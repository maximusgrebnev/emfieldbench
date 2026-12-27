"""Native FP64 CUDA C++ ``RawKernel`` suite for ``gpu_dense`` (CuPy/NVRTC).

Every kernel computes in full IEEE FP64 (``double`` / ``double2``) with zero
precision compromise versus CPU FP64 formulations:
- ``emfb_cuda_pws_far_z2`` — fused O(N^2) PWS-3.0 far-field 2x2 Gauss assembly.
- ``emfb_cuda_rwg_far_and_near`` — coalesced O(T^2) RWG centroid ``S0`` + compact
  near-pair slot list.
- ``emfb_cuda_rwg_near_wilton`` — exact analytic Wilton (1984) ``1/R`` + 7x7
  Dunavant cancellation-free smooth Green's function for all near pairs.
- ``emfb_cuda_rwg_accumulate_z`` — coalesced O(M^2) RWG impedance accumulation
  directly into device ``Z`` (direct + optional PEC image pass).
- ``emfb_cuda_rwg_far_field_nvec`` / ``emfb_cuda_wire_far_field_nvec`` — FP64
  GPU far-field pattern vector evaluation for dense 3D angular grids.
"""
from __future__ import annotations

import math
import threading
from typing import Any

import numpy as np

from .device import get_cupy

_CUDA_SOURCE = r"""
#define AFB_INV4PI 0.079577471545947667884441881686257
#define AFB_TWOPI  6.283185307179586476925286766559006
#define AFB_PI     3.141592653589793238462643383279503

struct dvec3 {
    double x, y, z;
};

__device__ __forceinline__ dvec3 dv3(double x, double y, double z) {
    dvec3 v = {x, y, z};
    return v;
}
__device__ __forceinline__ dvec3 dv_load(const double *p, int idx) {
    const double *q = p + (long long)idx * 3;
    return dv3(q[0], q[1], q[2]);
}
__device__ __forceinline__ dvec3 dv_add(dvec3 a, dvec3 b) {
    return dv3(a.x + b.x, a.y + b.y, a.z + b.z);
}
__device__ __forceinline__ dvec3 dv_sub(dvec3 a, dvec3 b) {
    return dv3(a.x - b.x, a.y - b.y, a.z - b.z);
}
__device__ __forceinline__ dvec3 dv_scale(double s, dvec3 a) {
    return dv3(s * a.x, s * a.y, s * a.z);
}
__device__ __forceinline__ double dv_dot(dvec3 a, dvec3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
__device__ __forceinline__ dvec3 dv_cross(dvec3 a, dvec3 b) {
    return dv3(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    );
}
__device__ __forceinline__ double dv_norm(dvec3 a) {
    return sqrt(a.x * a.x + a.y * a.y + a.z * a.z);
}
__device__ __forceinline__ double2 c2_add(double2 a, double2 b) {
    return make_double2(a.x + b.x, a.y + b.y);
}
__device__ __forceinline__ double2 c2_scale(double s, double2 a) {
    return make_double2(s * a.x, s * a.y);
}
__device__ __forceinline__ double2 c2_mul(double2 a, double2 b) {
    return make_double2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

extern "C" __global__ void emfb_cuda_pws_far_z2(
    int n,
    int r0,
    int nb,
    double k,
    double omega_mu0,
    double inv_omega_eps0,
    double scalar_sign,
    const double *los,
    const double *his,
    const double *los_s,
    const double *his_s,
    const double *tans,
    const double *ctans_s,
    const double *lengths,
    const double *radii,
    const double *wm_f,
    const double *wp_f,
    const double *dm_f,
    const double *dp_f,
    double2 *z2_out)
{
    int j = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int bi = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (bi >= nb || j >= n) return;
    int i = r0 + bi;

    const double xi_far[2] = { 0.21132486540518711775, 0.78867513459481288225 };
    dvec3 lo_m = dv_load(los, i);
    dvec3 d_m  = dv_sub(dv_load(his, i), lo_m);
    dvec3 lo_n = dv_load(los_s, j);
    dvec3 d_n  = dv_sub(dv_load(his_s, j), lo_n);
    double a2 = radii[i] * radii[j];

    double2 v00 = make_double2(0.0, 0.0), v01 = make_double2(0.0, 0.0);
    double2 v10 = make_double2(0.0, 0.0), v11 = make_double2(0.0, 0.0);
    double2 s00 = make_double2(0.0, 0.0), s01 = make_double2(0.0, 0.0);
    double2 s10 = make_double2(0.0, 0.0), s11 = make_double2(0.0, 0.0);

    for (int p = 0; p < 2; ++p) {
        dvec3 xm = dv_add(lo_m, dv_scale(xi_far[p], d_m));
        double wmp = wm_f[i * 2 + p];
        double wpp = wp_f[i * 2 + p];
        double dmp = dm_f[i * 2 + p];
        double dpp = dp_f[i * 2 + p];
        for (int q = 0; q < 2; ++q) {
            dvec3 xn = dv_add(lo_n, dv_scale(xi_far[q], d_n));
            double wmq = wm_f[j * 2 + q];
            double wpq = wp_f[j * 2 + q];
            double dmq = dm_f[j * 2 + q];
            double dpq = dp_f[j * 2 + q];
            dvec3 df = dv_sub(xm, xn);
            double r = sqrt(dv_dot(df, df) + a2);
            double ph = -k * r;
            double inv_r = AFB_INV4PI / r;
            double2 g = make_double2(cos(ph) * inv_r, sin(ph) * inv_r);
            v00 = c2_add(v00, c2_scale(wmp * wmq, g));
            v01 = c2_add(v01, c2_scale(wmp * wpq, g));
            v10 = c2_add(v10, c2_scale(wpp * wmq, g));
            v11 = c2_add(v11, c2_scale(wpp * wpq, g));
            s00 = c2_add(s00, c2_scale(dmp * dmq, g));
            s01 = c2_add(s01, c2_scale(dmp * dpq, g));
            s10 = c2_add(s10, c2_scale(dpp * dmq, g));
            s11 = c2_add(s11, c2_scale(dpp * dpq, g));
        }
    }

    double td = dv_dot(dv_load(tans, i), dv_load(ctans_s, j));
    double cv = omega_mu0 * lengths[i] * lengths[j] * td;
    double cs = -scalar_sign * inv_omega_eps0;

    long long n2 = (long long)(2 * n);
    long long r_out = (long long)(2 * i);
    long long c_out = (long long)(2 * j);
    z2_out[r_out * n2 + c_out] = make_double2(
        -cv * v00.y - cs * s00.y, cv * v00.x + cs * s00.x
    );
    z2_out[r_out * n2 + c_out + 1] = make_double2(
        -cv * v01.y - cs * s01.y, cv * v01.x + cs * s01.x
    );
    z2_out[(r_out + 1) * n2 + c_out] = make_double2(
        -cv * v10.y - cs * s10.y, cv * v10.x + cs * s10.x
    );
    z2_out[(r_out + 1) * n2 + c_out + 1] = make_double2(
        -cv * v11.y - cs * s11.y, cv * v11.x + cs * s11.x
    );
}

extern "C" __global__ void emfb_cuda_rwg_far_and_near(
    int n_o,
    int n_s,
    double k,
    double near_factor,
    const double *cents_o,
    const double *areas_o,
    const double *diam_o,
    const double *cents_s,
    const double *areas_s,
    const double *diam_s,
    double2 *s0_out,
    int *near_slot,
    unsigned int *near_pair,
    unsigned int *near_cnt)
{
    int j = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int i = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (i >= n_o || j >= n_s) return;
    long long lin = (long long)i * (long long)n_s + (long long)j;
    dvec3 df = dv_sub(dv_load(cents_o, i), dv_load(cents_s, j));
    double r = dv_norm(df);
    double dmax = fmax(diam_o[i], diam_s[j]);
    if (r < near_factor * dmax) {
        unsigned int idx = atomicAdd(near_cnt, 1u);
        near_slot[lin] = (int)idx;
        near_pair[(long long)idx * 2]     = (unsigned int)i;
        near_pair[(long long)idx * 2 + 1] = (unsigned int)j;
        return;
    }
    near_slot[lin] = -1;
    if (r <= 0.0) {
        s0_out[lin] = make_double2(0.0, 0.0);
        return;
    }
    double ph = -k * r;
    double amp = areas_o[i] * areas_s[j] * AFB_INV4PI / fmax(r, 1.0e-30);
    s0_out[lin] = make_double2(cos(ph) * amp, sin(ph) * amp);
}

__device__ __forceinline__ void wilton_1_over_r_fp64(
    dvec3 obs, dvec3 v0, dvec3 v1, dvec3 v2,
    double &i_s_out, dvec3 &i_r_out)
{
    dvec3 e0 = dv_sub(v1, v0);
    dvec3 e1 = dv_sub(v2, v1);
    dvec3 e2 = dv_sub(v0, v2);
    dvec3 n_vec = dv_cross(e0, dv_sub(v2, v0));
    double area2 = dv_norm(n_vec);
    dvec3 n_hat = dv_scale(1.0 / fmax(area2, 1.0e-30), n_vec);

    double d = dv_dot(dv_sub(obs, v0), n_hat);
    double abs_d = fabs(d);
    dvec3 rho = dv_sub(obs, dv_scale(d, n_hat));

    double i_s = 0.0;
    dvec3 i_rho = dv3(0.0, 0.0, 0.0);

    dvec3 vas[3] = { v0, v1, v2 };
    dvec3 vbs[3] = { v1, v2, v0 };
    dvec3 eds[3] = { e0, e1, e2 };

    for (int e = 0; e < 3; ++e) {
        dvec3 va = vas[e];
        dvec3 vb = vbs[e];
        dvec3 edge = eds[e];
        double elen = dv_norm(edge);
        dvec3 l_hat = dv_scale(1.0 / fmax(elen, 1.0e-30), edge);
        dvec3 u_hat = dv_cross(l_hat, n_hat);

        dvec3 ra = dv_sub(va, rho);
        dvec3 rb = dv_sub(vb, rho);
        double l_minus = dv_dot(ra, l_hat);
        double l_plus  = dv_dot(rb, l_hat);
        double p0 = dv_dot(ra, u_hat);

        double r_minus = dv_norm(dv_sub(va, obs));
        double r_plus  = dv_norm(dv_sub(vb, obs));
        double r0_sq = p0 * p0 + d * d;

        double num = (l_plus >= 0.0)
            ? (r_plus + l_plus)
            : (r0_sq / fmax(r_plus - l_plus, 1.0e-30));
        double den = (l_minus >= 0.0)
            ? (r_minus + l_minus)
            : (r0_sq / fmax(r_minus - l_minus, 1.0e-30));
        double log_term = (r0_sq > 1.0e-30 && num > 1.0e-30 && den > 1.0e-30)
            ? log(num / den) : 0.0;

        double ang = 0.0;
        if (abs_d > 1.0e-30 && fabs(p0) > 1.0e-30) {
            double t_plus  = atan2(p0 * l_plus,  r0_sq + abs_d * r_plus);
            double t_minus = atan2(p0 * l_minus, r0_sq + abs_d * r_minus);
            ang = abs_d * (t_plus - t_minus);
        }
        i_s += p0 * log_term - ang;

        double v_coeff = 0.5 * (r0_sq * log_term + l_plus * r_plus - l_minus * r_minus);
        i_rho = dv_add(i_rho, dv_scale(v_coeff, u_hat));
    }
    i_s_out = i_s;
    i_r_out = dv_add(i_rho, dv_scale(i_s, rho));
}

extern "C" __global__ void emfb_cuda_rwg_near_wilton(
    int n_s,
    unsigned int n_near,
    double k,
    const unsigned int *pairs,
    const double *lv0_o,
    const double *lv1_o,
    const double *lv2_o,
    const double *cents_o,
    const double *areas_o,
    const double *lv0_s,
    const double *lv1_s,
    const double *lv2_s,
    const double *cents_s,
    const double *areas_s,
    double2 *s0_out,
    double2 *sm_out,
    double2 *sn_out,
    double2 *dd_out)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n_near) return;
    int ti = (int)pairs[(long long)gid * 2];
    int tj = (int)pairs[(long long)gid * 2 + 1];

    const double b0[7] = {
        1.0 / 3.0, 0.059715871789770, 0.470142064105115, 0.470142064105115,
        0.797426985353087, 0.101286507323456, 0.101286507323456
    };
    const double b1[7] = {
        1.0 / 3.0, 0.470142064105115, 0.059715871789770, 0.470142064105115,
        0.101286507323456, 0.797426985353087, 0.101286507323456
    };
    const double b2[7] = {
        1.0 / 3.0, 0.470142064105115, 0.470142064105115, 0.059715871789770,
        0.101286507323456, 0.101286507323456, 0.797426985353087
    };
    const double w7[7] = {
        0.225, 0.132394152788506, 0.132394152788506, 0.132394152788506,
        0.125939180544827, 0.125939180544827, 0.125939180544827
    };

    dvec3 vo0 = dv_load(lv0_o, ti), vo1 = dv_load(lv1_o, ti), vo2 = dv_load(lv2_o, ti);
    dvec3 vs0 = dv_load(lv0_s, tj), vs1 = dv_load(lv1_s, tj), vs2 = dv_load(lv2_s, tj);
    dvec3 dc  = dv_sub(dv_load(cents_o, ti), dv_load(cents_s, tj));
    double ai = areas_o[ti];
    double aj = areas_s[tj];

    dvec3 src_pts[7];
    for (int q = 0; q < 7; ++q) {
        dvec3 s_ab = dv_add(dv_scale(b0[q], vs0), dv_scale(b1[q], vs1));
        src_pts[q] = dv_add(s_ab, dv_scale(b2[q], vs2));
    }

    double2 acc_s0  = make_double2(0.0, 0.0);
    double2 acc_sm0 = make_double2(0.0, 0.0);
    double2 acc_sm1 = make_double2(0.0, 0.0);
    double2 acc_sm2 = make_double2(0.0, 0.0);
    double2 acc_sn0 = make_double2(0.0, 0.0);
    double2 acc_sn1 = make_double2(0.0, 0.0);
    double2 acc_sn2 = make_double2(0.0, 0.0);
    double2 acc_dd  = make_double2(0.0, 0.0);

    for (int p = 0; p < 7; ++p) {
        dvec3 o_ab = dv_add(dv_scale(b0[p], vo0), dv_scale(b1[p], vo1));
        dvec3 r_o_rel = dv_add(o_ab, dv_scale(b2[p], vo2));
        dvec3 obs_j = dv_add(r_o_rel, dc);

        double is_st;
        dvec3 ir_st;
        wilton_1_over_r_fp64(obs_j, vs0, vs1, vs2, is_st, ir_st);
        double2 is_tot = make_double2(is_st * AFB_INV4PI, 0.0);
        double2 ir0 = make_double2(ir_st.x * AFB_INV4PI, 0.0);
        double2 ir1 = make_double2(ir_st.y * AFB_INV4PI, 0.0);
        double2 ir2 = make_double2(ir_st.z * AFB_INV4PI, 0.0);

        for (int q = 0; q < 7; ++q) {
            dvec3 sq = src_pts[q];
            double rn = dv_norm(dv_sub(obs_j, sq));
            double2 g_sm;
            if (rn > 1.0e-14) {
                double kr = k * rn;
                double sh = sin(0.5 * kr);
                double inv_r = AFB_INV4PI / rn;
                g_sm = make_double2(-2.0 * sh * sh * inv_r, -sin(kr) * inv_r);
            } else {
                g_sm = make_double2(0.0, -k * AFB_INV4PI);
            }
            double2 wg = c2_scale(aj * w7[q], g_sm);
            is_tot = c2_add(is_tot, wg);
            ir0 = c2_add(ir0, c2_scale(sq.x, wg));
            ir1 = c2_add(ir1, c2_scale(sq.y, wg));
            ir2 = c2_add(ir2, c2_scale(sq.z, wg));
        }

        double wp = ai * w7[p];
        acc_s0  = c2_add(acc_s0,  c2_scale(wp, is_tot));
        acc_sm0 = c2_add(acc_sm0, c2_scale(wp * r_o_rel.x, is_tot));
        acc_sm1 = c2_add(acc_sm1, c2_scale(wp * r_o_rel.y, is_tot));
        acc_sm2 = c2_add(acc_sm2, c2_scale(wp * r_o_rel.z, is_tot));
        acc_sn0 = c2_add(acc_sn0, c2_scale(wp, ir0));
        acc_sn1 = c2_add(acc_sn1, c2_scale(wp, ir1));
        acc_sn2 = c2_add(acc_sn2, c2_scale(wp, ir2));
        double2 dd_p = c2_add(
            c2_add(c2_scale(r_o_rel.x, ir0), c2_scale(r_o_rel.y, ir1)),
            c2_scale(r_o_rel.z, ir2)
        );
        acc_dd = c2_add(acc_dd, c2_scale(wp, dd_p));
    }

    s0_out[(long long)ti * (long long)n_s + (long long)tj] = acc_s0;
    long long s3 = (long long)gid * 3;
    sm_out[s3]     = acc_sm0;
    sm_out[s3 + 1] = acc_sm1;
    sm_out[s3 + 2] = acc_sm2;
    sn_out[s3]     = acc_sn0;
    sn_out[s3 + 1] = acc_sn1;
    sn_out[s3 + 2] = acc_sn2;
    dd_out[gid]    = acc_dd;
}

extern "C" __global__ void emfb_cuda_rwg_accumulate_z(
    int m_edges,
    int n_s,
    int add_to_z,
    double c_v_re,
    double c_v_im,
    double c_s_re,
    double c_s_im,
    const int *e_tp,
    const int *e_tm,
    const double *e_scp,
    const double *e_scm,
    const double *e_upo,
    const double *e_umo,
    const double *e_ups,
    const double *e_ums,
    const double2 *s0_mat,
    const int *nslot,
    const double2 *sm_arr,
    const double2 *sn_arr,
    const double2 *dd_arr,
    double2 *z_out)
{
    int q = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int p = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (p >= m_edges || q >= m_edges) return;

    int ta_arr[2] = { e_tp[p], e_tm[p] };
    int tb_arr[2] = { e_tp[q], e_tm[q] };
    double sa_arr[2] = { e_scp[p], e_scm[p] };
    double sb_arr[2] = { e_scp[q], e_scm[q] };
    dvec3 ua_arr[2] = { dv_load(e_upo, p), dv_load(e_umo, p) };
    dvec3 ub_arr[2] = { dv_load(e_ups, q), dv_load(e_ums, q) };

    double2 total = make_double2(0.0, 0.0);
    double2 c_v = make_double2(c_v_re, c_v_im);
    double2 c_s = make_double2(c_s_re, c_s_im);

    for (int a = 0; a < 2; ++a) {
        int ta = ta_arr[a];
        if (ta < 0) continue;
        double sa = sa_arr[a];
        dvec3 ua = ua_arr[a];
        long long row_off = (long long)ta * (long long)n_s;
        for (int b = 0; b < 2; ++b) {
            int tb = tb_arr[b];
            if (tb < 0) continue;
            double sc = sa * sb_arr[b];
            dvec3 ub = ub_arr[b];
            long long lin = row_off + (long long)tb;
            double2 s0 = s0_mat[lin];
            double2 vec = c2_scale(dv_dot(ua, ub), s0);
            int slot = nslot[lin];
            if (slot >= 0) {
                long long s3 = (long long)slot * 3;
                double2 dd = dd_arr[slot];
                double2 ua_sn = c2_add(
                    c2_add(c2_scale(ua.x, sn_arr[s3]), c2_scale(ua.y, sn_arr[s3 + 1])),
                    c2_scale(ua.z, sn_arr[s3 + 2])
                );
                double2 ub_sm = c2_add(
                    c2_add(c2_scale(ub.x, sm_arr[s3]), c2_scale(ub.y, sm_arr[s3 + 1])),
                    c2_scale(ub.z, sm_arr[s3 + 2])
                );
                vec = c2_add(vec, c2_add(dd, c2_add(ua_sn, ub_sm)));
            }
            double2 contrib = c2_add(c2_mul(c_v, vec), c2_mul(c_s, s0));
            total = c2_add(total, c2_scale(sc, contrib));
        }
    }

    long long z_idx = (long long)p * (long long)m_edges + (long long)q;
    if (add_to_z) {
        z_out[z_idx] = c2_add(z_out[z_idx], total);
    } else {
        z_out[z_idx] = total;
    }
}

extern "C" __global__ void emfb_cuda_rwg_far_field_nvec(
    int n_dir,
    int n_tri,
    double k,
    const double *r_hat,
    const double *cents,
    const double2 *mom_x,
    const double2 *mom_y,
    const double2 *mom_z,
    double2 *nvec_out)
{
    int d = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (d >= n_dir) return;
    dvec3 rh = dv_load(r_hat, d);
    double2 nx = make_double2(0.0, 0.0);
    double2 ny = make_double2(0.0, 0.0);
    double2 nz = make_double2(0.0, 0.0);
    for (int t = 0; t < n_tri; ++t) {
        double ph = k * dv_dot(rh, dv_load(cents, t));
        double2 e = make_double2(cos(ph), sin(ph));
        nx = c2_add(nx, c2_mul(e, mom_x[t]));
        ny = c2_add(ny, c2_mul(e, mom_y[t]));
        nz = c2_add(nz, c2_mul(e, mom_z[t]));
    }
    long long o3 = (long long)d * 3;
    nvec_out[o3]     = nx;
    nvec_out[o3 + 1] = ny;
    nvec_out[o3 + 2] = nz;
}

extern "C" __global__ void emfb_cuda_wire_far_field_nvec(
    int n_dir,
    int n_seg,
    double k,
    const double *r_hat,
    const double *mids,
    const double *tans,
    const double *kl_i2pi,
    const double2 *stan_x,
    const double2 *stan_y,
    const double2 *stan_z,
    double2 *nvec_out)
{
    int d = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (d >= n_dir) return;
    dvec3 rh = dv_load(r_hat, d);
    double2 nx = make_double2(0.0, 0.0);
    double2 ny = make_double2(0.0, 0.0);
    double2 nz = make_double2(0.0, 0.0);
    for (int s = 0; s < n_seg; ++s) {
        double ph = k * dv_dot(rh, dv_load(mids, s));
        double x = dv_dot(rh, dv_load(tans, s)) * kl_i2pi[s];
        double px = AFB_PI * x;
        double sc = (fabs(px) < 1.0e-7) ? (1.0 - (px * px) / 6.0) : (sin(px) / px);
        double2 w = make_double2(cos(ph) * sc, sin(ph) * sc);
        nx = c2_add(nx, c2_mul(w, stan_x[s]));
        ny = c2_add(ny, c2_mul(w, stan_y[s]));
        nz = c2_add(nz, c2_mul(w, stan_z[s]));
    }
    long long o3 = (long long)d * 3;
    nvec_out[o3]     = nx;
    nvec_out[o3 + 1] = ny;
    nvec_out[o3 + 2] = nz;
}
"""

_KERNEL_LOCK = threading.Lock()
_KERNEL_CACHE: dict[tuple[int, str], Any] = {}


def has_cuda_raw_kernel(xp: Any) -> bool:
    """Return True iff *xp* is a real CuPy module supporting ``RawKernel``."""
    return bool(xp is not None and callable(getattr(xp, "RawKernel", None)))


def get_cuda_kernel(xp: Any, name: str) -> Any:
    """Compile (once per CuPy module) and cache a CUDA ``RawKernel`` by name."""
    key = (id(xp), name)
    with _KERNEL_LOCK:
        kern = _KERNEL_CACHE.get(key)
        if kern is None:
            kern = xp.RawKernel(_CUDA_SOURCE, name)
            _KERNEL_CACHE[key] = kern
        return kern


def cuda_rwg_far_field_nvec(
    r_hat: np.ndarray,
    cents: np.ndarray,
    mom: np.ndarray,
    k: float,
) -> np.ndarray | None:
    """Evaluate 3D surface far-field pattern vector ``N(r_hat)`` on CUDA FP64."""
    xp = get_cupy()
    if not has_cuda_raw_kernel(xp):
        return None
    n_dir = int(r_hat.shape[0])
    n_tri = int(cents.shape[0])
    if n_dir <= 0 or n_tri <= 0:
        return np.zeros((n_dir, 3), dtype=np.complex128)
    try:
        kern = get_cuda_kernel(xp, "emfb_cuda_rwg_far_field_nvec")
        rh_d = xp.asarray(np.ascontiguousarray(r_hat, dtype=np.float64))
        c_d = xp.asarray(np.ascontiguousarray(cents, dtype=np.float64))
        mx_d = xp.asarray(np.ascontiguousarray(mom[:, 0], dtype=np.complex128))
        my_d = xp.asarray(np.ascontiguousarray(mom[:, 1], dtype=np.complex128))
        mz_d = xp.asarray(np.ascontiguousarray(mom[:, 2], dtype=np.complex128))
        out_d = xp.empty((n_dir, 3), dtype=xp.complex128)
        block = 256
        grid = (math.ceil(n_dir / block),)
        kern(
            grid,
            (block,),
            (n_dir, n_tri, float(k), rh_d, c_d, mx_d, my_d, mz_d, out_d),
        )
        return np.ascontiguousarray(xp.asnumpy(out_d))
    except Exception:
        return None


def cuda_wire_far_field_nvec(
    r_hat: np.ndarray,
    mids: np.ndarray,
    tans: np.ndarray,
    kl_inv2pi: np.ndarray,
    scaled_tans: np.ndarray,
    k: float,
) -> np.ndarray | None:
    """Evaluate wire segment far-field pattern vector ``N(r_hat)`` on CUDA FP64."""
    xp = get_cupy()
    if not has_cuda_raw_kernel(xp):
        return None
    n_dir = int(r_hat.shape[0])
    n_seg = int(mids.shape[0])
    if n_dir <= 0 or n_seg <= 0:
        return np.zeros((n_dir, 3), dtype=np.complex128)
    try:
        kern = get_cuda_kernel(xp, "emfb_cuda_wire_far_field_nvec")
        rh_d = xp.asarray(np.ascontiguousarray(r_hat, dtype=np.float64))
        mid_d = xp.asarray(np.ascontiguousarray(mids, dtype=np.float64))
        tan_d = xp.asarray(np.ascontiguousarray(tans, dtype=np.float64))
        kl_d = xp.asarray(np.ascontiguousarray(kl_inv2pi, dtype=np.float64))
        sx_d = xp.asarray(np.ascontiguousarray(scaled_tans[:, 0], dtype=np.complex128))
        sy_d = xp.asarray(np.ascontiguousarray(scaled_tans[:, 1], dtype=np.complex128))
        sz_d = xp.asarray(np.ascontiguousarray(scaled_tans[:, 2], dtype=np.complex128))
        out_d = xp.empty((n_dir, 3), dtype=xp.complex128)
        block = 256
        grid = (math.ceil(n_dir / block),)
        kern(
            grid,
            (block,),
            (n_dir, n_seg, float(k), rh_d, mid_d, tan_d, kl_d, sx_d, sy_d, sz_d, out_d),
        )
        return np.ascontiguousarray(xp.asnumpy(out_d))
    except Exception:
        return None
