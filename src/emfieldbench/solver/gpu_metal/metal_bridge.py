"""ctypes + cached Objective-C/Metal compute shader bridge for Apple Silicon.

Compiles a small Objective-C + Metal Shading Language (MSL) shared library once
using macOS ``clang`` and caches it under
``$XDG_CACHE_HOME/emfieldbench/metal/`` (or ``~/.cache/emfieldbench/metal/``).
When macOS/Metal/``clang`` is unavailable or compilation/dispatch fails, every
helper returns ``None`` cleanly so callers fall back to Apple Accelerate CPU.

GPU compute kernels provided:
- ``pws_far_z2`` — coalesced O(N^2) PWS far-field Galerkin block assembly.
- ``rwg_far_s0`` — coalesced O(T^2) RWG centroid scalar moment assembly.
- ``rwg_far_and_near`` + ``rwg_near_wilton`` + ``rwg_accumulate_z`` —
  complete end-to-end 3D Surface RWG impedance assembly on unified-memory Metal
  GPU (centroid-shifted local moments, exact Wilton 1/R + direct 7-pt Dunavant
  quadrature for well-separated source triangles, cancellation-free
  ``-2 sin^2(kR/2)`` smooth Green's function, and optional PEC-image pass).
- ``rwg_far_field_nvec`` / ``wire_far_field_nvec`` — GPU far-field pattern
  vector evaluation for dense 3D angular grids (e.g. 1 deg / 2 deg).
"""
from __future__ import annotations

import contextlib
import ctypes
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np

_OBJC_METAL_SOURCE = r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>
#include <string.h>

static const char *kAfbMetalMSL =
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"\n"
"constant float kInv4Pi = 0.07957747154594767f;\n"
"constant float kTwoPi  = 6.283185307179586f;\n"
"constant float kPi     = 3.141592653589793f;\n"
"\n"
"inline float2 cmul(float2 a, float2 b) {\n"
"    return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);\n"
"}\n"
"\n"
"struct PwsParams {\n"
"    int   n;\n"
"    float inv_lambda;\n"
"    float omega_mu0;\n"
"    float inv_omega_eps0;\n"
"    float scalar_sign;\n"
"};\n"
"\n"
"struct RwgParams {\n"
"    int   n_o;\n"
"    int   n_s;\n"
"    float inv_lambda;\n"
"};\n"
"\n"
"struct RwgFullParams {\n"
"    int   n_o;\n"
"    int   n_s;\n"
"    int   m_edges;\n"
"    int   add_to_z;\n"
"    float k;\n"
"    float inv_lambda;\n"
"    float near_factor;\n"
"    float pad0;\n"
"    float2 c_v;\n"
"    float2 c_s;\n"
"};\n"
"\n"
"struct FarFieldParams {\n"
"    int   n_dir;\n"
"    int   n_elem;\n"
"    float inv_lambda;\n"
"};\n"
"\n"
"kernel void pws_far_z2(\n"
"    constant PwsParams &prm      [[buffer(0)]],\n"
"    device const float3 *los     [[buffer(1)]],\n"
"    device const float3 *his     [[buffer(2)]],\n"
"    device const float3 *los_s   [[buffer(3)]],\n"
"    device const float3 *his_s   [[buffer(4)]],\n"
"    device const float3 *tans    [[buffer(5)]],\n"
"    device const float3 *ctans_s [[buffer(6)]],\n"
"    device const float  *lengths [[buffer(7)]],\n"
"    device const float  *radii   [[buffer(8)]],\n"
"    device const float  *wm_f    [[buffer(9)]],\n"
"    device const float  *wp_f    [[buffer(10)]],\n"
"    device const float  *dm_f    [[buffer(11)]],\n"
"    device const float  *dp_f    [[buffer(12)]],\n"
"    device float2       *z2_out  [[buffer(13)]],\n"
"    uint2 gid [[thread_position_in_grid]])\n"
"{\n"
"    int j = int(gid.x);\n"
"    int i = int(gid.y);\n"
"    int n = prm.n;\n"
"    if (i >= n || j >= n) return;\n"
"\n"
"    const float xi_far[2] = { 0.21132486540518713f, 0.7886751345948129f };\n"
"    float3 lo_m = los[i];\n"
"    float3 d_m  = his[i] - lo_m;\n"
"    float3 lo_n = los_s[j];\n"
"    float3 d_n  = his_s[j] - lo_n;\n"
"    float a2 = radii[i] * radii[j];\n"
"\n"
"    float2 v00 = float2(0.0f), v01 = float2(0.0f), v10 = float2(0.0f), v11 = float2(0.0f);\n"
"    float2 s00 = float2(0.0f), s01 = float2(0.0f), s10 = float2(0.0f), s11 = float2(0.0f);\n"
"\n"
"    for (int p = 0; p < 2; ++p) {\n"
"        float3 xm = lo_m + xi_far[p] * d_m;\n"
"        float wmp = wm_f[i * 2 + p];\n"
"        float wpp = wp_f[i * 2 + p];\n"
"        float dmp = dm_f[i * 2 + p];\n"
"        float dpp = dp_f[i * 2 + p];\n"
"        for (int q = 0; q < 2; ++q) {\n"
"            float3 xn = lo_n + xi_far[q] * d_n;\n"
"            float wmq = wm_f[j * 2 + q];\n"
"            float wpq = wp_f[j * 2 + q];\n"
"            float dmq = dm_f[j * 2 + q];\n"
"            float dpq = dp_f[j * 2 + q];\n"
"            float3 df = xm - xn;\n"
"            float r2 = dot(df, df) + a2;\n"
"            float r = sqrt(max(r2, 1.0e-24f));\n"
"            float cyc = r * prm.inv_lambda;\n"
"            float ph = -kTwoPi * (cyc - floor(cyc));\n"
"            float inv_r = kInv4Pi / r;\n"
"            float2 g = float2(cos(ph) * inv_r, sin(ph) * inv_r);\n"
"            v00 += (wmp * wmq) * g;\n"
"            v01 += (wmp * wpq) * g;\n"
"            v10 += (wpp * wmq) * g;\n"
"            v11 += (wpp * wpq) * g;\n"
"            s00 += (dmp * dmq) * g;\n"
"            s01 += (dmp * dpq) * g;\n"
"            s10 += (dpp * dmq) * g;\n"
"            s11 += (dpp * dpq) * g;\n"
"        }\n"
"    }\n"
"\n"
"    float td = dot(tans[i], ctans_s[j]);\n"
"    float cv = prm.omega_mu0 * lengths[i] * lengths[j] * td;\n"
"    float cs = -prm.scalar_sign * prm.inv_omega_eps0;\n"
"\n"
"    int n2 = 2 * n;\n"
"    int r0 = 2 * i;\n"
"    int c0 = 2 * j;\n"
"    z2_out[r0 * n2 + c0]         = float2(-cv * v00.y - cs * s00.y, cv * v00.x + cs * s00.x);\n"
"    z2_out[r0 * n2 + c0 + 1]     = float2(-cv * v01.y - cs * s01.y, cv * v01.x + cs * s01.x);\n"
"    z2_out[(r0 + 1) * n2 + c0]   = float2(-cv * v10.y - cs * s10.y, cv * v10.x + cs * s10.x);\n"
"    z2_out[(r0 + 1) * n2 + c0+1] = float2(-cv * v11.y - cs * s11.y, cv * v11.x + cs * s11.x);\n"
"}\n"
"\n"
"kernel void rwg_far_s0(\n"
"    constant RwgParams &prm      [[buffer(0)]],\n"
"    device const float3 *cents_o [[buffer(1)]],\n"
"    device const float  *areas_o [[buffer(2)]],\n"
"    device const float3 *cents_s [[buffer(3)]],\n"
"    device const float  *areas_s [[buffer(4)]],\n"
"    device float2       *s0_out  [[buffer(5)]],\n"
"    uint2 gid [[thread_position_in_grid]])\n"
"{\n"
"    int j = int(gid.x);\n"
"    int i = int(gid.y);\n"
"    if (i >= prm.n_o || j >= prm.n_s) return;\n"
"    float3 df = cents_o[i] - cents_s[j];\n"
"    float r = length(df);\n"
"    if (r <= 1.0e-12f) {\n"
"        s0_out[i * prm.n_s + j] = float2(0.0f, 0.0f);\n"
"        return;\n"
"    }\n"
"    float cyc = r * prm.inv_lambda;\n"
"    float ph = -kTwoPi * (cyc - floor(cyc));\n"
"    float amp = areas_o[i] * areas_s[j] * kInv4Pi / r;\n"
"    s0_out[i * prm.n_s + j] = float2(cos(ph) * amp, sin(ph) * amp);\n"
"}\n"
"\n"
"kernel void rwg_far_and_near(\n"
"    constant RwgFullParams &prm    [[buffer(0)]],\n"
"    device const float3 *cents_o   [[buffer(1)]],\n"
"    device const float  *areas_o   [[buffer(2)]],\n"
"    device const float  *diam_o    [[buffer(3)]],\n"
"    device const float3 *cents_s   [[buffer(4)]],\n"
"    device const float  *areas_s   [[buffer(5)]],\n"
"    device const float  *diam_s    [[buffer(6)]],\n"
"    device float2       *s0_out    [[buffer(7)]],\n"
"    device int          *near_slot [[buffer(8)]],\n"
"    device uint2        *near_pair [[buffer(9)]],\n"
"    device atomic_uint  *near_cnt  [[buffer(10)]],\n"
"    uint2 gid [[thread_position_in_grid]])\n"
"{\n"
"    int j = int(gid.x);\n"
"    int i = int(gid.y);\n"
"    if (i >= prm.n_o || j >= prm.n_s) return;\n"
"    int lin = i * prm.n_s + j;\n"
"    float3 df = cents_o[i] - cents_s[j];\n"
"    float r = length(df);\n"
"    float dmax = max(diam_o[i], diam_s[j]);\n"
"    if (r < prm.near_factor * dmax) {\n"
"        uint idx = atomic_fetch_add_explicit(near_cnt, 1u, memory_order_relaxed);\n"
"        near_slot[lin] = int(idx);\n"
"        near_pair[idx] = uint2(uint(i), uint(j));\n"
"        return;\n"
"    }\n"
"    near_slot[lin] = -1;\n"
"    if (r <= 1.0e-12f) {\n"
"        s0_out[lin] = float2(0.0f, 0.0f);\n"
"        return;\n"
"    }\n"
"    float cyc = r * prm.inv_lambda;\n"
"    float ph = -kTwoPi * (cyc - floor(cyc));\n"
"    float amp = areas_o[i] * areas_s[j] * kInv4Pi / r;\n"
"    s0_out[lin] = float2(cos(ph) * amp, sin(ph) * amp);\n"
"}\n"
"\n"
"inline void wilton_1_over_r(\n"
"    float3 obs, float3 v0, float3 v1, float3 v2,\n"
"    thread float &i_s_out, thread float3 &i_r_out)\n"
"{\n"
"    float3 e0 = v1 - v0;\n"
"    float3 e1 = v2 - v1;\n"
"    float3 e2 = v0 - v2;\n"
"    float3 n_vec = cross(e0, v2 - v0);\n"
"    float area2 = length(n_vec);\n"
"    float3 n_hat = n_vec / max(area2, 1.0e-30f);\n"
"\n"
"    float d = dot(obs - v0, n_hat);\n"
"    float abs_d = fabs(d);\n"
"    float3 rho = obs - d * n_hat;\n"
"\n"
"    float i_s = 0.0f;\n"
"    float3 i_rho = float3(0.0f);\n"
"\n"
"    float3 vas[3] = { v0, v1, v2 };\n"
"    float3 vbs[3] = { v1, v2, v0 };\n"
"    float3 eds[3] = { e0, e1, e2 };\n"
"\n"
"    for (int e = 0; e < 3; ++e) {\n"
"        float3 va = vas[e];\n"
"        float3 vb = vbs[e];\n"
"        float3 edge = eds[e];\n"
"        float elen = length(edge);\n"
"        float3 l_hat = edge / max(elen, 1.0e-30f);\n"
"        float3 u_hat = cross(l_hat, n_hat);\n"
"\n"
"        float3 ra = va - rho;\n"
"        float3 rb = vb - rho;\n"
"        float l_minus = dot(ra, l_hat);\n"
"        float l_plus  = dot(rb, l_hat);\n"
"        float p0 = dot(ra, u_hat);\n"
"\n"
"        float r_minus = length(va - obs);\n"
"        float r_plus  = length(vb - obs);\n"
"        float r0_sq = p0 * p0 + d * d;\n"
"\n"
"        float num = (l_plus >= 0.0f)\n"
"            ? (r_plus + l_plus)\n"
"            : (r0_sq / max(r_plus - l_plus, 1.0e-30f));\n"
"        float den = (l_minus >= 0.0f)\n"
"            ? (r_minus + l_minus)\n"
"            : (r0_sq / max(r_minus - l_minus, 1.0e-30f));\n"
"        float log_term = (r0_sq > 1.0e-28f && num > 1.0e-28f && den > 1.0e-28f)\n"
"            ? log(num / den) : 0.0f;\n"
"\n"
"        float ang = 0.0f;\n"
"        if (abs_d > 1.0e-24f && fabs(p0) > 1.0e-24f) {\n"
"            float t_plus  = atan2(p0 * l_plus,  r0_sq + abs_d * r_plus);\n"
"            float t_minus = atan2(p0 * l_minus, r0_sq + abs_d * r_minus);\n"
"            ang = abs_d * (t_plus - t_minus);\n"
"        }\n"
"        i_s += p0 * log_term - ang;\n"
"\n"
"        float v_coeff = 0.5f * (r0_sq * log_term + l_plus * r_plus - l_minus * r_minus);\n"
"        i_rho += v_coeff * u_hat;\n"
"    }\n"
"    i_s_out = i_s;\n"
"    i_r_out = i_rho + rho * i_s;\n"
"}\n"
"\n"
"kernel void rwg_near_wilton(\n"
"    constant RwgFullParams &prm    [[buffer(0)]],\n"
"    constant uint          &n_near [[buffer(1)]],\n"
"    device const uint2     *pairs  [[buffer(2)]],\n"
"    device const float3    *lv0_o  [[buffer(3)]],\n"
"    device const float3    *lv1_o  [[buffer(4)]],\n"
"    device const float3    *lv2_o  [[buffer(5)]],\n"
"    device const float3    *cents_o[[buffer(6)]],\n"
"    device const float     *areas_o[[buffer(7)]],\n"
"    device const float3    *lv0_s  [[buffer(8)]],\n"
"    device const float3    *lv1_s  [[buffer(9)]],\n"
"    device const float3    *lv2_s  [[buffer(10)]],\n"
"    device const float3    *cents_s[[buffer(11)]],\n"
"    device const float     *areas_s[[buffer(12)]],\n"
"    device const float     *diam_s [[buffer(13)]],\n"
"    device float2          *s0_out [[buffer(14)]],\n"
"    device float2          *sm_out [[buffer(15)]],\n"
"    device float2          *sn_out [[buffer(16)]],\n"
"    device float2          *dd_out [[buffer(17)]],\n"
"    uint gid [[thread_position_in_grid]])\n"
"{\n"
"    if (gid >= n_near) return;\n"
"    uint2 pr = pairs[gid];\n"
"    int ti = int(pr.x);\n"
"    int tj = int(pr.y);\n"
"\n"
"    const float b0[7] = {\n"
"        0.333333343f, 0.059715872f, 0.470142066f, 0.470142066f,\n"
"        0.797426999f, 0.101286508f, 0.101286508f\n"
"    };\n"
"    const float b1[7] = {\n"
"        0.333333343f, 0.470142066f, 0.059715872f, 0.470142066f,\n"
"        0.101286508f, 0.797426999f, 0.101286508f\n"
"    };\n"
"    const float b2[7] = {\n"
"        0.333333343f, 0.470142066f, 0.470142066f, 0.059715872f,\n"
"        0.101286508f, 0.101286508f, 0.797426999f\n"
"    };\n"
"    const float w7[7] = {\n"
"        0.225000000f, 0.132394150f, 0.132394150f, 0.132394150f,\n"
"        0.125939175f, 0.125939175f, 0.125939175f\n"
"    };\n"
"\n"
"    float3 vo0 = lv0_o[ti], vo1 = lv1_o[ti], vo2 = lv2_o[ti];\n"
"    float3 vs0 = lv0_s[tj], vs1 = lv1_s[tj], vs2 = lv2_s[tj];\n"
"    float3 dc  = cents_o[ti] - cents_s[tj];\n"
"    float ai = areas_o[ti];\n"
"    float aj = areas_s[tj];\n"
"    float quad_thresh = 2.5f * diam_s[tj];\n"
"\n"
"    float3 src_pts[7];\n"
"    for (int q = 0; q < 7; ++q) {\n"
"        src_pts[q] = b0[q] * vs0 + b1[q] * vs1 + b2[q] * vs2;\n"
"    }\n"
"\n"
"    float2 acc_s0  = float2(0.0f);\n"
"    float2 acc_sm0 = float2(0.0f), acc_sm1 = float2(0.0f), acc_sm2 = float2(0.0f);\n"
"    float2 acc_sn0 = float2(0.0f), acc_sn1 = float2(0.0f), acc_sn2 = float2(0.0f);\n"
"    float2 acc_dd  = float2(0.0f);\n"
"\n"
"    for (int p = 0; p < 7; ++p) {\n"
"        float3 r_o_rel = b0[p] * vo0 + b1[p] * vo1 + b2[p] * vo2;\n"
"        float3 obs_j = r_o_rel + dc;\n"
"        float dist_j = length(obs_j);\n"
"\n"
"        float2 is_tot = float2(0.0f);\n"
"        float2 ir0 = float2(0.0f), ir1 = float2(0.0f), ir2 = float2(0.0f);\n"
"\n"
"        if (dist_j > quad_thresh) {\n"
"            for (int q = 0; q < 7; ++q) {\n"
"                float3 sq = src_pts[q];\n"
"                float rn = length(obs_j - sq);\n"
"                float cyc = rn * prm.inv_lambda;\n"
"                float ph = -kTwoPi * (cyc - floor(cyc));\n"
"                float amp = aj * w7[q] * kInv4Pi / max(rn, 1.0e-30f);\n"
"                float2 g = float2(cos(ph) * amp, sin(ph) * amp);\n"
"                is_tot += g;\n"
"                ir0 += g * sq.x;\n"
"                ir1 += g * sq.y;\n"
"                ir2 += g * sq.z;\n"
"            }\n"
"        } else {\n"
"            float is_st;\n"
"            float3 ir_st;\n"
"            wilton_1_over_r(obs_j, vs0, vs1, vs2, is_st, ir_st);\n"
"            is_tot = float2(is_st * kInv4Pi, 0.0f);\n"
"            ir0 = float2(ir_st.x * kInv4Pi, 0.0f);\n"
"            ir1 = float2(ir_st.y * kInv4Pi, 0.0f);\n"
"            ir2 = float2(ir_st.z * kInv4Pi, 0.0f);\n"
"\n"
"            for (int q = 0; q < 7; ++q) {\n"
"                float3 sq = src_pts[q];\n"
"                float rn = length(obs_j - sq);\n"
"                float2 g_sm;\n"
"                if (rn > 1.0e-12f) {\n"
"                    float cyc = rn * prm.inv_lambda;\n"
"                    float kr = kTwoPi * (cyc - floor(cyc));\n"
"                    float sh = sin(0.5f * kr);\n"
"                    float inv_r = kInv4Pi / rn;\n"
"                    g_sm = float2(-2.0f * sh * sh * inv_r, -sin(kr) * inv_r);\n"
"                } else {\n"
"                    g_sm = float2(0.0f, -prm.k * kInv4Pi);\n"
"                }\n"
"                float2 wg = (aj * w7[q]) * g_sm;\n"
"                is_tot += wg;\n"
"                ir0 += wg * sq.x;\n"
"                ir1 += wg * sq.y;\n"
"                ir2 += wg * sq.z;\n"
"            }\n"
"        }\n"
"\n"
"        float wp = ai * w7[p];\n"
"        acc_s0  += wp * is_tot;\n"
"        acc_sm0 += (wp * r_o_rel.x) * is_tot;\n"
"        acc_sm1 += (wp * r_o_rel.y) * is_tot;\n"
"        acc_sm2 += (wp * r_o_rel.z) * is_tot;\n"
"        acc_sn0 += wp * ir0;\n"
"        acc_sn1 += wp * ir1;\n"
"        acc_sn2 += wp * ir2;\n"
"        acc_dd  += wp * (r_o_rel.x * ir0 + r_o_rel.y * ir1 + r_o_rel.z * ir2);\n"
"    }\n"
"\n"
"    s0_out[ti * prm.n_s + tj] = acc_s0;\n"
"    uint s3 = gid * 3u;\n"
"    sm_out[s3]     = acc_sm0;\n"
"    sm_out[s3 + 1] = acc_sm1;\n"
"    sm_out[s3 + 2] = acc_sm2;\n"
"    sn_out[s3]     = acc_sn0;\n"
"    sn_out[s3 + 1] = acc_sn1;\n"
"    sn_out[s3 + 2] = acc_sn2;\n"
"    dd_out[gid]    = acc_dd;\n"
"}\n"
"\n"
"kernel void rwg_accumulate_z(\n"
"    constant RwgFullParams &prm    [[buffer(0)]],\n"
"    device const int       *e_tp   [[buffer(1)]],\n"
"    device const int       *e_tm   [[buffer(2)]],\n"
"    device const float     *e_scp  [[buffer(3)]],\n"
"    device const float     *e_scm  [[buffer(4)]],\n"
"    device const float3    *e_upo  [[buffer(5)]],\n"
"    device const float3    *e_umo  [[buffer(6)]],\n"
"    device const float3    *e_ups  [[buffer(7)]],\n"
"    device const float3    *e_ums  [[buffer(8)]],\n"
"    device const float2    *s0_mat [[buffer(9)]],\n"
"    device const int       *nslot  [[buffer(10)]],\n"
"    device const float2    *sm_arr [[buffer(11)]],\n"
"    device const float2    *sn_arr [[buffer(12)]],\n"
"    device const float2    *dd_arr [[buffer(13)]],\n"
"    device float2          *z_out  [[buffer(14)]],\n"
"    uint2 gid [[thread_position_in_grid]])\n"
"{\n"
"    int q = int(gid.x);\n"
"    int p = int(gid.y);\n"
"    int m = prm.m_edges;\n"
"    if (p >= m || q >= m) return;\n"
"\n"
"    int ta_arr[2] = { e_tp[p], e_tm[p] };\n"
"    int tb_arr[2] = { e_tp[q], e_tm[q] };\n"
"    float sa_arr[2] = { e_scp[p], e_scm[p] };\n"
"    float sb_arr[2] = { e_scp[q], e_scm[q] };\n"
"    float3 ua_arr[2] = { e_upo[p], e_umo[p] };\n"
"    float3 ub_arr[2] = { e_ups[q], e_ums[q] };\n"
"\n"
"    float2 total = float2(0.0f);\n"
"    int n_s = prm.n_s;\n"
"    float2 c_v = prm.c_v;\n"
"    float2 c_s = prm.c_s;\n"
"\n"
"    for (int a = 0; a < 2; ++a) {\n"
"        int ta = ta_arr[a];\n"
"        if (ta < 0) continue;\n"
"        float sa = sa_arr[a];\n"
"        float3 ua = ua_arr[a];\n"
"        int row_off = ta * n_s;\n"
"        for (int b = 0; b < 2; ++b) {\n"
"            int tb = tb_arr[b];\n"
"            if (tb < 0) continue;\n"
"            float sc = sa * sb_arr[b];\n"
"            float3 ub = ub_arr[b];\n"
"            int lin = row_off + tb;\n"
"            float2 s0 = s0_mat[lin];\n"
"            float2 vec = dot(ua, ub) * s0;\n"
"            int slot = nslot[lin];\n"
"            if (slot >= 0) {\n"
"                int s3 = slot * 3;\n"
"                float2 dd = dd_arr[slot];\n"
"                float2 ua_sn = ua.x * sn_arr[s3]\n"
"                    + ua.y * sn_arr[s3 + 1] + ua.z * sn_arr[s3 + 2];\n"
"                float2 ub_sm = ub.x * sm_arr[s3]\n"
"                    + ub.y * sm_arr[s3 + 1] + ub.z * sm_arr[s3 + 2];\n"
"                vec += dd + ua_sn + ub_sm;\n"
"            }\n"
"            total += sc * (cmul(c_v, vec) + cmul(c_s, s0));\n"
"        }\n"
"    }\n"
"\n"
"    int z_idx = p * m + q;\n"
"    if (prm.add_to_z) {\n"
"        z_out[z_idx] += total;\n"
"    } else {\n"
"        z_out[z_idx] = total;\n"
"    }\n"
"}\n"
"\n"
"kernel void rwg_far_field_nvec(\n"
"    constant FarFieldParams &prm  [[buffer(0)]],\n"
"    device const float3 *r_hat    [[buffer(1)]],\n"
"    device const float3 *cents    [[buffer(2)]],\n"
"    device const float2 *mom_x    [[buffer(3)]],\n"
"    device const float2 *mom_y    [[buffer(4)]],\n"
"    device const float2 *mom_z    [[buffer(5)]],\n"
"    device float2       *nvec_out [[buffer(6)]],\n"
"    uint gid [[thread_position_in_grid]])\n"
"{\n"
"    int d = int(gid);\n"
"    if (d >= prm.n_dir) return;\n"
"    float3 rh = r_hat[d];\n"
"    float2 nx = float2(0.0f), ny = float2(0.0f), nz = float2(0.0f);\n"
"    int n_t = prm.n_elem;\n"
"    float inv_lam = prm.inv_lambda;\n"
"    for (int t = 0; t < n_t; ++t) {\n"
"        float cyc = dot(rh, cents[t]) * inv_lam;\n"
"        float ph = kTwoPi * (cyc - floor(cyc));\n"
"        float2 e = float2(cos(ph), sin(ph));\n"
"        nx += cmul(e, mom_x[t]);\n"
"        ny += cmul(e, mom_y[t]);\n"
"        nz += cmul(e, mom_z[t]);\n"
"    }\n"
"    int o3 = d * 3;\n"
"    nvec_out[o3]     = nx;\n"
"    nvec_out[o3 + 1] = ny;\n"
"    nvec_out[o3 + 2] = nz;\n"
"}\n"
"\n"
"kernel void wire_far_field_nvec(\n"
"    constant FarFieldParams &prm  [[buffer(0)]],\n"
"    device const float3 *r_hat    [[buffer(1)]],\n"
"    device const float3 *mids     [[buffer(2)]],\n"
"    device const float3 *tans     [[buffer(3)]],\n"
"    device const float  *kl_i2pi  [[buffer(4)]],\n"
"    device const float2 *stan_x   [[buffer(5)]],\n"
"    device const float2 *stan_y   [[buffer(6)]],\n"
"    device const float2 *stan_z   [[buffer(7)]],\n"
"    device float2       *nvec_out [[buffer(8)]],\n"
"    uint gid [[thread_position_in_grid]])\n"
"{\n"
"    int d = int(gid);\n"
"    if (d >= prm.n_dir) return;\n"
"    float3 rh = r_hat[d];\n"
"    float2 nx = float2(0.0f), ny = float2(0.0f), nz = float2(0.0f);\n"
"    int n_s = prm.n_elem;\n"
"    float inv_lam = prm.inv_lambda;\n"
"    for (int s = 0; s < n_s; ++s) {\n"
"        float cyc = dot(rh, mids[s]) * inv_lam;\n"
"        float ph = kTwoPi * (cyc - floor(cyc));\n"
"        float x = dot(rh, tans[s]) * kl_i2pi[s];\n"
"        float px = kPi * x;\n"
"        float sc = (fabs(px) < 1.0e-5f) ? (1.0f - (px * px) / 6.0f) : (sin(px) / px);\n"
"        float2 w = float2(cos(ph) * sc, sin(ph) * sc);\n"
"        nx += cmul(w, stan_x[s]);\n"
"        ny += cmul(w, stan_y[s]);\n"
"        nz += cmul(w, stan_z[s]);\n"
"    }\n"
"    int o3 = d * 3;\n"
"    nvec_out[o3]     = nx;\n"
"    nvec_out[o3 + 1] = ny;\n"
"    nvec_out[o3 + 2] = nz;\n"
"}\n";

typedef struct {
    int   n;
    float inv_lambda;
    float omega_mu0;
    float inv_omega_eps0;
    float scalar_sign;
} AfbPwsParams;

typedef struct {
    int   n_o;
    int   n_s;
    float inv_lambda;
} AfbRwgParams;

typedef struct {
    int   n_o;
    int   n_s;
    int   m_edges;
    int   add_to_z;
    float k;
    float inv_lambda;
    float near_factor;
    float pad0;
    float c_v_re;
    float c_v_im;
    float c_s_re;
    float c_s_im;
} AfbRwgFullParams;

typedef struct {
    int   n_dir;
    int   n_elem;
    float inv_lambda;
} AfbFarFieldParams;

static id<MTLDevice> g_device = nil;
static id<MTLCommandQueue> g_queue = nil;
static id<MTLComputePipelineState> g_pws_pipe = nil;
static id<MTLComputePipelineState> g_rwg_pipe = nil;
static id<MTLComputePipelineState> g_rwg_far_near_pipe = nil;
static id<MTLComputePipelineState> g_rwg_wilton_pipe = nil;
static id<MTLComputePipelineState> g_rwg_accum_pipe = nil;
static id<MTLComputePipelineState> g_rwg_ff_pipe = nil;
static id<MTLComputePipelineState> g_wire_ff_pipe = nil;
static int g_init_ok = 0;

static id<MTLComputePipelineState> emfb_make_pipe(id<MTLLibrary> lib, NSString *name) {
    NSError *err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) return nil;
    return [g_device newComputePipelineStateWithFunction:fn error:&err];
}

static void emfb_metal_init(void) {
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        @autoreleasepool {
            g_device = MTLCreateSystemDefaultDevice();
            if (!g_device) return;
            g_queue = [g_device newCommandQueue];
            if (!g_queue) return;
            NSError *err = nil;
            NSString *src = [NSString stringWithUTF8String:kAfbMetalMSL];
            MTLCompileOptions *opts = [MTLCompileOptions new];
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
            id<MTLLibrary> lib = [g_device newLibraryWithSource:src options:opts error:&err];
            if (!lib) return;
            g_pws_pipe          = emfb_make_pipe(lib, @"pws_far_z2");
            g_rwg_pipe          = emfb_make_pipe(lib, @"rwg_far_s0");
            g_rwg_far_near_pipe = emfb_make_pipe(lib, @"rwg_far_and_near");
            g_rwg_wilton_pipe   = emfb_make_pipe(lib, @"rwg_near_wilton");
            g_rwg_accum_pipe    = emfb_make_pipe(lib, @"rwg_accumulate_z");
            g_rwg_ff_pipe       = emfb_make_pipe(lib, @"rwg_far_field_nvec");
            g_wire_ff_pipe      = emfb_make_pipe(lib, @"wire_far_field_nvec");
            if (!g_pws_pipe || !g_rwg_pipe || !g_rwg_far_near_pipe ||
                !g_rwg_wilton_pipe || !g_rwg_accum_pipe ||
                !g_rwg_ff_pipe || !g_wire_ff_pipe) {
                return;
            }
            g_init_ok = 1;
        }
    });
}

static id<MTLBuffer> emfb_buf_copy(const void *ptr, size_t nbytes) {
    return [g_device newBufferWithBytes:ptr
                                 length:(nbytes > 0 ? nbytes : 16)
                                options:MTLResourceStorageModeShared];
}

int emfb_metal_device_info(char *name_buf, int name_cap, uint64_t *mem_bytes_out) {
    @autoreleasepool {
        emfb_metal_init();
        if (!g_init_ok || !g_device) return 0;
        if (name_buf && name_cap > 0) {
            const char *cname = [[g_device name] UTF8String];
            if (!cname) cname = "Apple Metal GPU";
            strncpy(name_buf, cname, (size_t)(name_cap - 1));
            name_buf[name_cap - 1] = '\0';
        }
        if (mem_bytes_out) {
            *mem_bytes_out = (uint64_t)[g_device recommendedMaxWorkingSetSize];
        }
        return 1;
    }
}

int emfb_metal_pws_far_z2(
    int n,
    float inv_lambda,
    float omega_mu0,
    float inv_omega_eps0,
    float scalar_sign,
    const float *los,
    const float *his,
    const float *los_s,
    const float *his_s,
    const float *tans,
    const float *cur_tans_s,
    const float *lengths,
    const float *radii,
    const float *wm_f,
    const float *wp_f,
    const float *dm_f,
    const float *dp_f,
    float *z2_out)
{
    @autoreleasepool {
        emfb_metal_init();
        if (!g_init_ok || n <= 0) return 0;

        size_t vec_bytes = (size_t)n * 4 * sizeof(float);
        size_t s_bytes   = (size_t)n * sizeof(float);
        size_t q_bytes   = (size_t)n * 2 * sizeof(float);
        size_t out_bytes = (size_t)(2 * n) * (size_t)(2 * n) * 2 * sizeof(float);

        AfbPwsParams prm;
        prm.n = n;
        prm.inv_lambda = inv_lambda;
        prm.omega_mu0 = omega_mu0;
        prm.inv_omega_eps0 = inv_omega_eps0;
        prm.scalar_sign = scalar_sign;

        id<MTLBuffer> b_los   = emfb_buf_copy(los, vec_bytes);
        id<MTLBuffer> b_his   = emfb_buf_copy(his, vec_bytes);
        id<MTLBuffer> b_los_s = emfb_buf_copy(los_s, vec_bytes);
        id<MTLBuffer> b_his_s = emfb_buf_copy(his_s, vec_bytes);
        id<MTLBuffer> b_tan   = emfb_buf_copy(tans, vec_bytes);
        id<MTLBuffer> b_ctan  = emfb_buf_copy(cur_tans_s, vec_bytes);
        id<MTLBuffer> b_len   = emfb_buf_copy(lengths, s_bytes);
        id<MTLBuffer> b_rad   = emfb_buf_copy(radii, s_bytes);
        id<MTLBuffer> b_wm    = emfb_buf_copy(wm_f, q_bytes);
        id<MTLBuffer> b_wp    = emfb_buf_copy(wp_f, q_bytes);
        id<MTLBuffer> b_dm    = emfb_buf_copy(dm_f, q_bytes);
        id<MTLBuffer> b_dp    = emfb_buf_copy(dp_f, q_bytes);
        id<MTLBuffer> b_out   = [g_device newBufferWithLength:out_bytes
                                                      options:MTLResourceStorageModeShared];
        if (!b_los || !b_his || !b_los_s || !b_his_s || !b_tan || !b_ctan ||
            !b_len || !b_rad || !b_wm || !b_wp || !b_dm || !b_dp || !b_out) {
            return 0;
        }

        id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
        if (!cmd) return 0;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) return 0;
        [enc setComputePipelineState:g_pws_pipe];
        [enc setBytes:&prm length:sizeof(prm) atIndex:0];
        [enc setBuffer:b_los   offset:0 atIndex:1];
        [enc setBuffer:b_his   offset:0 atIndex:2];
        [enc setBuffer:b_los_s offset:0 atIndex:3];
        [enc setBuffer:b_his_s offset:0 atIndex:4];
        [enc setBuffer:b_tan   offset:0 atIndex:5];
        [enc setBuffer:b_ctan  offset:0 atIndex:6];
        [enc setBuffer:b_len   offset:0 atIndex:7];
        [enc setBuffer:b_rad   offset:0 atIndex:8];
        [enc setBuffer:b_wm    offset:0 atIndex:9];
        [enc setBuffer:b_wp    offset:0 atIndex:10];
        [enc setBuffer:b_dm    offset:0 atIndex:11];
        [enc setBuffer:b_dp    offset:0 atIndex:12];
        [enc setBuffer:b_out   offset:0 atIndex:13];

        MTLSize grid = MTLSizeMake((NSUInteger)n, (NSUInteger)n, 1);
        NSUInteger tg_x = (n < 16) ? (NSUInteger)n : 16;
        NSUInteger tg_y = (n < 16) ? (NSUInteger)n : 16;
        MTLSize tg = MTLSizeMake(tg_x, tg_y, 1);
        [enc dispatchThreads:grid threadsPerThreadgroup:tg];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if ([cmd status] != MTLCommandBufferStatusCompleted) return 0;

        memcpy(z2_out, [b_out contents], out_bytes);
        return 1;
    }
}

int emfb_metal_rwg_far_s0(
    int n_o,
    int n_s,
    float inv_lambda,
    const float *cents_o,
    const float *areas_o,
    const float *cents_s,
    const float *areas_s,
    float *s0_out)
{
    @autoreleasepool {
        emfb_metal_init();
        if (!g_init_ok || n_o <= 0 || n_s <= 0) return 0;

        size_t co_bytes = (size_t)n_o * 4 * sizeof(float);
        size_t ao_bytes = (size_t)n_o * sizeof(float);
        size_t cs_bytes = (size_t)n_s * 4 * sizeof(float);
        size_t as_bytes = (size_t)n_s * sizeof(float);
        size_t out_bytes = (size_t)n_o * (size_t)n_s * 2 * sizeof(float);

        AfbRwgParams prm;
        prm.n_o = n_o;
        prm.n_s = n_s;
        prm.inv_lambda = inv_lambda;

        id<MTLBuffer> b_co  = emfb_buf_copy(cents_o, co_bytes);
        id<MTLBuffer> b_ao  = emfb_buf_copy(areas_o, ao_bytes);
        id<MTLBuffer> b_cs  = emfb_buf_copy(cents_s, cs_bytes);
        id<MTLBuffer> b_as  = emfb_buf_copy(areas_s, as_bytes);
        id<MTLBuffer> b_out = [g_device newBufferWithLength:out_bytes
                                                     options:MTLResourceStorageModeShared];
        if (!b_co || !b_ao || !b_cs || !b_as || !b_out) return 0;

        id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
        if (!cmd) return 0;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) return 0;
        [enc setComputePipelineState:g_rwg_pipe];
        [enc setBytes:&prm length:sizeof(prm) atIndex:0];
        [enc setBuffer:b_co  offset:0 atIndex:1];
        [enc setBuffer:b_ao  offset:0 atIndex:2];
        [enc setBuffer:b_cs  offset:0 atIndex:3];
        [enc setBuffer:b_as  offset:0 atIndex:4];
        [enc setBuffer:b_out offset:0 atIndex:5];

        MTLSize grid = MTLSizeMake((NSUInteger)n_s, (NSUInteger)n_o, 1);
        NSUInteger tg_x = (n_s < 16) ? (NSUInteger)n_s : 16;
        NSUInteger tg_y = (n_o < 16) ? (NSUInteger)n_o : 16;
        MTLSize tg = MTLSizeMake(tg_x, tg_y, 1);
        [enc dispatchThreads:grid threadsPerThreadgroup:tg];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if ([cmd status] != MTLCommandBufferStatusCompleted) return 0;

        memcpy(s0_out, [b_out contents], out_bytes);
        return 1;
    }
}

static int emfb_metal_rwg_pass(
    id<MTLBuffer> b_z,
    int n_t,
    int m_edges,
    int add_to_z,
    float k,
    float inv_lambda,
    float near_factor,
    float c_v_re,
    float c_v_im,
    float c_s_re,
    float c_s_im,
    id<MTLBuffer> b_lv0_o,
    id<MTLBuffer> b_lv1_o,
    id<MTLBuffer> b_lv2_o,
    id<MTLBuffer> b_co,
    id<MTLBuffer> b_ao,
    id<MTLBuffer> b_do,
    id<MTLBuffer> b_lv0_s,
    id<MTLBuffer> b_lv1_s,
    id<MTLBuffer> b_lv2_s,
    id<MTLBuffer> b_cs,
    id<MTLBuffer> b_as,
    id<MTLBuffer> b_ds,
    id<MTLBuffer> b_tp,
    id<MTLBuffer> b_tm,
    id<MTLBuffer> b_scp,
    id<MTLBuffer> b_scm,
    id<MTLBuffer> b_upo,
    id<MTLBuffer> b_umo,
    id<MTLBuffer> b_ups,
    id<MTLBuffer> b_ums,
    id<MTLBuffer> b_s0,
    id<MTLBuffer> b_nslot,
    id<MTLBuffer> b_npair,
    id<MTLBuffer> b_ncnt)
{
    AfbRwgFullParams prm;
    prm.n_o = n_t;
    prm.n_s = n_t;
    prm.m_edges = m_edges;
    prm.add_to_z = add_to_z;
    prm.k = k;
    prm.inv_lambda = inv_lambda;
    prm.near_factor = near_factor;
    prm.pad0 = 0.0f;
    prm.c_v_re = c_v_re;
    prm.c_v_im = c_v_im;
    prm.c_s_re = c_s_re;
    prm.c_s_im = c_s_im;

    *(uint32_t *)[b_ncnt contents] = 0u;

    // Pass 1: far-field S0 + collect near-pair list
    id<MTLCommandBuffer> cmd1 = [g_queue commandBuffer];
    if (!cmd1) return 0;
    id<MTLComputeCommandEncoder> enc1 = [cmd1 computeCommandEncoder];
    if (!enc1) return 0;
    [enc1 setComputePipelineState:g_rwg_far_near_pipe];
    [enc1 setBytes:&prm length:sizeof(prm) atIndex:0];
    [enc1 setBuffer:b_co    offset:0 atIndex:1];
    [enc1 setBuffer:b_ao    offset:0 atIndex:2];
    [enc1 setBuffer:b_do    offset:0 atIndex:3];
    [enc1 setBuffer:b_cs    offset:0 atIndex:4];
    [enc1 setBuffer:b_as    offset:0 atIndex:5];
    [enc1 setBuffer:b_ds    offset:0 atIndex:6];
    [enc1 setBuffer:b_s0    offset:0 atIndex:7];
    [enc1 setBuffer:b_nslot offset:0 atIndex:8];
    [enc1 setBuffer:b_npair offset:0 atIndex:9];
    [enc1 setBuffer:b_ncnt  offset:0 atIndex:10];
    MTLSize grid1 = MTLSizeMake((NSUInteger)n_t, (NSUInteger)n_t, 1);
    NSUInteger tg1 = (n_t < 16) ? (NSUInteger)n_t : 16;
    [enc1 dispatchThreads:grid1 threadsPerThreadgroup:MTLSizeMake(tg1, tg1, 1)];
    [enc1 endEncoding];
    [cmd1 commit];
    [cmd1 waitUntilCompleted];
    if ([cmd1 status] != MTLCommandBufferStatusCompleted) return 0;

    uint32_t n_near = *(const uint32_t *)[b_ncnt contents];
    size_t near_vec_bytes = (n_near > 0) ? ((size_t)n_near * 3 * 2 * sizeof(float)) : 16;
    size_t near_dd_bytes  = (n_near > 0) ? ((size_t)n_near * 2 * sizeof(float)) : 16;

    id<MTLBuffer> b_sm = [g_device newBufferWithLength:near_vec_bytes
                                               options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_sn = [g_device newBufferWithLength:near_vec_bytes
                                               options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_dd = [g_device newBufferWithLength:near_dd_bytes
                                               options:MTLResourceStorageModeShared];
    if (!b_sm || !b_sn || !b_dd) return 0;

    // Pass 2 + 3 in a single command buffer: near Wilton 1/R -> accumulate Z
    id<MTLCommandBuffer> cmd2 = [g_queue commandBuffer];
    if (!cmd2) return 0;

    if (n_near > 0) {
        id<MTLComputeCommandEncoder> enc2 = [cmd2 computeCommandEncoder];
        if (!enc2) return 0;
        [enc2 setComputePipelineState:g_rwg_wilton_pipe];
        [enc2 setBytes:&prm length:sizeof(prm) atIndex:0];
        [enc2 setBytes:&n_near length:sizeof(n_near) atIndex:1];
        [enc2 setBuffer:b_npair offset:0 atIndex:2];
        [enc2 setBuffer:b_lv0_o offset:0 atIndex:3];
        [enc2 setBuffer:b_lv1_o offset:0 atIndex:4];
        [enc2 setBuffer:b_lv2_o offset:0 atIndex:5];
        [enc2 setBuffer:b_co    offset:0 atIndex:6];
        [enc2 setBuffer:b_ao    offset:0 atIndex:7];
        [enc2 setBuffer:b_lv0_s offset:0 atIndex:8];
        [enc2 setBuffer:b_lv1_s offset:0 atIndex:9];
        [enc2 setBuffer:b_lv2_s offset:0 atIndex:10];
        [enc2 setBuffer:b_cs    offset:0 atIndex:11];
        [enc2 setBuffer:b_as    offset:0 atIndex:12];
        [enc2 setBuffer:b_ds    offset:0 atIndex:13];
        [enc2 setBuffer:b_s0    offset:0 atIndex:14];
        [enc2 setBuffer:b_sm    offset:0 atIndex:15];
        [enc2 setBuffer:b_sn    offset:0 atIndex:16];
        [enc2 setBuffer:b_dd    offset:0 atIndex:17];
        NSUInteger max_t = [g_rwg_wilton_pipe maxTotalThreadsPerThreadgroup];
        NSUInteger tgw = (max_t >= 256) ? 256 : max_t;
        if (n_near < tgw) tgw = (NSUInteger)n_near;
        [enc2 dispatchThreads:MTLSizeMake((NSUInteger)n_near, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(tgw, 1, 1)];
        [enc2 endEncoding];
    }

    id<MTLComputeCommandEncoder> enc3 = [cmd2 computeCommandEncoder];
    if (!enc3) return 0;
    [enc3 setComputePipelineState:g_rwg_accum_pipe];
    [enc3 setBytes:&prm length:sizeof(prm) atIndex:0];
    [enc3 setBuffer:b_tp    offset:0 atIndex:1];
    [enc3 setBuffer:b_tm    offset:0 atIndex:2];
    [enc3 setBuffer:b_scp   offset:0 atIndex:3];
    [enc3 setBuffer:b_scm   offset:0 atIndex:4];
    [enc3 setBuffer:b_upo   offset:0 atIndex:5];
    [enc3 setBuffer:b_umo   offset:0 atIndex:6];
    [enc3 setBuffer:b_ups   offset:0 atIndex:7];
    [enc3 setBuffer:b_ums   offset:0 atIndex:8];
    [enc3 setBuffer:b_s0    offset:0 atIndex:9];
    [enc3 setBuffer:b_nslot offset:0 atIndex:10];
    [enc3 setBuffer:b_sm    offset:0 atIndex:11];
    [enc3 setBuffer:b_sn    offset:0 atIndex:12];
    [enc3 setBuffer:b_dd    offset:0 atIndex:13];
    [enc3 setBuffer:b_z     offset:0 atIndex:14];
    MTLSize grid3 = MTLSizeMake((NSUInteger)m_edges, (NSUInteger)m_edges, 1);
    NSUInteger tg3 = (m_edges < 16) ? (NSUInteger)m_edges : 16;
    [enc3 dispatchThreads:grid3 threadsPerThreadgroup:MTLSizeMake(tg3, tg3, 1)];
    [enc3 endEncoding];

    [cmd2 commit];
    [cmd2 waitUntilCompleted];
    return ([cmd2 status] == MTLCommandBufferStatusCompleted) ? 1 : 0;
}

int emfb_metal_rwg_assemble_z(
    int n_t,
    int m_edges,
    int has_image,
    float k,
    float inv_lambda,
    float near_factor,
    float c_v_re,
    float c_v_im,
    float c_s_re,
    float c_s_im,
    const float *lv0_o,
    const float *lv1_o,
    const float *lv2_o,
    const float *cents_o,
    const float *areas,
    const float *diams,
    const float *lv0_img,
    const float *lv1_img,
    const float *lv2_img,
    const float *cents_img,
    const int   *e_tp,
    const int   *e_tm,
    const float *e_scp,
    const float *e_scm,
    const float *e_upo,
    const float *e_umo,
    const float *e_ups_img,
    const float *e_ums_img,
    float *z_out)
{
    @autoreleasepool {
        emfb_metal_init();
        if (!g_init_ok || n_t <= 0 || m_edges <= 0) return 0;

        size_t tvec_bytes = (size_t)n_t * 4 * sizeof(float);
        size_t ts_bytes   = (size_t)n_t * sizeof(float);
        size_t ei_bytes   = (size_t)m_edges * sizeof(int);
        size_t ef_bytes   = (size_t)m_edges * sizeof(float);
        size_t evec_bytes = (size_t)m_edges * 4 * sizeof(float);
        size_t tt         = (size_t)n_t * (size_t)n_t;
        size_t s0_bytes   = tt * 2 * sizeof(float);
        size_t slot_bytes = tt * sizeof(int);
        size_t pair_bytes = tt * 2 * sizeof(uint32_t);
        size_t z_bytes    = (size_t)m_edges * (size_t)m_edges * 2 * sizeof(float);

        id<MTLBuffer> b_lv0_o = emfb_buf_copy(lv0_o, tvec_bytes);
        id<MTLBuffer> b_lv1_o = emfb_buf_copy(lv1_o, tvec_bytes);
        id<MTLBuffer> b_lv2_o = emfb_buf_copy(lv2_o, tvec_bytes);
        id<MTLBuffer> b_co    = emfb_buf_copy(cents_o, tvec_bytes);
        id<MTLBuffer> b_ao    = emfb_buf_copy(areas, ts_bytes);
        id<MTLBuffer> b_do    = emfb_buf_copy(diams, ts_bytes);

        id<MTLBuffer> b_tp    = emfb_buf_copy(e_tp, ei_bytes);
        id<MTLBuffer> b_tm    = emfb_buf_copy(e_tm, ei_bytes);
        id<MTLBuffer> b_scp   = emfb_buf_copy(e_scp, ef_bytes);
        id<MTLBuffer> b_scm   = emfb_buf_copy(e_scm, ef_bytes);
        id<MTLBuffer> b_upo   = emfb_buf_copy(e_upo, evec_bytes);
        id<MTLBuffer> b_umo   = emfb_buf_copy(e_umo, evec_bytes);

        id<MTLBuffer> b_s0 = [g_device newBufferWithLength:s0_bytes
                                                   options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_nslot = [g_device newBufferWithLength:slot_bytes
                                                      options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_npair = [g_device newBufferWithLength:pair_bytes
                                                      options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_ncnt = [g_device newBufferWithLength:16
                                                     options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_z = [g_device newBufferWithLength:z_bytes
                                                  options:MTLResourceStorageModeShared];

        if (!b_lv0_o || !b_lv1_o || !b_lv2_o || !b_co || !b_ao || !b_do ||
            !b_tp || !b_tm || !b_scp || !b_scm || !b_upo || !b_umo ||
            !b_s0 || !b_nslot || !b_npair || !b_ncnt || !b_z) {
            return 0;
        }

        int ok = emfb_metal_rwg_pass(
            b_z, n_t, m_edges, 0, k, inv_lambda, near_factor,
            c_v_re, c_v_im, c_s_re, c_s_im,
            b_lv0_o, b_lv1_o, b_lv2_o, b_co, b_ao, b_do,
            b_lv0_o, b_lv1_o, b_lv2_o, b_co, b_ao, b_do,
            b_tp, b_tm, b_scp, b_scm, b_upo, b_umo, b_upo, b_umo,
            b_s0, b_nslot, b_npair, b_ncnt);
        if (!ok) return 0;

        if (has_image) {
            id<MTLBuffer> b_lv0_i = emfb_buf_copy(lv0_img, tvec_bytes);
            id<MTLBuffer> b_lv1_i = emfb_buf_copy(lv1_img, tvec_bytes);
            id<MTLBuffer> b_lv2_i = emfb_buf_copy(lv2_img, tvec_bytes);
            id<MTLBuffer> b_ci    = emfb_buf_copy(cents_img, tvec_bytes);
            id<MTLBuffer> b_ups_i = emfb_buf_copy(e_ups_img, evec_bytes);
            id<MTLBuffer> b_ums_i = emfb_buf_copy(e_ums_img, evec_bytes);
            if (!b_lv0_i || !b_lv1_i || !b_lv2_i || !b_ci || !b_ups_i || !b_ums_i) {
                return 0;
            }
            ok = emfb_metal_rwg_pass(
                b_z, n_t, m_edges, 1, k, inv_lambda, near_factor,
                -c_v_re, -c_v_im, -c_s_re, -c_s_im,
                b_lv0_o, b_lv1_o, b_lv2_o, b_co, b_ao, b_do,
                b_lv0_i, b_lv1_i, b_lv2_i, b_ci, b_ao, b_do,
                b_tp, b_tm, b_scp, b_scm, b_upo, b_umo, b_ups_i, b_ums_i,
                b_s0, b_nslot, b_npair, b_ncnt);
            if (!ok) return 0;
        }

        memcpy(z_out, [b_z contents], z_bytes);
        return 1;
    }
}

int emfb_metal_rwg_far_field_nvec(
    int n_dir,
    int n_tri,
    float inv_lambda,
    const float *r_hat,
    const float *cents,
    const float *mom_x,
    const float *mom_y,
    const float *mom_z,
    float *nvec_out)
{
    @autoreleasepool {
        emfb_metal_init();
        if (!g_init_ok || n_dir <= 0 || n_tri <= 0) return 0;

        size_t dir_bytes = (size_t)n_dir * 4 * sizeof(float);
        size_t tri_v     = (size_t)n_tri * 4 * sizeof(float);
        size_t tri_c     = (size_t)n_tri * 2 * sizeof(float);
        size_t out_bytes = (size_t)n_dir * 3 * 2 * sizeof(float);

        AfbFarFieldParams prm;
        prm.n_dir = n_dir;
        prm.n_elem = n_tri;
        prm.inv_lambda = inv_lambda;

        id<MTLBuffer> b_rh  = emfb_buf_copy(r_hat, dir_bytes);
        id<MTLBuffer> b_c   = emfb_buf_copy(cents, tri_v);
        id<MTLBuffer> b_mx  = emfb_buf_copy(mom_x, tri_c);
        id<MTLBuffer> b_my  = emfb_buf_copy(mom_y, tri_c);
        id<MTLBuffer> b_mz  = emfb_buf_copy(mom_z, tri_c);
        id<MTLBuffer> b_out = [g_device newBufferWithLength:out_bytes
                                                    options:MTLResourceStorageModeShared];
        if (!b_rh || !b_c || !b_mx || !b_my || !b_mz || !b_out) return 0;

        id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
        if (!cmd) return 0;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) return 0;
        [enc setComputePipelineState:g_rwg_ff_pipe];
        [enc setBytes:&prm length:sizeof(prm) atIndex:0];
        [enc setBuffer:b_rh  offset:0 atIndex:1];
        [enc setBuffer:b_c   offset:0 atIndex:2];
        [enc setBuffer:b_mx  offset:0 atIndex:3];
        [enc setBuffer:b_my  offset:0 atIndex:4];
        [enc setBuffer:b_mz  offset:0 atIndex:5];
        [enc setBuffer:b_out offset:0 atIndex:6];

        NSUInteger max_t = [g_rwg_ff_pipe maxTotalThreadsPerThreadgroup];
        NSUInteger tg = (max_t >= 256) ? 256 : max_t;
        if ((NSUInteger)n_dir < tg) tg = (NSUInteger)n_dir;
        [enc dispatchThreads:MTLSizeMake((NSUInteger)n_dir, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if ([cmd status] != MTLCommandBufferStatusCompleted) return 0;

        memcpy(nvec_out, [b_out contents], out_bytes);
        return 1;
    }
}

int emfb_metal_wire_far_field_nvec(
    int n_dir,
    int n_seg,
    float inv_lambda,
    const float *r_hat,
    const float *mids,
    const float *tans,
    const float *kl_i2pi,
    const float *stan_x,
    const float *stan_y,
    const float *stan_z,
    float *nvec_out)
{
    @autoreleasepool {
        emfb_metal_init();
        if (!g_init_ok || n_dir <= 0 || n_seg <= 0) return 0;

        size_t dir_bytes = (size_t)n_dir * 4 * sizeof(float);
        size_t seg_v     = (size_t)n_seg * 4 * sizeof(float);
        size_t seg_f     = (size_t)n_seg * sizeof(float);
        size_t seg_c     = (size_t)n_seg * 2 * sizeof(float);
        size_t out_bytes = (size_t)n_dir * 3 * 2 * sizeof(float);

        AfbFarFieldParams prm;
        prm.n_dir = n_dir;
        prm.n_elem = n_seg;
        prm.inv_lambda = inv_lambda;

        id<MTLBuffer> b_rh  = emfb_buf_copy(r_hat, dir_bytes);
        id<MTLBuffer> b_mid = emfb_buf_copy(mids, seg_v);
        id<MTLBuffer> b_tan = emfb_buf_copy(tans, seg_v);
        id<MTLBuffer> b_kl  = emfb_buf_copy(kl_i2pi, seg_f);
        id<MTLBuffer> b_sx  = emfb_buf_copy(stan_x, seg_c);
        id<MTLBuffer> b_sy  = emfb_buf_copy(stan_y, seg_c);
        id<MTLBuffer> b_sz  = emfb_buf_copy(stan_z, seg_c);
        id<MTLBuffer> b_out = [g_device newBufferWithLength:out_bytes
                                                    options:MTLResourceStorageModeShared];
        if (!b_rh || !b_mid || !b_tan || !b_kl || !b_sx || !b_sy || !b_sz || !b_out) return 0;

        id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
        if (!cmd) return 0;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) return 0;
        [enc setComputePipelineState:g_wire_ff_pipe];
        [enc setBytes:&prm length:sizeof(prm) atIndex:0];
        [enc setBuffer:b_rh  offset:0 atIndex:1];
        [enc setBuffer:b_mid offset:0 atIndex:2];
        [enc setBuffer:b_tan offset:0 atIndex:3];
        [enc setBuffer:b_kl  offset:0 atIndex:4];
        [enc setBuffer:b_sx  offset:0 atIndex:5];
        [enc setBuffer:b_sy  offset:0 atIndex:6];
        [enc setBuffer:b_sz  offset:0 atIndex:7];
        [enc setBuffer:b_out offset:0 atIndex:8];

        NSUInteger max_t = [g_wire_ff_pipe maxTotalThreadsPerThreadgroup];
        NSUInteger tg = (max_t >= 256) ? 256 : max_t;
        if ((NSUInteger)n_dir < tg) tg = (NSUInteger)n_dir;
        [enc dispatchThreads:MTLSizeMake((NSUInteger)n_dir, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if ([cmd status] != MTLCommandBufferStatusCompleted) return 0;

        memcpy(nvec_out, [b_out contents], out_bytes);
        return 1;
    }
}
"""

_LIB_LOCK = threading.Lock()
_CACHED_LIB: ctypes.CDLL | None = None
_LOAD_ATTEMPTED = False
_LAST_ERROR = ""


def _cache_dylib_path() -> Path:
    src_hash = hashlib.sha256(_OBJC_METAL_SOURCE.encode("utf-8")).hexdigest()[:12]
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg) if xdg else (Path.home() / ".cache")
    return base / "emfieldbench" / "metal" / f"libemfb_metal_{src_hash}.dylib"


def _bind_abi(lib: ctypes.CDLL) -> ctypes.CDLL:
    c_flt_p = ctypes.POINTER(ctypes.c_float)
    c_int_p = ctypes.POINTER(ctypes.c_int)

    lib.emfb_metal_device_info.argtypes = [
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.emfb_metal_device_info.restype = ctypes.c_int

    lib.emfb_metal_pws_far_z2.argtypes = [
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        c_flt_p,
        c_flt_p,
        c_flt_p,
        c_flt_p,
        c_flt_p,
        c_flt_p,
        c_flt_p,
        c_flt_p,
        c_flt_p,
        c_flt_p,
        c_flt_p,
        c_flt_p,
        c_flt_p,
    ]
    lib.emfb_metal_pws_far_z2.restype = ctypes.c_int

    lib.emfb_metal_rwg_far_s0.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        c_flt_p,
        c_flt_p,
        c_flt_p,
        c_flt_p,
        c_flt_p,
    ]
    lib.emfb_metal_rwg_far_s0.restype = ctypes.c_int

    lib.emfb_metal_rwg_assemble_z.argtypes = [
        ctypes.c_int,   # n_t
        ctypes.c_int,   # m_edges
        ctypes.c_int,   # has_image
        ctypes.c_float,  # k
        ctypes.c_float,  # inv_lambda
        ctypes.c_float,  # near_factor
        ctypes.c_float,  # c_v_re
        ctypes.c_float,  # c_v_im
        ctypes.c_float,  # c_s_re
        ctypes.c_float,  # c_s_im
        c_flt_p,  # lv0_o
        c_flt_p,  # lv1_o
        c_flt_p,  # lv2_o
        c_flt_p,  # cents_o
        c_flt_p,  # areas
        c_flt_p,  # diams
        c_flt_p,  # lv0_img
        c_flt_p,  # lv1_img
        c_flt_p,  # lv2_img
        c_flt_p,  # cents_img
        c_int_p,  # e_tp
        c_int_p,  # e_tm
        c_flt_p,  # e_scp
        c_flt_p,  # e_scm
        c_flt_p,  # e_upo
        c_flt_p,  # e_umo
        c_flt_p,  # e_ups_img
        c_flt_p,  # e_ums_img
        c_flt_p,  # z_out
    ]
    lib.emfb_metal_rwg_assemble_z.restype = ctypes.c_int

    lib.emfb_metal_rwg_far_field_nvec.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        c_flt_p,
        c_flt_p,
        c_flt_p,
        c_flt_p,
        c_flt_p,
        c_flt_p,
    ]
    lib.emfb_metal_rwg_far_field_nvec.restype = ctypes.c_int

    lib.emfb_metal_wire_far_field_nvec.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        c_flt_p,
        c_flt_p,
        c_flt_p,
        c_flt_p,
        c_flt_p,
        c_flt_p,
        c_flt_p,
        c_flt_p,
    ]
    lib.emfb_metal_wire_far_field_nvec.restype = ctypes.c_int
    return lib


def last_metal_error() -> str:
    return _LAST_ERROR


def _reset_metal_cache() -> None:
    global _CACHED_LIB, _LOAD_ATTEMPTED, _LAST_ERROR
    with _LIB_LOCK:
        _CACHED_LIB = None
        _LOAD_ATTEMPTED = False
        _LAST_ERROR = ""


def load_metal_library() -> ctypes.CDLL | None:
    """Compile (once) and load the cached Objective-C/Metal ``.dylib``."""
    global _CACHED_LIB, _LOAD_ATTEMPTED, _LAST_ERROR
    if sys.platform != "darwin":
        _LAST_ERROR = "Metal is only available on macOS"
        return None
    with _LIB_LOCK:
        if _LOAD_ATTEMPTED:
            return _CACHED_LIB
        _LOAD_ATTEMPTED = True
        dylib_path = _cache_dylib_path()
        if not dylib_path.exists():
            clang = shutil.which("clang")
            if not clang:
                _LAST_ERROR = "macOS clang compiler not found on PATH"
                return None
            dylib_path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(
                prefix=".emfb_metal_", suffix=".dylib", dir=str(dylib_path.parent)
            )
            os.close(fd)
            try:
                proc = subprocess.run(
                    [
                        clang,
                        "-O3",
                        "-shared",
                        "-fPIC",
                        "-fobjc-arc",
                        "-framework",
                        "Metal",
                        "-framework",
                        "Foundation",
                        "-o",
                        tmp_name,
                        "-x",
                        "objective-c",
                        "-",
                    ],
                    input=_OBJC_METAL_SOURCE.encode("utf-8"),
                    capture_output=True,
                    timeout=30,
                    check=False,
                )
                if proc.returncode != 0:
                    err_txt = proc.stderr.decode("utf-8", errors="replace").strip()
                    _LAST_ERROR = err_txt.splitlines()[0] if err_txt else "clang failed"
                    with contextlib.suppress(OSError):
                        os.unlink(tmp_name)
                    return None
                os.replace(tmp_name, dylib_path)
            except Exception as exc:  # pragma: no cover - defensive
                _LAST_ERROR = f"{type(exc).__name__}: {exc}"
                with contextlib.suppress(OSError):
                    os.unlink(tmp_name)
                return None
        try:
            lib = _bind_abi(ctypes.CDLL(str(dylib_path)))
            _CACHED_LIB = lib
            _LAST_ERROR = ""
            return lib
        except Exception as exc:  # pragma: no cover - defensive
            _LAST_ERROR = f"failed to load Metal dylib: {exc}"
            return None


def metal_device_info() -> tuple[str, int] | None:
    """Return ``(device_name, max_working_set_bytes)`` or ``None``."""
    lib = load_metal_library()
    if lib is None:
        return None
    buf = ctypes.create_string_buffer(256)
    mem = ctypes.c_uint64(0)
    ok = lib.emfb_metal_device_info(buf, len(buf), ctypes.byref(mem))
    if not ok:
        return None
    name = buf.value.decode("utf-8", errors="replace").strip() or "Apple Metal GPU"
    return name, int(mem.value)


def _pack_vec3_to_float4(arr: np.ndarray) -> np.ndarray:
    """Pack ``(N, 3)`` array into 16-byte-aligned Metal ``float3`` (stride 4 floats)."""
    n = int(arr.shape[0])
    out = np.zeros((n, 4), dtype=np.float32)
    out[:, :3] = np.asarray(arr, dtype=np.float32)
    return np.ascontiguousarray(out)


def _f32_ptr(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def _i32_ptr(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int))


def metal_pws_far_z2(
    los: np.ndarray,
    his: np.ndarray,
    los_s: np.ndarray,
    his_s: np.ndarray,
    tans: np.ndarray,
    cur_tans_s: np.ndarray,
    lengths: np.ndarray,
    radii: np.ndarray,
    k: float,
    omega: float,
    scalar_sign: float,
    pm_f: np.ndarray,
    pp_f: np.ndarray,
    dpm_f: np.ndarray,
    dpp_f: np.ndarray,
) -> np.ndarray | None:
    """Compute full ``(2N, 2N)`` PWS far-field matrix on Metal GPU (complex128).

    Returns ``None`` on failure so the caller can fall back cleanly to CPU.
    """
    lib = load_metal_library()
    if lib is None:
        return None
    n = int(lengths.shape[0])
    if n <= 0:
        return np.zeros((0, 0), dtype=np.complex128)

    from ...constants import EPS0, MU0

    inv_lambda = float(k / (2.0 * np.pi))
    omega_mu0 = float(omega * MU0)
    inv_omega_eps0 = float(1.0 / (omega * EPS0))

    # Pre-multiply 2-point Gauss-Legendre weight 0.5 directly into basis arrays.
    wm_f = np.ascontiguousarray(0.5 * pm_f, dtype=np.float32)
    wp_f = np.ascontiguousarray(0.5 * pp_f, dtype=np.float32)
    dm_f = np.ascontiguousarray(0.5 * dpm_f, dtype=np.float32)
    dp_f = np.ascontiguousarray(0.5 * dpp_f, dtype=np.float32)

    b_los = _pack_vec3_to_float4(los)
    b_his = _pack_vec3_to_float4(his)
    b_los_s = _pack_vec3_to_float4(los_s)
    b_his_s = _pack_vec3_to_float4(his_s)
    b_tan = _pack_vec3_to_float4(tans)
    b_ctan = _pack_vec3_to_float4(cur_tans_s)
    b_len = np.ascontiguousarray(lengths, dtype=np.float32)
    b_rad = np.ascontiguousarray(radii, dtype=np.float32)
    out_c64 = np.empty((2 * n, 2 * n), dtype=np.complex64)

    ok = lib.emfb_metal_pws_far_z2(
        n,
        inv_lambda,
        omega_mu0,
        inv_omega_eps0,
        float(scalar_sign),
        _f32_ptr(b_los),
        _f32_ptr(b_his),
        _f32_ptr(b_los_s),
        _f32_ptr(b_his_s),
        _f32_ptr(b_tan),
        _f32_ptr(b_ctan),
        _f32_ptr(b_len),
        _f32_ptr(b_rad),
        _f32_ptr(wm_f),
        _f32_ptr(wp_f),
        _f32_ptr(dm_f),
        _f32_ptr(dp_f),
        _f32_ptr(out_c64.view(np.float32)),
    )
    if not ok:
        return None
    return np.ascontiguousarray(out_c64, dtype=np.complex128)


def metal_rwg_far_s0(
    cents_o: np.ndarray,
    areas_o: np.ndarray,
    cents_s: np.ndarray,
    areas_s: np.ndarray,
    k: float,
) -> np.ndarray | None:
    """Compute ``(T_o, T_s)`` RWG centroid scalar moment ``S0`` on Metal GPU."""
    lib = load_metal_library()
    if lib is None:
        return None
    n_o = int(areas_o.shape[0])
    n_s = int(areas_s.shape[0])
    if n_o <= 0 or n_s <= 0:
        return np.zeros((n_o, n_s), dtype=np.complex128)

    inv_lambda = float(k / (2.0 * np.pi))
    b_co = _pack_vec3_to_float4(cents_o)
    b_ao = np.ascontiguousarray(areas_o, dtype=np.float32)
    b_cs = _pack_vec3_to_float4(cents_s)
    b_as = np.ascontiguousarray(areas_s, dtype=np.float32)
    out_c64 = np.empty((n_o, n_s), dtype=np.complex64)

    ok = lib.emfb_metal_rwg_far_s0(
        n_o,
        n_s,
        inv_lambda,
        _f32_ptr(b_co),
        _f32_ptr(b_ao),
        _f32_ptr(b_cs),
        _f32_ptr(b_as),
        _f32_ptr(out_c64.view(np.float32)),
    )
    if not ok:
        return None
    return np.ascontiguousarray(out_c64, dtype=np.complex128)


def metal_rwg_assemble_z(
    verts: np.ndarray,
    tris: np.ndarray,
    edges: list[object],
    freq_hz: float,
    *,
    ground_mode: str = "free",
    sigma_s_per_m: float | None = None,
) -> tuple[np.ndarray, float] | None:
    """Assemble the complete ``(M, M)`` 3D RWG EFIE impedance matrix on Metal GPU.

    Uses centroid-shifted local moments, exact Wilton ``1/R`` near-field
    extraction + direct 7-point Dunavant quadrature for well-separated source
    triangles, cancellation-free ``-2 sin^2(kR/2)`` smooth Green's function,
    and GPU edge accumulation (direct + optional PEC image pass).

    Returns ``(z_mat_complex128, z_symmetry_rel)``, or ``None`` if Metal is
    unavailable or dispatch fails (allowing clean CPU fallback).
    """
    lib = load_metal_library()
    if lib is None:
        return None
    m = len(edges)
    n_t = int(tris.shape[0])
    if m == 0 or n_t == 0:
        return np.zeros((m, m), dtype=np.complex128), 0.0

    from ...constants import C0, EPS0, MU0
    from ...formulation.conductor import surface_sheet_impedance
    from ...formulation.rwg import (
        _IMAGE_FLIP,
        _NEAR_DIAM_FACTOR,
        _add_rwg_sheet_loss,
    )

    k = 2.0 * np.pi * float(freq_hz) / C0
    omega = 2.0 * np.pi * float(freq_hz)
    inv_lambda = float(k / (2.0 * np.pi))
    c_v = 1j * omega * MU0 / 4.0
    c_s = 1.0 / (1j * omega * EPS0)

    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=-1)
    cents = (v0 + v1 + v2) / 3.0
    diams = np.maximum(
        np.maximum(
            np.linalg.norm(v1 - v0, axis=-1),
            np.linalg.norm(v2 - v1, axis=-1),
        ),
        np.linalg.norm(v0 - v2, axis=-1),
    )

    # Shift global centroids by mesh mean in FP64 before FP32 packing to
    # eliminate global-altitude cancellation.
    c_ref = np.mean(cents, axis=0)
    b_lv0_o = _pack_vec3_to_float4(v0 - cents)
    b_lv1_o = _pack_vec3_to_float4(v1 - cents)
    b_lv2_o = _pack_vec3_to_float4(v2 - cents)
    b_co = _pack_vec3_to_float4(cents - c_ref[None, :])
    b_areas = np.ascontiguousarray(areas, dtype=np.float32)
    b_diams = np.ascontiguousarray(diams, dtype=np.float32)

    tp = np.array([e.t_plus for e in edges], dtype=np.int32)  # type: ignore[attr-defined]
    tm = np.array([e.t_minus for e in edges], dtype=np.int32)  # type: ignore[attr-defined]
    op = np.array([e.opp_plus for e in edges], dtype=np.int64)  # type: ignore[attr-defined]
    om = np.array([e.opp_minus for e in edges], dtype=np.int64)  # type: ignore[attr-defined]
    el = np.array([e.length for e in edges], dtype=np.float64)  # type: ignore[attr-defined]

    has_minus = tm >= 0
    safe_tm = np.where(has_minus, tm, 0)
    safe_om = np.where(has_minus, om, 0)

    e_scp = np.ascontiguousarray(el / areas[tp], dtype=np.float32)
    e_scm = np.ascontiguousarray(
        np.where(has_minus, -el / areas[safe_tm], 0.0), dtype=np.float32
    )
    up_o = cents[tp] - verts[op]
    um_o = cents[safe_tm] - verts[safe_om]
    b_upo = _pack_vec3_to_float4(up_o)
    b_umo = _pack_vec3_to_float4(um_o)

    has_image = int(ground_mode in ("perfect", "real"))
    if has_image:
        flip = _IMAGE_FLIP[None, :]
        b_lv0_i = _pack_vec3_to_float4((v0 - cents) * flip)
        b_lv1_i = _pack_vec3_to_float4((v1 - cents) * flip)
        b_lv2_i = _pack_vec3_to_float4((v2 - cents) * flip)
        b_ci = _pack_vec3_to_float4(cents * flip - c_ref[None, :])
        b_ups_i = _pack_vec3_to_float4(up_o * flip)
        b_ums_i = _pack_vec3_to_float4(um_o * flip)
    else:
        b_lv0_i = b_lv0_o
        b_lv1_i = b_lv1_o
        b_lv2_i = b_lv2_o
        b_ci = b_co
        b_ups_i = b_upo
        b_ums_i = b_umo

    z_c64 = np.empty((m, m), dtype=np.complex64)
    ok = lib.emfb_metal_rwg_assemble_z(
        n_t,
        m,
        has_image,
        float(k),
        inv_lambda,
        float(_NEAR_DIAM_FACTOR),
        float(c_v.real),
        float(c_v.imag),
        float(c_s.real),
        float(c_s.imag),
        _f32_ptr(b_lv0_o),
        _f32_ptr(b_lv1_o),
        _f32_ptr(b_lv2_o),
        _f32_ptr(b_co),
        _f32_ptr(b_areas),
        _f32_ptr(b_diams),
        _f32_ptr(b_lv0_i),
        _f32_ptr(b_lv1_i),
        _f32_ptr(b_lv2_i),
        _f32_ptr(b_ci),
        _i32_ptr(tp),
        _i32_ptr(tm),
        _f32_ptr(e_scp),
        _f32_ptr(e_scm),
        _f32_ptr(b_upo),
        _f32_ptr(b_umo),
        _f32_ptr(b_ups_i),
        _f32_ptr(b_ums_i),
        _f32_ptr(z_c64.view(np.float32)),
    )
    if not ok:
        return None

    z_mat = np.ascontiguousarray(z_c64, dtype=np.complex128)
    if sigma_s_per_m is not None and sigma_s_per_m > 0.0:
        z_s = surface_sheet_impedance(omega, sigma_s_per_m)
        _add_rwg_sheet_loss(z_mat, edges, verts, tris, areas, z_s)  # type: ignore[arg-type]

    if not np.isfinite(z_mat.view(np.float64)).all():
        return None

    z_max = float(np.max(np.abs(z_mat))) if z_mat.size else 0.0
    z_sym = (
        float(np.max(np.abs(z_mat - z_mat.T))) / z_max if z_max > 0.0 else 0.0
    )
    z_mat = 0.5 * (z_mat + z_mat.T)
    return z_mat, z_sym


def metal_rwg_far_field_nvec(
    r_hat: np.ndarray,
    cents: np.ndarray,
    mom: np.ndarray,
    k: float,
) -> np.ndarray | None:
    """Evaluate 3D surface far-field pattern vector ``N(r_hat)`` on Metal GPU."""
    lib = load_metal_library()
    if lib is None:
        return None
    n_dir = int(r_hat.shape[0])
    n_tri = int(cents.shape[0])
    if n_dir <= 0 or n_tri <= 0:
        return np.zeros((n_dir, 3), dtype=np.complex128)

    # Shift triangle centroids to mesh mean in FP64 so dot(r_hat, cents_s)
    # stays small in FP32, then restore exact FP64 global phase factor.
    c_ref = np.mean(cents, axis=0)
    b_rh = _pack_vec3_to_float4(r_hat)
    b_c = _pack_vec3_to_float4(cents - c_ref[None, :])
    mx = np.ascontiguousarray(mom[:, 0], dtype=np.complex64)
    my = np.ascontiguousarray(mom[:, 1], dtype=np.complex64)
    mz = np.ascontiguousarray(mom[:, 2], dtype=np.complex64)
    out_c64 = np.empty((n_dir, 3), dtype=np.complex64)

    ok = lib.emfb_metal_rwg_far_field_nvec(
        n_dir,
        n_tri,
        float(k / (2.0 * np.pi)),
        _f32_ptr(b_rh),
        _f32_ptr(b_c),
        _f32_ptr(mx.view(np.float32)),
        _f32_ptr(my.view(np.float32)),
        _f32_ptr(mz.view(np.float32)),
        _f32_ptr(out_c64.view(np.float32)),
    )
    if not ok:
        return None

    out = np.ascontiguousarray(out_c64, dtype=np.complex128)
    phase_ref = np.exp(1j * float(k) * (r_hat @ c_ref))
    out *= phase_ref[:, None]
    return out


def metal_wire_far_field_nvec(
    r_hat: np.ndarray,
    mids: np.ndarray,
    tans: np.ndarray,
    kl_inv2pi: np.ndarray,
    scaled_tans: np.ndarray,
    k: float,
) -> np.ndarray | None:
    """Evaluate wire segment far-field pattern vector ``N(r_hat)`` on Metal GPU."""
    lib = load_metal_library()
    if lib is None:
        return None
    n_dir = int(r_hat.shape[0])
    n_seg = int(mids.shape[0])
    if n_dir <= 0 or n_seg <= 0:
        return np.zeros((n_dir, 3), dtype=np.complex128)

    c_ref = np.mean(mids, axis=0)
    b_rh = _pack_vec3_to_float4(r_hat)
    b_mid = _pack_vec3_to_float4(mids - c_ref[None, :])
    b_tan = _pack_vec3_to_float4(tans)
    b_kl = np.ascontiguousarray(kl_inv2pi, dtype=np.float32)
    sx = np.ascontiguousarray(scaled_tans[:, 0], dtype=np.complex64)
    sy = np.ascontiguousarray(scaled_tans[:, 1], dtype=np.complex64)
    sz = np.ascontiguousarray(scaled_tans[:, 2], dtype=np.complex64)
    out_c64 = np.empty((n_dir, 3), dtype=np.complex64)

    ok = lib.emfb_metal_wire_far_field_nvec(
        n_dir,
        n_seg,
        float(k / (2.0 * np.pi)),
        _f32_ptr(b_rh),
        _f32_ptr(b_mid),
        _f32_ptr(b_tan),
        _f32_ptr(b_kl),
        _f32_ptr(sx.view(np.float32)),
        _f32_ptr(sy.view(np.float32)),
        _f32_ptr(sz.view(np.float32)),
        _f32_ptr(out_c64.view(np.float32)),
    )
    if not ok:
        return None

    out = np.ascontiguousarray(out_c64, dtype=np.complex128)
    phase_ref = np.exp(1j * float(k) * (r_hat @ c_ref))
    out *= phase_ref[:, None]
    return out
