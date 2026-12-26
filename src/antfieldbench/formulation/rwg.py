"""Full-wave 3D Surface Electric Field Integral Equation (EFIE) using
Rao–Wilton–Glisson (RWG, 1982) triangle-mesh basis functions and exact
Wilton (1984) analytic ``1/R`` triangle potential extraction — formulation
``AFB-EFIE-RWG-3D-1.0``.

Pure NumPy/SciPy headless core (zero Qt/VTK imports). Supports:
- Arbitrary 3D metallic triangle meshes (patches, finite ground plates,
  bowties, solid corner reflectors, solid parabolic dishes, extruded 3D
  cylindrical tubes);
- Exact Wilton (1984) analytic ``1/R`` scalar and vector triangle integrals on
  self and near triangle pairs paired with 7-point Dunavant quadrature;
- PEC image theory (including half-RWG ground-plane boundary edges at ``z=0``);
- Finite metallic sheet conductivity ``Z_s = (1+j) sqrt(omega mu0 / (2 sigma))``;
- Direct 3D surface far-field radiation, gain, F/B, and power-balance checks;
- Extrusion of straight / mitered wire models into watertight 3D polygonal
  tubes for direct cross-verification against thin-wire MoM and NEC-2.
"""
from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from ..constants import C0, EPS0, ETA0, MU0
from ..core.native_rust import rust_rwg_assemble_z, rust_rwg_far_field_nvec
from ..core.parallel import parallel_for_ranges, resolved_cpu_workers
from ..discretization.segment import DiscretizedModel
from ..model.errors import ModelGuardError
from ..settings import (
    DEFAULT_MAX_SURFACE_RWG_EDGES,
    HARD_MAX_SURFACE_RWG_EDGES,
    MIN_SURFACE_RWG_EDGES,
    detect_system_ram_gb,
    estimate_rwg_dense_ram_gb,
    get_max_surface_rwg_edges,
    recommended_max_surface_rwg_edges,
    set_max_surface_rwg_edges,
)
from .conductor import surface_sheet_impedance
from .ground import fresnel_rho

#: Formulation identifier for all 3D Surface RWG MoM solves.
FORMULATION_RWG_ID = "AFB-EFIE-RWG-3D-1.0"

#: Default maximum RWG unknowns for wire-tube extrusion on dense CPU FP64.
DEFAULT_MAX_RWG_EDGES = 2800

#: Near-triangle extraction threshold in units of ``max(diam_m, diam_n)``.
_NEAR_DIAM_FACTOR = 4.0

_IMAGE_FLIP = np.array([1.0, 1.0, -1.0], dtype=np.float64)
_IMAGE_TAN_FLIP = np.array([-1.0, -1.0, 1.0], dtype=np.float64)


def _dunavant_7() -> tuple[np.ndarray, np.ndarray]:
    """7-point degree-5 symmetric Dunavant quadrature rule on reference triangle."""
    a1, b1 = 0.059715871789770, 0.470142064105115
    a2, b2 = 0.797426985353087, 0.101286507323456
    bary = np.array(
        [
            [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
            [a1, b1, b1],
            [b1, a1, b1],
            [b1, b1, a1],
            [a2, b2, b2],
            [b2, a2, b2],
            [b2, b2, a2],
        ],
        dtype=np.float64,
    )
    weights = np.array(
        [
            0.225,
            0.132394152788506,
            0.132394152788506,
            0.132394152788506,
            0.125939180544827,
            0.125939180544827,
            0.125939180544827,
        ],
        dtype=np.float64,
    )
    return bary, weights


_BARY7, _W7 = _dunavant_7()


@dataclass(frozen=True)
class RwgEdge:
    """One RWG basis edge: full interior edge or half-RWG grounded edge."""

    u: int
    v: int
    t_plus: int
    opp_plus: int
    t_minus: int  # -1 for a half-RWG edge on z = 0 PEC ground
    opp_minus: int  # -1 for a half-RWG edge on z = 0 PEC ground
    length: float


def wilton_1_over_r_triangle(
    obs: np.ndarray,
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact analytic Wilton (1984) ``1/R`` integrals over triangle ``(v0, v1, v2)``.

    Returns ``(I_s, I_r)`` (without the ``1 / (4 pi)`` factor):
    - ``I_s = int_T (1 / |obs - r'|) dS'``
    - ``I_r = int_T (r' / |obs - r'|) dS'``
    """
    e0 = v1 - v0
    e1 = v2 - v1
    e2 = v0 - v2
    n_vec = np.cross(e0, v2 - v0)
    area2 = np.linalg.norm(n_vec, axis=-1, keepdims=True)
    n_hat = n_vec / np.maximum(area2, 1.0e-30)

    d = np.sum((obs - v0) * n_hat, axis=-1)
    abs_d = np.abs(d)
    rho = obs - d[..., None] * n_hat

    i_s = np.zeros_like(d)
    i_rho = np.zeros_like(obs)

    for va, vb, edge in ((v0, v1, e0), (v1, v2, e1), (v2, v0, e2)):
        elen = np.linalg.norm(edge, axis=-1)
        l_hat = edge / np.maximum(elen[..., None], 1.0e-30)
        u_hat = np.cross(l_hat, n_hat)

        ra = va - rho
        rb = vb - rho
        l_minus = np.sum(ra * l_hat, axis=-1)
        l_plus = np.sum(rb * l_hat, axis=-1)
        p0 = np.sum(ra * u_hat, axis=-1)

        r_minus = np.sqrt(np.sum((va - obs) ** 2, axis=-1))
        r_plus = np.sqrt(np.sum((vb - obs) ** 2, axis=-1))
        r0_sq = p0 * p0 + d * d

        num = np.where(
            l_plus >= 0.0,
            r_plus + l_plus,
            r0_sq / np.maximum(r_plus - l_plus, 1.0e-30),
        )
        den = np.where(
            l_minus >= 0.0,
            r_minus + l_minus,
            r0_sq / np.maximum(r_minus - l_minus, 1.0e-30),
        )
        valid_log = (num > 1.0e-30) & (den > 1.0e-30)
        ratio = np.where(valid_log, num / np.where(valid_log, den, 1.0), 1.0)
        log_term = np.where(valid_log, np.log(ratio), 0.0)

        t_plus = np.arctan2(p0 * l_plus, r0_sq + abs_d * r_plus)
        t_minus = np.arctan2(p0 * l_minus, r0_sq + abs_d * r_minus)
        i_s += p0 * log_term - abs_d * (t_plus - t_minus)

        v_coeff = 0.5 * (r0_sq * log_term + l_plus * r_plus - l_minus * r_minus)
        i_rho += v_coeff[..., None] * u_hat

    i_r = i_rho + rho * i_s[..., None]
    return i_s, i_r


def build_rwg_basis(
    verts: np.ndarray,
    tris: np.ndarray,
    *,
    grounded_z0: bool = False,
    z0_tol: float = 1.0e-9,
) -> list[RwgEdge]:
    """Extract all RWG interior edges (and optional ``z = 0`` half-RWG edges)."""
    edge_map: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for ti, (a, b, c) in enumerate(tris):
        ia, ib, ic = int(a), int(b), int(c)
        for u, v, opp in ((ia, ib, ic), (ib, ic, ia), (ic, ia, ib)):
            key = (u, v) if u < v else (v, u)
            edge_map.setdefault(key, []).append((ti, opp))

    edges: list[RwgEdge] = []
    for (u, v), owners in edge_map.items():
        elen = float(np.linalg.norm(verts[v] - verts[u]))
        if elen <= 1.0e-15:
            continue
        if len(owners) == 2:
            (tp, op), (tm, om) = owners
            edges.append(RwgEdge(u, v, tp, op, tm, om, elen))
        elif len(owners) > 2:
            # T-junction / branch edge joining d >= 3 triangles: d - 1 independent RWG pairs
            tp, op = owners[0]
            for tm, om in owners[1:]:
                edges.append(RwgEdge(u, v, tp, op, tm, om, elen))
        elif grounded_z0 and (
            abs(float(verts[u, 2])) <= z0_tol
            and abs(float(verts[v, 2])) <= z0_tol
        ):
            tp, op = owners[0]
            edges.append(RwgEdge(u, v, tp, op, -1, -1, elen))
    return edges


def _triangle_pair_moments(
    v0_o: np.ndarray,
    v1_o: np.ndarray,
    v2_o: np.ndarray,
    areas_o: np.ndarray,
    cents_o: np.ndarray,
    diam_o: np.ndarray,
    v0_s: np.ndarray,
    v1_s: np.ndarray,
    v2_s: np.ndarray,
    areas_s: np.ndarray,
    cents_s: np.ndarray,
    diam_s: np.ndarray,
    k: float,
    *,
    tan_flip_s: np.ndarray | None = None,
    far_s0_fn: Callable[..., np.ndarray | None] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute triangle-pair EFIE moments ``(S0, Sm, Sn, D_dot)`` of shape ``(T, T)``.

    For image source triangles with ``tan_flip_s = [-1, -1, +1]``, ``Sn`` and
    ``D_dot`` carry the flipped image current vector ``r'_flip = r' * tan_flip_s``
    so the vector dot product evaluates ``(r - r_a) . ((r' - r_b) * tan_flip_s)``.
    """
    inv4pi = 1.0 / (4.0 * math.pi)
    n_o = int(cents_o.shape[0])
    n_s = int(cents_s.shape[0])
    cs_eff = cents_s if tan_flip_s is None else cents_s * tan_flip_s[None, :]

    s0_ext = (
        far_s0_fn(cents_o, areas_o, cents_s, areas_s, k)
        if far_s0_fn is not None
        else None
    )

    if s0_ext is not None:
        s0 = np.ascontiguousarray(s0_ext, dtype=np.complex128)
        if n_o < 192 or resolved_cpu_workers() <= 1:
            diff_c = cents_o[:, None, :] - cents_s[None, :, :]
            r_c = np.linalg.norm(diff_c, axis=-1)
            sm = s0[:, :, None] * cents_o[:, None, :]
            sn = s0[:, :, None] * cs_eff[None, :, :]
            d_dot = s0 * (cents_o @ cs_eff.T)
        else:
            r_c = np.empty((n_o, n_s), dtype=np.float64)
            sm = np.empty((n_o, n_s, 3), dtype=np.complex128)
            sn = np.empty((n_o, n_s, 3), dtype=np.complex128)
            d_dot = np.empty((n_o, n_s), dtype=np.complex128)
            w_cnt = resolved_cpu_workers()
            row_blk = max(32, min(256, (n_o + 2 * w_cnt - 1) // (2 * w_cnt)))

            def _ext_rows(r0: int, r1: int) -> None:
                co = cents_o[r0:r1]
                diff = co[:, None, :] - cents_s[None, :, :]
                r_c[r0:r1] = np.linalg.norm(diff, axis=-1)
                s0_b = s0[r0:r1]
                sm[r0:r1] = s0_b[:, :, None] * co[:, None, :]
                sn[r0:r1] = s0_b[:, :, None] * cs_eff[None, :, :]
                d_dot[r0:r1] = s0_b * (co @ cs_eff.T)

            parallel_for_ranges(n_o, row_blk, _ext_rows)
    elif n_o < 192 or resolved_cpu_workers() <= 1:
        diff_c = cents_o[:, None, :] - cents_s[None, :, :]
        r_c = np.linalg.norm(diff_c, axis=-1)
        g_c = np.where(
            r_c > 0.0,
            np.exp(-1j * k * r_c) * (inv4pi / np.maximum(r_c, 1.0e-30)),
            0.0,
        )
        aa = np.outer(areas_o, areas_s)
        s0 = aa * g_c
        sm = s0[:, :, None] * cents_o[:, None, :]
        sn = s0[:, :, None] * cs_eff[None, :, :]
        d_dot = s0 * (cents_o @ cs_eff.T)
    else:
        r_c = np.empty((n_o, n_s), dtype=np.float64)
        s0 = np.empty((n_o, n_s), dtype=np.complex128)
        sm = np.empty((n_o, n_s, 3), dtype=np.complex128)
        sn = np.empty((n_o, n_s, 3), dtype=np.complex128)
        d_dot = np.empty((n_o, n_s), dtype=np.complex128)
        w_cnt = resolved_cpu_workers()
        row_blk = max(32, min(256, (n_o + 2 * w_cnt - 1) // (2 * w_cnt)))

        def _far_rows(r0: int, r1: int) -> None:
            co = cents_o[r0:r1]
            diff = co[:, None, :] - cents_s[None, :, :]
            rc = np.linalg.norm(diff, axis=-1)
            r_c[r0:r1] = rc
            gc = np.where(
                rc > 0.0,
                np.exp(-1j * k * rc) * (inv4pi / np.maximum(rc, 1.0e-30)),
                0.0,
            )
            s0_b = (areas_o[r0:r1, None] * areas_s[None, :]) * gc
            s0[r0:r1] = s0_b
            sm[r0:r1] = s0_b[:, :, None] * co[:, None, :]
            sn[r0:r1] = s0_b[:, :, None] * cs_eff[None, :, :]
            d_dot[r0:r1] = s0_b * (co @ cs_eff.T)

        parallel_for_ranges(n_o, row_blk, _far_rows)

    d_max = np.maximum(diam_o[:, None], diam_s[None, :])
    ni, nj = np.where(r_c < _NEAR_DIAM_FACTOR * d_max)
    if ni.size > 0:
        qpts_o = (
            _BARY7[None, :, 0:1] * v0_o[:, None, :]
            + _BARY7[None, :, 1:2] * v1_o[:, None, :]
            + _BARY7[None, :, 2:3] * v2_o[:, None, :]
        )
        qpts_s = (
            _BARY7[None, :, 0:1] * v0_s[:, None, :]
            + _BARY7[None, :, 1:2] * v1_s[:, None, :]
            + _BARY7[None, :, 2:3] * v2_s[:, None, :]
        )
        chunk = 4096

        def _near_chunk(c0: int, c1: int) -> None:
            ti = ni[c0:c1]
            tj = nj[c0:c1]
            obs = qpts_o[ti]  # (C, 7, 3)
            src = qpts_s[tj]  # (C, 7, 3)
            is_st, ir_st = wilton_1_over_r_triangle(
                obs, v0_s[tj][:, None, :], v1_s[tj][:, None, :], v2_s[tj][:, None, :]
            )
            is_st *= inv4pi
            ir_st *= inv4pi

            df = obs[:, :, None, :] - src[:, None, :, :]
            rn = np.linalg.norm(df, axis=-1)
            g_sm = np.where(
                rn > 1.0e-14,
                np.expm1(-1j * k * rn) * (inv4pi / np.maximum(rn, 1.0e-30)),
                -1j * k * inv4pi,
            )
            aj = areas_s[tj]
            is_sm = aj[:, None] * (g_sm @ _W7)
            ir_sm = aj[:, None, None] * np.einsum("cpq,q,cqd->cpd", g_sm, _W7, src)
            is_tot = is_st + is_sm
            ir_tot = ir_st + ir_sm
            if tan_flip_s is not None:
                ir_tot = ir_tot * tan_flip_s[None, None, :]

            ai = areas_o[ti]
            s0[ti, tj] = ai * (is_tot @ _W7)
            sm[ti, tj] = ai[:, None] * np.einsum("p,cp,cpd->cd", _W7, is_tot, obs)
            sn[ti, tj] = ai[:, None] * np.einsum("p,cpd->cd", _W7, ir_tot)
            d_dot[ti, tj] = ai * np.einsum("p,cpd,cpd->c", _W7, obs, ir_tot)

        parallel_for_ranges(int(ni.size), chunk, _near_chunk, min_blocks=2)

    return s0, sm, sn, d_dot


def _accumulate_rwg_from_moments(
    z_mat: np.ndarray,
    edges: list[RwgEdge],
    verts: np.ndarray,
    areas: np.ndarray,
    s0: np.ndarray,
    sm: np.ndarray,
    sn: np.ndarray,
    d_dot: np.ndarray,
    c_v: complex,
    c_s: complex,
    *,
    tan_flip_s: np.ndarray | None = None,
    src_verts: np.ndarray | None = None,
) -> None:
    """Accumulate RWG impedance contributions from precomputed triangle moments."""
    sv = verts if src_verts is None else src_verts
    m = len(edges)
    tp = np.array([e.t_plus for e in edges], dtype=np.int64)
    tm = np.array([e.t_minus for e in edges], dtype=np.int64)
    op_idx = np.array([e.opp_plus for e in edges], dtype=np.int64)
    om_idx = np.array([e.opp_minus for e in edges], dtype=np.int64)
    el = np.array([e.length for e in edges], dtype=np.float64)

    has_minus = tm >= 0
    safe_tm = np.where(has_minus, tm, 0)
    safe_om = np.where(has_minus, om_idx, 0)

    rp_o = verts[op_idx]
    rm_o = verts[safe_om]
    rp_s = sv[op_idx]
    rm_s = sv[safe_om]
    if tan_flip_s is not None:
        rp_s = rp_s * tan_flip_s[None, :]
        rm_s = rm_s * tan_flip_s[None, :]

    ap = areas[tp]
    am = areas[safe_tm]
    w_p = np.ones(m, dtype=np.float64)
    w_m = has_minus.astype(np.float64)

    a_terms = [
        term
        for term in (
            (tp, rp_o, ap, +1.0, w_p),
            (safe_tm, rm_o, am, -1.0, w_m),
        )
        if np.any(term[4])
    ]
    b_terms = [
        term
        for term in (
            (tp, rp_s, ap, +1.0, w_p),
            (safe_tm, rm_s, am, -1.0, w_m),
        )
        if np.any(term[4])
    ]
    if not a_terms or not b_terms:
        return

    # Split sn/sm once into 3 contiguous 2D views so row-stripe accumulation
    # avoids allocating huge (M, M, 3) temporaries and stays cache-resident.
    sn0 = np.ascontiguousarray(sn[:, :, 0])
    sn1 = np.ascontiguousarray(sn[:, :, 1])
    sn2 = np.ascontiguousarray(sn[:, :, 2])
    sm0 = np.ascontiguousarray(sm[:, :, 0])
    sm1 = np.ascontiguousarray(sm[:, :, 1])
    sm2 = np.ascontiguousarray(sm[:, :, 2])

    w_cnt = resolved_cpu_workers()
    row_blk = max(64, min(256, (m + 2 * w_cnt - 1) // (2 * w_cnt)))

    def _accum_rows(r0: int, r1: int) -> None:
        el_r = el[r0:r1]
        z_slice = z_mat[r0:r1, :]
        for t_a, r_a, a_a, s_a, m_a in a_terms:
            ta_sub = t_a[r0:r1]
            ra_sub = r_a[r0:r1]
            aa_sub = a_a[r0:r1]
            ma_sub = m_a[r0:r1]
            scale_a = (s_a * ma_sub * el_r) / aa_sub
            # Contract r_a with sn on (rb, T) ONCE before gathering t_b columns
            ra_sn_t = (
                ra_sub[:, 0:1] * sn0[ta_sub]
                + ra_sub[:, 1:2] * sn1[ta_sub]
                + ra_sub[:, 2:3] * sn2[ta_sub]
            )
            s0_t = s0[ta_sub]
            dd_t = d_dot[ta_sub]
            sm0_t = sm0[ta_sub]
            sm1_t = sm1[ta_sub]
            sm2_t = sm2[ta_sub]
            for t_b, r_b, a_b, s_b, m_b in b_terms:
                scale_b = (s_b * m_b * el) / a_b
                inv_aa = scale_a[:, None] * scale_b[None, :]
                s0_ab = s0_t[:, t_b]
                d_ab = dd_t[:, t_b]
                ra_sn = ra_sn_t[:, t_b]
                rb_sm = (
                    sm0_t[:, t_b] * r_b[None, :, 0]
                    + sm1_t[:, t_b] * r_b[None, :, 1]
                    + sm2_t[:, t_b] * r_b[None, :, 2]
                )
                rarb = ra_sub @ r_b.T
                vec_ab = d_ab - ra_sn - rb_sm + rarb * s0_ab
                z_slice += inv_aa * (c_v * vec_ab + c_s * s0_ab)

    parallel_for_ranges(m, row_blk, _accum_rows, min_blocks=2)


def _add_rwg_sheet_loss(
    z_mat: np.ndarray,
    edges: list[RwgEdge],
    verts: np.ndarray,
    tris: np.ndarray,
    areas: np.ndarray,
    z_s: complex,
) -> None:
    """Add exact metallic sheet loss ``Z_s * int_S f_p . f_q dS`` to ``z_mat``."""
    if z_s == 0.0:
        return
    # Group edge half-contributions by triangle for fast sparse-like inner products
    tri_owners: dict[int, list[tuple[int, float, np.ndarray]]] = {}
    for idx, e in enumerate(edges):
        tri_owners.setdefault(e.t_plus, []).append(
            (idx, +e.length / (2.0 * areas[e.t_plus]), verts[e.opp_plus])
        )
        if e.t_minus >= 0:
            tri_owners.setdefault(e.t_minus, []).append(
                (idx, -e.length / (2.0 * areas[e.t_minus]), verts[e.opp_minus])
            )
    for ti, owners in tri_owners.items():
        v0 = verts[tris[ti, 0]]
        v1 = verts[tris[ti, 1]]
        v2 = verts[tris[ti, 2]]
        area = float(areas[ti])
        qpts = (
            _BARY7[:, 0:1] * v0[None, :]
            + _BARY7[:, 1:2] * v1[None, :]
            + _BARY7[:, 2:3] * v2[None, :]
        )
        for p_idx, c_p, r_p in owners:
            fp = c_p * (qpts - r_p[None, :])
            for q_idx, c_q, r_q in owners:
                fq = c_q * (qpts - r_q[None, :])
                dot_val = area * float(np.sum(_W7 * np.sum(fp * fq, axis=-1)))
                z_mat[p_idx, q_idx] += z_s * dot_val


def assemble_rwg_impedance(
    verts: np.ndarray,
    tris: np.ndarray,
    edges: list[RwgEdge],
    freq_hz: float,
    *,
    ground_mode: str = "free",
    sigma_s_per_m: float | None = None,
    far_s0_fn: Callable[..., np.ndarray | None] | None = None,
) -> tuple[np.ndarray, float]:
    """Assemble the ``(M, M)`` complex128 3D Surface RWG EFIE impedance matrix."""
    k = 2.0 * math.pi * float(freq_hz) / C0
    omega = 2.0 * math.pi * float(freq_hz)
    m = len(edges)
    if m == 0:
        return np.zeros((0, 0), dtype=np.complex128), 0.0

    c_v = 1j * omega * MU0 / 4.0
    c_s = 1.0 / (1j * omega * EPS0)
    z_s = (
        surface_sheet_impedance(omega, sigma_s_per_m)
        if (sigma_s_per_m is not None and sigma_s_per_m > 0.0)
        else 0.0j
    )
    has_image = ground_mode in ("perfect", "real")

    z_mat: np.ndarray | None = None
    if far_s0_fn is None:
        tp_arr = np.array([e.t_plus for e in edges], dtype=np.int64)
        tm_arr = np.array([e.t_minus for e in edges], dtype=np.int64)
        op_arr = np.array([e.opp_plus for e in edges], dtype=np.int64)
        om_arr = np.array([e.opp_minus for e in edges], dtype=np.int64)
        el_arr = np.array([e.length for e in edges], dtype=np.float64)
        z_mat = rust_rwg_assemble_z(
            verts,
            tris,
            tp_arr,
            tm_arr,
            op_arr,
            om_arr,
            el_arr,
            k,
            c_v,
            c_s,
            has_image=has_image,
            z_s=z_s,
        )

    if z_mat is None:
        v0 = verts[tris[:, 0]]
        v1 = verts[tris[:, 1]]
        v2 = verts[tris[:, 2]]
        areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=-1)
        cents = (v0 + v1 + v2) / 3.0
        diam = np.maximum(
            np.maximum(
                np.linalg.norm(v1 - v0, axis=-1),
                np.linalg.norm(v2 - v1, axis=-1),
            ),
            np.linalg.norm(v0 - v2, axis=-1),
        )

        s0, sm, sn, d_dot = _triangle_pair_moments(
            v0, v1, v2, areas, cents, diam,
            v0, v1, v2, areas, cents, diam,
            k,
            far_s0_fn=far_s0_fn,
        )
        z_mat = np.zeros((m, m), dtype=np.complex128)
        _accumulate_rwg_from_moments(
            z_mat, edges, verts, areas, s0, sm, sn, d_dot, c_v, c_s
        )

        if has_image:
            # Mirror across z = 0: M = diag(1, 1, -1). Since r_img - r_opp_img = M*(r - r_opp)
            # and the PEC image current satisfies J_img = -M*J, the image basis vector is
            # (-M)*(M*(r - r_opp)) = -(r - r_opp) -> simply negate c_v and c_s with no extra flip!
            verts_i = verts * _IMAGE_FLIP[None, :]
            v0_i = v0 * _IMAGE_FLIP[None, :]
            v1_i = v1 * _IMAGE_FLIP[None, :]
            v2_i = v2 * _IMAGE_FLIP[None, :]
            cents_i = cents * _IMAGE_FLIP[None, :]
            s0_i, sm_i, sn_i, d_dot_i = _triangle_pair_moments(
                v0, v1, v2, areas, cents, diam,
                v0_i, v1_i, v2_i, areas, cents_i, diam,
                k,
                far_s0_fn=far_s0_fn,
            )
            _accumulate_rwg_from_moments(
                z_mat,
                edges,
                verts,
                areas,
                s0_i,
                sm_i,
                sn_i,
                d_dot_i,
                -c_v,
                -c_s,
                src_verts=verts_i,
            )

        if z_s != 0.0:
            _add_rwg_sheet_loss(z_mat, edges, verts, tris, areas, z_s)

    if not np.isfinite(z_mat.view(np.float64)).all():
        raise ModelGuardError("RWG 3D impedance matrix contains non-finite entries")

    z_max = float(np.max(np.abs(z_mat))) if z_mat.size else 0.0
    z_sym = (
        float(np.max(np.abs(z_mat - z_mat.T))) / z_max if z_max > 0.0 else 0.0
    )
    z_mat = 0.5 * (z_mat + z_mat.T)
    return z_mat, z_sym


def rwg_triangle_currents(
    verts: np.ndarray,
    tris: np.ndarray,
    edges: list[RwgEdge],
    i_edge: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate 3D surface current density ``J_s`` [A/m] at each triangle centroid.

    Returns ``(cents, areas, j_tri)`` of shapes ``(T, 3), (T,), (T, 3)``.
    """
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=-1)
    cents = (v0 + v1 + v2) / 3.0
    j_tri = np.zeros((len(tris), 3), dtype=np.complex128)
    for idx, e in enumerate(edges):
        cur = complex(i_edge[idx])
        if cur == 0.0:
            continue
        tp = e.t_plus
        j_tri[tp] += cur * (e.length / (2.0 * areas[tp])) * (cents[tp] - verts[e.opp_plus])
        if e.t_minus >= 0:
            tm = e.t_minus
            j_tri[tm] -= cur * (e.length / (2.0 * areas[tm])) * (cents[tm] - verts[e.opp_minus])
    return cents, areas, j_tri


def rwg_triangle_charges(
    verts: np.ndarray,
    tris: np.ndarray,
    edges: list[RwgEdge],
    i_edge: np.ndarray,
    freq_hz: float,
) -> np.ndarray:
    """Exact complex RWG surface charge density ``rho_s`` [C/m²] per triangle.

    Uses the analytic constant divergence of each RWG basis function on
    ``T_n^+ / T_n^-`` together with time-harmonic continuity
    ``div_s J_s + j*omega*rho_s = 0`` -> ``rho_s = (j / omega) * div_s J_s``.
    On any ungrounded isolated PEC surface, ``sum(area_t * rho_s[t]) == 0``
    to machine precision.
    """
    n_tris = len(tris)
    if n_tris == 0:
        return np.zeros((0,), dtype=np.complex128)
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=-1)
    div_j = np.zeros(n_tris, dtype=np.complex128)
    for idx, e in enumerate(edges):
        cur = complex(i_edge[idx])
        if cur == 0.0:
            continue
        tp = e.t_plus
        if areas[tp] > 0.0:
            div_j[tp] += cur * (e.length / areas[tp])
        if e.t_minus >= 0:
            tm = e.t_minus
            if areas[tm] > 0.0:
                div_j[tm] -= cur * (e.length / areas[tm])
    omega = 2.0 * math.pi * max(float(freq_hz), 1.0)
    return (1.0j / omega) * div_j


def compute_surface_hotspots(
    centroids: np.ndarray,
    j_mag: np.ndarray,
    rho_mag: np.ndarray | None = None,
    *,
    top_k: int = 3,
) -> dict[str, Any]:
    """Identify spatially separated inductive (``|J_s|``) & capacitive (``|rho_s|``) peaks."""
    c = np.asarray(centroids, dtype=np.float64)
    jm = np.asarray(j_mag, dtype=np.float64)
    n_t = len(jm)
    if n_t == 0 or len(c) != n_t:
        return {"current_hotspots": [], "charge_hotspots": []}
    span = float(np.max(c.max(axis=0) - c.min(axis=0))) if n_t > 1 else 1.0
    min_sep = max(0.08 * span, 1e-6)

    def _pick(vals: np.ndarray) -> list[dict[str, Any]]:
        if vals.size == 0 or float(np.max(vals)) <= 0.0:
            return []
        order = np.argsort(vals)[::-1]
        picked: list[int] = []
        for idx in order:
            ti = int(idx)
            if vals[ti] <= 0.0 or not math.isfinite(float(vals[ti])):
                continue
            pt = c[ti]
            if any(float(np.linalg.norm(pt - c[p])) < min_sep for p in picked):
                continue
            picked.append(ti)
            if len(picked) >= top_k:
                break
        if not picked and order.size > 0 and vals[int(order[0])] > 0.0:
            picked.append(int(order[0]))
        return [
            {
                "triangle_index": ti,
                "value": float(vals[ti]),
                "location_m": {
                    "x": float(c[ti, 0]),
                    "y": float(c[ti, 1]),
                    "z": float(c[ti, 2]),
                },
            }
            for ti in picked
        ]

    rm = np.asarray(rho_mag, dtype=np.float64) if rho_mag is not None else np.empty(0)
    return {
        "current_hotspots": _pick(jm),
        "charge_hotspots": _pick(rm) if len(rm) == n_t else [],
    }


def rwg_far_field(
    cents: np.ndarray,
    areas: np.ndarray,
    j_tri: np.ndarray,
    freq_hz: float,
    zenith_deg: np.ndarray,
    azimuth_deg: np.ndarray,
    *,
    ground_mode: str = "free",
    ground_eps_r: float | None = None,
    ground_sigma_s_per_m: float | None = None,
    nvec_fn: Callable[
        [np.ndarray, np.ndarray, np.ndarray, float], np.ndarray | None
    ]
    | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact 3D surface far-field ``(e_theta, e_phi, valid)`` from ``J_s``."""
    k = 2.0 * math.pi * float(freq_hz) / C0
    zen = np.deg2rad(np.asarray(zenith_deg, dtype=np.float64))
    az = np.deg2rad(np.asarray(azimuth_deg, dtype=np.float64))
    st = np.sin(zen)
    ct = np.cos(zen)
    sp = np.sin(az)
    cp = np.cos(az)

    r_hat = np.column_stack([st * cp, st * sp, ct])  # (K, 3)
    t_hat = np.column_stack([ct * cp, ct * sp, -st])
    p_hat = np.column_stack([-sp, cp, np.zeros_like(sp)])

    # Complex dipole moments per triangle: J_s * Area (T, 3)
    mom = j_tri * areas[:, None]  # (T, 3)

    def _eval_n(c_arr: np.ndarray, m_arr: np.ndarray) -> np.ndarray:
        if nvec_fn is not None:
            res = nvec_fn(r_hat, c_arr, m_arr, k)
            if res is not None:
                return res
        elif r_hat.shape[0] * c_arr.shape[0] >= 8192:
            res = rust_rwg_far_field_nvec(r_hat, c_arr, m_arr, k)
            if res is not None:
                return res
        return np.exp(1j * k * (r_hat @ c_arr.T)) @ m_arr

    n_vec = _eval_n(cents, mom)  # (K, 3)

    valid = np.ones(zen.shape[0], dtype=bool)
    if ground_mode == "perfect":
        valid = ct >= -1.0e-12
        c_img = cents * _IMAGE_FLIP[None, :]
        m_img = mom * _IMAGE_TAN_FLIP[None, :]
        n_vec = n_vec + _eval_n(c_img, m_img)
    elif ground_mode == "real":
        valid = ct > 1.0e-12
        eps_r = float(ground_eps_r if ground_eps_r is not None else 13.0)
        sig = float(ground_sigma_s_per_m if ground_sigma_s_per_m is not None else 5.0e-3)
        omega = 2.0 * math.pi * float(freq_hz)
        eps_t = complex(eps_r, -sig / (omega * EPS0))
        rho_v, rho_h = fresnel_rho(eps_t, np.maximum(ct, 0.0))
        c_img = cents * _IMAGE_FLIP[None, :]
        m_img = mom * _IMAGE_TAN_FLIP[None, :]
        n_img = _eval_n(c_img, m_img)
        # Apply Fresnel reflection dyad D = rho_v (I - p p^T) - rho_h (p p^T)
        np_dot = np.sum(n_img * p_hat, axis=-1, keepdims=True)
        d_n_img = rho_v[:, None] * n_img - (rho_v + rho_h)[:, None] * np_dot * p_hat
        n_vec = n_vec + np.where(valid[:, None], d_n_img, 0.0)

    pref = -1j * k * ETA0 / (4.0 * math.pi)
    e_theta = pref * np.sum(n_vec * t_hat, axis=-1)
    e_phi = pref * np.sum(n_vec * p_hat, axis=-1)
    e_theta = np.where(valid, e_theta, 0.0)
    e_phi = np.where(valid, e_phi, 0.0)
    return e_theta, e_phi, valid


def rwg_port_impedance(
    edges: list[RwgEdge],
    feeds: list[tuple[int, complex]],
    i_edge: np.ndarray,
    rhs: np.ndarray,
    *,
    meta: dict[str, Any] | None = None,
) -> tuple[complex, float, list[complex], list[int]]:
    """Compute reference active port impedance ``Zin``, total accepted power
    ``P_acc``, per-port active impedances, and representative feed edge indices.

    - Uses exact total power ``P_acc = 0.5 * Re(i_edge^H @ rhs)`` across all
      excited edges so radiation gain ``4π U / P_acc`` is always exact.
    - When ``meta`` provides ``"port_edge_groups"`` (list of per-port
      ``[(edge_idx, v_eff), ...]`` groups, e.g. dual-feed CP patches or phased
      arrays), computes each port's active impedance ``V_ref / I_port`` using
      conjugate voltage weighting (safe for arbitrary complex phases) and
      returns ``zin = zin_per_port[0]``.
    - For legacy single-port meshes without ``port_edge_groups``, aggregates
      parallel slit edges with conjugate voltage weighting (bit-identical for
      real ``±1`` voltages and immune to quadrature cancellation).
    """
    p_acc = 0.5 * float(np.real(np.vdot(i_edge, rhs)))
    groups = (meta or {}).get("port_edge_groups") if isinstance(meta, dict) else None
    if not groups:
        groups = [feeds]
    zin_list: list[complex] = []
    feed_seg_list: list[int] = []
    for grp in groups:
        if not grp:
            continue
        v0 = complex(grp[0][1])
        if abs(v0) <= 0.0:
            v0 = 1.0 + 0.0j
        denom = abs(v0) ** 2
        i_p = sum(
            (np.conj(complex(v_eff)) * v0 / denom)
            * edges[e_idx].length
            * complex(i_edge[e_idx])
            for e_idx, v_eff in grp
        )
        if i_p == 0.0:
            raise ModelGuardError("RWG 3D feed port current is zero")
        z_p = complex(v0 / i_p)
        if not (math.isfinite(z_p.real) and math.isfinite(z_p.imag)):
            raise ModelGuardError(f"RWG 3D produced non-finite Zin ({z_p!r})")
        zin_list.append(z_p)
        feed_seg_list.append(int(grp[0][0]))
    if not zin_list:
        raise ModelGuardError("RWG 3D surface has no valid feed port")
    return zin_list[0], p_acc, zin_list, feed_seg_list


@dataclass(frozen=True)
class SurfacePortInfo:
    """Descriptor for one integral 3D RWG feed port built into a surface mesh."""

    port_index: int
    edge_indices: tuple[int, ...]
    center_m: tuple[float, float, float]
    axis_label: str
    voltage_v: float
    phase_deg: float
    nominal_weight: complex
    basis_entries: tuple[tuple[int, float], ...]
    zin_ohm: complex | None = None
    swr: float | None = None


def _canonical_edge_sign(
    verts: np.ndarray,
    tris: np.ndarray,
    edge: RwgEdge,
) -> tuple[float, str]:
    """Return deterministic physical orientation ``(±1.0, axis_label)`` for *edge*."""
    c_plus = (
        verts[tris[edge.t_plus, 0]]
        + verts[tris[edge.t_plus, 1]]
        + verts[tris[edge.t_plus, 2]]
    ) / 3.0
    if edge.t_minus >= 0:
        c_minus = (
            verts[tris[edge.t_minus, 0]]
            + verts[tris[edge.t_minus, 1]]
            + verts[tris[edge.t_minus, 2]]
        ) / 3.0
        flow = c_minus - c_plus
    else:
        flow = 0.5 * (verts[edge.u] + verts[edge.v]) - c_plus
    # Project out component along the shared edge so skewed triangles still
    # report the exact transverse current-crossing direction (e.g. +Z on probes).
    e_vec = verts[edge.v] - verts[edge.u]
    e_len = float(np.linalg.norm(e_vec))
    if e_len > 1.0e-15:
        e_hat = e_vec / e_len
        flow_perp = flow - float(np.dot(flow, e_hat)) * e_hat
        if float(np.linalg.norm(flow_perp)) > 1.0e-12 * max(float(np.linalg.norm(flow)), 1.0e-15):
            flow = flow_perp
    ax_idx = int(np.argmax(np.abs(flow)))
    sgn = 1.0 if float(flow[ax_idx]) >= 0.0 else -1.0
    return sgn, ("+X", "+Y", "+Z")[ax_idx]


def extract_surface_ports(
    verts: np.ndarray,
    tris: np.ndarray,
    edges: list[RwgEdge],
    feeds: list[tuple[int, complex]],
    *,
    meta: dict[str, Any] | None = None,
    zin_per_source: list[complex] | None = None,
    zref_ohm: float = 50.0,
) -> list[SurfacePortInfo]:
    """Extract integral 3D RWG port metadata, real basis weights, and optional Zin/SWR."""
    groups = (meta or {}).get("port_edge_groups") if isinstance(meta, dict) else None
    if not groups:
        groups = [feeds] if feeds else []

    ports: list[SurfacePortInfo] = []
    for p_idx, grp in enumerate(groups):
        if not grp:
            continue
        e0_idx, v0_raw = int(grp[0][0]), complex(grp[0][1])
        sgn0, axis_lbl = _canonical_edge_sign(verts, tris, edges[e0_idx])
        w_nom = v0_raw / sgn0

        basis_entries: list[tuple[int, float]] = []
        mid_pts: list[np.ndarray] = []
        for e_i, v_raw in grp:
            ei = int(e_i)
            edge = edges[ei]
            mid_pts.append(0.5 * (verts[edge.u] + verts[edge.v]))
            if abs(w_nom) > 1.0e-15:
                rel_w = float(np.real(complex(v_raw) / w_nom))
            else:
                rel_w = _canonical_edge_sign(verts, tris, edge)[0]
            basis_entries.append((ei, rel_w * float(edge.length)))

        ctr = np.mean(np.asarray(mid_pts, dtype=np.float64), axis=0)
        amp = float(abs(w_nom))
        ang = float(math.degrees(math.atan2(w_nom.imag, w_nom.real))) if amp > 0.0 else 0.0
        if abs(ang) < 1.0e-9:
            ang = 0.0

        z_val: complex | None = None
        swr_val: float | None = None
        if zin_per_source is not None and p_idx < len(zin_per_source):
            z_val = complex(zin_per_source[p_idx])
            if math.isfinite(z_val.real) and math.isfinite(z_val.imag) and zref_ohm > 0.0:
                gamma = abs((z_val - zref_ohm) / (z_val + zref_ohm))
                swr_val = (1.0 + gamma) / max(1.0 - gamma, 1.0e-15) if gamma < 1.0 else math.inf

        ports.append(
            SurfacePortInfo(
                port_index=len(ports) + 1,
                edge_indices=tuple(int(e_i) for e_i, _ in grp),
                center_m=(float(ctr[0]), float(ctr[1]), float(ctr[2])),
                axis_label=axis_lbl,
                voltage_v=amp,
                phase_deg=ang,
                nominal_weight=w_nom,
                basis_entries=tuple(basis_entries),
                zin_ohm=z_val,
                swr=swr_val,
            )
        )
    return ports


def surface_port_basis_matrix(
    m_edges: int,
    ports: list[SurfacePortInfo],
) -> tuple[np.ndarray, np.ndarray]:
    """Return real port-basis matrix ``B`` ``(M, P)`` and nominal weights ``w`` ``(P,)``.

    Because ``B`` is real and ``Z`` is complex symmetric (``Z = Z.T``), the
    short-circuit port admittance matrix ``Y_port = B.T @ inv(Z) @ B`` is
    strictly reciprocal (``Y = Y.T``) and strictly passive, while ``B @ w``
    reproduces the preset's exact full-array excitation ``rhs``.
    """
    p_cnt = len(ports)
    b_mat = np.zeros((m_edges, p_cnt), dtype=np.float64)
    w_nom = np.zeros(p_cnt, dtype=np.complex128)
    for j, port in enumerate(ports):
        for e_idx, coeff in port.basis_entries:
            b_mat[e_idx, j] += coeff
        w_nom[j] = port.nominal_weight
    return b_mat, w_nom


def rwg_triangle_currents_batch(
    verts: np.ndarray,
    tris: np.ndarray,
    edges: list[RwgEdge],
    i_edge_mat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate 3D surface current ``J_s`` for ``P`` port excitations simultaneously.

    ``i_edge_mat`` has shape ``(M, P)``; returns ``(cents (T,3), areas (T,), j_tri (T, P, 3))``.
    """
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=-1)
    cents = (v0 + v1 + v2) / 3.0
    i_mat = np.asarray(i_edge_mat, dtype=np.complex128)
    p_cnt = int(i_mat.shape[1])
    j_tri = np.zeros((len(tris), p_cnt, 3), dtype=np.complex128)
    for idx, e in enumerate(edges):
        row = i_mat[idx]
        if not np.any(row):
            continue
        tp = e.t_plus
        vec_p = (e.length / (2.0 * areas[tp])) * (cents[tp] - verts[e.opp_plus])
        j_tri[tp] += row[:, None] * vec_p[None, :]
        if e.t_minus >= 0:
            tm = e.t_minus
            vec_m = (e.length / (2.0 * areas[tm])) * (cents[tm] - verts[e.opp_minus])
            j_tri[tm] -= row[:, None] * vec_m[None, :]
    return cents, areas, j_tri


def rwg_far_field_batch(
    cents: np.ndarray,
    areas: np.ndarray,
    j_tri_batch: np.ndarray,
    freq_hz: float,
    zenith_deg: np.ndarray,
    azimuth_deg: np.ndarray,
    *,
    ground_mode: str = "free",
    ground_eps_r: float | None = None,
    ground_sigma_s_per_m: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Batched exact 3D surface far-field ``(e_theta (K, P), e_phi (K, P), valid (K,))``.

    Computes the phase matrix ``exp(j k r_hat @ cents.T)`` ONCE and contracts all
    ``P`` embedded port current distributions in a single BLAS matrix multiply.
    """
    k = 2.0 * math.pi * float(freq_hz) / C0
    zen = np.deg2rad(np.asarray(zenith_deg, dtype=np.float64))
    az = np.deg2rad(np.asarray(azimuth_deg, dtype=np.float64))
    st = np.sin(zen)
    ct = np.cos(zen)
    sp = np.sin(az)
    cp = np.cos(az)

    r_hat = np.column_stack([st * cp, st * sp, ct])  # (K, 3)
    t_hat = np.column_stack([ct * cp, ct * sp, -st])
    p_hat = np.column_stack([-sp, cp, np.zeros_like(sp)])

    n_dir = int(zen.shape[0])
    n_tri = int(cents.shape[0])
    p_cnt = int(j_tri_batch.shape[1])
    mom = j_tri_batch * areas[:, None, None]  # (T, P, 3)
    mom_2d = np.ascontiguousarray(mom.reshape(n_tri, p_cnt * 3))

    phase = np.exp(1j * k * (r_hat @ cents.T))  # (K, T)
    n_vec = (phase @ mom_2d).reshape(n_dir, p_cnt, 3)

    valid = np.ones(n_dir, dtype=bool)
    if ground_mode == "perfect":
        valid = ct >= -1.0e-12
        c_img = cents * _IMAGE_FLIP[None, :]
        m_img = (mom * _IMAGE_TAN_FLIP[None, None, :]).reshape(n_tri, p_cnt * 3)
        n_vec = n_vec + (np.exp(1j * k * (r_hat @ c_img.T)) @ m_img).reshape(
            n_dir, p_cnt, 3
        )
    elif ground_mode == "real":
        valid = ct > 1.0e-12
        eps_r = float(ground_eps_r if ground_eps_r is not None else 13.0)
        sig = float(
            ground_sigma_s_per_m if ground_sigma_s_per_m is not None else 5.0e-3
        )
        omega = 2.0 * math.pi * float(freq_hz)
        eps_t = complex(eps_r, -sig / (omega * EPS0))
        rho_v, rho_h = fresnel_rho(eps_t, np.maximum(ct, 0.0))
        c_img = cents * _IMAGE_FLIP[None, :]
        m_img = (mom * _IMAGE_TAN_FLIP[None, None, :]).reshape(n_tri, p_cnt * 3)
        n_img = (np.exp(1j * k * (r_hat @ c_img.T)) @ m_img).reshape(n_dir, p_cnt, 3)
        np_dot = np.sum(n_img * p_hat[:, None, :], axis=-1, keepdims=True)
        d_n_img = (
            rho_v[:, None, None] * n_img
            - (rho_v + rho_h)[:, None, None] * np_dot * p_hat[:, None, :]
        )
        n_vec = n_vec + np.where(valid[:, None, None], d_n_img, 0.0)

    pref = -1j * k * ETA0 / (4.0 * math.pi)
    e_theta = pref * np.sum(n_vec * t_hat[:, None, :], axis=-1)
    e_phi = pref * np.sum(n_vec * p_hat[:, None, :], axis=-1)
    e_theta = np.where(valid[:, None], e_theta, 0.0)
    e_phi = np.where(valid[:, None], e_phi, 0.0)
    return e_theta, e_phi, valid


def solve_rwg_surface_problem(
    verts: np.ndarray,
    tris: np.ndarray,
    freq_hz: float,
    feed_edge_specs: list[tuple[int, complex]],
    *,
    ground_mode: str = "free",
    sigma_s_per_m: float | None = None,
    ground_eps_r: float | None = None,
    ground_sigma_s_per_m: float | None = None,
    zref_ohm: float = 50.0,
    edges: list[RwgEdge] | None = None,
    zenith_step_deg: float = 5.0,
    azimuth_step_deg: float = 5.0,
) -> dict[str, Any]:
    """Complete full-wave 3D RWG surface solve + far-field metrics."""
    t0 = time.perf_counter()
    grounded = ground_mode in ("perfect", "real")
    if edges is None:
        edges = build_rwg_basis(verts, tris, grounded_z0=grounded)
    m = len(edges)
    if m == 0:
        raise ModelGuardError("RWG surface mesh has 0 interior basis edges")
    if not feed_edge_specs:
        raise ModelGuardError("RWG surface solve requires at least one feed edge")

    z_mat, z_sym = assemble_rwg_impedance(
        verts, tris, edges, freq_hz,
        ground_mode=ground_mode, sigma_s_per_m=sigma_s_per_m,
    )
    rhs = np.zeros(m, dtype=np.complex128)
    for e_idx, v_eff in feed_edge_specs:
        rhs[e_idx] += edges[e_idx].length * complex(v_eff)

    try:
        i_edge = np.linalg.solve(z_mat, rhs)
    except np.linalg.LinAlgError as exc:
        raise ModelGuardError(f"RWG 3D surface matrix singular: {exc}") from exc

    scale = float(np.max(np.abs(rhs)))
    residual = (
        float(np.max(np.abs(z_mat @ i_edge - rhs))) / scale if scale > 0.0 else 0.0
    )
    if not np.all(np.isfinite(i_edge.view(np.float64))) or residual > 1.0e-6:
        raise ModelGuardError(
            f"RWG 3D surface solve failed residual gate ({residual:.3e})"
        )

    zin, p_acc, _zin_list, _feed_segs = rwg_port_impedance(
        edges, feed_edge_specs, i_edge, rhs
    )
    wall_ms = (time.perf_counter() - t0) * 1e3

    cents, areas, j_tri = rwg_triangle_currents(verts, tris, edges, i_edge)
    j_mag = np.linalg.norm(j_tri, axis=-1)

    # Far-field grid + radiation power integration
    n_zen = max(int(round(180.0 / zenith_step_deg)) + 1, 19)
    n_az = max(int(round(360.0 / azimuth_step_deg)), 36)
    zen_1d = np.linspace(0.0, 180.0, n_zen)
    az_1d = np.linspace(0.0, 360.0 - 360.0 / n_az, n_az)
    zen_g = np.repeat(zen_1d, n_az)
    az_g = np.tile(az_1d, n_zen)

    e_th, e_ph, valid = rwg_far_field(
        cents, areas, j_tri, freq_hz, zen_g, az_g,
        ground_mode=ground_mode,
        ground_eps_r=ground_eps_r,
        ground_sigma_s_per_m=ground_sigma_s_per_m,
    )

    # Integrate P_rad via Gauss-Legendre in cos(theta) x uniform azimuth
    gl_u, gl_w = np.polynomial.legendre.leggauss(48)
    if ground_mode in ("perfect", "real"):
        # Upper hemisphere u in [0, 1]
        u_q = 0.5 * (gl_u + 1.0)
        w_u = 0.5 * gl_w
    else:
        u_q = gl_u
        w_u = gl_w
    zen_q = np.rad2deg(np.arccos(np.clip(u_q, -1.0, 1.0)))
    n_phi_q = 72
    az_q = np.linspace(0.0, 360.0 - 360.0 / n_phi_q, n_phi_q)
    dphi = 2.0 * math.pi / n_phi_q
    zq = np.repeat(zen_q, n_phi_q)
    aq = np.tile(az_q, zen_q.size)
    wq = np.repeat(w_u, n_phi_q) * dphi
    eq_t, eq_p, _ = rwg_far_field(
        cents, areas, j_tri, freq_hz, zq, aq,
        ground_mode=ground_mode,
        ground_eps_r=ground_eps_r,
        ground_sigma_s_per_m=ground_sigma_s_per_m,
    )
    p_rad = float(np.sum(wq * (np.abs(eq_t) ** 2 + np.abs(eq_p) ** 2))) / (2.0 * ETA0)

    # Gain dBi = 10 log10(4 pi U / P_acc) where U = (|E_th|^2 + |E_ph|^2)/(2 ETA0)
    u_rad = (np.abs(e_th) ** 2 + np.abs(e_ph) ** 2) / (2.0 * ETA0)
    if p_acc > 0.0:
        g_lin = np.where(valid, 4.0 * math.pi * u_rad / p_acc, np.nan)
        gain_dbi = np.where(g_lin > 1.0e-30, 10.0 * np.log10(np.maximum(g_lin, 1.0e-30)), np.nan)
    else:
        gain_dbi = np.full_like(u_rad, np.nan)

    finite_g = gain_dbi[np.isfinite(gain_dbi)]
    max_gain = float(np.max(finite_g)) if finite_g.size else float("nan")
    eff_pct = (100.0 * p_rad / p_acc) if p_acc > 0.0 else float("nan")

    # True 3D spherical rear-cone F/B (60° half-angle around -r_peak)
    fb_db = None
    if finite_g.size:
        pk_idx = int(np.nanargmax(gain_dbi))
        zen_r = np.deg2rad(zen_g)
        az_r = np.deg2rad(az_g)
        r_all = np.column_stack([
            np.sin(zen_r) * np.cos(az_r),
            np.sin(zen_r) * np.sin(az_r),
            np.cos(zen_r),
        ])
        r_rear = -r_all[pk_idx]
        cos_ang = r_all @ r_rear
        rear_mask = valid & (cos_ang >= math.cos(math.radians(60.0))) & np.isfinite(gain_dbi)
        if np.any(rear_mask):
            fb_db = max_gain - float(np.max(gain_dbi[rear_mask]))

    # SWR
    gamma = (zin - zref_ohm) / (zin + zref_ohm)
    ag = min(abs(gamma), 0.999999)
    swr_val = (1.0 + ag) / (1.0 - ag)

    return {
        "formulation": FORMULATION_RWG_ID,
        "zin": zin,
        "swr": float(swr_val),
        "max_gain_dbi": max_gain,
        "fb_db": fb_db,
        "p_rad_w": p_rad,
        "p_acc_w": p_acc,
        "efficiency_pct": eff_pct,
        "n_triangles": int(len(tris)),
        "n_edges": m,
        "solve_residual_rel": residual,
        "z_symmetry_rel": z_sym,
        "wall_ms": wall_ms,
        "verts": verts,
        "tris": tris,
        "cents": cents,
        "j_tri": j_tri,
        "j_mag": j_mag,
        "zenith_deg": zen_g,
        "azimuth_deg": az_g,
        "gain_dbi": gain_dbi,
        "e_theta": e_th,
        "e_phi": e_ph,
        "valid": valid,
    }


def _orthonormal_frame(tangent: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    t = tangent / max(float(np.linalg.norm(tangent)), 1.0e-30)
    ref = np.array([1.0, 0.0, 0.0]) if abs(t[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(t, ref)
    u /= max(float(np.linalg.norm(u)), 1.0e-30)
    v = np.cross(t, u)
    return u, v


def _conformal_polygon_scale(n_phi: int) -> float:
    """Circumradius scale ``R / a`` so a regular ``n_phi``-gon has the exact
    electrostatic conformal capacity radius of a round cylinder of radius ``a``
    (Pólya & Szegő Schwarz–Christoffel external mapping)."""
    from scipy.special import gamma as _gamma

    n = float(n_phi)
    s_over_a = (
        (2.0 / n)
        * (2.0 ** (2.0 / n))
        * math.sqrt(math.pi)
        * float(_gamma(0.5 + 1.0 / n))
        / float(_gamma(1.0 + 1.0 / n))
    )
    return s_over_a / (2.0 * math.sin(math.pi / n))


def extrude_wire_model_to_rwg(
    model: DiscretizedModel,
    *,
    n_phi: int | None = None,
    max_edges: int = DEFAULT_MAX_RWG_EDGES,
    end_caps: bool = True,
) -> tuple[
    np.ndarray,
    np.ndarray,
    list[RwgEdge],
    list[list[tuple[int, float]]],
    list[list[tuple[int, float]]],
]:
    """Extrude a discretized wire model into a 3D polygonal tube surface mesh.

    Returns ``(verts, tris, edges, seg_edge_groups, feed_edge_groups)``:
    - ``seg_edge_groups[s]``: list of ``(edge_idx, axial_sign)`` on segment ``s``
      whose signed sum ``sum(sign * l_e * I_e)`` equals the axial wire current.
    - ``feed_edge_groups[fi]``: list of ``(edge_idx, axial_sign)`` across feed
      ``fi``'s cross-sectional drive ring.

    Supports straight wires, multi-element arrays, grounded monopoles, and
    degree-2 wire bends/loops (mitered seam rings). Refuses degree >= 3 star
    hubs and oversized meshes exceeding ``max_edges`` honestly.
    """
    n_seg = model.n_segments
    if n_seg == 0:
        raise ModelGuardError("rwg_surface: model has 0 segments")

    # Adaptive circumferential resolution: 6 sides for small models, 4 for medium
    if n_phi is None:
        n_phi = 6 if n_seg <= 60 else 4
    est_edges = n_seg * n_phi * 3
    if est_edges > max_edges:
        raise ModelGuardError(
            f"rwg_surface: 3D polygonal extrusion of N = {n_seg} segments "
            f"(~{est_edges} RWG surface edges) exceeds the interactive dense cap "
            f"({max_edges} edges) — reduce wire seg counts or use 'galerkin_pws'"
        )

    # Check multi-wire junctions: allow degree 1 (open/grounded) and degree 2 (bends/loops),
    # honestly refuse degree >= 3 solid-tube intersections without a 3D CAD union.
    n_wires = len(model.wires)
    w_ends = np.vstack(
        [
            np.array([w.los[0] for w in model.wires], dtype=np.float64),
            np.array([w.his[-1] for w in model.wires], dtype=np.float64),
        ]
    )
    tree = cKDTree(w_ends)
    parent = list(range(2 * n_wires))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in tree.query_pairs(r=1.0e-9):
        ri, rj = _find(i), _find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)
    clusters: dict[int, list[int]] = {}
    for idx in range(2 * n_wires):
        clusters.setdefault(_find(idx), []).append(idx)

    # Map wire endpoints to chains (each chain is a polyline of connected wires)
    adj: dict[int, list[tuple[int, int, int]]] = {wi: [] for wi in range(n_wires)}
    for members in clusters.values():
        if len(members) > 2:
            raise ModelGuardError(
                f"rwg_surface: {len(members)}-way wire hub requires 3D CAD "
                "boolean union (not supported by tube extrusion) — use "
                "'galerkin_pws' for multi-branch wire hubs"
            )
        if len(members) == 2:
            a, b = members
            wa, ea = (a, 0) if a < n_wires else (a - n_wires, 1)
            wb, eb = (b, 0) if b < n_wires else (b - n_wires, 1)
            if wa != wb:
                adj[wa].append((ea, wb, eb))
                adj[wb].append((eb, wa, ea))

    # Build ordered chains (open chains start at degree-1 wires; closed loops anywhere)
    visited = [False] * n_wires
    chains: list[tuple[list[tuple[int, bool]], bool]] = []  # ([(wire_idx, reversed)], closed)

    def _trace_chain(start_w: int, start_rev: bool) -> tuple[list[tuple[int, bool]], bool]:
        seq: list[tuple[int, bool]] = []
        cur_w, cur_rev = start_w, start_rev
        while True:
            visited[cur_w] = True
            seq.append((cur_w, cur_rev))
            exit_end = 0 if cur_rev else 1
            nxt = [item for item in adj[cur_w] if item[0] == exit_end]
            if not nxt:
                return seq, False
            _, nw, n_enter = nxt[0]
            if nw == start_w:
                return seq, True
            if visited[nw]:
                return seq, False
            cur_w = nw
            cur_rev = n_enter == 1

    # First trace open chains starting at endpoints with no connection on one side
    for wi in range(n_wires):
        if visited[wi]:
            continue
        has_lo = any(e == 0 for e, _, _ in adj[wi])
        has_hi = any(e == 1 for e, _, _ in adj[wi])
        if not has_lo:
            chains.append(_trace_chain(wi, False))
        elif not has_hi:
            chains.append(_trace_chain(wi, True))
    # Remaining unvisited wires form closed loops
    for wi in range(n_wires):
        if not visited[wi]:
            chains.append(_trace_chain(wi, False))

    # Precompute global segment offsets per wire
    wire_seg_offset: list[int] = []
    acc_off = 0
    for w in model.wires:
        wire_seg_offset.append(acc_off)
        acc_off += w.seg_count

    # Extrude each chain into a continuous polygonal cylinder with parallel-transport frames
    all_verts: list[np.ndarray] = []
    all_tris: list[tuple[int, int, int]] = []
    # Track which vertex ring starts/ends each global segment
    seg_rings: dict[int, tuple[int, int, float]] = {}  # seg -> (ring_lo, ring_hi, sign)
    phis = np.linspace(0.0, 2.0 * math.pi, n_phi, endpoint=False)
    cos_p = np.cos(phis)
    sin_p = np.sin(phis)
    rad_scale = _conformal_polygon_scale(n_phi)
    grounded = model.ground_mode in ("perfect", "real")
    cap_specs: list[tuple[int, np.ndarray, bool]] = []  # (ring_id, center, is_start)

    ring_count = 0
    for seq, is_closed in chains:
        # Collect ordered segments along the chain: (global_seg, p_start, p_end, radius, sign)
        chain_segs: list[tuple[int, np.ndarray, np.ndarray, float, float]] = []
        for wi, rev in seq:
            ws = model.wires[wi]
            off = wire_seg_offset[wi]
            if not rev:
                for k_s in range(ws.seg_count):
                    chain_segs.append(
                        (off + k_s, ws.los[k_s], ws.his[k_s], ws.radius, +1.0)
                    )
            else:
                for k_s in range(ws.seg_count - 1, -1, -1):
                    chain_segs.append(
                        (off + k_s, ws.his[k_s], ws.los[k_s], ws.radius, -1.0)
                    )

        m_s = len(chain_segs)
        # Tangent per segment along chain
        t_list = [
            (pe - ps) / max(float(np.linalg.norm(pe - ps)), 1.0e-30)
            for _, ps, pe, _, _ in chain_segs
        ]
        # Parallel-transport orthonormal frame along chain stations
        u0, v0 = _orthonormal_frame(t_list[0])
        frames_u = [u0]
        frames_v = [v0]
        for idx_s in range(1, m_s):
            t_cur = t_list[idx_s]
            u_prev = frames_u[-1]
            # Project u_prev orthogonal to t_cur
            u_new = u_prev - float(np.dot(u_prev, t_cur)) * t_cur
            un = float(np.linalg.norm(u_new))
            if un < 1.0e-8:
                u_new, v_new = _orthonormal_frame(t_cur)
            else:
                u_new /= un
                v_new = np.cross(t_cur, u_new)
            frames_u.append(u_new)
            frames_v.append(v_new)

        n_stations = m_s if is_closed else m_s + 1
        first_ring = ring_count
        for st_i in range(n_stations):
            if st_i == 0 and not is_closed:
                center = chain_segs[0][1]
                rad = chain_segs[0][3]
                u_ax, v_ax = frames_u[0], frames_v[0]
            elif st_i == m_s:
                center = chain_segs[-1][2]
                rad = chain_segs[-1][3]
                u_ax, v_ax = frames_u[-1], frames_v[-1]
            else:
                prev_s = (st_i - 1) % m_s
                next_s = st_i % m_s
                center = chain_segs[next_s][1]
                rad = 0.5 * (chain_segs[prev_s][3] + chain_segs[next_s][3])
                # Mitered average tangent frame at corner
                t_avg = t_list[prev_s] + t_list[next_s]
                tn = float(np.linalg.norm(t_avg))
                if tn < 1.0e-8:
                    u_ax, v_ax = frames_u[next_s], frames_v[next_s]
                else:
                    t_avg /= tn
                    u_tmp = frames_u[prev_s] - float(np.dot(frames_u[prev_s], t_avg)) * t_avg
                    un = float(np.linalg.norm(u_tmp))
                    if un < 1.0e-8:
                        u_ax, v_ax = _orthonormal_frame(t_avg)
                    else:
                        u_ax = u_tmp / un
                        v_ax = np.cross(t_avg, u_ax)
            r_poly = rad * rad_scale
            ring_pts = (
                center[None, :]
                + (r_poly * cos_p)[:, None] * u_ax[None, :]
                + (r_poly * sin_p)[:, None] * v_ax[None, :]
            )
            all_verts.append(ring_pts)
            ring_count += 1

        # Record flat metallic end caps for ungrounded open chain tips
        if end_caps and not is_closed:
            c_start = chain_segs[0][1]
            c_end = chain_segs[-1][2]
            if not (grounded and abs(float(c_start[2])) <= 1.0e-7):
                cap_specs.append((first_ring, c_start, True))
            if not (grounded and abs(float(c_end[2])) <= 1.0e-7):
                cap_specs.append((first_ring + m_s, c_end, False))

        # Connect rings with triangles
        for idx_s, (g_seg, _ps, _pe, _r, sgn) in enumerate(chain_segs):
            r0 = first_ring + idx_s
            r1 = first_ring + ((idx_s + 1) % n_stations)
            seg_rings[g_seg] = (r0, r1, sgn)
            base0 = r0 * n_phi
            base1 = r1 * n_phi
            for k_p in range(n_phi):
                kn = (k_p + 1) % n_phi
                v00 = base0 + k_p
                v10 = base0 + kn
                v01 = base1 + k_p
                v11 = base1 + kn
                all_tris.append((v00, v10, v11))
                all_tris.append((v00, v11, v01))

    tube_verts = np.vstack(all_verts).astype(np.float64)
    n_tube_verts = int(tube_verts.shape[0])
    if cap_specs:
        cap_centers = np.vstack([c[1] for c in cap_specs]).astype(np.float64)
        for ci, (r_id, _ctr, is_start) in enumerate(cap_specs):
            c_idx = n_tube_verts + ci
            base = r_id * n_phi
            for k_p in range(n_phi):
                kn = (k_p + 1) % n_phi
                if is_start:
                    all_tris.append((c_idx, base + kn, base + k_p))
                else:
                    all_tris.append((c_idx, base + k_p, base + kn))
        verts = np.vstack([tube_verts, cap_centers])
    else:
        verts = tube_verts
    tris = np.array(all_tris, dtype=np.int64)
    edges = build_rwg_basis(verts, tris, grounded_z0=grounded)
    if len(edges) > max_edges:
        raise ModelGuardError(
            f"rwg_surface: 3D mesh produced {len(edges)} RWG edges "
            f"(> {max_edges} interactive dense limit) — reduce wire segments "
            "or use 'galerkin_pws'"
        )

    # Index circumferential tube ring edges strictly among tube ring vertices
    ring_edges: dict[int, list[int]] = {}
    for e_idx, e in enumerate(edges):
        if e.u >= n_tube_verts or e.v >= n_tube_verts:
            continue
        ru = e.u // n_phi
        rv = e.v // n_phi
        if ru == rv:
            ring_edges.setdefault(ru, []).append(e_idx)

    # For each global segment s, orient its start/end ring edges along +model.tangents[s]
    cents_t = (verts[tris[:, 0]] + verts[tris[:, 1]] + verts[tris[:, 2]]) / 3.0

    def _orient_ring_edges(ring_id: int, seg_idx: int) -> list[tuple[int, float]]:
        tan = model.tangents[seg_idx]
        out: list[tuple[int, float]] = []
        for e_idx in ring_edges.get(ring_id, []):
            e = edges[e_idx]
            # RWG positive current flows from t_plus across edge into t_minus
            emid = 0.5 * (verts[e.u] + verts[e.v])
            if e.t_minus >= 0:
                flow_dir = cents_t[e.t_minus] - cents_t[e.t_plus]
            else:
                flow_dir = emid - cents_t[e.t_plus]
            sgn = 1.0 if float(np.dot(flow_dir, tan)) >= 0.0 else -1.0
            out.append((e_idx, sgn))
        return out

    seg_edge_groups: list[list[tuple[int, float]]] = [[] for _ in range(n_seg)]
    for s in range(n_seg):
        r0, r1, _sgn = seg_rings[s]
        g0 = _orient_ring_edges(r0, s)
        g1 = _orient_ring_edges(r1, s)
        # Average of start and end ring currents (or single ring if one end is open)
        if g0 and g1:
            seg_edge_groups[s] = [(ei, 0.5 * sg) for ei, sg in g0] + [
                (ei, 0.5 * sg) for ei, sg in g1
            ]
        elif g0:
            seg_edge_groups[s] = [(ei, 0.5 * sg) for ei, sg in g0]
        elif g1:
            seg_edge_groups[s] = [(ei, 0.5 * sg) for ei, sg in g1]

    # Feed port edge rings: apply voltage equally across the feed segment's
    # active cross-section rings (if both rings are interior, split 0.5 V on each
    # to mirror the finite-gap segment excitation; if grounded B0, 1.0 V on base ring!)
    feed_edge_groups: list[list[tuple[int, float]]] = []
    for feed in model.feeds:
        r0, r1, _ = seg_rings[feed.segment]
        g0 = _orient_ring_edges(r0, feed.segment)
        g1 = _orient_ring_edges(r1, feed.segment)
        if g0 and g1:
            # Grounded monopole feed on B0: check if either ring lies on z = 0
            z0_a = float(np.mean(np.abs(verts[r0 * n_phi : (r0 + 1) * n_phi, 2])))
            z0_b = float(np.mean(np.abs(verts[r1 * n_phi : (r1 + 1) * n_phi, 2])))
            if grounded and z0_a <= 1.0e-7:
                feed_edge_groups.append(g0)
            elif grounded and z0_b <= 1.0e-7:
                feed_edge_groups.append(g1)
            else:
                feed_edge_groups.append(
                    [(ei, 0.5 * sg) for ei, sg in g0]
                    + [(ei, 0.5 * sg) for ei, sg in g1]
                )
        elif g0:
            feed_edge_groups.append(g0)
        elif g1:
            feed_edge_groups.append(g1)
        else:
            raise ModelGuardError(
                f"rwg_surface: feed segment {feed.segment} has no active cross-section ring"
            )

    return verts, tris, edges, seg_edge_groups, feed_edge_groups


__all__ = [
    "DEFAULT_MAX_RWG_EDGES",
    "DEFAULT_MAX_SURFACE_RWG_EDGES",
    "FORMULATION_RWG_ID",
    "HARD_MAX_SURFACE_RWG_EDGES",
    "MIN_SURFACE_RWG_EDGES",
    "RwgEdge",
    "assemble_rwg_impedance",
    "build_rwg_basis",
    "detect_system_ram_gb",
    "estimate_rwg_dense_ram_gb",
    "extrude_wire_model_to_rwg",
    "get_max_surface_rwg_edges",
    "recommended_max_surface_rwg_edges",
    "rwg_far_field",
    "rwg_port_impedance",
    "rwg_triangle_currents",
    "set_max_surface_rwg_edges",
    "solve_rwg_surface_problem",
    "wilton_1_over_r_triangle",
]
