"""Single-level H-matrix / ACA operator for 3D Surface RWG MoM (``AFB-EFIE-RWG-3D-1.0``).

Evaluates near edge-block interactions exactly and compresses admissible far
surface blocks via weak Adaptive Cross Approximation (:func:`aca_lowrank`)
using the zero-allocation Rust sub-block kernel (:func:`rust_rwg_eval_block`),
with a pure-Python touched-triangle fallback when Rust is disabled.

This decouples large-``M`` 3D surface solves (e.g. multi-thousand-edge AESA
panels and imported CAD meshes) from the ``O(M^2)`` dense RAM ceiling while
sharing the same partition / ACA infrastructure as :class:`PwsHierarchicalOperator`.
"""
from __future__ import annotations

import math

import numpy as np

from ...constants import C0, EPS0, MU0
from ...core.native_rust import rust_rwg_eval_block
from ...core.parallel import parallel_map
from ...formulation.conductor import surface_sheet_impedance
from ...formulation.rwg import _BARY7, _W7, RwgEdge, _triangle_pair_moments
from .aca import AcaFactors, aca_lowrank
from .partition import Block, admissible

__all__ = ["RwgHierarchicalOperator", "spatial_rwg_edge_blocks"]

_IMAGE_FLIP = np.array([1.0, 1.0, -1.0], dtype=np.float64)


def spatial_rwg_edge_blocks(
    verts: np.ndarray,
    edges: list[RwgEdge],
    block_size: int = 128,
) -> list[Block]:
    """Balanced median-split spatial partition of 3D RWG edge basis indices."""
    if block_size < 2:
        raise ValueError(f"block_size must be >= 2, got {block_size}")
    m = len(edges)
    if m == 0:
        return []

    v = np.asarray(verts, dtype=np.float64)
    mids = np.empty((m, 3), dtype=np.float64)
    e_lo = np.empty((m, 3), dtype=np.float64)
    e_hi = np.empty((m, 3), dtype=np.float64)
    for i, e in enumerate(edges):
        vu = v[e.u]
        vv = v[e.v]
        vop = v[e.opp_plus]
        mids[i] = 0.5 * (vu + vv)
        lo = np.minimum(np.minimum(vu, vv), vop)
        hi = np.maximum(np.maximum(vu, vv), vop)
        if e.t_minus >= 0:
            vom = v[e.opp_minus]
            lo = np.minimum(lo, vom)
            hi = np.maximum(hi, vom)
        e_lo[i] = lo
        e_hi[i] = hi

    out: list[Block] = []
    stack = [np.arange(m, dtype=np.intp)]
    while stack:
        idx = stack.pop()
        if idx.size <= block_size:
            out.append(
                Block(
                    idx=np.sort(idx),
                    lo=e_lo[idx].min(axis=0),
                    hi=e_hi[idx].max(axis=0),
                )
            )
            continue
        pts = mids[idx]
        span = pts.max(axis=0) - pts.min(axis=0)
        axis = int(np.argmax(span))
        order = np.argsort(pts[:, axis], kind="stable")
        mid = idx.size // 2
        stack.append(np.sort(idx[order[:mid]]))
        stack.append(np.sort(idx[order[mid:]]))
    return out


def _tri_subset_geom(
    verts: np.ndarray,
    tris: np.ndarray,
    tri_ids: np.ndarray,
    *,
    z_flip: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    t_sub = tris[tri_ids]
    v0 = verts[t_sub[:, 0]].copy()
    v1 = verts[t_sub[:, 1]].copy()
    v2 = verts[t_sub[:, 2]].copy()
    if z_flip < 0.0:
        v0[:, 2] *= -1.0
        v1[:, 2] *= -1.0
        v2[:, 2] *= -1.0
    e0 = v1 - v0
    e1 = v2 - v1
    e2 = v0 - v2
    areas = 0.5 * np.linalg.norm(np.cross(e0, v2 - v0), axis=-1)
    cents = (v0 + v1 + v2) / 3.0
    diam = np.maximum.reduce(
        [
            np.linalg.norm(e0, axis=-1),
            np.linalg.norm(e1, axis=-1),
            np.linalg.norm(e2, axis=-1),
        ]
    )
    return v0, v1, v2, areas, cents, diam


class RwgHierarchicalOperator:
    """Block-partitioned 3D RWG operator: near blocks exact, far blocks ACA."""

    def __init__(
        self,
        verts: np.ndarray,
        tris: np.ndarray,
        edges: list[RwgEdge],
        freq_hz: float,
        *,
        ground_mode: str = "free",
        sigma_s_per_m: float | None = None,
        block_size: int = 128,
        eta: float = 2.0,
        tol: float = 1.0e-5,
        max_rank: int = 64,
    ) -> None:
        self.verts = np.ascontiguousarray(verts, dtype=np.float64)
        self.tris = np.ascontiguousarray(tris, dtype=np.int64)
        self.edges = list(edges)
        self.freq_hz = float(freq_hz)
        self.k = 2.0 * math.pi * self.freq_hz / C0
        self.omega = 2.0 * math.pi * self.freq_hz
        self.c_v = 1j * self.omega * MU0 / 4.0
        self.c_s = 1.0 / (1j * self.omega * EPS0)
        self.has_image = ground_mode in ("perfect", "real")
        self.z_s = (
            surface_sheet_impedance(self.omega, sigma_s_per_m)
            if (sigma_s_per_m is not None and sigma_s_per_m > 0.0)
            else 0.0j
        )
        self.block_size = int(block_size)
        self.eta = float(eta)
        self.tol = float(tol)
        self.max_rank = int(max_rank)
        m = len(self.edges)
        self.shape = (m, m)

        self._tp = np.array([e.t_plus for e in self.edges], dtype=np.int64)
        self._tm = np.array([e.t_minus for e in self.edges], dtype=np.int64)
        self._op = np.array([e.opp_plus for e in self.edges], dtype=np.int64)
        self._om = np.array([e.opp_minus for e in self.edges], dtype=np.int64)
        self._el = np.array([e.length for e in self.edges], dtype=np.float64)

        self.blocks = spatial_rwg_edge_blocks(self.verts, self.edges, self.block_size)
        self._near: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self._far: list[tuple[np.ndarray, np.ndarray, AcaFactors]] = []
        self.matvecs = 0
        self.build_entry_evals = 0

        pairs = [
            (bi, bj)
            for bi in range(len(self.blocks))
            for bj in range(len(self.blocks))
        ]

        def _build_pair(
            _idx: int, pair: tuple[int, int]
        ) -> tuple[bool, np.ndarray, np.ndarray, AcaFactors | np.ndarray, int]:
            bi, bj = pair
            b_a = self.blocks[bi]
            b_b = self.blocks[bj]
            pa = b_a.idx
            pb = b_b.idx
            if admissible(b_a, b_b, self.eta):
                def entry_row(i: int) -> np.ndarray:
                    return self.eval_block(pa[i : i + 1], pb)[0]

                def entry_col(j: int) -> np.ndarray:
                    return self.eval_block(pa, pb[j : j + 1])[:, 0]

                fac = aca_lowrank(
                    entry_row,
                    entry_col,
                    pa.size,
                    pb.size,
                    tol=self.tol,
                    max_rank=self.max_rank,
                )
                return True, pa, pb, fac, fac.entry_evals

            blk = self.eval_block(pa, pb)
            return False, pa, pb, blk, int(pa.size * pb.size)

        for is_far, pa, pb, payload, evals in parallel_map(
            pairs, _build_pair, min_items=4
        ):
            if is_far:
                self._far.append((pa, pb, payload))  # type: ignore[arg-type]
            else:
                self._near.append((pa, pb, payload))  # type: ignore[arg-type]
            self.build_entry_evals += evals

    def eval_block(self, row_edges: np.ndarray, col_edges: np.ndarray) -> np.ndarray:
        """Evaluate an exact ``(len(row_edges), len(col_edges))`` RWG sub-block."""
        rows = np.asarray(row_edges, dtype=np.int64).ravel()
        cols = np.asarray(col_edges, dtype=np.int64).ravel()
        nr = int(rows.size)
        nc = int(cols.size)
        if nr == 0 or nc == 0:
            return np.zeros((nr, nc), dtype=np.complex128)

        blk_rust = rust_rwg_eval_block(
            self.verts,
            self.tris,
            self._tp,
            self._tm,
            self._op,
            self._om,
            self._el,
            rows,
            cols,
            self.k,
            self.c_v,
            self.c_s,
            has_image=self.has_image,
            z_s=self.z_s,
        )
        if blk_rust is not None:
            return blk_rust

        return self._eval_block_python(rows, cols)

    def _eval_block_python(self, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        """Pure-Python touched-triangle fallback matching ``rust_rwg_eval_block``."""
        fwd = self._eval_block_python_raw(rows, cols)
        rev = self._eval_block_python_raw(cols, rows)
        return 0.5 * (fwd + rev.T)

    def _eval_block_python_raw(self, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        nr = int(rows.size)
        nc = int(cols.size)
        tp_r, tm_r = self._tp[rows], self._tm[rows]
        tp_c, tm_c = self._tp[cols], self._tm[cols]

        obs_tris = np.unique(np.concatenate([tp_r, tm_r[tm_r >= 0]]))
        src_tris = np.unique(np.concatenate([tp_c, tm_c[tm_c >= 0]]))

        v0_o, v1_o, v2_o, a_o, c_o, d_o = _tri_subset_geom(
            self.verts, self.tris, obs_tris, z_flip=1.0
        )
        v0_s, v1_s, v2_s, a_s, c_s, d_s = _tri_subset_geom(
            self.verts, self.tris, src_tris, z_flip=1.0
        )

        s0, sm, sn, dd = _triangle_pair_moments(
            v0_o, v1_o, v2_o, a_o, c_o, d_o,
            v0_s, v1_s, v2_s, a_s, c_s, d_s,
            self.k,
        )

        obs_pos = {int(t): idx for idx, t in enumerate(obs_tris)}
        src_pos = {int(t): idx for idx, t in enumerate(src_tris)}

        out = np.zeros((nr, nc), dtype=np.complex128)

        def _scatter(
            s0_m: np.ndarray,
            sm_m: np.ndarray,
            sn_m: np.ndarray,
            dd_m: np.ndarray,
            cv: complex,
            cs: complex,
            *,
            img_src: bool = False,
        ) -> None:
            for r_i, er in enumerate(rows):
                ea = self.edges[int(er)]
                ia_p = obs_pos[ea.t_plus]
                halves_a = [(ia_p, +ea.length / a_o[ia_p], self.verts[ea.opp_plus])]
                if ea.t_minus >= 0:
                    ia_m = obs_pos[ea.t_minus]
                    halves_a.append(
                        (ia_m, -ea.length / a_o[ia_m], self.verts[ea.opp_minus])
                    )
                for c_i, ec in enumerate(cols):
                    eb = self.edges[int(ec)]
                    ib_p = src_pos[eb.t_plus]
                    rb_p = self.verts[eb.opp_plus]
                    if img_src:
                        rb_p = rb_p * _IMAGE_FLIP
                    halves_b = [(ib_p, +eb.length / a_s[ib_p], rb_p)]
                    if eb.t_minus >= 0:
                        ib_m = src_pos[eb.t_minus]
                        rb_m = self.verts[eb.opp_minus]
                        if img_src:
                            rb_m = rb_m * _IMAGE_FLIP
                        halves_b.append((ib_m, -eb.length / a_s[ib_m], rb_m))

                    acc = 0.0j
                    for ia, sca, ra in halves_a:
                        for ib, scb, rb in halves_b:
                            s0_v = s0_m[ia, ib]
                            vec_v = (
                                dd_m[ia, ib]
                                - float(np.dot(ra, sn_m[ia, ib].real))
                                - 1j * float(np.dot(ra, sn_m[ia, ib].imag))
                                - float(np.dot(rb, sm_m[ia, ib].real))
                                - 1j * float(np.dot(rb, sm_m[ia, ib].imag))
                                + float(np.dot(ra, rb)) * s0_v
                            )
                            acc += (sca * scb) * (cv * vec_v + cs * s0_v)
                    out[r_i, c_i] += acc

        _scatter(s0, sm, sn, dd, self.c_v, self.c_s, img_src=False)

        if self.has_image:
            v0_i, v1_i, v2_i, a_i, c_i, d_i = _tri_subset_geom(
                self.verts, self.tris, src_tris, z_flip=-1.0
            )
            s0_i, sm_i, sn_i, dd_i = _triangle_pair_moments(
                v0_o, v1_o, v2_o, a_o, c_o, d_o,
                v0_i, v1_i, v2_i, a_i, c_i, d_i,
                self.k,
            )
            _scatter(s0_i, sm_i, sn_i, dd_i, -self.c_v, -self.c_s, img_src=True)

        if self.z_s != 0.0:
            for r_i, er in enumerate(rows):
                ea = self.edges[int(er)]
                ha = [
                    (
                        ea.t_plus,
                        +0.5 * ea.length / a_o[obs_pos[ea.t_plus]],
                        self.verts[ea.opp_plus],
                    )
                ]
                if ea.t_minus >= 0:
                    ha.append(
                        (
                            ea.t_minus,
                            -0.5 * ea.length / a_o[obs_pos[ea.t_minus]],
                            self.verts[ea.opp_minus],
                        )
                    )
                for c_i, ec in enumerate(cols):
                    eb = self.edges[int(ec)]
                    hb = [
                        (
                            eb.t_plus,
                            +0.5 * eb.length / a_s[src_pos[eb.t_plus]],
                            self.verts[eb.opp_plus],
                        )
                    ]
                    if eb.t_minus >= 0:
                        hb.append(
                            (
                                eb.t_minus,
                                -0.5 * eb.length / a_s[src_pos[eb.t_minus]],
                                self.verts[eb.opp_minus],
                            )
                        )
                    for ta, cp, rp in ha:
                        for tb, cq, rq in hb:
                            if ta == tb:
                                t_idx = obs_pos[ta]
                                qpts = (
                                    _BARY7[:, 0:1] * v0_o[t_idx][None, :]
                                    + _BARY7[:, 1:2] * v1_o[t_idx][None, :]
                                    + _BARY7[:, 2:3] * v2_o[t_idx][None, :]
                                )
                                fp = cp * (qpts - rp[None, :])
                                fq = cq * (qpts - rq[None, :])
                                dv = float(a_o[t_idx]) * float(
                                    np.sum(_W7 * np.sum(fp * fq, axis=-1))
                                )
                                out[r_i, c_i] += self.z_s * dv
        return out

    def matvec(self, v: np.ndarray) -> np.ndarray:
        """Apply the 3D RWG H-matrix operator to edge-current vector ``v``."""
        m = self.shape[0]
        vec = np.asarray(v, dtype=np.complex128)
        if vec.shape != (m,):
            raise ValueError(f"expected vector of shape ({m},), got {vec.shape}")
        self.matvecs += 1
        out = np.zeros(m, dtype=np.complex128)
        for p, q, blk in self._near:
            out[p] += blk @ vec[q]
        for p, q, fac in self._far:
            if fac.rank:
                out[p] += fac.u @ (fac.w @ vec[q])
        return out

    def stats(self) -> dict:
        ranks = [f.rank for _, _, f in self._far]
        mem_near = sum(int(blk.nbytes) for _, _, blk in self._near)
        mem_far = sum(f.memory_bytes for _, _, f in self._far)
        m = self.shape[0]
        dense = 16 * m * m
        stop_tol = sum(1 for _, _, f in self._far if f.stop_reason == "tol")
        stop_cap = sum(1 for _, _, f in self._far if f.stop_reason == "max_rank")
        stop_zero = sum(1 for _, _, f in self._far if f.stop_reason == "zero")
        ratios = [
            f.stop_ratio for _, _, f in self._far if f.stop_ratio is not None
        ]
        return {
            "n_blocks": len(self.blocks),
            "n_near": len(self._near),
            "n_far": len(self._far),
            "rank_min": min(ranks) if ranks else 0,
            "rank_max": max(ranks) if ranks else 0,
            "rank_mean": (sum(ranks) / len(ranks)) if ranks else 0.0,
            "stop_by_tol": stop_tol,
            "stop_by_max_rank": stop_cap,
            "stop_by_zero": stop_zero,
            "stop_ratio_max": max(ratios) if ratios else 0.0,
            "memory_bytes": mem_near + mem_far,
            "dense_bytes": dense,
            "compression_ratio": (
                (dense / (mem_near + mem_far)) if (mem_near + mem_far) else 1.0
            ),
        }
