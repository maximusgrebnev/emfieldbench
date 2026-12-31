"""Multi-level H-matrix / ACA operator for 3D Surface RWG MoM (``AFB-EFIE-RWG-3D-1.0``).

Builds a balanced spatial binary cluster tree and a symmetric block-cluster
tree (exploiting complex reciprocity ``Z = Z^T``) where near leaf blocks are
evaluated exactly and admissible multi-level far blocks are compressed via
Adaptive Cross Approximation (ACA), with adaptive subdivision on rank
saturation.

When the native Rust ABI v3 shared library (``emfieldbench_native``) is
available, the entire cluster tree, ACA compression, diagonal leaf LU
preconditioner (Block-Jacobi / Block-SGS), and multi-threaded matvec run
natively in Rust with zero Python per-row/col ``ctypes`` overhead. When Rust
is disabled (``EMFB_NATIVE_RUST=0``), a pure-Python multi-level fallback
executes the exact same hierarchical block-cluster structure.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.linalg import lu_factor, lu_solve
from scipy.spatial import cKDTree

from ...constants import C0, EPS0, MU0
from ...core.native_rust import (
    RustHmatMemoryCapError,
    RustRwgHmat,
    rust_rwg_eval_block,
    rust_rwg_hmat_create,
)
from ...core.parallel import parallel_for_ranges, parallel_map
from ...formulation.conductor import surface_sheet_impedance
from ...formulation.rwg import (
    _BARY7,
    _NEAR_DIAM_FACTOR,
    _W7,
    RwgEdge,
    _triangle_pair_moments,
    wilton_1_over_r_triangle,
)
from ...model.errors import ModelGuardError
from .aca import AcaFactors
from .partition import Block, admissible

__all__ = [
    "ClusterNode",
    "NearIluPreconditioner",
    "RwgHierarchicalOperator",
    "build_rwg_cluster_tree",
    "spatial_rwg_edge_blocks",
]


@dataclass
class NearIluPreconditioner:
    """Symmetrically equilibrated sparse near-block ILU preconditioner.

    Applies ``M^-1 v = D^{-1/2} (U^-1 L^-1 (D^{-1/2} v))`` where
    ``D = diag(|Z_ii|)``. Symmetric diagonal equilibration eliminates the
    10x-100x self-impedance scale disparity between fine feed/probe triangles
    and coarse ground/patch triangles in 3D RWG EFIE, preventing SuperLU
    threshold-dropping pivot blowup (``||U^-1|| ~ 10^12``) while also cutting
    ILU fill-in and factorization time.
    """

    ilu: Any
    inv_sqrt_diag: np.ndarray
    drop_tol: float
    fill_factor: int
    diag_shift: float = 0.0
    stability_err: float = 0.0
    attempt: int = 1

    @property
    def L(self):  # noqa: N802 — SuperLU compatibility
        return self.ilu.L

    @property
    def U(self):  # noqa: N802 — SuperLU compatibility
        return self.ilu.U

    @property
    def nnz(self) -> int:
        return int(self.ilu.L.nnz + self.ilu.U.nnz)

    def solve(self, v: np.ndarray) -> np.ndarray:
        s = self.inv_sqrt_diag
        return s * self.ilu.solve(s * np.asarray(v, dtype=np.complex128))

_IMAGE_FLIP = np.array([1.0, 1.0, -1.0], dtype=np.float64)
_MAX_CLUSTER_KR = 6.0 * math.pi


@dataclass
class ClusterNode:
    """One node in a balanced binary spatial cluster tree over RWG edges."""

    node_id: int
    idx: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    left: ClusterNode | None = None
    right: ClusterNode | None = None
    leaf_id: int | None = None
    depth: int = 0

    @property
    def center(self) -> np.ndarray:
        return 0.5 * (self.lo + self.hi)

    @property
    def radius(self) -> float:
        return float(np.linalg.norm(self.hi - self.lo) / 2.0)

    @property
    def is_leaf(self) -> bool:
        return self.left is None and self.right is None

    def as_block(self) -> Block:
        return Block(idx=self.idx, lo=self.lo, hi=self.hi)


def _edge_mids_and_boxes(
    verts: np.ndarray,
    edges: list[RwgEdge],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    m = len(edges)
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
    return mids, e_lo, e_hi


def build_rwg_cluster_tree(
    verts: np.ndarray,
    edges: list[RwgEdge],
    block_size: int = 128,
) -> tuple[ClusterNode | None, list[ClusterNode], int, int]:
    """Build a multi-level balanced median-split cluster tree over 3D RWG edges.

    Returns ``(root, leaves, n_nodes, max_depth)``.
    """
    if block_size < 2:
        raise ValueError(f"block_size must be >= 2, got {block_size}")
    m = len(edges)
    if m == 0:
        return None, [], 0, 0

    mids, e_lo, e_hi = _edge_mids_and_boxes(verts, edges)
    leaves: list[ClusterNode] = []
    node_count = 0
    max_depth = 0

    def _rec(idx: np.ndarray, depth: int) -> ClusterNode:
        nonlocal node_count, max_depth
        nid = node_count
        node_count += 1
        if depth > max_depth:
            max_depth = depth
        lo = e_lo[idx].min(axis=0)
        hi = e_hi[idx].max(axis=0)
        if idx.size <= block_size:
            leaf = ClusterNode(
                node_id=nid,
                idx=np.sort(idx),
                lo=lo,
                hi=hi,
                leaf_id=len(leaves),
                depth=depth,
            )
            leaves.append(leaf)
            return leaf
        pts = mids[idx]
        span = pts.max(axis=0) - pts.min(axis=0)
        axis = int(np.argmax(span))
        order = np.argsort(pts[:, axis], kind="stable")
        mid = idx.size // 2
        left = _rec(np.sort(idx[order[:mid]]), depth + 1)
        right = _rec(np.sort(idx[order[mid:]]), depth + 1)
        return ClusterNode(
            node_id=nid,
            idx=np.sort(idx),
            lo=lo,
            hi=hi,
            left=left,
            right=right,
            leaf_id=None,
            depth=depth,
        )

    root = _rec(np.arange(m, dtype=np.intp), 0)
    return root, leaves, node_count, max_depth


def spatial_rwg_edge_blocks(
    verts: np.ndarray,
    edges: list[RwgEdge],
    block_size: int = 128,
) -> list[Block]:
    """Balanced median-split spatial leaf blocks of 3D RWG edge basis indices."""
    _root, leaves, _n_nodes, _depth = build_rwg_cluster_tree(verts, edges, block_size)
    return [leaf.as_block() for leaf in leaves]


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
    """Multi-level 3D RWG H-matrix operator: near leaf blocks exact, far blocks ACA.

    Exploits complex symmetry ``Z = Z^T`` and provides built-in Block-Jacobi
    and Block-SGS preconditioners reusing the exact near blocks at zero extra
    matrix-evaluation cost.
    """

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
        max_memory_bytes: int | None = None,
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
        self.max_memory_bytes = (
            int(max_memory_bytes) if max_memory_bytes is not None else 0
        )
        m = len(self.edges)
        self.shape = (m, m)

        self._tp = np.array([e.t_plus for e in self.edges], dtype=np.int64)
        self._tm = np.array([e.t_minus for e in self.edges], dtype=np.int64)
        self._op = np.array([e.opp_plus for e in self.edges], dtype=np.int64)
        self._om = np.array([e.opp_minus for e in self.edges], dtype=np.int64)
        self._el = np.array([e.length for e in self.edges], dtype=np.float64)

        self.matvecs = 0
        self.build_entry_evals = 0
        self._rust_hmat: RustRwgHmat | None = None
        self.blocks: list[Block] = []
        self._n_tree_nodes = 0
        self._tree_depth = 0
        # Python fallback structures (populated only when Rust ABI v3 is unavailable)
        self._near: list[tuple[np.ndarray, np.ndarray, int, int, bool, np.ndarray]] = []
        self._far: list[tuple[np.ndarray, np.ndarray, bool, AcaFactors]] = []
        self._py_diag_lu: list[tuple[np.ndarray, tuple[np.ndarray, np.ndarray] | None]] = []
        self._py_near_lower: list[list[tuple[int, int, bool]]] = []
        self._py_near_upper: list[list[tuple[int, int, bool]]] = []
        self._near_ilu_cache: dict[tuple[int, float, int], Any] = {}
        self._py_geom_ready = False

        if m == 0:
            return

        # Primary fast path: Native Rust ABI v3 multi-level H-matrix + preconditioner
        try:
            rust_handle = rust_rwg_hmat_create(
                self.verts,
                self.tris,
                self._tp,
                self._tm,
                self._op,
                self._om,
                self._el,
                self.k,
                self.c_v,
                self.c_s,
                has_image=self.has_image,
                z_s=self.z_s,
                block_size=self.block_size,
                eta=self.eta,
                tol=self.tol,
                max_rank=self.max_rank,
                max_memory_bytes=self.max_memory_bytes,
            )
        except RustHmatMemoryCapError as exc:
            raise ModelGuardError(
                f"hmat (RWG 3D): estimated compressed H-Matrix memory "
                f"~{exc.estimated_bytes / 1024**3:.2f} GiB exceeds host memory "
                f"cap ({exc.cap_bytes / 1024**3:.2f} GiB) for M = {m} edges — "
                "reduce mesh density, relax tol/eta, or run on a higher-RAM host"
            ) from exc

        if rust_handle is not None:
            self._rust_hmat = rust_handle
            st = rust_handle.stats()
            self.build_entry_evals = int(st["entry_evals"])
            self._n_tree_nodes = int(st["n_tree_nodes"])
            self._tree_depth = int(st["tree_depth"])
            return

        # Pure-Python multi-level fallback (used when EMFB_NATIVE_RUST=0)
        self._build_python_multilevel()

    def _ensure_python_geom(self) -> None:
        """Precompute triangle & edge half-basis geometry once for Python fallback."""
        if self._py_geom_ready:
            return
        t = self.tris
        v0 = self.verts[t[:, 0]]
        v1 = self.verts[t[:, 1]]
        v2 = self.verts[t[:, 2]]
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
        self._tri_v0 = v0
        self._tri_v1 = v1
        self._tri_v2 = v2
        self._tri_areas = areas
        self._tri_cents = cents
        self._tri_diam = diam

        has_m = self._tm >= 0
        safe_tm = np.where(has_m, self._tm, 0)
        safe_om = np.where(has_m, self._om, 0)
        self._has_m = has_m
        self._cp = cents[self._tp]
        self._cm = cents[safe_tm]
        self._rhop = self._cp - self.verts[self._op]
        self._rhom = self._cm - self.verts[safe_om]
        self._wp = self._el
        self._wm = np.where(has_m, -self._el, 0.0)
        self._dp = diam[self._tp]
        self._dm = np.where(has_m, diam[safe_tm], 0.0)
        self._edge_max_diam = np.maximum(self._dp, self._dm)
        if self.has_image:
            self._tri_v0_i = v0 * _IMAGE_FLIP[None, :]
            self._tri_v1_i = v1 * _IMAGE_FLIP[None, :]
            self._tri_v2_i = v2 * _IMAGE_FLIP[None, :]
            self._tri_cents_i = cents * _IMAGE_FLIP[None, :]
            self._cp_i = self._cp * _IMAGE_FLIP[None, :]
            self._cm_i = self._cm * _IMAGE_FLIP[None, :]
            self._rhop_i = self._rhop * _IMAGE_FLIP[None, :]
            self._rhom_i = self._rhom * _IMAGE_FLIP[None, :]
        self._py_geom_ready = True

    @staticmethod
    def _aca_partial_frob(
        entry_row,
        entry_col,
        nr: int,
        nc: int,
        *,
        tol: float,
        max_rank: int,
    ) -> AcaFactors:
        """Partially-pivoted Frobenius-norm ACA matching Rust ``aca_compress_rwg_block``.

        Evaluates 1 residual row + 1 residual col per rank step (instead of
        re-probing 16 candidate rows at every step) and includes the strided
        unvisited-row safeguard for dual-pol / disjoint array clusters.
        """
        k_cap = min(int(max_rank), nr, nc)
        if nr == 0 or nc == 0 or k_cap == 0:
            return AcaFactors(
                np.zeros((nr, 0), dtype=np.complex128),
                np.zeros((0, nc), dtype=np.complex128),
                [],
                "zero",
                0.0,
                0,
                0,
            )

        u_mat = np.empty((nr, k_cap), dtype=np.complex128)
        w_mat = np.empty((k_cap, nc), dtype=np.complex128)
        used_rows = np.zeros(nr, dtype=bool)
        used_cols = np.zeros(nc, dtype=bool)
        pivots: list[complex] = []
        rank = 0
        evals = 0

        def _res_row(i_loc: int) -> np.ndarray:
            nonlocal evals
            row = np.array(entry_row(i_loc), dtype=np.complex128, copy=True)
            evals += nc
            if rank:
                row -= u_mat[i_loc, :rank] @ w_mat[:rank, :]
            return row

        def _res_col(j_loc: int) -> np.ndarray:
            nonlocal evals
            col = np.array(entry_col(j_loc), dtype=np.complex128, copy=True)
            evals += nr
            if rank:
                col -= u_mat[:, :rank] @ w_mat[:rank, j_loc]
            return col

        # Probe up to 4 strided rows to seed on strong non-orthogonal coupling
        n_init = min(nr, 4)
        cur_row = 0
        best_init_max = -1.0
        row_buf = np.zeros(nc, dtype=np.complex128)
        for s in range(n_init):
            cand_i = (s * nr) // n_init
            probe = _res_row(cand_i)
            mx = float(np.max(probe.real * probe.real + probe.imag * probe.imag))
            if mx > best_init_max:
                best_init_max = mx
                cur_row = cand_i
                row_buf = probe

        have_row = True
        frob_sq = 0.0
        first_pivot_abs = 0.0
        stop_reason = "tol"
        stop_ratio = 0.0
        stride_step = max(nr // 3, 1)
        stride_cursor = stride_step % nr

        def _next_unvisited_strided() -> int | None:
            nonlocal stride_cursor
            for step in range(nr):
                idx = (stride_cursor + step) % nr
                if not used_rows[idx]:
                    stride_cursor = (idx + stride_step) % nr
                    return idx
            return None

        while True:
            if not have_row:
                row_buf = _res_row(cur_row)
            have_row = False

            row_abs2 = row_buf.real * row_buf.real + row_buf.imag * row_buf.imag
            row_abs2 = np.where(used_cols, -1.0, row_abs2)
            best_j = int(np.argmax(row_abs2))
            best_j_abs2 = float(row_abs2[best_j])

            if best_j_abs2 <= 1.0e-300:
                used_rows[cur_row] = True
                next_i = _next_unvisited_strided()
                if next_i is not None:
                    probe = _res_row(next_i)
                    p_abs2 = probe.real * probe.real + probe.imag * probe.imag
                    p_abs2 = np.where(used_cols, -1.0, p_abs2)
                    mx2 = float(np.max(p_abs2))
                    if mx2 > 1.0e-300 and (
                        first_pivot_abs == 0.0 or math.sqrt(mx2) > tol * first_pivot_abs
                    ):
                        cur_row = next_i
                        row_buf = probe
                        have_row = True
                        continue
                stop_reason = "zero" if rank == 0 else "tol"
                break

            rho = complex(row_buf[best_j])
            rho_abs = math.sqrt(best_j_abs2)
            if rank == 0:
                first_pivot_abs = rho_abs

            if rank >= k_cap:
                stop_reason = "max_rank" if k_cap < min(nr, nc) else "tol"
                stop_ratio = (rho_abs / first_pivot_abs) if first_pivot_abs > 0.0 else 0.0
                break

            used_rows[cur_row] = True
            used_cols[best_j] = True
            col_buf = _res_col(best_j)

            s_root = math.sqrt(rho_abs)
            uk = col_buf / s_root
            wk = row_buf * (s_root / rho)
            uk_norm2 = float(np.vdot(uk, uk).real)
            wk_norm2 = float(np.vdot(wk, wk).real)
            step_norm2 = uk_norm2 * wk_norm2

            if rank:
                du = u_mat[:, :rank].conj().T @ uk
                dw = w_mat[:rank, :].conj() @ wk
                cross = float(np.sum(du * dw).real)
            else:
                cross = 0.0
            frob_sq = max(frob_sq + 2.0 * cross + step_norm2, step_norm2)
            step_ratio = math.sqrt(step_norm2 / max(frob_sq, 1.0e-300))

            u_mat[:, rank] = uk
            w_mat[rank, :] = wk
            pivots.append(rho)
            rank += 1

            if step_ratio <= tol:
                if rank < k_cap and nr > rank + 1:
                    ex_i = _next_unvisited_strided()
                    if ex_i is not None:
                        probe = _res_row(ex_i)
                        ex_norm2 = float(np.vdot(probe, probe).real)
                        if math.sqrt(ex_norm2 * nr) > 5.0 * tol * math.sqrt(frob_sq):
                            cur_row = ex_i
                            row_buf = probe
                            have_row = True
                            continue
                stop_reason = "tol"
                stop_ratio = step_ratio
                break

            col_abs2 = col_buf.real * col_buf.real + col_buf.imag * col_buf.imag
            col_abs2 = np.where(used_rows, -1.0, col_abs2)
            next_row = int(np.argmax(col_abs2))
            if float(col_abs2[next_row]) < 0.0:
                stop_reason = "tol"
                stop_ratio = step_ratio
                break
            cur_row = next_row

        return AcaFactors(
            u_mat[:, :rank].copy(),
            w_mat[:rank, :].copy(),
            pivots,
            stop_reason,
            stop_ratio,
            evals,
            rank,
        )

    def _build_python_delta_z_near(self) -> sp.csr_matrix:
        """One-pass sparse exact near-singular correction ``ΔZ_near = Z_exact - Z_1pt``.

        Computes Wilton 1/R + smooth-kernel 7-pt quadrature ONCE over all unique
        near-singular triangle pairs (``r_c < _NEAR_DIAM_FACTOR * max(d_i, d_j)``),
        plus optional PEC image near pairs and triangle-overlap sheet loss ``z_s``,
        eliminating 10x-50x redundant Wilton recomputation across overlapping
        H-matrix blocks while preserving bit-for-bit FP64 EFIE accuracy.
        """
        self._ensure_python_geom()
        m = self.shape[0]
        n_t = int(self.tris.shape[0])
        if m == 0 or n_t == 0:
            return sp.csr_matrix((m, m), dtype=np.complex128)

        inv4pi = 1.0 / (4.0 * math.pi)
        k = self.k
        v0, v1, v2 = self._tri_v0, self._tri_v1, self._tri_v2
        areas = self._tri_areas
        cents = self._tri_cents
        diam = self._tri_diam
        max_d = float(diam.max())

        qpts = (
            _BARY7[None, :, 0:1] * v0[:, None, :]
            + _BARY7[None, :, 1:2] * v1[:, None, :]
            + _BARY7[None, :, 2:3] * v2[:, None, :]
        )

        # Build dynamic triangle -> incident RWG edge slots (handles T-junctions)
        tri_cnt = np.zeros(n_t, dtype=np.int32)
        for e in self.edges:
            tri_cnt[e.t_plus] += 1
            if e.t_minus >= 0:
                tri_cnt[e.t_minus] += 1
        max_slots = int(tri_cnt.max())
        tri_edges = np.full((n_t, max_slots), -1, dtype=np.int32)
        tri_sc = np.zeros((n_t, max_slots), dtype=np.float64)
        tri_ropp = np.zeros((n_t, max_slots, 3), dtype=np.float64)
        tri_cnt.fill(0)
        for ei, e in enumerate(self.edges):
            for t_id, sgn, op_v in (
                (e.t_plus, +1.0, e.opp_plus),
                (e.t_minus, -1.0, e.opp_minus),
            ):
                if t_id >= 0:
                    slot = int(tri_cnt[t_id])
                    tri_edges[t_id, slot] = ei
                    tri_sc[t_id, slot] = sgn * e.length / areas[t_id]
                    tri_ropp[t_id, slot] = self.verts[op_v]
                    tri_cnt[t_id] = slot + 1

        dz = sp.csr_matrix((m, m), dtype=np.complex128)

        def _accum_pair_set(
            ti: np.ndarray,
            tj: np.ndarray,
            dist_k: np.ndarray,
            v0_s: np.ndarray,
            v1_s: np.ndarray,
            v2_s: np.ndarray,
            qpts_s: np.ndarray,
            cents_s: np.ndarray,
            ropp_s: np.ndarray,
            cv: complex,
            cs: complex,
        ) -> None:
            nonlocal dz
            n_pairs = int(ti.size)
            if n_pairs == 0:
                return
            ds0 = np.empty(n_pairs, dtype=np.complex128)
            dsm = np.empty((n_pairs, 3), dtype=np.complex128)
            dsn = np.empty((n_pairs, 3), dtype=np.complex128)
            ddd = np.empty(n_pairs, dtype=np.complex128)

            def _chunk(c0: int, c1: int) -> None:
                a_i = ti[c0:c1]
                b_j = tj[c0:c1]
                obs = qpts[a_i]
                src = qpts_s[b_j]
                is_st, ir_st = wilton_1_over_r_triangle(
                    obs,
                    v0_s[b_j][:, None, :],
                    v1_s[b_j][:, None, :],
                    v2_s[b_j][:, None, :],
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
                aj = areas[b_j]
                is_tot = is_st + aj[:, None] * (g_sm @ _W7)
                ir_tot = ir_st + aj[:, None, None] * np.einsum(
                    "cpq,q,cqd->cpd", g_sm, _W7, src
                )
                ai = areas[a_i]
                s0_w = ai * (is_tot @ _W7)
                sm_w = ai[:, None] * np.einsum("p,cp,cpd->cd", _W7, is_tot, obs)
                sn_w = ai[:, None] * np.einsum("p,cpd->cd", _W7, ir_tot)
                dd_w = ai * np.einsum("p,cpd,cpd->c", _W7, obs, ir_tot)

                rc = dist_k[c0:c1]
                gc = np.where(
                    rc > 0.0,
                    np.exp(-1j * k * rc) * (inv4pi / np.maximum(rc, 1.0e-30)),
                    0.0,
                )
                s0_1 = (ai * aj) * gc
                co = cents[a_i]
                cs_c = cents_s[b_j]
                ds0[c0:c1] = s0_w - s0_1
                dsm[c0:c1] = sm_w - s0_1[:, None] * co
                dsn[c0:c1] = sn_w - s0_1[:, None] * cs_c
                ddd[c0:c1] = dd_w - s0_1 * np.einsum("ij,ij->i", co, cs_c)

            parallel_for_ranges(n_pairs, 4096, _chunk, min_blocks=2)

            for s_a in range(max_slots):
                ea = tri_edges[ti, s_a]
                ma = ea >= 0
                if not np.any(ma):
                    continue
                ti_a, tj_a = ti[ma], tj[ma]
                ea_a = ea[ma]
                sca_a = tri_sc[ti_a, s_a]
                ra_a = tri_ropp[ti_a, s_a]
                ds0_a, dsm_a, dsn_a, ddd_a = ds0[ma], dsm[ma], dsn[ma], ddd[ma]
                ra_sn_a = np.einsum("ij,ij->i", ra_a, dsn_a)
                for s_b in range(max_slots):
                    eb = tri_edges[tj_a, s_b]
                    mb = eb >= 0
                    if not np.any(mb):
                        continue
                    tj_b = tj_a[mb]
                    eb_b = eb[mb]
                    scb_b = tri_sc[tj_b, s_b]
                    rb_b = ropp_s[tj_b, s_b]
                    ra_b = ra_a[mb]
                    s0_b = ds0_a[mb]
                    vec_b = (
                        ddd_a[mb]
                        - ra_sn_a[mb]
                        - np.einsum("ij,ij->i", rb_b, dsm_a[mb])
                        + np.einsum("ij,ij->i", ra_b, rb_b) * s0_b
                    )
                    vals = (sca_a[mb] * scb_b) * (cv * vec_b + cs * s0_b)
                    dz = dz + sp.coo_matrix(
                        (vals, (ea_a[mb], eb_b)), shape=(m, m)
                    ).tocsr()

        # 1. Direct near-singular pairs
        tree_o = cKDTree(cents)
        r_search = _NEAR_DIAM_FACTOR * max_d
        pairs = tree_o.query_pairs(r_search, output_type="ndarray")
        ti_all = np.concatenate(
            [np.arange(n_t, dtype=np.int64), pairs[:, 0], pairs[:, 1]]
        )
        tj_all = np.concatenate(
            [np.arange(n_t, dtype=np.int64), pairs[:, 1], pairs[:, 0]]
        )
        dist = np.linalg.norm(cents[ti_all] - cents[tj_all], axis=-1)
        keep = dist < (_NEAR_DIAM_FACTOR * np.maximum(diam[ti_all], diam[tj_all]))
        _accum_pair_set(
            ti_all[keep],
            tj_all[keep],
            dist[keep],
            v0,
            v1,
            v2,
            qpts,
            cents,
            tri_ropp,
            self.c_v,
            self.c_s,
        )

        # 2. Optional PEC image near-singular pairs
        if self.has_image:
            tree_i = cKDTree(self._tri_cents_i)
            hits = tree_o.query_ball_tree(tree_i, r_search)
            ti_img_list: list[np.ndarray] = []
            tj_img_list: list[np.ndarray] = []
            for a_idx, nbrs in enumerate(hits):
                if nbrs:
                    ti_img_list.append(np.full(len(nbrs), a_idx, dtype=np.int64))
                    tj_img_list.append(np.asarray(nbrs, dtype=np.int64))
            if ti_img_list:
                ti_im = np.concatenate(ti_img_list)
                tj_im = np.concatenate(tj_img_list)
                dist_im = np.linalg.norm(
                    cents[ti_im] - self._tri_cents_i[tj_im], axis=-1
                )
                keep_im = dist_im < (
                    _NEAR_DIAM_FACTOR * np.maximum(diam[ti_im], diam[tj_im])
                )
                if np.any(keep_im):
                    qpts_i = qpts * _IMAGE_FLIP[None, None, :]
                    ropp_i = tri_ropp * _IMAGE_FLIP[None, None, :]
                    _accum_pair_set(
                        ti_im[keep_im],
                        tj_im[keep_im],
                        dist_im[keep_im],
                        self._tri_v0_i,
                        self._tri_v1_i,
                        self._tri_v2_i,
                        qpts_i,
                        self._tri_cents_i,
                        ropp_i,
                        -self.c_v,
                        -self.c_s,
                    )

        # 3. Optional conductor sheet loss z_s on overlapping triangles (ta == tb)
        if self.z_s != 0.0:
            r_ls: list[int] = []
            c_ls: list[int] = []
            v_ls: list[complex] = []
            for t_idx in range(n_t):
                cnt_t = int(tri_cnt[t_idx])
                if cnt_t == 0:
                    continue
                qt = qpts[t_idx]
                at = float(areas[t_idx])
                fps = [
                    0.5 * tri_sc[t_idx, s] * (qt - tri_ropp[t_idx, s][None, :])
                    for s in range(cnt_t)
                ]
                for sa in range(cnt_t):
                    ea_i = int(tri_edges[t_idx, sa])
                    for sb in range(cnt_t):
                        eb_i = int(tri_edges[t_idx, sb])
                        dv = at * float(np.sum(_W7 * np.sum(fps[sa] * fps[sb], axis=-1)))
                        r_ls.append(ea_i)
                        c_ls.append(eb_i)
                        v_ls.append(self.z_s * dv)
            if r_ls:
                dz = dz + sp.coo_matrix(
                    (
                        np.asarray(v_ls, dtype=np.complex128),
                        (np.asarray(r_ls, dtype=np.int32), np.asarray(c_ls, dtype=np.int32)),
                    ),
                    shape=(m, m),
                ).tocsr()

        dz = 0.5 * (dz + dz.T)
        dz.sort_indices()
        return dz

    def _eval_1pt_1d_python(
        self, single_edge: int, other_edges: np.ndarray, dz: sp.csr_matrix | None
    ) -> np.ndarray:
        """Vectorized 1-pt centroid 1xN EFIE row/col + optional sparse ``ΔZ_near``."""
        n_oth = int(other_edges.size)
        if n_oth == 0:
            return np.zeros(0, dtype=np.complex128)
        inv4pi = 1.0 / (4.0 * math.pi)
        k = self.k
        cv = self.c_v
        cs = self.c_s
        e0 = int(single_edge)
        a_halves = [(self._cp[e0], self._rhop[e0], float(self._wp[e0]))]
        if self._has_m[e0]:
            a_halves.append((self._cm[e0], self._rhom[e0], float(self._wm[e0])))

        out = np.zeros(n_oth, dtype=np.complex128)
        any_bm = bool(np.any(self._has_m[other_edges]))

        def _accum(
            cp_b: np.ndarray,
            rhop_b: np.ndarray,
            wp_b: np.ndarray,
            cm_b: np.ndarray,
            rhom_b: np.ndarray,
            wm_b: np.ndarray,
            c_v_eff: complex,
            c_s_eff: complex,
        ) -> None:
            b_halves = [(cp_b, rhop_b, wp_b)]
            if any_bm:
                b_halves.append((cm_b, rhom_b, wm_b))
            for ca, ra, wa in a_halves:
                for cb, rb, wb in b_halves:
                    diff = cb - ca[None, :]
                    r = np.sqrt(np.einsum("ij,ij->i", diff, diff))
                    g = np.where(
                        r > 0.0,
                        np.exp(-1j * k * r) * (inv4pi / np.maximum(r, 1.0e-30)),
                        0.0,
                    )
                    dots = rb @ ra
                    out[...] += (wa * wb) * g * (c_v_eff * dots + c_s_eff)

        _accum(
            self._cp[other_edges],
            self._rhop[other_edges],
            self._wp[other_edges],
            self._cm[other_edges],
            self._rhom[other_edges],
            self._wm[other_edges],
            cv,
            cs,
        )
        if self.has_image:
            _accum(
                self._cp_i[other_edges],
                self._rhop_i[other_edges],
                self._wp[other_edges],
                self._cm_i[other_edges],
                self._rhom_i[other_edges],
                self._wm[other_edges],
                -cv,
                -cs,
            )
        if dz is not None:
            r0, r1 = int(dz.indptr[e0]), int(dz.indptr[e0 + 1])
            if r1 > r0:
                c_row = dz.indices[r0:r1]
                v_row = dz.data[r0:r1]
                pos = np.searchsorted(c_row, other_edges)
                safe_pos = np.minimum(pos, c_row.size - 1)
                hit = (pos < c_row.size) & (c_row[safe_pos] == other_edges)
                if bool(np.any(hit)):
                    out[hit] += v_row[pos[hit]]
        return out

    def _eval_1pt_block_python(
        self, rows: np.ndarray, cols: np.ndarray, dz: sp.csr_matrix | None
    ) -> np.ndarray:
        """Vectorized 1-pt centroid MxN EFIE block + optional sparse ``ΔZ_near``."""
        nr, nc = int(rows.size), int(cols.size)
        inv4pi = 1.0 / (4.0 * math.pi)
        k = self.k
        cv = self.c_v
        cs = self.c_s
        out = np.zeros((nr, nc), dtype=np.complex128)
        a_halves = [(self._cp[rows], self._rhop[rows], self._wp[rows])]
        if bool(np.any(self._has_m[rows])):
            a_halves.append((self._cm[rows], self._rhom[rows], self._wm[rows]))
        any_bm = bool(np.any(self._has_m[cols]))

        def _accum(
            cp_b: np.ndarray,
            rhop_b: np.ndarray,
            wp_b: np.ndarray,
            cm_b: np.ndarray,
            rhom_b: np.ndarray,
            wm_b: np.ndarray,
            c_v_eff: complex,
            c_s_eff: complex,
        ) -> None:
            b_halves = [(cp_b, rhop_b, wp_b)]
            if any_bm:
                b_halves.append((cm_b, rhom_b, wm_b))
            for ca, ra, wa in a_halves:
                for cb, rb, wb in b_halves:
                    diff = ca[:, None, :] - cb[None, :, :]
                    r = np.sqrt(np.einsum("ijk,ijk->ij", diff, diff))
                    g = np.where(
                        r > 0.0,
                        np.exp(-1j * k * r) * (inv4pi / np.maximum(r, 1.0e-30)),
                        0.0,
                    )
                    dots = ra @ rb.T
                    out[...] += (wa[:, None] * wb[None, :]) * g * (
                        c_v_eff * dots + c_s_eff
                    )

        _accum(
            self._cp[cols],
            self._rhop[cols],
            self._wp[cols],
            self._cm[cols],
            self._rhom[cols],
            self._wm[cols],
            cv,
            cs,
        )
        if self.has_image:
            _accum(
                self._cp_i[cols],
                self._rhop_i[cols],
                self._wp[cols],
                self._cm_i[cols],
                self._rhom_i[cols],
                self._wm[cols],
                -cv,
                -cs,
            )
        if dz is not None:
            indptr = dz.indptr
            indices = dz.indices
            data = dz.data
            for ri, gi in enumerate(rows):
                r0 = int(indptr[int(gi)])
                r1 = int(indptr[int(gi) + 1])
                if r1 > r0:
                    c_row = indices[r0:r1]
                    pos = np.searchsorted(c_row, cols)
                    safe_pos = np.minimum(pos, c_row.size - 1)
                    hit = (pos < c_row.size) & (c_row[safe_pos] == cols)
                    if bool(np.any(hit)):
                        out[ri, hit] += data[r0 + pos[hit]]
        return out

    def _build_python_multilevel(self) -> None:
        self._ensure_python_geom()
        root, leaves, n_nodes, max_depth = build_rwg_cluster_tree(
            self.verts, self.edges, self.block_size
        )
        self.blocks = [leaf.as_block() for leaf in leaves]
        self._n_tree_nodes = n_nodes
        self._tree_depth = max_depth
        if root is None:
            return

        near_tasks: list[tuple[ClusterNode, ClusterNode, bool]] = []
        far_tasks: list[tuple[ClusterNode, ClusterNode, bool]] = []

        def _collect(a: ClusterNode, b: ClusterNode) -> None:
            if a is b:
                if a.is_leaf:
                    near_tasks.append((a, b, False))
                else:
                    assert a.left is not None and a.right is not None
                    _collect(a.left, a.left)
                    _collect(a.left, a.right)
                    _collect(a.right, a.right)
                return

            if admissible(a.as_block(), b.as_block(), self.eta):
                max_kr = self.k * max(a.radius, b.radius)
                if (a.is_leaf and b.is_leaf) or max_kr <= _MAX_CLUSTER_KR:
                    far_tasks.append((a, b, True))
                    return

            if a.is_leaf and b.is_leaf:
                near_tasks.append((a, b, True))
                return

            if not a.is_leaf and (b.is_leaf or a.radius >= b.radius):
                assert a.left is not None and a.right is not None
                _collect(a.left, b)
                _collect(a.right, b)
            else:
                assert b.left is not None and b.right is not None
                _collect(a, b.left)
                _collect(a, b.right)

        _collect(root, root)

        # Upfront honest memory cap check
        if self.max_memory_bytes > 0:
            est_near = sum(16 * int(a.idx.size) * int(b.idx.size) for a, b, _ in near_tasks)
            est_pre = sum(
                16 * int(a.idx.size) * int(a.idx.size)
                for a, _b, sym in near_tasks
                if not sym
            )
            est_r = min(self.max_rank, 16)
            est_far = sum(
                16 * est_r * (int(a.idx.size) + int(b.idx.size))
                for a, b, _ in far_tasks
            )
            est_total = est_near + est_far + est_pre
            if est_total > self.max_memory_bytes:
                raise ModelGuardError(
                    f"hmat (RWG 3D): estimated compressed H-Matrix memory "
                    f"~{est_total / 1024**3:.2f} GiB exceeds host memory cap "
                    f"({self.max_memory_bytes / 1024**3:.2f} GiB) for "
                    f"M = {self.shape[0]} edges — reduce mesh density or relax tol/eta"
                )

        # Precompute exact near-singular ΔZ_near once (released after build)
        dz_near = self._build_python_delta_z_near()

        def _build_near(
            _idx: int, task: tuple[ClusterNode, ClusterNode, bool]
        ) -> tuple[np.ndarray, np.ndarray, int, int, bool, np.ndarray, int]:
            a, b, sym = task
            blk = self._eval_1pt_block_python(a.idx, b.idx, dz_near)
            assert a.leaf_id is not None and b.leaf_id is not None
            return a.idx, b.idx, a.leaf_id, b.leaf_id, sym, blk, int(a.idx.size * b.idx.size)

        for pa, pb, la, lb, sym, blk, ev in parallel_map(near_tasks, _build_near, min_items=4):
            self._near.append((pa, pb, la, lb, sym, blk))
            self.build_entry_evals += ev

        def _build_far_rec(
            a: ClusterNode, b: ClusterNode, sym: bool
        ) -> tuple[
            list[tuple[np.ndarray, np.ndarray, int, int, bool, np.ndarray]],
            list[tuple[np.ndarray, np.ndarray, bool, AcaFactors]],
            int,
        ]:
            pa, pb = a.idx, b.idx

            def entry_row(i: int) -> np.ndarray:
                return self._eval_1pt_1d_python(int(pa[i]), pb, dz_near)

            def entry_col(j: int) -> np.ndarray:
                return self._eval_1pt_1d_python(int(pb[j]), pa, dz_near)

            fac = self._aca_partial_frob(
                entry_row,
                entry_col,
                int(pa.size),
                int(pb.size),
                tol=self.tol,
                max_rank=self.max_rank,
            )
            no_savings = fac.rank * (int(pa.size) + int(pb.size)) >= int(pa.size * pb.size)
            if (fac.stop_reason == "max_rank" or no_savings) and (not a.is_leaf or not b.is_leaf):
                if not a.is_leaf and (b.is_leaf or a.radius >= b.radius):
                    assert a.left is not None and a.right is not None
                    n1, f1, e1 = _build_far_rec(a.left, b, sym)
                    n2, f2, e2 = _build_far_rec(a.right, b, sym)
                else:
                    assert b.left is not None and b.right is not None
                    n1, f1, e1 = _build_far_rec(a, b.left, sym)
                    n2, f2, e2 = _build_far_rec(a, b.right, sym)
                return n1 + n2, f1 + f2, e1 + e2

            if fac.stop_reason == "max_rank" and no_savings and a.is_leaf and b.is_leaf:
                blk = self._eval_1pt_block_python(pa, pb, dz_near)
                assert a.leaf_id is not None and b.leaf_id is not None
                return (
                    [(pa, pb, a.leaf_id, b.leaf_id, sym, blk)],
                    [],
                    int(pa.size * pb.size),
                )
            return [], [(pa, pb, sym, fac)], int(fac.entry_evals)

        for extra_n, far_items, ev in parallel_map(
            far_tasks, lambda _i, t: _build_far_rec(t[0], t[1], t[2]), min_items=4
        ):
            self._near.extend(extra_n)
            self._far.extend(far_items)
            self.build_entry_evals += ev

        # Build leaf diagonal LU factors & near adjacency for Python Block-Jacobi / Block-SGS
        n_leaves = len(leaves)
        diag_map: dict[int, np.ndarray] = {}
        self._py_near_lower = [[] for _ in range(n_leaves)]
        self._py_near_upper = [[] for _ in range(n_leaves)]
        for bi, (_pa, _pb, la, lb, _sym, blk) in enumerate(self._near):
            if la == lb:
                diag_map[la] = blk
            elif lb < la:
                self._py_near_lower[la].append((bi, lb, False))
                self._py_near_upper[lb].append((bi, la, True))
            else:
                self._py_near_upper[la].append((bi, lb, False))
                self._py_near_lower[lb].append((bi, la, True))

        self._py_diag_lu = []
        for li, leaf in enumerate(leaves):
            blk = diag_map.get(li)
            if blk is not None and blk.size > 0:
                try:
                    lu_piv = lu_factor(blk, check_finite=False)
                except Exception:
                    lu_piv = None
                self._py_diag_lu.append((leaf.idx, lu_piv))
            else:
                self._py_diag_lu.append((leaf.idx, None))

    def close(self) -> None:
        """Release any native Rust H-Matrix memory deterministically."""
        self._near_ilu_cache.clear()
        if self._rust_hmat is not None:
            self._rust_hmat.close()
            self._rust_hmat = None

    def extract_near_sparse(self, k_keep: int = 48) -> sp.csc_matrix:
        """Build a symmetric sparse CSC near-field matrix (top ``k_keep`` entries/row)
        reusing the exact near blocks already stored in this operator (zero extra evals)."""
        m = self.shape[0]
        if m == 0:
            return sp.csc_matrix((0, 0), dtype=np.complex128)
        k_eff = max(1, min(int(k_keep), m))
        if self._rust_hmat is not None:
            rows, cols, vals = self._rust_hmat.extract_near_topk(k_keep=k_eff)
        else:
            # Vectorized pure-Python extraction from stored near leaf blocks
            r_chunks: list[np.ndarray] = []
            c_chunks: list[np.ndarray] = []
            v_chunks: list[np.ndarray] = []
            for pa, pb, _la, _lb, sym, blk in self._near:
                nr_b, nc_b = blk.shape
                rr = np.repeat(pa.astype(np.int32), nc_b)
                cc = np.tile(pb.astype(np.int32), nr_b)
                vv = blk.ravel()
                r_chunks.append(rr)
                c_chunks.append(cc)
                v_chunks.append(vv)
                if sym:
                    r_chunks.append(cc)
                    c_chunks.append(rr)
                    v_chunks.append(vv)
            all_r0 = np.concatenate(r_chunks) if r_chunks else np.zeros(0, dtype=np.int32)
            all_c0 = np.concatenate(c_chunks) if c_chunks else np.zeros(0, dtype=np.int32)
            all_v0 = np.concatenate(v_chunks) if v_chunks else np.zeros(0, dtype=np.complex128)

            diag_inv_abs = np.ones(m, dtype=np.float64)
            d_mask = all_r0 == all_c0
            if np.any(d_mask):
                d_mag = np.abs(all_v0[d_mask])
                good = d_mag > 1.0e-30
                diag_inv_abs[all_r0[d_mask][good]] = 1.0 / d_mag[good]

            order = np.argsort(all_r0, kind="mergesort")
            sr = all_r0[order]
            sc = all_c0[order]
            sv = all_v0[order]
            starts = np.searchsorted(sr, np.arange(m, dtype=np.int32), side="left")
            ends = np.searchsorted(sr, np.arange(m, dtype=np.int32), side="right")

            keep_r: list[np.ndarray] = []
            keep_c: list[np.ndarray] = []
            keep_v: list[np.ndarray] = []
            for gi in range(m):
                s0, s1 = int(starts[gi]), int(ends[gi])
                if s0 >= s1:
                    continue
                rc_i = sc[s0:s1]
                rv_i = sv[s0:s1]
                if (s1 - s0) <= k_eff:
                    keep_r.append(np.full(s1 - s0, gi, dtype=np.int32))
                    keep_c.append(rc_i)
                    keep_v.append(rv_i)
                    continue
                is_d = rc_i == gi
                # Score off-diagonals by |Z_ij|^2 / |Z_jj|, force diagonal to +inf
                scores = (rv_i.real * rv_i.real + rv_i.imag * rv_i.imag) * diag_inv_abs[rc_i]
                scores = np.where(is_d, np.inf, scores)
                top = np.argpartition(scores, -k_eff)[-k_eff:]
                keep_r.append(np.full(k_eff, gi, dtype=np.int32))
                keep_c.append(rc_i[top])
                keep_v.append(rv_i[top])
            rows = np.concatenate(keep_r) if keep_r else np.zeros(0, dtype=np.int32)
            cols = np.concatenate(keep_c) if keep_c else np.zeros(0, dtype=np.int32)
            vals = np.concatenate(keep_v) if keep_v else np.zeros(0, dtype=np.complex128)

        # Symmetrize pattern cleanly (Z = Z^T) without double-counting mutual pairs
        diag_m = rows == cols
        off_m = ~diag_m
        r_o = rows[off_m]
        c_o = cols[off_m]
        v_o = vals[off_m]
        if r_o.size:
            lo = np.minimum(r_o, c_o)
            hi = np.maximum(r_o, c_o)
            keys = lo.astype(np.int64) * m + hi.astype(np.int64)
            _, first_idx = np.unique(keys, return_index=True)
            lo_u = lo[first_idx]
            hi_u = hi[first_idx]
            v_u = v_o[first_idx]
            all_r = np.concatenate([rows[diag_m], lo_u, hi_u])
            all_c = np.concatenate([cols[diag_m], hi_u, lo_u])
            all_v = np.concatenate([vals[diag_m], v_u, v_u])
        else:
            all_r = rows[diag_m]
            all_c = cols[diag_m]
            all_v = vals[diag_m]
        return sp.csc_matrix((all_v, (all_r, all_c)), shape=(m, m), dtype=np.complex128)

    def build_near_ilu(
        self,
        *,
        k_keep: int = 48,
        drop_tol: float = 1.0e-2,
        fill_factor: int = 10,
        max_stability_err: float = 50.0,
    ) -> NearIluPreconditioner:
        """Factor a symmetrically equilibrated near-block ILU preconditioner.

        Uses symmetric diagonal equilibration ``D^{-1/2} Z_near D^{-1/2}``
        (preserving ``Z = Z^T``) followed by a fast deterministic sparse
        residual stability check ``||Z_near M^-1 u - u|| / ||u||``. If an
        indefinite near-resonant EFIE frequency triggers an unstable ILU
        triangular factor or singular pivot, automatically retries along a
        tighter-fill / passive-damping stabilization ladder.
        """
        key = (int(k_keep), float(drop_tol), int(fill_factor))
        cached = self._near_ilu_cache.get(key)
        if cached is not None:
            return cached
        z_sp = self.extract_near_sparse(k_keep=k_keep)
        m = z_sp.shape[0]
        abs_d = np.maximum(np.abs(z_sp.diagonal()), 1.0e-30)
        inv_sqrt = 1.0 / np.sqrt(abs_d)
        d_inv = sp.diags(inv_sqrt, format="csc")
        z_eq = (d_inv @ z_sp @ d_inv).tocsc()

        # Deterministic unit probe vector for O(nnz) ILU stability verification
        rng = np.random.default_rng(0x52574749)
        probe = rng.standard_normal(m) + 1j * rng.standard_normal(m)
        probe /= max(float(np.linalg.norm(probe)), 1.0e-30)

        dt0 = float(drop_tol)
        ff0 = int(fill_factor)
        ladder: list[tuple[float, int, float]] = [
            (dt0, ff0, 0.0),
            (min(dt0, 3.0e-3), max(ff0, 16), 0.0),
            (min(dt0, 1.0e-3), max(ff0, 24), 0.0),
            (min(dt0, 5.0e-3), max(ff0, 16), 0.02),
            (max(dt0, 1.0e-2), max(ff0, 12), 0.05),
        ]
        # Deduplicate ladder stages while preserving order
        seen_stages: set[tuple[float, int, float]] = set()
        stages: list[tuple[float, int, float]] = []
        for st in ladder:
            if st not in seen_stages:
                seen_stages.add(st)
                stages.append(st)

        best: NearIluPreconditioner | None = None
        last_exc: Exception | None = None
        for attempt_idx, (dt, ff, damp) in enumerate(stages, start=1):
            mat = (
                z_eq
                if damp == 0.0
                else (z_eq + sp.diags(np.full(m, damp, dtype=np.float64), format="csc"))
            )
            try:
                ilu = spla.spilu(
                    mat,
                    drop_tol=dt,
                    fill_factor=ff,
                    permc_spec="MMD_AT_PLUS_A",
                )
                y = inv_sqrt * ilu.solve(inv_sqrt * probe)
                sp_err = float(np.linalg.norm(z_sp @ y - probe))
            except Exception as exc:
                last_exc = exc
                continue
            if not math.isfinite(sp_err):
                continue
            cand = NearIluPreconditioner(
                ilu=ilu,
                inv_sqrt_diag=inv_sqrt,
                drop_tol=dt,
                fill_factor=ff,
                diag_shift=damp,
                stability_err=sp_err,
                attempt=attempt_idx,
            )
            if best is None or sp_err < best.stability_err:
                best = cand
            if sp_err <= float(max_stability_err):
                self._near_ilu_cache[key] = cand
                return cand

        if best is not None and best.stability_err < 1.0e4:
            self._near_ilu_cache[key] = best
            return best
        if last_exc is not None:
            raise last_exc
        raise RuntimeError(
            f"near-ILU failed stability check across {len(stages)} stages "
            f"(best sp_err={best.stability_err:.2e})"
            if best is not None
            else "near-ILU produced non-finite factors"
        )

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
        return self._eval_block_python_exact(rows, cols)

    def _eval_block_python_exact(self, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        fwd = self._eval_block_python_raw(rows, cols)
        if rows.size == cols.size and np.array_equal(rows, cols):
            return 0.5 * (fwd + fwd.T)
        rev = self._eval_block_python_raw(cols, rows)
        return 0.5 * (fwd + rev.T)

    def _eval_block_python_raw(self, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        self._ensure_python_geom()
        nr = int(rows.size)
        nc = int(cols.size)
        tp_r, tm_r = self._tp[rows], self._tm[rows]
        tp_c, tm_c = self._tp[cols], self._tm[cols]

        obs_tris = np.unique(np.concatenate([tp_r, tm_r[tm_r >= 0]]))
        src_tris = np.unique(np.concatenate([tp_c, tm_c[tm_c >= 0]]))

        v0_o = self._tri_v0[obs_tris]
        v1_o = self._tri_v1[obs_tris]
        v2_o = self._tri_v2[obs_tris]
        a_o = self._tri_areas[obs_tris]
        c_o = self._tri_cents[obs_tris]
        d_o = self._tri_diam[obs_tris]

        v0_s = self._tri_v0[src_tris]
        v1_s = self._tri_v1[src_tris]
        v2_s = self._tri_v2[src_tris]
        a_s = self._tri_areas[src_tris]
        c_s = self._tri_cents[src_tris]
        d_s = self._tri_diam[src_tris]

        s0, sm, sn, dd = _triangle_pair_moments(
            v0_o, v1_o, v2_o, a_o, c_o, d_o,
            v0_s, v1_s, v2_s, a_s, c_s, d_s,
            self.k,
        )

        # Vectorized local triangle indexing (obs_tris / src_tris are sorted unique)
        ia_p = np.searchsorted(obs_tris, tp_r)
        has_mr = tm_r >= 0
        ia_m = np.searchsorted(obs_tris, np.where(has_mr, tm_r, obs_tris[0]))
        ra_p = self.verts[self._op[rows]]
        ra_m = self.verts[np.where(has_mr, self._om[rows], 0)]
        el_r = self._el[rows]

        ib_p = np.searchsorted(src_tris, tp_c)
        has_mc = tm_c >= 0
        ib_m = np.searchsorted(src_tris, np.where(has_mc, tm_c, src_tris[0]))
        rb_p_base = self.verts[self._op[cols]]
        rb_m_base = self.verts[np.where(has_mc, self._om[cols], 0)]
        el_c = self._el[cols]

        a_terms: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = [
            (ia_p, ra_p, el_r / a_o[ia_p])
        ]
        if np.any(has_mr):
            a_terms.append((ia_m, ra_m, -(el_r * has_mr) / a_o[ia_m]))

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
            rb_p = rb_p_base * _IMAGE_FLIP[None, :] if img_src else rb_p_base
            b_terms: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = [
                (ib_p, rb_p, el_c / a_s[ib_p])
            ]
            if np.any(has_mc):
                rb_m = rb_m_base * _IMAGE_FLIP[None, :] if img_src else rb_m_base
                b_terms.append((ib_m, rb_m, -(el_c * has_mc) / a_s[ib_m]))

            sn0 = sn_m[:, :, 0]
            sn1 = sn_m[:, :, 1]
            sn2 = sn_m[:, :, 2]
            sm0 = sm_m[:, :, 0]
            sm1 = sm_m[:, :, 1]
            sm2 = sm_m[:, :, 2]
            for ta, ra, sca in a_terms:
                s0_t = s0_m[ta]
                dd_t = dd_m[ta]
                ra_sn_t = (
                    ra[:, 0:1] * sn0[ta]
                    + ra[:, 1:2] * sn1[ta]
                    + ra[:, 2:3] * sn2[ta]
                )
                sm0_t = sm0[ta]
                sm1_t = sm1[ta]
                sm2_t = sm2[ta]
                for tb, rb, scb in b_terms:
                    s0_ab = s0_t[:, tb]
                    d_ab = dd_t[:, tb]
                    ra_sn = ra_sn_t[:, tb]
                    rb_sm = (
                        sm0_t[:, tb] * rb[None, :, 0]
                        + sm1_t[:, tb] * rb[None, :, 1]
                        + sm2_t[:, tb] * rb[None, :, 2]
                    )
                    rarb = ra @ rb.T
                    vec_ab = d_ab - ra_sn - rb_sm + rarb * s0_ab
                    out[...] += (sca[:, None] * scb[None, :]) * (cv * vec_ab + cs * s0_ab)

        _scatter(s0, sm, sn, dd, self.c_v, self.c_s, img_src=False)

        if self.has_image:
            v0_i = self._tri_v0_i[src_tris]
            v1_i = self._tri_v1_i[src_tris]
            v2_i = self._tri_v2_i[src_tris]
            a_i = a_s
            c_i = self._tri_cents_i[src_tris]
            d_i = d_s
            s0_i, sm_i, sn_i, dd_i = _triangle_pair_moments(
                v0_o, v1_o, v2_o, a_o, c_o, d_o,
                v0_i, v1_i, v2_i, a_i, c_i, d_i,
                self.k,
            )
            _scatter(s0_i, sm_i, sn_i, dd_i, -self.c_v, -self.c_s, img_src=True)

        if self.z_s != 0.0:
            obs_pos = {int(t): idx for idx, t in enumerate(obs_tris)}
            src_pos = {int(t): idx for idx, t in enumerate(src_tris)}
            col_by_tri: dict[int, list[tuple[int, float, np.ndarray]]] = {}
            for c_i, ec in enumerate(cols):
                eb = self.edges[int(ec)]
                col_by_tri.setdefault(eb.t_plus, []).append(
                    (c_i, +0.5 * eb.length / a_s[src_pos[eb.t_plus]], self.verts[eb.opp_plus])
                )
                if eb.t_minus >= 0:
                    col_by_tri.setdefault(eb.t_minus, []).append(
                        (
                            c_i,
                            -0.5 * eb.length / a_s[src_pos[eb.t_minus]],
                            self.verts[eb.opp_minus],
                        )
                    )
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
                for ta, cp, rp in ha:
                    c_hits = col_by_tri.get(ta)
                    if not c_hits:
                        continue
                    t_idx = obs_pos[ta]
                    qpts = (
                        _BARY7[:, 0:1] * v0_o[t_idx][None, :]
                        + _BARY7[:, 1:2] * v1_o[t_idx][None, :]
                        + _BARY7[:, 2:3] * v2_o[t_idx][None, :]
                    )
                    fp = cp * (qpts - rp[None, :])
                    area_t = float(a_o[t_idx])
                    for c_i, cq, rq in c_hits:
                        fq = cq * (qpts - rq[None, :])
                        dv = area_t * float(np.sum(_W7 * np.sum(fp * fq, axis=-1)))
                        out[r_i, c_i] += self.z_s * dv
        return out

    def matvec(self, v: np.ndarray) -> np.ndarray:
        """Apply the 3D RWG H-matrix operator to edge-current vector ``v``."""
        m = self.shape[0]
        vec = np.asarray(v, dtype=np.complex128)
        if vec.shape != (m,):
            raise ValueError(f"expected vector of shape ({m},), got {vec.shape}")
        self.matvecs += 1
        if m == 0:
            return np.zeros(0, dtype=np.complex128)
        if self._rust_hmat is not None:
            return self._rust_hmat.matvec(vec)

        out = np.zeros(m, dtype=np.complex128)
        for p, q, _la, _lb, sym, blk in self._near:
            out[p] += blk @ vec[q]
            if sym:
                out[q] += blk.T @ vec[p]
        for p, q, sym, fac in self._far:
            if fac.rank:
                out[p] += fac.u @ (fac.w @ vec[q])
                if sym:
                    out[q] += fac.w.T @ (fac.u.T @ vec[p])
        return out

    def apply_precond(self, r: np.ndarray, *, mode: str = "sgs") -> np.ndarray:
        """Apply Block-SGS (``'sgs'``) or Block-Jacobi (``'jacobi'``) preconditioner."""
        m = self.shape[0]
        vec = np.asarray(r, dtype=np.complex128)
        if vec.shape != (m,):
            raise ValueError(f"expected vector of shape ({m},), got {vec.shape}")
        if m == 0:
            return np.zeros(0, dtype=np.complex128)
        if self._rust_hmat is not None:
            return self._rust_hmat.apply_precond(vec, mode=mode)

        n_leaves = len(self._py_diag_lu)
        if mode == "jacobi":
            out = np.zeros(m, dtype=np.complex128)
            for idx, lu_piv in self._py_diag_lu:
                rhs_loc = vec[idx]
                out[idx] = (
                    lu_solve(lu_piv, rhs_loc, check_finite=False)
                    if lu_piv is not None
                    else rhs_loc
                )
            return out

        # Block-SGS: (D + L) D^-1 (D + U) z = r
        y = np.zeros(m, dtype=np.complex128)
        for li in range(n_leaves):
            idx, lu_piv = self._py_diag_lu[li]
            rhs_loc = vec[idx].copy()
            for bi, other_leaf, trans in self._py_near_lower[li]:
                blk = self._near[bi][5]
                oj_idx = self._py_diag_lu[other_leaf][0]
                rhs_loc -= (blk.T if trans else blk) @ y[oj_idx]
            y[idx] = (
                lu_solve(lu_piv, rhs_loc, check_finite=False)
                if lu_piv is not None
                else rhs_loc
            )

        z = np.zeros(m, dtype=np.complex128)
        for li in range(n_leaves - 1, -1, -1):
            idx, lu_piv = self._py_diag_lu[li]
            if not self._py_near_upper[li]:
                z[idx] = y[idx]
                continue
            corr = np.zeros(idx.size, dtype=np.complex128)
            for bi, other_leaf, trans in self._py_near_upper[li]:
                blk = self._near[bi][5]
                oj_idx = self._py_diag_lu[other_leaf][0]
                corr += (blk.T if trans else blk) @ z[oj_idx]
            sol_corr = (
                lu_solve(lu_piv, corr, check_finite=False)
                if lu_piv is not None
                else corr
            )
            z[idx] = y[idx] - sol_corr
        return z

    def stats(self) -> dict:
        m = self.shape[0]
        dense = 16 * m * m
        if self._rust_hmat is not None:
            st = self._rust_hmat.stats()
            mem = int(st["memory_bytes"])
            st["dense_bytes"] = dense
            st["compression_ratio"] = (dense / mem) if mem else 1.0
            return st

        ranks = [f.rank for _, _, _, f in self._far]
        mem_near = sum(int(blk.nbytes) for _, _, _, _, _, blk in self._near)
        mem_far = sum(f.memory_bytes for _, _, _, f in self._far)
        mem_pre = sum(
            int(lu_piv[0].nbytes)
            for _, lu_piv in self._py_diag_lu
            if lu_piv is not None
        )
        stop_tol = sum(1 for _, _, _, f in self._far if f.stop_reason == "tol")
        stop_cap = sum(1 for _, _, _, f in self._far if f.stop_reason == "max_rank")
        stop_zero = sum(1 for _, _, _, f in self._far if f.stop_reason == "zero")
        ratios = [
            f.stop_ratio for _, _, _, f in self._far if f.stop_ratio is not None
        ]
        mem = mem_near + mem_far
        return {
            "n_blocks": len(self.blocks),
            "n_tree_nodes": self._n_tree_nodes,
            "tree_depth": self._tree_depth,
            "n_near": len(self._near),
            "n_far": len(self._far),
            "rank_min": min(ranks) if ranks else 0,
            "rank_max": max(ranks) if ranks else 0,
            "rank_mean": (sum(ranks) / len(ranks)) if ranks else 0.0,
            "stop_by_tol": stop_tol,
            "stop_by_max_rank": stop_cap,
            "stop_by_zero": stop_zero,
            "stop_ratio_max": max(ratios) if ratios else 0.0,
            "mem_near_bytes": mem_near,
            "mem_far_bytes": mem_far,
            "mem_precond_bytes": mem_pre,
            "memory_bytes": mem,
            "dense_bytes": dense,
            "compression_ratio": (dense / mem) if mem else 1.0,
            "entry_evals": self.build_entry_evals,
            "native_rust": False,
        }
