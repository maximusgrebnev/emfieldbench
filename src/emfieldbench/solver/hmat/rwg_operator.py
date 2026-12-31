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

from ...constants import C0, EPS0, MU0
from ...core.native_rust import (
    RustHmatMemoryCapError,
    RustRwgHmat,
    rust_rwg_eval_block,
    rust_rwg_hmat_create,
)
from ...core.parallel import parallel_map
from ...formulation.conductor import surface_sheet_impedance
from ...formulation.rwg import _BARY7, _W7, RwgEdge, _triangle_pair_moments
from ...model.errors import ModelGuardError
from .aca import AcaFactors, aca_lowrank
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

    def _build_python_multilevel(self) -> None:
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

        def _build_near(
            _idx: int, task: tuple[ClusterNode, ClusterNode, bool]
        ) -> tuple[np.ndarray, np.ndarray, int, int, bool, np.ndarray, int]:
            a, b, sym = task
            blk = self.eval_block(a.idx, b.idx)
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
                return self.eval_block(pa[i : i + 1], pb)[0]

            def entry_col(j: int) -> np.ndarray:
                return self.eval_block(pa, pb[j : j + 1])[:, 0]

            fac = aca_lowrank(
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
                blk = self.eval_block(pa, pb)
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
            # Pure-Python fallback extraction from stored near leaf blocks
            row_buckets: list[list[tuple[int, complex]]] = [[] for _ in range(m)]
            for pa, pb, _la, _lb, sym, blk in self._near:
                for i_loc, gi in enumerate(pa):
                    rb = row_buckets[int(gi)]
                    row_vals = blk[i_loc]
                    for j_loc, gj in enumerate(pb):
                        rb.append((int(gj), complex(row_vals[j_loc])))
                if sym:
                    for j_loc, gj in enumerate(pb):
                        rb = row_buckets[int(gj)]
                        col_vals = blk[:, j_loc]
                        for i_loc, gi in enumerate(pa):
                            rb.append((int(gi), complex(col_vals[i_loc])))
            diag_inv_abs = np.ones(m, dtype=np.float64)
            for gi, items in enumerate(row_buckets):
                for gj, v in items:
                    if gj == gi:
                        mag = abs(v)
                        if mag > 1.0e-30:
                            diag_inv_abs[gi] = 1.0 / mag
                        break
            r_list: list[int] = []
            c_list: list[int] = []
            v_list: list[complex] = []
            for gi, items in enumerate(row_buckets):
                diag_v: complex | None = None
                offs: list[tuple[int, complex]] = []
                for gj, v in items:
                    if gj == gi:
                        diag_v = v
                    else:
                        offs.append((gj, v))
                if diag_v is not None:
                    r_list.append(gi)
                    c_list.append(gi)
                    v_list.append(diag_v)
                rem = k_eff - (1 if diag_v is not None else 0)
                if rem > 0 and offs:
                    if len(offs) > rem:
                        offs.sort(
                            key=lambda pair: (abs(pair[1]) ** 2) * diag_inv_abs[pair[0]],
                            reverse=True,
                        )
                        offs = offs[:rem]
                    for gj, v in offs:
                        r_list.append(gi)
                        c_list.append(gj)
                        v_list.append(v)
            rows = np.asarray(r_list, dtype=np.int32)
            cols = np.asarray(c_list, dtype=np.int32)
            vals = np.asarray(v_list, dtype=np.complex128)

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
