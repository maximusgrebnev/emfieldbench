"""Single-level H-matrix operator with weak ACA far blocks for ``AFB-EFIE-PWS-3.0``.

Reuses :class:`~antfieldbench.solver.hmat.partition.Block`,
:func:`~antfieldbench.solver.hmat.partition.admissible`, and
:func:`~antfieldbench.solver.hmat.aca.aca_lowrank` over the continuous PWS
rooftop/end-cap DOF set, supporting arbitrary wire junctions, finite-wire
Bessel skin-effect loss, and PEC / real+PEC ground images natively.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from ...discretization.segment import DiscretizedModel
from ...formulation.pws import PwsBasisData, build_pws_basis_and_caps
from .aca import AcaFactors, aca_lowrank
from .partition import Block, admissible

__all__ = ["PwsHierarchicalOperator", "spatial_dof_blocks"]


def spatial_dof_blocks(basis: PwsBasisData, block_size: int) -> list[Block]:
    """Balanced median-split spatial partition of the PWS DOF index set."""
    if block_size < 2:
        raise ValueError(f"block_size must be >= 2, got {block_size}")
    m = basis.m_total
    if m == 0:
        return []
    out: list[Block] = []
    stack = [np.arange(m, dtype=np.intp)]
    while stack:
        idx = stack.pop()
        if idx.size <= block_size:
            lo = basis.dof_lo[idx].min(axis=0)
            hi = basis.dof_hi[idx].max(axis=0)
            out.append(Block(idx=np.sort(idx), lo=lo, hi=hi))
            continue
        pts = basis.dof_midpoints[idx]
        lo_m = pts.min(axis=0)
        hi_m = pts.max(axis=0)
        axis = int(np.argmax(hi_m - lo_m))
        order = np.argsort(pts[:, axis], kind="stable")
        mid = idx.size // 2
        stack.append(np.sort(idx[order[:mid]]))
        stack.append(np.sort(idx[order[mid:]]))
    return out


class PwsHierarchicalOperator:
    """Block-partitioned PWS operator: near blocks exact, far blocks ACA."""

    def __init__(
        self,
        model: DiscretizedModel,
        *,
        block_size: int = 128,
        eta: float = 2.0,
        tol: float = 1e-6,
        max_rank: int = 64,
        exact_cylinder: bool = True,
        end_caps: bool = True,
        basis: PwsBasisData | None = None,
    ) -> None:
        if (
            model.ground_mode == "real"
            and model.ground_impedance_mode == "sommerfeld"
        ):
            raise NotImplementedError(
                "Sommerfeld real-ground remainder is a dense global surface "
                "integral and is not supported by PwsHierarchicalOperator; "
                "use 'galerkin_pws' or 'gpu_metal' instead."
            )
        self.model = model
        self.basis = (
            build_pws_basis_and_caps(model, end_caps=end_caps)
            if basis is None
            else basis
        )
        self.block_size = int(block_size)
        self.eta = float(eta)
        self.tol = float(tol)
        self.max_rank = int(max_rank)
        self.exact_cylinder = bool(exact_cylinder)
        self.shape = (self.basis.m_total, self.basis.m_total)

        self.blocks = spatial_dof_blocks(self.basis, self.block_size)
        self._prepared: list[tuple[np.ndarray, sp.csc_matrix]] = [
            self.basis.prepare_dofs(b.idx) for b in self.blocks
        ]
        # Per-DOF singleton prepared data for fast ACA row/column probes
        self._near: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self._far: list[tuple[np.ndarray, np.ndarray, AcaFactors]] = []
        self.matvecs = 0
        self.build_entry_evals = 0

        for bi, b_a in enumerate(self.blocks):
            pa = b_a.idx
            prep_a = self._prepared[bi]
            for bj, b_b in enumerate(self.blocks):
                pb = b_b.idx
                prep_b = self._prepared[bj]
                if admissible(b_a, b_b, self.eta):
                    row_cache: dict[int, tuple[np.ndarray, sp.csc_matrix]] = {}
                    col_cache: dict[int, tuple[np.ndarray, sp.csc_matrix]] = {}

                    def entry_row(
                        i: int,
                        pa: np.ndarray = pa,
                        pb: np.ndarray = pb,
                        prep_b: tuple[np.ndarray, sp.csc_matrix] = prep_b,
                        rc: dict[int, tuple[np.ndarray, sp.csc_matrix]] = row_cache,
                    ) -> np.ndarray:
                        if i not in rc:
                            rc[i] = self.basis.prepare_dofs(pa[i : i + 1])
                        return self.basis.eval_dof_block(
                            self.model,
                            pa[i : i + 1],
                            pb,
                            exact_cylinder=self.exact_cylinder,
                            p_prepared=rc[i],
                            q_prepared=prep_b,
                        )[0]

                    def entry_col(
                        j: int,
                        pa: np.ndarray = pa,
                        pb: np.ndarray = pb,
                        prep_a: tuple[np.ndarray, sp.csc_matrix] = prep_a,
                        cc: dict[int, tuple[np.ndarray, sp.csc_matrix]] = col_cache,
                    ) -> np.ndarray:
                        if j not in cc:
                            cc[j] = self.basis.prepare_dofs(pb[j : j + 1])
                        return self.basis.eval_dof_block(
                            self.model,
                            pa,
                            pb[j : j + 1],
                            exact_cylinder=self.exact_cylinder,
                            p_prepared=prep_a,
                            q_prepared=cc[j],
                        )[:, 0]

                    fac = aca_lowrank(
                        entry_row,
                        entry_col,
                        pa.size,
                        pb.size,
                        tol=self.tol,
                        max_rank=self.max_rank,
                    )
                    self._far.append((pa, pb, fac))
                    self.build_entry_evals += fac.entry_evals
                else:
                    blk = self.basis.eval_dof_block(
                        self.model,
                        pa,
                        pb,
                        exact_cylinder=self.exact_cylinder,
                        p_prepared=prep_a,
                        q_prepared=prep_b,
                    )
                    self._near.append((pa, pb, blk))
                    self.build_entry_evals += int(pa.size * pb.size)

    def matvec(self, v: np.ndarray) -> np.ndarray:
        """Apply the H-matrix operator to DOF vector ``v``."""
        m = self.basis.m_total
        vec = np.asarray(v, dtype=np.complex128)
        if vec.shape != (m,):
            raise ValueError(f"expected vector of shape ({m},), got {vec.shape}")
        self.matvecs += 1
        out = np.zeros(m, dtype=np.complex128)
        for p, q, blk in self._near:
            out[p] += blk @ vec[q]
        for p, q, fac in self._far:
            if fac.rank:
                # plain transpose: bilinear u (x) w factors
                out[p] += fac.u @ (fac.w @ vec[q])
        return out

    def stats(self) -> dict:
        ranks = [f.rank for _, _, f in self._far]
        mem_near = sum(int(blk.nbytes) for _, _, blk in self._near)
        mem_far = sum(f.memory_bytes for _, _, f in self._far)
        m = self.basis.m_total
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
