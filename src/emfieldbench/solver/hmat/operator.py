"""Hierarchical impedance operator (M6): near blocks exact, far blocks ACA.

matvec = sum of dense near-block products + low-rank far-block products,
plus the M5 wrapper semantics: loads as a diagonal vector, junction basis
T applied inside (y = T^H[(Z_h + L)(Tv)]). The block partition DISJOINTLY
covers the segment index set (median-split leaves), so block scatter is
unambiguous.

Near blocks are EXACT (dense, built with the byte-equal ``efie.z_pair``
grid evaluation): a diagonal block (self-interactions, near neighbors)
is never approximated — the singular-ish near field is exactly where a
low-rank surrogate would lie. Only spatially separated (admissible)
pairs are approximated, and the operator reports per-block rank and
pivot-ratio statistics so accuracy is attributable, not global-fudge.
"""
from __future__ import annotations

import time

import numpy as np

from ...discretization.segment import DiscretizedModel
from ...formulation.efie import z_pair
from .aca import AcaFactors, aca_lowrank
from .partition import admissible, spatial_blocks

__all__ = ["HierarchicalImpedanceOperator"]


class HierarchicalImpedanceOperator:
    def __init__(
        self,
        model: DiscretizedModel,
        *,
        block_size: int = 64,
        eta: float = 1.0,
        tol: float = 1e-6,
        max_rank: int = 64,
        t_mat: np.ndarray | None = None,
        seed: int = 7,
    ) -> None:
        if model.ground_mode == "real" and model.ground_impedance_mode == "sommerfeld":
            raise NotImplementedError(
                "hmat: Sommerfeld ground assembles a dense global remainder "
                "(M2d-B) — no hierarchical partition of it yet (its kernel is a "
                "surface-integral correction, not a pairwise 1/R family); use "
                "reference_dense"
            )
        if not (0.0 < tol < 1.0):
            raise ValueError(f"tol must be in (0, 1), got {tol}")
        if max_rank < 1:
            raise ValueError(f"max_rank must be >= 1, got {max_rank}")
        self.model = model
        self.block_size = int(block_size)
        self.eta = float(eta)
        self.tol = float(tol)
        self.max_rank = int(max_rank)
        self.t_mat = t_mat
        self.n = model.n_segments

        t0 = time.perf_counter()
        blocks = spatial_blocks(model, self.block_size)
        self.blocks = blocks
        self.near: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self.far: list[tuple[np.ndarray, np.ndarray, AcaFactors]] = []
        self.rank_stats: list[int] = []
        #: per-far-block STOP evidence (rejected pivot / first pivot when
        #: stop_reason == "tol"; None for "zero"/"max_rank" exits) —
        #: an ESTIMATE, explicitly not an error bound (register #36)
        self.stop_ratios: list[float | None] = []
        self.stop_reasons: list[str] = []
        self.build_entry_evals = 0

        for pi, bp in enumerate(blocks):
            for qi, bq in enumerate(blocks):
                if admissible(bp, bq, self.eta):
                    f = self._build_factor(bp, bq, seed=seed + 1000 * pi + qi)
                    self.far.append((bp.idx, bq.idx, f))
                    self.rank_stats.append(f.rank)
                    self.stop_ratios.append(f.stop_ratio)
                    self.stop_reasons.append(f.stop_reason)
                    self.build_entry_evals += f.entry_evals
                else:
                    self.near.append((bp.idx, bq.idx, self._dense_block(bp, bq)))
        self.build_time_s = time.perf_counter() - t0

        self.load_diag = np.zeros(self.n, dtype=np.complex128)
        for ld in model.loads:
            self.load_diag[ld.segment] += ld.impedance
        self.matvecs = 0

    # ------------------------------------------------------------------
    def _entry_fn(self, bp, bq):
        def row(i: int) -> np.ndarray:
            return z_pair(self.model,
                          np.full(bq.idx.size, bp.idx[i], dtype=np.intp), bq.idx)

        def col(j: int) -> np.ndarray:
            return z_pair(self.model, bp.idx,
                          np.full(bp.idx.size, bq.idx[j], dtype=np.intp))

        return row, col

    def _build_factor(self, bp, bq, *, seed: int) -> AcaFactors:
        row, col = self._entry_fn(bp, bq)
        return aca_lowrank(
            row, col, bp.idx.size, bq.idx.size,
            tol=self.tol, max_rank=self.max_rank, seed=seed,
        )

    def _dense_block(self, bp, bq) -> np.ndarray:
        ii = np.repeat(bp.idx, bq.idx.size)
        jj = np.tile(bq.idx, bp.idx.size)
        return z_pair(self.model, ii, jj).reshape(bp.idx.size, bq.idx.size)

    # ------------------------------------------------------------------
    def matvec(self, v: np.ndarray) -> np.ndarray:
        v = np.asarray(v, dtype=np.complex128)
        w = self.t_mat @ v if self.t_mat is not None else v
        y = np.zeros(self.n, dtype=np.complex128)
        for p_idx, q_idx, B in self.near:
            y[p_idx] += B @ w[q_idx]
        for p_idx, q_idx, f in self.far:
            if f.rank:
                y[p_idx] += f.u @ (f.w @ w[q_idx])
        y += self.load_diag * w
        self.matvecs += 1
        if self.t_mat is not None:
            return self.t_mat.conj().T @ y
        return y

    # ------------------------------------------------------------------
    def stats(self) -> dict:
        near_mem = sum(16 * p_idx.size * q_idx.size for p_idx, q_idx, _B in self.near)
        far_mem = sum(f.memory_bytes for _p, _q, f in self.far)
        known = [r for r in self.stop_ratios if r is not None]
        return {
            "n_blocks": len(self.blocks),
            "near_blocks": len(self.near),
            "far_blocks": len(self.far),
            "rank_min": min(self.rank_stats, default=0),
            "rank_max": max(self.rank_stats, default=0),
            "rank_mean": (sum(self.rank_stats) / len(self.rank_stats)
                          if self.rank_stats else 0.0),
            "stop_by_tol": self.stop_reasons.count("tol"),
            "stop_by_max_rank": self.stop_reasons.count("max_rank"),
            "stop_by_zero": self.stop_reasons.count("zero"),
            "stop_ratio_max": max(known) if known else float("nan"),
            "build_entry_evals": self.build_entry_evals,
            "build_time_s": self.build_time_s,
            "memory_bytes": near_mem + far_mem,
            "dense_equivalent_bytes": 16 * self.n * self.n,
        }
