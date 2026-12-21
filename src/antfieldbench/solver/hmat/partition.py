"""Spatial block partition of the segment index set (M6 single level).

Blocks are leaves of a median-split octree over segment MIDPOINTS (each
block <= ``block_size`` segments). A block carries an axis-aligned
bounding box of its segment ENDPOINTS; the admissibility test
(center distance >= eta * (radius_P + radius_Q)) is the classical
H-layout far/nar split. The parameter is MEASURED, not assumed:
docs/HIERARCHICAL.md tabulates rank and accuracy vs eta."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ...discretization.segment import DiscretizedModel

__all__ = ["Block", "admissible", "spatial_blocks"]


@dataclass(frozen=True)
class Block:
    idx: np.ndarray  # global segment indices (sorted)
    lo: np.ndarray   # bounding-box min over segment endpoints [m]
    hi: np.ndarray   # bounding-box max [m]

    @property
    def center(self) -> np.ndarray:
        return 0.5 * (self.lo + self.hi)

    @property
    def radius(self) -> float:
        return float(np.linalg.norm(self.hi - self.lo) / 2.0)


def _bbox(model: DiscretizedModel, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pts = np.vstack([model.los[idx], model.his[idx]])
    return pts.min(axis=0), pts.max(axis=0)


def spatial_blocks(model: DiscretizedModel, block_size: int) -> list[Block]:
    """Balanced spatial blocks (median split on the longest axis)."""
    if block_size < 2:
        raise ValueError(f"block_size must be >= 2, got {block_size}")
    n = model.n_segments
    out: list[Block] = []
    stack = [np.arange(n)]
    while stack:
        idx = stack.pop()
        if idx.size <= block_size:
            lo, hi = _bbox(model, idx)
            out.append(Block(idx=np.sort(idx), lo=lo, hi=hi))
            continue
        pts = model.mids[idx]
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        axis = int(np.argmax(hi - lo))
        order = np.argsort(pts[:, axis], kind="stable")
        mid = idx.size // 2
        stack.append(np.sort(idx[order[:mid]]))
        stack.append(np.sort(idx[order[mid:]]))
    return out


def admissible(a: Block, b: Block, eta: float) -> bool:
    """Far-interaction test: center distance >= eta * (r_a + r_b).

    eta <= 0 makes everything near (the exactness escape hatch used by
    the accuracy ladder in the tests)."""
    if eta <= 0.0:
        return False
    return float(np.linalg.norm(a.center - b.center)) >= eta * (a.radius + b.radius)
