"""Matrix-free impedance operator + banded preconditioner (M5, Strategy D).

The operator never materializes Z: every matvec recomputes row tiles of
the FROZEN formulation blocks (:func:`antfieldbench.formulation.efie.
free_z_block` / ``image_z_block``, the exact functions the CPU reference
and the M3 GPU assembler share — one kernel source of truth). Peak extra
memory is one tile (``tile_rows x N``), not ``N x N``. Loads are a
diagonal vector added per matvec (same semantics as the reference's
``Z[s, s] += Z_load`` insertion); a junction elimination basis ``T`` is
applied inside (``y = T^H [ (Z + L) (T v) ]``), mirroring the reference's
reduced system exactly.

The banded preconditioner reads Z's diagonals at O(N·bw) via
:func:`antfieldbench.formulation.efie.z_band` (byte-equal to the dense
assembly's diagonals — pinned in tests). Measured conditioning on the
free u201 deck: cond(Z) = 4.7e3 -> cond(M^-1 A) = 5.5 (docs/
MATRIX_FREE.md §3); Jacobi measurably does nothing here (cond stays
4.7e3 — negative result, register #35), so band is THE preconditioner.
"""
from __future__ import annotations

import numpy as np
import scipy.linalg as sla

from ...discretization.segment import DiscretizedModel
from ...formulation.efie import free_z_block, image_z_block, z_band

__all__ = ["BandPreconditioner", "ImpedanceOperator"]


class ImpedanceOperator:
    """Linear operator for ``T^H (Z + L) T`` without ever storing Z.

    ``tile_rows`` sets the row block width (None = one full block: same
    arithmetic, dense-class memory; the parity gates pin tiled == dense
    matvec within 1e-12 relative).
    """

    def __init__(self, model: DiscretizedModel, *, tile_rows: int | None = 256,
                 t_mat: np.ndarray | None = None) -> None:
        if model.ground_mode == "real" and model.ground_impedance_mode == "sommerfeld":
            raise NotImplementedError(
                "matrix_free: Sommerfeld ground assembles a dense global "
                "remainder (M2d-B) — no matrix-free operator for it yet "
                "(hierarchical/M6); use reference_dense"
            )
        if tile_rows is not None and tile_rows < 1:
            raise ValueError(f"tile_rows must be >= 1 or None, got {tile_rows}")
        self.model = model
        self.tile_rows = tile_rows
        self.t_mat = t_mat
        self.pec_image = model.ground_mode == "perfect" or (
            model.ground_mode == "real" and model.ground_impedance_mode == "pec"
        )
        n = model.n_segments
        self.n = n
        self.reduced = int(t_mat.shape[1]) if t_mat is not None else n
        self.shape = (self.reduced, self.reduced)
        # lumped loads as a diagonal vector (reference inserts Z[s,s] += Z_load;
        # a load on a feed segment is part of the driven impedance the same way)
        self.load_diag = np.zeros(n, dtype=np.complex128)
        for ld in model.loads:
            self.load_diag[ld.segment] += ld.impedance
        self.matvecs = 0

    def matvec(self, v: np.ndarray) -> np.ndarray:
        """y = T^H [ (Z + L) (T v) ] (T = identity when no junctions)."""
        v = np.asarray(v, dtype=np.complex128)
        m = self.model
        w = self.t_mat @ v if self.t_mat is not None else v
        y = np.zeros(self.n, dtype=np.complex128)
        step = self.tile_rows or self.n
        for r0 in range(0, self.n, step):
            rows = slice(r0, min(r0 + step, self.n))
            zv, zs = free_z_block(
                np, m.los, m.his, m.mids, m.tangents, m.lengths, m.radii,
                m.k, m.omega, rows,
            )
            block = zv + zs
            if self.pec_image:
                zv_i, zs_i = image_z_block(
                    np, m.los, m.his, m.mids, m.tangents, m.lengths, m.radii,
                    m.k, m.omega, rows,
                )
                block += zv_i + zs_i
            y[rows] = block @ w
        y += self.load_diag * w
        self.matvecs += 1
        if self.t_mat is not None:
            return self.t_mat.conj().T @ y
        return y

    def peak_workspace_bytes(self) -> int:
        """One tile (zv + zs + image temporaries + block) + dense vectors."""
        step = self.tile_rows or self.n
        tile = 5 * 16 * min(step, self.n) * self.n
        return tile + 16 * self.n * 4


class BandPreconditioner:
    """Banded LU on the (Z + L) band — the measured-strong M5 preconditioner.

    Built from :func:`antfieldbench.formulation.efie.z_band` (frozen-kernel
    diagonals, loads folded onto the main diagonal). ``apply`` re-solves
    the banded system per call (O(N·bw²), negligible next to matvec); a
    factor-cache (LAPACK zgbtrf/zgbtrs) is an M6 micro-optimization.
    """

    def __init__(self, model: DiscretizedModel, half_width: int) -> None:
        if half_width < 1:
            raise ValueError(f"band half_width must be >= 1, got {half_width}")
        self.half_width = min(int(half_width), max(0, model.n_segments - 1))
        self.ab = z_band(model, self.half_width)
        for ld in model.loads:
            self.ab[self.half_width, ld.segment] += ld.impedance
        if not np.all(np.isfinite(self.ab.view(np.float64))):
            raise ValueError("band preconditioner hit non-finite entries")

    def apply(self, v: np.ndarray) -> np.ndarray:
        vec = np.asarray(v, dtype=np.complex128)
        if self.half_width == 0:
            return vec / self.ab[0]
        return sla.solve_banded((self.half_width, self.half_width), self.ab, vec)
