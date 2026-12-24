"""Matrix-free PWS Exact-Kernel operator and RCM banded preconditioner
for ``AFB-EFIE-PWS-3.0``.

Never materializes the ``(2N, 2N)`` or ``(M, M)`` impedance matrices:
- :class:`PwsImpedanceOperator` evaluates row tiles of ``Z_seg`` on the fly
  through :func:`assemble_pws_segment_subblock` and projects through the
  sparse rooftop/end-cap basis ``b_ext`` plus compact end-cap border
  matrices ``(z_cw, z_cc)``.
- :class:`PwsBandPreconditioner` applies Reverse Cuthill–McKee ordering to
  the DOF-segment adjacency graph so end-cap DOFs sit next to their wire-tip
  DOFs and junction branches cluster tightly, then builds and factors only
  the ``±bw`` band of the reordered PWS operator.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as csgraph
import scipy.sparse.linalg as spla

from ...discretization.segment import DiscretizedModel
from ...formulation.pws import (
    PwsBasisData,
    assemble_pws_segment_subblock,
    build_pws_basis_and_caps,
)

__all__ = ["PwsBandPreconditioner", "PwsImpedanceOperator"]


class PwsImpedanceOperator:
    """Tiled matrix-free matvec for ``AFB-EFIE-PWS-3.0``."""

    def __init__(
        self,
        model: DiscretizedModel,
        *,
        tile_rows: int = 256,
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
                "integral and is not supported by PwsImpedanceOperator; "
                "use 'galerkin_pws' or 'gpu_metal' instead."
            )
        self.model = model
        self.basis = (
            build_pws_basis_and_caps(model, end_caps=end_caps)
            if basis is None
            else basis
        )
        self.tile_rows = max(1, int(tile_rows))
        self.exact_cylinder = bool(exact_cylinder)
        self.n_segments = model.n_segments
        self.shape = (self.basis.m_total, self.basis.m_total)
        self.matvecs = 0
        self._all_segs = np.arange(self.n_segments, dtype=np.intp)

    def peak_workspace_bytes(self) -> int:
        n = self.n_segments
        tr = min(self.tile_rows, max(1, n))
        tile_bytes = 16 * (2 * tr) * (2 * n)
        cap_bytes = self.basis.z_cw.nbytes + self.basis.z_cc.nbytes
        vec_bytes = 16 * (2 * n + self.basis.m_total) * 3
        return int(tile_bytes + cap_bytes + vec_bytes)

    def matvec(self, v: np.ndarray) -> np.ndarray:
        """Apply ``Z_dof @ v`` without materializing full ``Z_seg`` or ``Z_dof``."""
        basis = self.basis
        m = basis.m_total
        vec = np.asarray(v, dtype=np.complex128)
        if vec.shape != (m,):
            raise ValueError(f"expected vector of shape ({m},), got {vec.shape}")
        self.matvecs += 1
        if m == 0:
            return np.zeros(0, dtype=np.complex128)

        n = self.n_segments
        u = basis.b_ext_csr @ vec  # (2N,)
        y_half = np.zeros(2 * n, dtype=np.complex128)

        tr = self.tile_rows
        for i0 in range(0, n, tr):
            i1 = min(i0 + tr, n)
            obs_tile = self._all_segs[i0:i1]
            z2_tile = assemble_pws_segment_subblock(
                self.model,
                obs_tile,
                self._all_segs,
                exact_cylinder=self.exact_cylinder,
            )
            y_half[2 * i0 : 2 * i1] = z2_tile @ u

        y_dof = np.asarray(basis.b_ext_csc.T @ y_half, dtype=np.complex128)

        if basis.n_caps > 0:
            m_orig = basis.m_orig
            v_cap = vec[m_orig:]
            y_dof += basis.z_cw.T @ v_cap
            y_dof[m_orig:] += basis.z_cw @ vec + basis.z_cc @ v_cap

        if basis.load_rows:
            for l_cols, l_vals, z_l in basis.load_rows:
                w_dot = float(np.dot(l_vals, vec[l_cols].real)) + 1j * float(
                    np.dot(l_vals, vec[l_cols].imag)
                )
                y_dof[l_cols] += (z_l * w_dot) * l_vals

        return y_dof


class PwsBandPreconditioner:
    """RCM-reordered banded LU preconditioner for ``AFB-EFIE-PWS-3.0``."""

    def __init__(
        self,
        model: DiscretizedModel,
        band_width: int = 12,
        *,
        exact_cylinder: bool = True,
        end_caps: bool = True,
        basis: PwsBasisData | None = None,
    ) -> None:
        if (
            model.ground_mode == "real"
            and model.ground_impedance_mode == "sommerfeld"
        ):
            raise NotImplementedError(
                "Sommerfeld real-ground remainder is not supported by "
                "PwsBandPreconditioner; use 'galerkin_pws' or 'gpu_metal'."
            )
        self.basis = (
            build_pws_basis_and_caps(model, end_caps=end_caps)
            if basis is None
            else basis
        )
        m = self.basis.m_total
        self.size = m
        self.band_width = max(0, int(band_width))
        self._lu: spla.SuperLU | None = None
        self._diag: np.ndarray | None = None
        self.perm = np.arange(m, dtype=np.intp)
        if m == 0:
            return

        # RCM ordering places end-cap DOFs adjacent to their wire-tip interior
        # DOFs and clusters junction branches tightly within the band.
        adj = (self.basis.seg_inc_csc.T @ self.basis.seg_inc_csc).tocsr()
        self.perm = np.asarray(
            csgraph.reverse_cuthill_mckee(adj, symmetric_mode=True),
            dtype=np.intp,
        )

        bw = min(self.band_width, max(0, m - 1))
        if bw == 0:
            diag = np.empty(m, dtype=np.complex128)
            for i in range(m):
                d_idx = self.perm[i : i + 1]
                diag[i] = self.basis.eval_dof_block(
                    model, d_idx, d_idx, exact_cylinder=exact_cylinder
                )[0, 0]
            self._diag = diag
            return

        rows_list: list[np.ndarray] = []
        cols_list: list[np.ndarray] = []
        vals_list: list[np.ndarray] = []

        chunk = max(32, 2 * bw)
        for i0 in range(0, m, chunk):
            i1 = min(i0 + chunk, m)
            c0 = max(0, i0 - bw)
            c1 = min(m, i1 + bw)
            blk = self.basis.eval_dof_block(
                model,
                self.perm[i0:i1],
                self.perm[c0:c1],
                exact_cylinder=exact_cylinder,
            )
            r_idx = np.arange(i0, i1)[:, None]
            c_idx = np.arange(c0, c1)[None, :]
            mask = np.abs(r_idx - c_idx) <= bw
            lr, lc = np.nonzero(mask)
            rows_list.append(i0 + lr)
            cols_list.append(c0 + lc)
            vals_list.append(blk[lr, lc])

        rows_all = np.concatenate(rows_list)
        cols_all = np.concatenate(cols_list)
        vals_all = np.concatenate(vals_list)
        band_csc = sp.csc_matrix(
            (vals_all, (rows_all, cols_all)),
            shape=(m, m),
            dtype=np.complex128,
        )
        self._lu = spla.splu(band_csc)

    def apply(self, v: np.ndarray) -> np.ndarray:
        """Apply ``M^{-1} v`` in the original DOF ordering."""
        vec = np.asarray(v, dtype=np.complex128)
        if self.size == 0:
            return np.zeros(0, dtype=np.complex128)
        vp = vec[self.perm]
        if self._lu is not None:
            yp = self._lu.solve(vp)
        else:
            assert self._diag is not None
            yp = vp / self._diag
        out = np.empty_like(yp)
        out[self.perm] = yp
        return out
