"""Full-Wave 2.5D Multilayer Planar Grounded-Substrate MPIE MoM (AFB-15 Track B).

Pure headless NumPy/SciPy module (zero Qt/VTK/PyVista imports). Implements
Michalski–Zheng Formulation C Mixed-Potential Integral Equation (MPIE) for
metallic conductors printed on top of an arbitrary ``L``-layer grounded planar
dielectric stackup (infinite PEC ground at ``z = 0``, layers ``1..L`` up to
``z = H``, air half-space ``z > H``), plus vertical coax-probe feeds passing
through the substrate.

Conventions (frozen ``docs/NUMERICAL_CONVENTIONS.md``):
- Time dependence: ``e^{+jωt}``
- Complex permittivity: ``ε̃_l = ε₀ ε_{r,l} (1 - j tan δ_l)`` (passive ``Im ≤ 0``)
- Longitudinal wavenumber: ``k_{z,l} = sqrt(k_l² - k_ρ²)`` with ``Im(k_{z,l}) ≤ 0``
- Spectral-domain transmission-line recursion uses reflection-coefficient
  propagation ``Γ_top = Γ_bot · exp(-2 j k_{z,l} h_l)`` (bounded ``|Γ| ≤ 1``
  everywhere — zero ``tan()`` overflow even for ``k_ρ h ≫ 100``).
- Sommerfeld inverse Hankel transforms integrate on a 1st-quadrant deformed
  contour ``Im(k_ρ) > 0`` enclosing ZERO branch points or 4th-quadrant
  ``TM_0 / TE_1`` surface-wave poles, with exact quasi-static multi-image
  extraction and exact Wilton (1984) ``1/R`` triangle singularity extraction.
- Far-field patterns use exact reciprocity plane-wave transfer functions
  ``(1 + Γ^{TE/TM}(θ)) exp(+j k₀ H cos θ)`` for horizontal currents and exact
  TM current transfer ``τ_I^{TM}(z'; θ) / ε̃_r`` for vertical probes, plus exact
  residue evaluation of ``TM_0`` surface-wave power ``P_sw``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.special import jv

from ..constants import C0, EPS0, ETA0, MU0
from ..core.parallel import parallel_for_ranges
from ..model.errors import ModelGuardError
from .materials import SubstrateLayerSpec, complex_medium_params
from .rwg import (
    _BARY7,
    _NEAR_DIAM_FACTOR,
    _W7,
    RwgEdge,
    _accumulate_rwg_from_moments,
    _add_rwg_sheet_loss,
    build_rwg_basis,
    surface_sheet_impedance,
    wilton_1_over_r_triangle,
)

FORMULATION_SUBSTRATE_25D_ID = "AFB-MPIE-25D-SUBSTRATE-1.0"

__all__ = [
    "FORMULATION_SUBSTRATE_25D_ID",
    "GroundedMultilayerSlab",
    "SubstrateGreenTables",
    "assemble_substrate_25d_impedance",
    "build_inset_microstrip_patch",
    "build_stacked_substrate_patch",
    "compute_substrate_25d_far_field",
    "compute_tm0_surface_wave_power",
    "strip_finite_ground_for_25d",
]


# ---------------------------------------------------------------------------
# 1. Exact Spectral-Domain Multilayer Grounded-Slab Transmission-Line Engine
# ---------------------------------------------------------------------------


def _causal_kz(k_c: complex, k_rho: np.ndarray) -> np.ndarray:
    """Return ``k_z = sqrt(k² - k_ρ²)`` with passive branch ``Im(k_z) ≤ 0``."""
    kz = np.sqrt(k_c * k_c - k_rho * k_rho)
    # Enforce Im(kz) <= 0 everywhere; on real axis enforce Re(kz) >= 0
    flip = (kz.imag > 0.0) | ((kz.imag == 0.0) & (kz.real < 0.0))
    return np.where(flip, -kz, kz)


@dataclass(frozen=True)
class GroundedMultilayerSlab:
    """Stratified ``L``-layer grounded planar dielectric stackup over PEC ``z = 0``."""

    layers: tuple[SubstrateLayerSpec, ...]
    freq_hz: float

    @property
    def total_height_m(self) -> float:
        return float(sum(layer.thickness_m for layer in self.layers))

    @property
    def interface_heights(self) -> tuple[float, ...]:
        """Cumulative interface z-elevations ``(0.0, z_1, ..., z_L = H)``."""
        zs = [0.0]
        acc = 0.0
        for layer in self.layers:
            acc += float(layer.thickness_m)
            zs.append(acc)
        return tuple(zs)

    @property
    def top_layer(self) -> SubstrateLayerSpec:
        return self.layers[-1]

    @property
    def is_air_only(self) -> bool:
        return all(
            abs(layer.eps_r - 1.0) <= 1e-12
            and abs(layer.tan_delta) <= 1e-12
            and abs(layer.mu_r - 1.0) <= 1e-12
            for layer in self.layers
        )

    @property
    def is_lossy(self) -> bool:
        return any(layer.tan_delta > 0.0 for layer in self.layers)

    def with_conductor_elevations(
        self,
        z_levels: list[float] | tuple[float, ...],
        *,
        tol: float = 1.0e-7,
    ) -> tuple[GroundedMultilayerSlab, list[int]]:
        """Split dielectric layers so every conductor plane ``z > 0`` lies on an interface.

        Returns ``(augmented_slab, iface_indices)`` where ``iface_indices[k] ∈ {1..L'}``
        is the 1-based interface index of ``z_levels[k]`` in ``augmented_slab``.
        If any conductor sits above ``total_height_m``, appends a virtual air layer.
        """
        orig_zs = list(self.interface_heights)
        h_orig = orig_zs[-1]
        z_req = [float(z) for z in z_levels]
        if not z_req:
            return self, []

        # Fast path: single conductor on top interface z == H
        if len(z_req) == 1 and abs(z_req[0] - h_orig) <= tol:
            return self, [len(self.layers)]

        # Collect all unique sorted split heights (snapping within tol to existing boundaries)
        splits: list[float] = list(orig_zs)
        snapped_req: list[float] = []
        for zc in z_req:
            if zc <= tol:
                raise ModelGuardError(
                    f"2.5D horizontal conductor elevation z={zc * 1e3:.4f} mm must be > 0"
                )
            matched = None
            for zs in splits:
                if abs(zc - zs) <= tol:
                    matched = zs
                    break
            if matched is None:
                splits.append(zc)
                matched = zc
            snapped_req.append(matched)
        splits.sort()

        # Build sub-layers covering each consecutive split interval
        new_layers: list[SubstrateLayerSpec] = []
        for za, zb in zip(splits[:-1], splits[1:], strict=True):
            dh = zb - za
            if dh <= tol * 0.1:
                continue
            z_mid = 0.5 * (za + zb)
            if z_mid > h_orig:
                new_layers.append(
                    SubstrateLayerSpec(
                        thickness_m=dh,
                        eps_r=1.0,
                        tan_delta=0.0,
                        mu_r=1.0,
                        name="air_above",
                    )
                )
            else:
                src_layer = self.layers[-1]
                for li in range(len(self.layers)):
                    if orig_zs[li] - tol <= z_mid <= orig_zs[li + 1] + tol:
                        src_layer = self.layers[li]
                        break
                new_layers.append(
                    SubstrateLayerSpec(
                        thickness_m=dh,
                        eps_r=src_layer.eps_r,
                        tan_delta=src_layer.tan_delta,
                        mu_r=src_layer.mu_r,
                        name=src_layer.name,
                    )
                )

        aug = GroundedMultilayerSlab(layers=tuple(new_layers), freq_hz=self.freq_hz)
        aug_zs = aug.interface_heights
        iface_indices: list[int] = []
        for zm in snapped_req:
            best_i = min(range(1, len(aug_zs)), key=lambda i: abs(aug_zs[i] - zm))
            iface_indices.append(int(best_i))
        return aug, iface_indices

    def _layer_params(self) -> tuple[float, list[tuple[float, complex, complex, complex]]]:
        omega = 2.0 * math.pi * float(self.freq_hz)
        out: list[tuple[float, complex, complex, complex]] = []
        for layer in self.layers:
            eps_c, mu_c, k_c, _ = complex_medium_params(
                self.freq_hz, layer.eps_r, layer.tan_delta, layer.mu_r
            )
            out.append((float(layer.thickness_m), eps_c, mu_c, k_c))
        return omega, out

    def _tl_cascade(self, k_rho: np.ndarray) -> dict[str, Any]:
        """Exact bounded bottom-up & top-down transmission-line cascade (zero overflow).

        Uses Fresnel reflection-coefficient composition ``(r + Γ) / (1 + r Γ)`` so
        open-circuit and short-circuit layer resonances never produce ``∞ / ∞`` or ``0 / 0``.
        """
        kr = np.asarray(k_rho, dtype=np.complex128)
        omega, lparams = self._layer_params()
        n_layers = len(lparams)
        k0 = omega / C0
        kz0 = _causal_kz(complex(k0, 0.0), kr)
        z0_te = (omega * MU0) / np.where(np.abs(kz0) > 1e-30, kz0, 1e-30)
        z0_tm = kz0 / (omega * EPS0)

        kz_l: list[np.ndarray] = []
        z_te: list[np.ndarray] = []
        z_tm: list[np.ndarray] = []
        prop1: list[np.ndarray] = []
        prop2: list[np.ndarray] = []
        for h_l, eps_l, mu_l, k_l in lparams:
            kzl = _causal_kz(k_l, kr)
            kz_l.append(kzl)
            z_te.append((omega * mu_l) / np.where(np.abs(kzl) > 1e-30, kzl, 1e-30))
            z_tm.append(kzl / (omega * eps_l))
            p1 = np.exp(-1j * kzl * h_l)
            prop1.append(p1)
            prop2.append(p1 * p1)
        # Index n_layers corresponds to upper air half-space z > H
        z_te.append(z0_te)
        z_tm.append(z0_tm)

        # Fresnel reflection r_dn[idx] looking DOWN from medium idx+1 onto medium idx
        r_dn_te: list[np.ndarray] = []
        r_dn_tm: list[np.ndarray] = []
        for idx in range(n_layers):
            den_te = z_te[idx] + z_te[idx + 1]
            den_tm = z_tm[idx] + z_tm[idx + 1]
            r_dn_te.append(
                (z_te[idx] - z_te[idx + 1]) / np.where(np.abs(den_te) > 1e-30, den_te, 1e-30)
            )
            r_dn_tm.append(
                (z_tm[idx] - z_tm[idx + 1]) / np.where(np.abs(den_tm) > 1e-30, den_tm, 1e-30)
            )

        # Bottom-up sweep: gd_bot[idx] at z_{idx} inside layer idx, gd_top[idx] at z_{idx+1}
        # gd_bot[n_layers] == Gamma_air at z = H inside air half-space!
        gd_bot_te: list[np.ndarray] = [np.full(kr.shape, -1.0 + 0.0j, dtype=np.complex128)]
        gd_bot_tm: list[np.ndarray] = [np.full(kr.shape, -1.0 + 0.0j, dtype=np.complex128)]
        gd_top_te: list[np.ndarray] = []
        gd_top_tm: list[np.ndarray] = []
        for idx in range(n_layers):
            gt_te = gd_bot_te[idx] * prop2[idx]
            gt_tm = gd_bot_tm[idx] * prop2[idx]
            gd_top_te.append(gt_te)
            gd_top_tm.append(gt_tm)
            rd_te = r_dn_te[idx]
            rd_tm = r_dn_tm[idx]
            d1_te = 1.0 + rd_te * gt_te
            d1_tm = 1.0 + rd_tm * gt_tm
            gd_bot_te.append(
                (rd_te + gt_te) / np.where(np.abs(d1_te) > 1e-30, d1_te, 1e-30)
            )
            gd_bot_tm.append(
                (rd_tm + gt_tm) / np.where(np.abs(d1_tm) > 1e-30, d1_tm, 1e-30)
            )

        # Top-down sweep: gu_top[idx] at z_{idx+1} inside layer idx, gu_bot[idx] at z_{idx}
        # gu_bot[n_layers] == 0.0 (radiation condition in semi-infinite air z > H)
        gu_top_te: list[np.ndarray] = [np.zeros(kr.shape, dtype=np.complex128)] * n_layers
        gu_top_tm: list[np.ndarray] = [np.zeros(kr.shape, dtype=np.complex128)] * n_layers
        gu_bot_te: list[np.ndarray] = [np.zeros(kr.shape, dtype=np.complex128)] * (n_layers + 1)
        gu_bot_tm: list[np.ndarray] = [np.zeros(kr.shape, dtype=np.complex128)] * (n_layers + 1)
        for idx in range(n_layers - 1, -1, -1):
            ru_te = -r_dn_te[idx]
            ru_tm = -r_dn_tm[idx]
            gb_above_te = gu_bot_te[idx + 1]
            gb_above_tm = gu_bot_tm[idx + 1]
            u1_te = 1.0 + ru_te * gb_above_te
            u1_tm = 1.0 + ru_tm * gb_above_tm
            gut_te = (ru_te + gb_above_te) / np.where(np.abs(u1_te) > 1e-30, u1_te, 1e-30)
            gut_tm = (ru_tm + gb_above_tm) / np.where(np.abs(u1_tm) > 1e-30, u1_tm, 1e-30)
            gu_top_te[idx] = gut_te
            gu_top_tm[idx] = gut_tm
            gu_bot_te[idx] = gut_te * prop2[idx]
            gu_bot_tm[idx] = gut_tm * prop2[idx]

        return {
            "omega": omega,
            "n_layers": n_layers,
            "kz0": kz0,
            "kz_l": kz_l,
            "z_te": z_te,
            "z_tm": z_tm,
            "prop1": prop1,
            "r_dn_te": r_dn_te,
            "r_dn_tm": r_dn_tm,
            "gd_bot_te": gd_bot_te,
            "gd_bot_tm": gd_bot_tm,
            "gd_top_te": gd_top_te,
            "gd_top_tm": gd_top_tm,
            "gu_bot_te": gu_bot_te,
            "gu_bot_tm": gu_bot_tm,
            "gu_top_te": gu_top_te,
            "gu_top_tm": gu_top_tm,
        }

    def reflection_te_tm(
        self, k_rho: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute exact top-interface ``(Gamma_TE, Gamma_TM, Z0_TE, Z0_TM, kz0)``."""
        c = self._tl_cascade(k_rho)
        n = c["n_layers"]
        return (
            c["gd_bot_te"][n],
            c["gd_bot_tm"][n],
            c["z_te"][n],
            c["z_tm"][n],
            c["kz0"],
        )

    def _vi_pair_from_cascade(
        self,
        c: dict[str, Any],
        iface_o: int,
        iface_s: int,
        mode: str,
    ) -> np.ndarray:
        """Compute exact transmission-line voltage Green's function ``V_i(iface_o, iface_s)``."""
        z_arr = c[f"z_{mode}"]
        r_dn = c[f"r_dn_{mode}"]
        gd_bot = c[f"gd_bot_{mode}"]
        gd_top = c[f"gd_top_{mode}"]
        gu_bot = c[f"gu_bot_{mode}"]
        gu_top = c[f"gu_top_{mode}"]
        prop1 = c["prop1"]

        s = int(iface_s)
        o = int(iface_o)
        gd_ab = gd_bot[s]
        gu_ab = gu_bot[s]
        z_ab = z_arr[s]
        denom = 1.0 - gd_ab * gu_ab
        denom_safe = np.where(np.abs(denom) > 1e-30, denom, 1e-30)

        if o == s:
            return 0.5 * z_ab * (1.0 + gd_ab) * (1.0 + gu_ab) / denom_safe

        if o > s:
            u_cur = 0.5 * z_ab * (1.0 + gd_ab) / denom_safe
            for idx in range(s, o):
                u_top = u_cur * prop1[idx]
                if idx + 1 == o:
                    return (1.0 + gu_top[idx]) * u_top
                ru = -r_dn[idx]
                du = 1.0 + ru * gu_bot[idx + 1]
                u_cur = ((1.0 + ru) / np.where(np.abs(du) > 1e-30, du, 1e-30)) * u_top
            return u_cur  # pragma: no cover

        rd0 = r_dn[s - 1]
        d0 = 1.0 + rd0 * gd_top[s - 1]
        b_cur = (
            0.5
            * z_ab
            * (1.0 + rd0)
            * (1.0 + gu_ab)
            / (np.where(np.abs(d0) > 1e-30, d0, 1e-30) * denom_safe)
        )
        for idx in range(s - 1, o - 1, -1):
            a_below = b_cur * prop1[idx]
            if idx == o:
                return (1.0 + gd_bot[idx]) * a_below
            rd = r_dn[idx - 1]
            dd = 1.0 + rd * gd_top[idx - 1]
            b_cur = ((1.0 + rd) / np.where(np.abs(dd) > 1e-30, dd, 1e-30)) * a_below
        return b_cur  # pragma: no cover

    def spectral_greens_pair(
        self,
        k_rho: np.ndarray,
        iface_o: int,
        iface_s: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact Michalski–Zheng Formulation C ``(G̃_A^{xx}, G̃_q, k_{z0})`` between interfaces."""
        kr = np.asarray(k_rho, dtype=np.complex128)
        omega = 2.0 * math.pi * float(self.freq_hz)
        k0 = omega / C0
        kr_safe = np.where(np.abs(kr) < 1e-6 * k0, complex(1e-6 * k0, 0.0), kr)
        c = self._tl_cascade(kr_safe)

        v_te = self._vi_pair_from_cascade(c, iface_o, iface_s, "te")
        v_tm = self._vi_pair_from_cascade(c, iface_o, iface_s, "tm")

        g_a_tilde = v_te / (1j * omega * MU0)
        g_q_tilde = (-1j * omega * EPS0 / (kr_safe * kr_safe)) * (v_te - v_tm)
        return g_a_tilde, g_q_tilde, c["kz0"]

    def spectral_greens_top(self, k_rho: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact Michalski–Zheng Formulation C ``(G̃_A^{xx}, G̃_q, k_{z0})`` at ``z = z' = H``."""
        n = len(self.layers)
        return self.spectral_greens_pair(k_rho, n, n)

    def far_field_transfers(
        self,
        k_rho: np.ndarray,
        iface_indices: list[int],
    ) -> tuple[
        dict[int, np.ndarray],
        dict[int, np.ndarray],
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        """Singularity-free downward plane-wave voltage & Layer-1 current transfer functions.

        Returns ``(v_te_by_iface, v_tm_by_iface, l1_i_scale_tm, kz_l1, kz0)`` referenced to
        unit incident plane wave at ``z = H`` (multiply by ``exp(+j k_0 H cos θ)`` to
        reference to ``z = 0``). At ``ε_r = 1`` matches exact PEC image factors to ``1e-15``.
        """
        c = self._tl_cascade(k_rho)
        n = c["n_layers"]
        wanted = set(int(i) for i in iface_indices)

        v_te_out: dict[int, np.ndarray] = {}
        v_tm_out: dict[int, np.ndarray] = {}
        if n in wanted:
            v_te_out[n] = 1.0 + c["gd_bot_te"][n]
            v_tm_out[n] = 1.0 + c["gd_bot_tm"][n]

        a_te = np.ones(np.shape(k_rho), dtype=np.complex128)
        a_tm = np.ones(np.shape(k_rho), dtype=np.complex128)
        b0_tm = np.ones(np.shape(k_rho), dtype=np.complex128)
        for idx in range(n - 1, -1, -1):
            rd_te = c["r_dn_te"][idx]
            rd_tm = c["r_dn_tm"][idx]
            d_te = 1.0 + rd_te * c["gd_top_te"][idx]
            d_tm = 1.0 + rd_tm * c["gd_top_tm"][idx]
            b_te = ((1.0 + rd_te) / np.where(np.abs(d_te) > 1e-30, d_te, 1e-30)) * a_te
            b_tm = ((1.0 + rd_tm) / np.where(np.abs(d_tm) > 1e-30, d_tm, 1e-30)) * a_tm
            if idx == 0:
                b0_tm = b_tm
            a_te = b_te * c["prop1"][idx]
            a_tm = b_tm * c["prop1"][idx]
            if idx in wanted:
                v_te_out[idx] = (1.0 + c["gd_bot_te"][idx]) * a_te
                v_tm_out[idx] = (1.0 + c["gd_bot_tm"][idx]) * a_tm

        z_l1_tm = c["z_tm"][0]
        z_air_tm = c["z_tm"][n]
        l1_i_scale_tm = (
            (z_air_tm / np.where(np.abs(z_l1_tm) > 1e-30, z_l1_tm, 1e-30))
            * 2.0
            * b0_tm
            * c["prop1"][0]
        )
        return v_te_out, v_tm_out, l1_i_scale_tm, c["kz_l"][0], c["kz0"]

    def quasi_static_images_at(
        self,
        iface_o: int,
        iface_s: int,
        n_images: int = 8,
    ) -> tuple[complex, list[tuple[complex, float]], complex, list[tuple[complex, float]]]:
        """Return ``(a_self, a_images, q_self, q_images)`` for ``(iface_o, iface_s)``."""
        zs = self.interface_heights
        zo = zs[iface_o]
        zsrc = zs[iface_s]
        if iface_o != iface_s:
            if self.is_air_only:
                dz = abs(zo - zsrc)
                imgs = [(1.0 + 0.0j, dz), (-1.0 + 0.0j, zo + zsrc)]
                return 0.0 + 0.0j, list(imgs), 0.0 + 0.0j, list(imgs)
            return 0.0 + 0.0j, [], 0.0 + 0.0j, []

        s = int(iface_s)
        n = len(self.layers)
        below = self.layers[s - 1]
        eps_b = complex(below.eps_r, -below.eps_r * below.tan_delta)
        mu_b = float(below.mu_r)
        if s < n:
            above = self.layers[s]
            eps_a = complex(above.eps_r, -above.eps_r * above.tan_delta)
            mu_a = float(above.mu_r)
        else:
            eps_a = 1.0 + 0.0j
            mu_a = 1.0

        a_self = complex(2.0 * mu_b * mu_a / (mu_b + mu_a), 0.0)
        a_images: list[tuple[complex, float]] = [(-a_self, 2.0 * zsrc)]
        q_self = 2.0 / (eps_b + eps_a)

        if self.is_air_only:
            return (
                1.0 + 0.0j,
                [(-1.0 + 0.0j, 2.0 * zsrc)],
                1.0 + 0.0j,
                [(-1.0 + 0.0j, 2.0 * zsrc)],
            )

        if s == n:
            q_self_top, q_imgs_top = self.quasi_static_images(n_images=n_images)
            return a_self, a_images, q_self_top, q_imgs_top

        q_images: list[tuple[complex, float]] = []
        h_b = float(below.thickness_m)
        if s == 1:
            k_top = (eps_b - eps_a) / (eps_b + eps_a)
            pref = -q_self * (2.0 * eps_b / (eps_b + eps_a))
            for k_n in range(1, min(6, max(1, int(n_images))) + 1):
                w_n = pref * ((-k_top) ** (k_n - 1))
                if abs(w_n) < 1e-13:
                    break
                q_images.append((w_n, 2.0 * k_n * h_b))
        else:
            lower = self.layers[s - 2]
            eps_low = complex(lower.eps_r, -lower.eps_r * lower.tan_delta)
            k_12 = (eps_b - eps_low) / (eps_b + eps_low)
            k_top = (eps_b - eps_a) / (eps_b + eps_a)
            if abs(k_12) > 1e-13:
                pref = q_self * (2.0 * eps_b / (eps_b + eps_a))
                for k_n in range(1, min(4, int(n_images)) + 1):
                    w_n = pref * (k_12 ** k_n) * (k_top ** (k_n - 1))
                    if abs(w_n) < 1e-13:
                        break
                    q_images.append((w_n, 2.0 * k_n * h_b))
            else:
                q_images.append((-q_self, 2.0 * zsrc))
        return a_self, a_images, q_self, q_images

    def quasi_static_images(self, n_images: int = 8) -> tuple[complex, list[tuple[complex, float]]]:
        """Return ``(q_self_coeff, [(weight_n, z_dist_n), ...])`` for ``G_q`` extraction.

        For a single grounded slab ``(h, ε̃_r)``, extracts the exact electrostatic
        infinite-image series up to ``n_images`` bounces, making ``ΔG̃_q(k_ρ)`` decay
        exponentially fast for ``k_ρ h ≫ 1`` and vanish identically at ``ε_r = 1``.
        For multilayer slabs ``L ≥ 2``, extracts the exact top air-dielectric self
        singularity ``2 / (ε̃_L + 1)`` plus the first interface/ground bounce.
        """
        top = self.top_layer
        eps_top_r = complex(top.eps_r, -top.eps_r * top.tan_delta)
        q_self = 2.0 / (eps_top_r + 1.0)
        h_top = float(top.thickness_m)

        images: list[tuple[complex, float]] = []
        if len(self.layers) == 1:
            k_c = (eps_top_r - 1.0) / (eps_top_r + 1.0)
            if abs(k_c) <= 1e-13:
                # Exact air-over-PEC single image: -G_0(sqrt(rho^2 + (2h)^2))
                images.append((-1.0 + 0.0j, 2.0 * h_top))
            else:
                pref = -q_self * (2.0 * eps_top_r / (eps_top_r + 1.0))
                for n in range(1, max(1, int(n_images)) + 1):
                    w_n = pref * ((-k_c) ** (n - 1))
                    if abs(w_n) < 1e-13:
                        break
                    images.append((w_n, 2.0 * n * h_top))
        else:
            # First bounce from layer below top layer (quasi-static reflection)
            below = self.layers[-2]
            eps_below_r = complex(below.eps_r, -below.eps_r * below.tan_delta)
            k_12 = (eps_top_r - eps_below_r) / (eps_top_r + eps_below_r)
            k_top = (eps_top_r - 1.0) / (eps_top_r + 1.0)
            pref = q_self * (2.0 * eps_top_r / (eps_top_r + 1.0))
            if abs(k_12) > 1e-13:
                for n in range(1, min(4, int(n_images)) + 1):
                    w_n = pref * (k_12 ** n) * (k_top ** (n - 1))
                    if abs(w_n) < 1e-13:
                        break
                    images.append((w_n, 2.0 * n * h_top))
            else:
                # Identical adjacent layers -> bounce off total PEC ground
                h_tot = self.total_height_m
                pref_g = -q_self * (2.0 * eps_top_r / (eps_top_r + 1.0))
                for n in range(1, max(1, int(n_images)) + 1):
                    w_n = pref_g * ((-k_top) ** (n - 1))
                    if abs(w_n) < 1e-13:
                        break
                    images.append((w_n, 2.0 * n * h_tot))

        return q_self, images

    def find_tm0_pole(self) -> float | None:
        """Find dominant ``TM_0`` surface-wave pole ``k_{ρ,p} ∈ (k₀, k₀√ε_max)``."""
        if self.is_air_only or self.is_lossy:
            return None
        omega = 2.0 * math.pi * float(self.freq_hz)
        k0 = omega / C0
        eps_max = max(layer.eps_r * layer.mu_r for layer in self.layers)
        if eps_max <= 1.0 + 1e-9:
            return None
        k_hi = k0 * math.sqrt(eps_max)

        # At k_rho in (k0, k_hi), Z_down^TM is purely imaginary (+j X_down) and
        # Z_0^TM = -j gamma_0 / (omega eps0) is purely negative imaginary.
        # Pole occurs where Im(Z_down^TM + Z_0^TM) = 0 <=> Re(1 / (1 + Gamma_TM)) = 0
        # Equivalently: D(kr) = Im((1 - Gamma_TM) / (1 + Gamma_TM))? Even cleaner:
        # 1 / (Z_down^TM + Z_0^TM) has pole where (Z_down^TM + Z_0^TM) = 0.
        def _tm_disp(kr_val: float) -> float:
            gte, gtm, _, z0_tm, _ = self.reflection_te_tm(np.array([kr_val + 0j]))
            # Z_down + Z_0 = 2 Z_0 / (1 - Gamma_TM); pole <=> 1 / Gamma_TM = 0? No!
            # Gamma_TM = (Z_down - Z_0) / (Z_down + Z_0) -> pole at Z_down + Z_0 = 0
            # Since 1 + Gamma_TM = 2 Z_down / (Z_down + Z_0), its reciprocal
            # 1 / (1 + Gamma_TM) = 0.5 * (1 + Z_0 / Z_down) vanishes at Z_down + Z_0 = 0.
            val = 1.0 / (1.0 + gtm[0])
            return float(val.real)

        # Sample finely to bracket the TM0 root (nearest to k0 for thin slabs!)
        grid = np.linspace(k0 * (1.0 + 1e-7), k_hi * (1.0 - 1e-7), 64)
        vals = [_tm_disp(float(x)) for x in grid]
        for i in range(len(grid) - 1):
            if vals[i] == 0.0:
                return float(grid[i])
            if vals[i] * vals[i + 1] < 0.0:
                return float(brentq(_tm_disp, float(grid[i]), float(grid[i + 1]), xtol=1e-13 * k0))
        return None


# ---------------------------------------------------------------------------
# 2. Fast 1D Radial Tabulation of Smooth Sommerfeld Remainders
# ---------------------------------------------------------------------------


@dataclass
class SubstrateGreenTables:
    """Tabulated 1D smooth Sommerfeld remainders + quasi-static images on ``z = H``."""

    slab: GroundedMultilayerSlab
    rho_max: float
    a_self_coeff: complex
    a_images: list[tuple[complex, float]]
    q_self_coeff: complex
    q_images: list[tuple[complex, float]]
    spline_da_re: CubicSpline | None
    spline_da_im: CubicSpline | None
    spline_dq_re: CubicSpline | None
    spline_dq_im: CubicSpline | None
    tm0_pole: float | None = None

    def eval_smooth_delta_a(self, rho: np.ndarray) -> np.ndarray:
        if self.spline_da_re is None or self.spline_da_im is None:
            return np.zeros(np.shape(rho), dtype=np.complex128)
        r_cl = np.clip(np.asarray(rho, dtype=np.float64), 0.0, self.rho_max)
        return self.spline_da_re(r_cl) + 1j * self.spline_da_im(r_cl)

    def eval_smooth_delta_q(self, rho: np.ndarray) -> np.ndarray:
        if self.spline_dq_re is None or self.spline_dq_im is None:
            return np.zeros(np.shape(rho), dtype=np.complex128)
        r_cl = np.clip(np.asarray(rho, dtype=np.float64), 0.0, self.rho_max)
        return self.spline_dq_re(r_cl) + 1j * self.spline_dq_im(r_cl)

    def eval_full_a(self, rho: np.ndarray) -> np.ndarray:
        """Full spatial ``G_A^{xx}(ρ)`` (strictly for ``ρ > 0``)."""
        r = np.asarray(rho, dtype=np.float64)
        k0 = 2.0 * math.pi * float(self.slab.freq_hz) / C0
        inv4pi = 1.0 / (4.0 * math.pi)
        out = self.a_self_coeff * np.exp(-1j * k0 * r) * (inv4pi / np.maximum(r, 1e-30))
        for w_n, d_n in self.a_images:
            rn = np.sqrt(r * r + d_n * d_n)
            out = out + w_n * np.exp(-1j * k0 * rn) * (inv4pi / rn)
        return out + self.eval_smooth_delta_a(r)

    def eval_full_q(self, rho: np.ndarray) -> np.ndarray:
        """Full spatial ``G_q(ρ)`` (strictly for ``ρ > 0``)."""
        r = np.asarray(rho, dtype=np.float64)
        k0 = 2.0 * math.pi * float(self.slab.freq_hz) / C0
        inv4pi = 1.0 / (4.0 * math.pi)
        out = self.q_self_coeff * np.exp(-1j * k0 * r) * (inv4pi / np.maximum(r, 1e-30))
        for w_n, d_n in self.q_images:
            rn = np.sqrt(r * r + d_n * d_n)
            out = out + w_n * np.exp(-1j * k0 * rn) * (inv4pi / rn)
        return out + self.eval_smooth_delta_q(r)


def build_substrate_green_tables(
    slab: GroundedMultilayerSlab,
    rho_max: float,
    *,
    n_rho: int = 160,
    iface_o: int | None = None,
    iface_s: int | None = None,
    tm0_pole: float | None = None,
    compute_tm0: bool = True,
) -> SubstrateGreenTables:
    """Build 1D cubic-spline tables for smooth remainders ``ΔG_A^{xx}(ρ)`` and ``ΔG_q(ρ)``.

    Supports both same-plane (``iface_o == iface_s``, default top interface ``L``) and
    cross-plane multi-elevation (``iface_o != iface_s``) horizontal conductors.
    """
    n_layers = len(slab.layers)
    io = n_layers if iface_o is None else int(iface_o)
    isrc = n_layers if iface_s is None else int(iface_s)
    h_tot = slab.total_height_m
    rmax = max(float(rho_max) * 1.05, 0.25 * (C0 / float(slab.freq_hz)), 4.0 * h_tot)

    a_self, a_images, q_self, q_images = slab.quasi_static_images_at(io, isrc, n_images=8)

    if slab.is_air_only:
        return SubstrateGreenTables(
            slab=slab,
            rho_max=rmax,
            a_self_coeff=a_self,
            a_images=a_images,
            q_self_coeff=q_self,
            q_images=q_images,
            spline_da_re=None,
            spline_da_im=None,
            spline_dq_re=None,
            spline_dq_im=None,
            tm0_pole=None,
        )

    k0 = 2.0 * math.pi * float(slab.freq_hz) / C0
    eps_max = max(layer.eps_r * layer.mu_r for layer in slab.layers)
    k_max = k0 * math.sqrt(eps_max)

    # 1st-quadrant deformed contour avoiding branch points & 4th-quadrant surface-wave poles.
    # Bound delta * rmax <= 0.6 so J_0(k_rho * rho) stays O(1) everywhere (zero overflow!).
    delta = min(0.22 * k0, 0.60 / max(rmax, 1e-6))
    delta = max(delta, 1e-3 * k0)
    k_join = k_max + 0.45 * k0

    def _gl_seg(z0: complex, z1: complex, n_pts: int) -> tuple[np.ndarray, np.ndarray]:
        gx, gw = np.polynomial.legendre.leggauss(n_pts)
        t = 0.5 * (gx + 1.0)
        z = z0 + (z1 - z0) * t
        dz = 0.5 * (z1 - z0) * gw
        return z, dz

    # 3 deformed contour legs in 1st quadrant
    z1, dz1 = _gl_seg(0.0 + 0.0j, 0.5 * k0 + 1j * delta, 24)
    z2, dz2 = _gl_seg(0.5 * k0 + 1j * delta, k_join + 1j * delta, 56)
    z3, dz3 = _gl_seg(k_join + 1j * delta, k_join + 0.0j, 20)

    # Real-axis tail [k_join, k_end] split geometrically (converges exponentially with k_rho*h)
    h_min = min(layer.thickness_m for layer in slab.layers)
    zs = slab.interface_heights
    dz_sep = abs(zs[io] - zs[isrc])
    decay_scale = min(h_min, dz_sep) if io != isrc and dz_sep > 1e-7 else h_min
    k_step1 = k_join + max(4.0 * k0, 2.0 / max(decay_scale, 1e-5))
    k_step2 = k_join + max(18.0 * k0, 12.0 / max(decay_scale, 1e-5))
    k_end = k_join + max(80.0 * k0, 48.0 / max(decay_scale, 1e-5))
    z4, dz4 = _gl_seg(k_join + 0j, k_step1 + 0j, 36)
    z5, dz5 = _gl_seg(k_step1 + 0j, k_step2 + 0j, 36)
    z6, dz6 = _gl_seg(k_step2 + 0j, k_end + 0j, 32)

    kr_all = np.concatenate([z1, z2, z3, z4, z5, z6])
    dkr_all = np.concatenate([dz1, dz2, dz3, dz4, dz5, dz6])

    g_a_tilde, g_q_tilde, kz0 = slab.spectral_greens_pair(kr_all, io, isrc)
    inv_2jkz0 = 1.0 / (2j * kz0)

    # Subtract exact quasi-static spectral images
    g_a_qs = a_self * inv_2jkz0
    for w_n, d_n in a_images:
        g_a_qs = g_a_qs + w_n * np.exp(-1j * kz0 * d_n) * inv_2jkz0

    g_q_qs = q_self * inv_2jkz0
    for w_n, d_n in q_images:
        g_q_qs = g_q_qs + w_n * np.exp(-1j * kz0 * d_n) * inv_2jkz0

    dg_a = g_a_tilde - g_a_qs
    dg_q = g_q_tilde - g_q_qs

    # Radial tabulation grid: finer sinh clustering near rho = 0 for cross-plane smooth peaks
    n_pts_rho = max(64, int(n_rho) if io == isrc else max(200, int(n_rho)))
    s = np.linspace(0.0, 1.0, n_pts_rho)
    if io != isrc:
        alpha = 4.5
        rho_grid = rmax * (np.sinh(alpha * s) / math.sinh(alpha))
    else:
        rho_grid = rmax * (0.25 * s * s + 0.75 * s)
    rho_grid[0] = 0.0
    rho_grid[-1] = rmax

    # Vectorized Hankel inverse transform: (1 / 2π) ∫ ΔG̃(k_ρ) J_0(k_ρ ρ) k_ρ dk_ρ
    j0_mat = jv(0, kr_all[:, None] * rho_grid[None, :])  # (N_k, N_rho)
    w_k = (kr_all * dkr_all) / (2.0 * math.pi)
    da_vals = (w_k * dg_a) @ j0_mat
    dq_vals = (w_k * dg_q) @ j0_mat

    pole = tm0_pole if tm0_pole is not None else (slab.find_tm0_pole() if compute_tm0 else None)
    return SubstrateGreenTables(
        slab=slab,
        rho_max=rmax,
        a_self_coeff=a_self,
        a_images=a_images,
        q_self_coeff=q_self,
        q_images=q_images,
        spline_da_re=CubicSpline(rho_grid, da_vals.real),
        spline_da_im=CubicSpline(rho_grid, da_vals.imag),
        spline_dq_re=CubicSpline(rho_grid, dq_vals.real),
        spline_dq_im=CubicSpline(rho_grid, dq_vals.imag),
        tm0_pole=pole,
    )


# ---------------------------------------------------------------------------
# 3. 2.5D Multilayer RWG Impedance Assembly (Horizontal Metal + Vertical Probes)
# ---------------------------------------------------------------------------


def _eval_kernel_moments_25d(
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
    k0: float,
    self_coeff: complex,
    images: list[tuple[complex, float]],
    delta_fn,
    *,
    compute_vec: bool,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Compute triangle-pair moments for horizontal 2.5D kernel ``G_A^{xx}`` or ``G_q``."""
    inv4pi = 1.0 / (4.0 * math.pi)
    diff_c = cents_o[:, None, :] - cents_s[None, :, :]
    rho_c = np.hypot(diff_c[:, :, 0], diff_c[:, :, 1])
    aa = np.outer(areas_o, areas_s)

    # Far-pair centroid kernel
    g_c = np.where(
        rho_c > 1e-14,
        self_coeff * np.exp(-1j * k0 * rho_c) * (inv4pi / np.maximum(rho_c, 1e-30)),
        0.0,
    )
    for w_n, d_n in images:
        rn = np.sqrt(rho_c * rho_c + d_n * d_n)
        g_c = g_c + w_n * np.exp(-1j * k0 * rn) * (inv4pi / rn)
    g_c = g_c + delta_fn(rho_c)

    s0 = aa * g_c
    if compute_vec:
        sm = s0[:, :, None] * cents_o[:, None, :]
        sn = s0[:, :, None] * cents_s[None, :, :]
        d_dot = s0 * (cents_o @ cents_s.T)
    else:
        sm = sn = d_dot = None

    # Near-pair Wilton 1/R self-extraction + 7-pt Dunavant on smooth & image parts
    d_max = np.maximum(diam_o[:, None], diam_s[None, :])
    r_3d = np.linalg.norm(diff_c, axis=-1)
    ni, nj = np.where(r_3d < _NEAR_DIAM_FACTOR * d_max)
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
        chunk = 2048

        def _near_chunk(c0: int, c1: int) -> None:
            ti = ni[c0:c1]
            tj = nj[c0:c1]
            obs = qpts_o[ti]
            src = qpts_s[tj]
            v0j = v0_s[tj][:, None, :]
            v1j = v1_s[tj][:, None, :]
            v2j = v2_s[tj][:, None, :]
            if abs(self_coeff) > 1e-18:
                is_st, ir_st = wilton_1_over_r_triangle(obs, v0j, v1j, v2j)
                is_st = is_st * (self_coeff * inv4pi)
                ir_st = ir_st * (self_coeff * inv4pi)
            else:
                is_st = np.zeros(obs.shape[:2], dtype=np.complex128)
                ir_st = np.zeros(obs.shape, dtype=np.complex128)

            df = obs[:, :, None, :] - src[:, None, :, :]
            rn = np.linalg.norm(df, axis=-1)
            rhon = np.hypot(df[..., 0], df[..., 1])
            if abs(self_coeff) > 1e-18:
                g_sm = np.where(
                    rn > 1.0e-14,
                    self_coeff * np.expm1(-1j * k0 * rn) * (inv4pi / np.maximum(rn, 1.0e-30)),
                    self_coeff * (-1j * k0 * inv4pi),
                )
            else:
                g_sm = np.zeros(rn.shape, dtype=np.complex128)
            # Extract exact Wilton 1/R on near quasi-static images (crucial for thin PCB
            # substrates and close stacked PCBs where d_n < triangle diameter!).
            d_max_c = float(np.max(d_max[ti, tj]))
            dz_src_minus_obs = v0j[:, :, 2:3] - obs[:, 0:1, 2:3]  # (C, 1, 1)
            for w_n, d_n in images:
                r_im = np.sqrt(rhon * rhon + d_n * d_n)
                if d_n < _NEAR_DIAM_FACTOR * d_max_c:
                    z_shift = np.zeros((ti.size, 1, 3), dtype=np.float64)
                    z_shift[:, :, 2:3] = dz_src_minus_obs + d_n
                    is_im, ir_im = wilton_1_over_r_triangle(
                        obs, v0j - z_shift, v1j - z_shift, v2j - z_shift
                    )
                    is_st = is_st + (w_n * inv4pi) * is_im
                    if compute_vec:
                        ir_im_phys = ir_im + z_shift * is_im[..., None]
                        ir_st = ir_st + (w_n * inv4pi) * ir_im_phys
                    g_sm = g_sm + w_n * np.expm1(-1j * k0 * r_im) * (
                        inv4pi / np.maximum(r_im, 1.0e-30)
                    )
                else:
                    g_sm = g_sm + w_n * np.exp(-1j * k0 * r_im) * (inv4pi / r_im)
            g_sm = g_sm + delta_fn(rhon)

            aj = areas_s[tj]
            is_tot = is_st + aj[:, None] * (g_sm @ _W7)
            ai = areas_o[ti]
            s0[ti, tj] = ai * (is_tot @ _W7)
            if compute_vec and sm is not None and sn is not None and d_dot is not None:
                ir_tot = ir_st + aj[:, None, None] * np.einsum("cpq,q,cqd->cpd", g_sm, _W7, src)
                sm[ti, tj] = ai[:, None] * np.einsum("p,cp,cpd->cd", _W7, is_tot, obs)
                sn[ti, tj] = ai[:, None] * np.einsum("p,cpd->cd", _W7, ir_tot)
                d_dot[ti, tj] = ai * np.einsum("p,cpd,cpd->c", _W7, obs, ir_tot)

        parallel_for_ranges(int(ni.size), chunk, _near_chunk, min_blocks=2)

    return s0, sm, sn, d_dot


def _accumulate_scalar_only(
    z_mat: np.ndarray,
    edges: list[RwgEdge],
    areas: np.ndarray,
    s0_q: np.ndarray,
    c_s: complex,
) -> None:
    """Accumulate scalar-potential ``c_s * ∬ (∇·f_m)(∇'·f_n) G_q dS' dS`` into ``z_mat``."""
    m = len(edges)
    tp = np.array([e.t_plus for e in edges], dtype=np.int64)
    tm = np.array([e.t_minus for e in edges], dtype=np.int64)
    el = np.array([e.length for e in edges], dtype=np.float64)
    hm = tm >= 0
    stm = np.where(hm, tm, 0)
    ap = areas[tp]
    am = areas[stm]

    a_terms = [
        t
        for t in (
            (tp, +el / ap, np.ones(m, dtype=np.float64)),
            (stm, -el / am, hm.astype(np.float64)),
        )
        if np.any(t[2])
    ]
    for ta, sa, ma in a_terms:
        wa = sa * ma
        s0_t = s0_q[ta]
        for tb, sb, mb in a_terms:
            wb = sb * mb
            z_mat += (c_s * (wa[:, None] * wb[None, :])) * s0_t[:, tb]


def strip_finite_ground_for_25d(
    verts: np.ndarray,
    tris: np.ndarray,
    edges: list[RwgEdge],
    feeds: list[tuple[int, complex]],
    *,
    z0_tol: float = 1.0e-6,
    meta: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[RwgEdge], list[tuple[int, complex]], bool]:
    """Strip explicit ``z = 0`` finite ground-plate triangles for 2.5D infinite-PEC slab MoM.

    If a 3D planar template (e.g. ``patch_ground``, ``stacked_patch_array``,
    ``patch_seq_rot_array``, ``sotm_phased_array``) includes both a horizontal
    ground sheet at ``z = 0`` and radiating patch(es) + vertical probes above ``z = 0``,
    the infinite PEC ground plane is already built into the 2.5D multilayer Green's
    function. Removing the ``z = 0`` sheet triangles avoids double-counting the ground,
    creates grounded half-RWG base edges where vertical probes touch ``z = 0``, and
    remaps ``feeds`` (and ``meta["port_edge_groups"]`` when ``meta`` is provided).
    If no triangles lie flat on ``z = 0`` (e.g. planar inset-fed patch already at ``z = H``),
    returns the mesh unchanged.
    """
    v = np.asarray(verts, dtype=np.float64)
    t = np.asarray(tris, dtype=np.int64)
    tri_z = v[t, 2]
    is_gnd_tri = np.max(np.abs(tri_z), axis=1) <= z0_tol
    if not bool(np.any(is_gnd_tri)):
        return v, t, edges, feeds, False

    cents_old = (v[t[:, 0]] + v[t[:, 1]] + v[t[:, 2]]) / 3.0

    def _capture_feed(ei: int, val: complex) -> tuple[tuple[int, int], complex, np.ndarray]:
        e = edges[ei]
        vk = (min(e.u, e.v), max(e.u, e.v))
        emid = 0.5 * (v[e.u] + v[e.v])
        flow = (
            cents_old[e.t_minus] - cents_old[e.t_plus]
            if e.t_minus >= 0
            else emid - cents_old[e.t_plus]
        )
        return (vk, complex(val), flow)

    feed_vkeys = [_capture_feed(ei, val) for ei, val in feeds]
    orig_groups = (
        meta.get("port_edge_groups")
        if (isinstance(meta, dict) and isinstance(meta.get("port_edge_groups"), list))
        else None
    )
    captured_groups: list[list[tuple[tuple[int, int], complex, np.ndarray]]] | None = (
        [[_capture_feed(ei, val) for ei, val in grp] for grp in orig_groups]
        if orig_groups is not None
        else None
    )

    keep_tris = t[~is_gnd_tri]
    used_v = np.unique(keep_tris.ravel())
    v_remap = np.full(len(v), -1, dtype=np.int64)
    v_remap[used_v] = np.arange(len(used_v), dtype=np.int64)
    new_verts = v[used_v]
    new_tris = v_remap[keep_tris]
    new_edges = build_rwg_basis(new_verts, new_tris, grounded_z0=True, z0_tol=z0_tol)

    cents_new = (
        new_verts[new_tris[:, 0]] + new_verts[new_tris[:, 1]] + new_verts[new_tris[:, 2]]
    ) / 3.0
    edge_lookup: dict[tuple[int, int], int] = {}
    for ni, e in enumerate(new_edges):
        edge_lookup[(min(e.u, e.v), max(e.u, e.v))] = ni

    def _remap_one(
        rec: tuple[tuple[int, int], complex, np.ndarray],
    ) -> tuple[int, complex] | None:
        (u_o, v_o), val, flow_old = rec
        un, vn = int(v_remap[u_o]), int(v_remap[v_o])
        if un < 0 or vn < 0:
            return None
        ni = edge_lookup.get((min(un, vn), max(un, vn)))
        if ni is None:
            return None
        en = new_edges[ni]
        emid = 0.5 * (new_verts[en.u] + new_verts[en.v])
        flow_new = (
            cents_new[en.t_minus] - cents_new[en.t_plus]
            if en.t_minus >= 0
            else emid - cents_new[en.t_plus]
        )
        sgn = 1.0 if float(np.dot(flow_old, flow_new)) >= 0.0 else -1.0
        return (ni, complex(sgn * val))

    new_feeds: list[tuple[int, complex]] = []
    for rec in feed_vkeys:
        mapped = _remap_one(rec)
        if mapped is not None:
            new_feeds.append(mapped)

    if captured_groups is not None and isinstance(meta, dict):
        new_groups: list[list[tuple[int, complex]]] = []
        for grp in captured_groups:
            m_grp = [m for rec in grp if (m := _remap_one(rec)) is not None]
            if m_grp:
                new_groups.append(m_grp)
        if new_groups:
            meta["port_edge_groups"] = new_groups

    return new_verts, new_tris, new_edges, new_feeds, True


def assemble_substrate_25d_impedance(
    verts: np.ndarray,
    tris: np.ndarray,
    edges: list[RwgEdge],
    freq_hz: float,
    slab: GroundedMultilayerSlab,
    *,
    sigma_s_per_m: float | None = None,
) -> tuple[np.ndarray, float, SubstrateGreenTables]:
    """Assemble ``(M, M)`` 2.5D multilayer grounded-substrate RWG MPIE impedance matrix.

    Supports:
    - Pure horizontal planar conductors at ``z = H`` (exact Michalski–Zheng Formulation C:
      ``G_A^{xx}(ρ)`` + ``G_q(ρ)`` via 1st-quadrant Sommerfeld contour + Wilton ``1/R``);
    - Mixed horizontal patch (``z = H``) + vertical coax-probe strips (``0 ≤ z ≤ H``)
      with grounded half-RWG base edges at ``z = 0``.
    """
    m = len(edges)
    if m == 0:
        tables = build_substrate_green_tables(slab, 0.1)
        return np.zeros((0, 0), dtype=np.complex128), 0.0, tables

    omega = 2.0 * math.pi * float(freq_hz)
    k0 = omega / C0
    c_v = 1j * omega * MU0 / 4.0
    c_s = 1.0 / (1j * omega * EPS0)

    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    areas = 0.5 * np.linalg.norm(cross, axis=-1)
    normals = cross / np.maximum(2.0 * areas[:, None], 1e-30)
    cents = (v0 + v1 + v2) / 3.0
    diam = np.maximum(
        np.maximum(np.linalg.norm(v1 - v0, axis=-1), np.linalg.norm(v2 - v1, axis=-1)),
        np.linalg.norm(v0 - v2, axis=-1),
    )

    # Determine horizontal span for radial Sommerfeld tabulation
    xy_span = float(
        np.hypot(verts[:, 0].max() - verts[:, 0].min(), verts[:, 1].max() - verts[:, 1].min())
    )
    rho_tab = max(xy_span, 1e-4)

    # Classify triangles as horizontal (at one or more z_g > 0 planes) vs vertical/probe
    is_horiz = np.abs(normals[:, 2]) >= 0.7
    h_idx_all = np.flatnonzero(is_horiz)
    v_idx = np.flatnonzero(~is_horiz)
    has_vertical = bool(v_idx.size > 0)

    # Cluster horizontal triangles by exact elevation z_g (supports embedded & stacked multi-PCB!)
    z_groups: list[tuple[float, np.ndarray]] = []
    if h_idx_all.size > 0:
        hz_vals = cents[h_idx_all, 2]
        order = np.argsort(hz_vals)
        cur_grp: list[int] = [int(h_idx_all[order[0]])]
        cur_z = float(hz_vals[order[0]])
        for k_ord in order[1:]:
            ti = int(h_idx_all[k_ord])
            zv = float(hz_vals[k_ord])
            if abs(zv - cur_z) > 1.0e-6:
                arr = np.asarray(cur_grp, dtype=np.int64)
                z_groups.append((float(np.mean(cents[arr, 2])), arr))
                cur_grp = [ti]
                cur_z = zv
            else:
                cur_grp.append(ti)
        arr = np.asarray(cur_grp, dtype=np.int64)
        z_groups.append((float(np.mean(cents[arr, 2])), arr))

    eff_slab, iface_ids = slab.with_conductor_elevations([zg for zg, _ in z_groups])
    n_groups = len(z_groups)
    tm0_pole = eff_slab.find_tm0_pole()

    # Build 1D Sommerfeld remainder tables for every unique horizontal plane pair (a <= b)
    pair_tables: dict[tuple[int, int], SubstrateGreenTables] = {}
    for a in range(n_groups):
        for b in range(a, n_groups):
            pair_tables[(a, b)] = build_substrate_green_tables(
                eff_slab,
                rho_tab,
                iface_o=iface_ids[a],
                iface_s=iface_ids[b],
                tm0_pole=tm0_pole,
                compute_tm0=False,
            )
    tables = pair_tables[(0, 0)] if n_groups > 0 else build_substrate_green_tables(slab, rho_tab)

    n_tri = len(tris)
    z_mat = np.zeros((m, m), dtype=np.complex128)

    if not has_vertical and n_groups == 1:
        # Fast path: single-elevation planar horizontal metal (100% exact Formulation C)
        s0_a, sm_a, sn_a, dd_a = _eval_kernel_moments_25d(
            v0, v1, v2, areas, cents, diam,
            v0, v1, v2, areas, cents, diam,
            k0, tables.a_self_coeff, tables.a_images, tables.eval_smooth_delta_a,
            compute_vec=True,
        )
        assert sm_a is not None and sn_a is not None and dd_a is not None
        _accumulate_rwg_from_moments(
            z_mat, edges, verts, areas, s0_a, sm_a, sn_a, dd_a, c_v, 0.0j
        )

        s0_q, _, _, _ = _eval_kernel_moments_25d(
            v0, v1, v2, areas, cents, diam,
            v0, v1, v2, areas, cents, diam,
            k0, tables.q_self_coeff, tables.q_images, tables.eval_smooth_delta_q,
            compute_vec=False,
        )
        _accumulate_scalar_only(z_mat, edges, areas, s0_q, c_s)
    else:
        # Multi-elevation horizontal planes (embedded PCB / stacked multi-PCB) and/or
        # vertical SMA launcher / coax probe inside bottom Layer 1 (0 <= z <= h_1).
        s0_a = np.zeros((n_tri, n_tri), dtype=np.complex128)
        sm_a = np.zeros((n_tri, n_tri, 3), dtype=np.complex128)
        sn_a = np.zeros((n_tri, n_tri, 3), dtype=np.complex128)
        dd_a = np.zeros((n_tri, n_tri), dtype=np.complex128)
        s0_q = np.zeros((n_tri, n_tri), dtype=np.complex128)

        # (1) Horizontal-to-horizontal blocks for all plane pairs (a, b) via exact 2.5D tables
        for a in range(n_groups):
            ia = z_groups[a][1]
            for b in range(a, n_groups):
                ib = z_groups[b][1]
                tbl = pair_tables[(a, b)]
                b_s0a, b_sma, b_sna, b_dda = _eval_kernel_moments_25d(
                    v0[ia], v1[ia], v2[ia], areas[ia], cents[ia], diam[ia],
                    v0[ib], v1[ib], v2[ib], areas[ib], cents[ib], diam[ib],
                    k0, tbl.a_self_coeff, tbl.a_images, tbl.eval_smooth_delta_a,
                    compute_vec=True,
                )
                assert b_sma is not None and b_sna is not None and b_dda is not None
                b_s0q, _, _, _ = _eval_kernel_moments_25d(
                    v0[ia], v1[ia], v2[ia], areas[ia], cents[ia], diam[ia],
                    v0[ib], v1[ib], v2[ib], areas[ib], cents[ib], diam[ib],
                    k0, tbl.q_self_coeff, tbl.q_images, tbl.eval_smooth_delta_q,
                    compute_vec=False,
                )
                ix_ab = np.ix_(ia, ib)
                s0_a[ix_ab] = b_s0a
                sm_a[ix_ab] = b_sma
                sn_a[ix_ab] = b_sna
                dd_a[ix_ab] = b_dda
                s0_q[ix_ab] = b_s0q
                if a != b:
                    ix_ba = np.ix_(ib, ia)
                    s0_a[ix_ba] = b_s0a.T
                    sm_a[ix_ba] = np.transpose(b_sna, (1, 0, 2))
                    sn_a[ix_ba] = np.transpose(b_sma, (1, 0, 2))
                    dd_a[ix_ba] = b_dda.T
                    s0_q[ix_ba] = b_s0q.T

        if has_vertical:
            # Vertical feed tab / probe resides inside bottom substrate layer (0 <= z <= h_v)
            l1 = eff_slab.layers[0]
            h_v = float(l1.thickness_m)
            _, _, k_sub, _ = complex_medium_params(freq_hz, l1.eps_r, l1.tan_delta, l1.mu_r)
            eps_sub_r = complex(l1.eps_r, -l1.eps_r * l1.tan_delta)
            if len(eff_slab.layers) > 1:
                l2 = eff_slab.layers[1]
                eps_ab_r = complex(l2.eps_r, -l2.eps_r * l2.tan_delta)
            else:
                eps_ab_r = 1.0 + 0.0j
            k_diel = (eps_sub_r - eps_ab_r) / (eps_sub_r + eps_ab_r)
            inv4pi = 1.0 / (4.0 * math.pi)
            tbl_00 = pair_tables[(0, 0)] if n_groups > 0 else tables

            qpts_all = (
                _BARY7[None, :, 0:1] * v0[:, None, :]
                + _BARY7[None, :, 1:2] * v1[:, None, :]
                + _BARY7[None, :, 2:3] * v2[:, None, :]
            )

            # (2) Vertical-to-vertical pairs (inside bottom Layer 1: 0 <= z, z' <= h_v)
            img_z = np.array([1.0, 1.0, -1.0], dtype=np.float64)
            n_v_img = 0 if abs(k_diel) <= 1e-13 else 4
            for ti in v_idx:
                obs = qpts_all[ti]
                ai = float(areas[ti])
                for tj in v_idx:
                    src = qpts_all[tj]
                    aj = float(areas[tj])
                    v0j = v0[tj][None, :]
                    v1j = v1[tj][None, :]
                    v2j = v2[tj][None, :]
                    is_st, ir_st = wilton_1_over_r_triangle(obs, v0j, v1j, v2j)
                    is_st *= inv4pi
                    ir_st *= inv4pi

                    v0i, v1i, v2i = v0j * img_z, v1j * img_z, v2j * img_z
                    is_im0, ir_im0 = wilton_1_over_r_triangle(obs, v0i, v1i, v2i)
                    is_im0 *= inv4pi
                    ir_im0 = (ir_im0 * img_z[None, :]) * inv4pi

                    df = obs[:, None, :] - src[None, :, :]
                    rn = np.linalg.norm(df, axis=-1)
                    rhon_sq = df[..., 0] ** 2 + df[..., 1] ** 2
                    g_dir_sm = np.where(
                        rn > 1e-14,
                        np.expm1(-1j * k_sub * rn) * (inv4pi / np.maximum(rn, 1e-30)),
                        -1j * k_sub * inv4pi,
                    )
                    src_img = src * img_z[None, :]
                    r_i = np.linalg.norm(obs[:, None, :] - src_img[None, :, :], axis=-1)
                    g_img_sm = np.where(
                        r_i > 1e-14,
                        np.expm1(-1j * k_sub * r_i) * (inv4pi / np.maximum(r_i, 1e-30)),
                        -1j * k_sub * inv4pi,
                    )

                    is_a = (is_st + is_im0) + aj * ((g_dir_sm + g_img_sm) @ _W7)
                    ir_a = (ir_st + ir_im0) + aj * np.einsum(
                        "pq,q,qd->pd", g_dir_sm + g_img_sm, _W7, src
                    )
                    s0_a[ti, tj] = ai * np.sum(_W7 * is_a)
                    sm_a[ti, tj] = ai * np.einsum("p,p,pd->d", _W7, is_a, obs)
                    sn_a[ti, tj] = ai * np.einsum("p,pd->d", _W7, ir_a)
                    dd_a[ti, tj] = ai * np.einsum("p,pd,pd->", _W7, obs, ir_a)

                    g_q_rem = g_dir_sm - g_img_sm
                    if n_v_img > 0:
                        z_o = obs[:, 2:3]
                        z_s = src[None, :, 2]
                        for n_b in range(1, n_v_img + 1):
                            wk = (-k_diel) ** n_b
                            if abs(wk) < 1e-12:
                                break
                            for sgn_n in (+1.0, -1.0):
                                dz1 = z_o - z_s + sgn_n * (2.0 * n_b * h_v)
                                dz2 = z_o + z_s + sgn_n * (2.0 * n_b * h_v)
                                r1 = np.sqrt(rhon_sq + dz1 * dz1)
                                r2 = np.sqrt(rhon_sq + dz2 * dz2)
                                g_q_rem = g_q_rem + wk * (
                                    np.exp(-1j * k_sub * r1) * (inv4pi / np.maximum(r1, 1e-30))
                                    - np.exp(-1j * k_sub * r2) * (inv4pi / np.maximum(r2, 1e-30))
                                )
                    is_q = ((is_st - is_im0) + aj * (g_q_rem @ _W7)) / eps_sub_r
                    s0_q[ti, tj] = ai * np.sum(_W7 * is_q)

            # (3) Vertical-to-horizontal scalar coupling across all horizontal elevation groups
            for g_idx, (_, h_idx_g) in enumerate(z_groups):
                tbl_0g = pair_tables[(0, g_idx)]
                for ti in v_idx:
                    obs_v = qpts_all[ti]
                    ai = float(areas[ti])
                    z_frac_q = np.clip(obs_v[:, 2] / max(h_v, 1e-12), 0.0, 1.0)
                    for tj in h_idx_g:
                        src_h = qpts_all[tj]
                        aj = float(areas[tj])
                        if g_idx == 0:
                            dist_c = float(np.linalg.norm(cents[ti] - cents[tj]))
                            if dist_c < _NEAR_DIAM_FACTOR * max(float(diam[ti]), float(diam[tj])):
                                v0h, v1h, v2h = v0[tj][None, :], v1[tj][None, :], v2[tj][None, :]
                                is_st, _ = wilton_1_over_r_triangle(obs_v, v0h, v1h, v2h)
                                is_st = is_st * (tbl_00.q_self_coeff * inv4pi)
                                is_im, _ = wilton_1_over_r_triangle(
                                    obs_v, v0h * img_z, v1h * img_z, v2h * img_z
                                )
                                is_im = is_im * (tbl_00.q_self_coeff * inv4pi)

                                df = obs_v[:, None, :] - src_h[None, :, :]
                                rn = np.linalg.norm(df, axis=-1)
                                rhon_sq = df[..., 0] ** 2 + df[..., 1] ** 2
                                rhon = np.sqrt(rhon_sq)
                                g_sm = np.where(
                                    rn > 1e-14,
                                    tbl_00.q_self_coeff
                                    * np.expm1(-1j * k0 * rn)
                                    * (inv4pi / np.maximum(rn, 1e-30)),
                                    tbl_00.q_self_coeff * (-1j * k0 * inv4pi),
                                )
                                src_h_img = src_h * img_z[None, :]
                                r_hi = np.linalg.norm(
                                    obs_v[:, None, :] - src_h_img[None, :, :], axis=-1
                                )
                                g_sm = g_sm - np.where(
                                    r_hi > 1e-14,
                                    tbl_00.q_self_coeff
                                    * np.expm1(-1j * k0 * r_hi)
                                    * (inv4pi / np.maximum(r_hi, 1e-30)),
                                    tbl_00.q_self_coeff * (-1j * k0 * inv4pi),
                                )
                                for n_b in range(1, n_v_img + 1):
                                    wk = tbl_00.q_self_coeff * ((-k_diel) ** n_b)
                                    if abs(wk) < 1e-12:
                                        break
                                    z_o = obs_v[:, 2:3]
                                    r_p = np.sqrt(rhon_sq + ((2 * n_b + 1) * h_v - z_o) ** 2)
                                    r_m = np.sqrt(rhon_sq + ((2 * n_b + 1) * h_v + z_o) ** 2)
                                    g_sm = g_sm + wk * (
                                        np.exp(-1j * k0 * r_p) * (inv4pi / np.maximum(r_p, 1e-30))
                                        - np.exp(-1j * k0 * r_m) * (inv4pi / np.maximum(r_m, 1e-30))
                                    )
                                g_sm = g_sm + z_frac_q[:, None] * tbl_00.eval_smooth_delta_q(rhon)
                                val = ai * np.sum(_W7 * ((is_st - is_im) + aj * (g_sm @ _W7)))
                            else:
                                dx = cents[ti, 0] - cents[tj, 0]
                                dy = cents[ti, 1] - cents[tj, 1]
                                rh2 = dx * dx + dy * dy
                                rh = math.sqrt(rh2)
                                zv = float(cents[ti, 2])
                                g_val = 0.0j
                                for n_b in range(0, n_v_img + 1):
                                    wk = tbl_00.q_self_coeff * ((-k_diel) ** n_b)
                                    if abs(wk) < 1e-12:
                                        break
                                    rp = math.sqrt(rh2 + ((2 * n_b + 1) * h_v - zv) ** 2)
                                    rm = math.sqrt(rh2 + ((2 * n_b + 1) * h_v + zv) ** 2)
                                    g_val += wk * (
                                        np.exp(-1j * k0 * rp) * (inv4pi / max(rp, 1e-30))
                                        - np.exp(-1j * k0 * rm) * (inv4pi / max(rm, 1e-30))
                                    )
                                dq_val = complex(tbl_00.eval_smooth_delta_q(np.array([rh]))[0])
                                g_val += (zv / max(h_v, 1e-12)) * dq_val
                                val = ai * aj * g_val
                        elif eff_slab.is_air_only:
                            df = obs_v[:, None, :] - src_h[None, :, :]
                            r_d = np.linalg.norm(df, axis=-1)
                            src_h_img = src_h * img_z[None, :]
                            r_i = np.linalg.norm(obs_v[:, None, :] - src_h_img[None, :, :], axis=-1)
                            g_ex = (
                                np.exp(-1j * k0 * r_d) * (inv4pi / np.maximum(r_d, 1e-30))
                                - np.exp(-1j * k0 * r_i) * (inv4pi / np.maximum(r_i, 1e-30))
                            )
                            val = ai * aj * complex(np.sum(_W7 * (g_ex @ _W7)))
                        else:
                            dx = cents[ti, 0] - cents[tj, 0]
                            dy = cents[ti, 1] - cents[tj, 1]
                            rh = math.hypot(dx, dy)
                            zv = float(cents[ti, 2])
                            gq_hv = complex(tbl_0g.eval_full_q(np.array([rh]))[0])
                            val = ai * aj * (zv / max(h_v, 1e-12)) * gq_hv
                        s0_q[ti, tj] = val
                        s0_q[tj, ti] = val

        _accumulate_rwg_from_moments(
            z_mat, edges, verts, areas, s0_a, sm_a, sn_a, dd_a, c_v, 0.0j
        )
        _accumulate_scalar_only(z_mat, edges, areas, s0_q, c_s)

    if sigma_s_per_m is not None and sigma_s_per_m > 0.0:
        z_s = surface_sheet_impedance(omega, sigma_s_per_m)
        _add_rwg_sheet_loss(z_mat, edges, verts, tris, areas, z_s)

    if not np.isfinite(z_mat.view(np.float64)).all():
        raise ModelGuardError(
            "2.5D multilayer substrate impedance matrix contains non-finite entries"
        )

    z_max = float(np.max(np.abs(z_mat))) if z_mat.size else 0.0
    z_sym = float(np.max(np.abs(z_mat - z_mat.T))) / z_max if z_max > 0.0 else 0.0
    z_mat = 0.5 * (z_mat + z_mat.T)
    return z_mat, z_sym, tables


# ---------------------------------------------------------------------------
# 4. Exact Reciprocity Stationary-Phase Far-Field & TM0 Surface-Wave Power
# ---------------------------------------------------------------------------


def compute_substrate_25d_far_field(
    cents: np.ndarray,
    areas: np.ndarray,
    j_tri: np.ndarray,
    slab: GroundedMultilayerSlab,
    zenith_deg: np.ndarray,
    azimuth_deg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact reciprocity far-field ``(E_theta, E_phi)`` [V] over a grounded multilayer slab.

    Evaluated in the upper hemisphere ``θ ∈ [0, 90°]`` (zero below PEC ground ``z = 0``).
    At ``ε_r = 1`` reproduces free-space + PEC image far-field identically!
    """
    th = np.deg2rad(np.asarray(zenith_deg, dtype=np.float64))
    ph = np.deg2rad(np.asarray(azimuth_deg, dtype=np.float64))
    st, ct = np.sin(th), np.cos(th)
    sp, cp = np.sin(ph), np.cos(ph)

    k0 = 2.0 * math.pi * float(slab.freq_hz) / C0
    kr = (k0 * st).astype(np.complex128)

    ja = j_tri * areas[:, None]  # (T, 3)
    k_xy = np.stack([k0 * st * cp, k0 * st * sp], axis=-1)  # (N_dir, 2)
    exp_xy = np.exp(1j * (k_xy @ cents[:, :2].T))  # (N_dir, T)

    # Identify horizontal-current elevation groups (ignore triangles carrying purely vertical J_z)
    h_mag = np.hypot(np.abs(ja[:, 0]), np.abs(ja[:, 1]))
    h_idx = np.flatnonzero(h_mag > 1e-24)
    z_groups: list[tuple[float, np.ndarray]] = []
    if h_idx.size > 0:
        hz = cents[h_idx, 2]
        order = np.argsort(hz)
        cur: list[int] = [int(h_idx[order[0]])]
        cz = float(hz[order[0]])
        for k_o in order[1:]:
            ti = int(h_idx[k_o])
            zv = float(hz[k_o])
            if abs(zv - cz) > 1.0e-6:
                arr = np.asarray(cur, dtype=np.int64)
                z_groups.append((float(np.mean(cents[arr, 2])), arr))
                cur = [ti]
                cz = zv
            else:
                cur.append(ti)
        arr = np.asarray(cur, dtype=np.int64)
        z_groups.append((float(np.mean(cents[arr, 2])), arr))

    eff_slab, iface_ids = slab.with_conductor_elevations([zg for zg, _ in z_groups])
    h_eff = eff_slab.total_height_m
    ph_h = np.exp(1j * k0 * h_eff * ct)
    v_te_map, v_tm_map, l1_i_scale_tm, kz_l1, _ = eff_slab.far_field_transfers(kr, iface_ids)

    e_th_sum = np.zeros(th.shape, dtype=np.complex128)
    e_ph_sum = np.zeros(th.shape, dtype=np.complex128)
    for (_, g_idx), iface in zip(z_groups, iface_ids, strict=True):
        exp_g = exp_xy[:, g_idx]
        jx_f = exp_g @ ja[g_idx, 0]
        jy_f = exp_g @ ja[g_idx, 1]
        j_rho = cp * jx_f + sp * jy_f
        j_phi = -sp * jx_f + cp * jy_f
        t_te = v_te_map[iface] * ph_h
        t_tm_rho = ct * v_tm_map[iface] * ph_h
        e_th_sum = e_th_sum + t_tm_rho * j_rho
        e_ph_sum = e_ph_sum + t_te * j_phi

    # Vertical feed tab / probe J_z inside bottom Layer 1 (exact reciprocity E_z(z'))
    if np.any(np.abs(ja[:, 2]) > 1e-18):
        l1 = eff_slab.layers[0]
        eps_l1_r = complex(l1.eps_r, -l1.eps_r * l1.tan_delta)
        base_fac = (l1_i_scale_tm * ph_h) / eps_l1_r
        cos_z = np.cos(kz_l1[:, None] * cents[None, :, 2])  # (N_dir, T)
        jz_f = np.einsum("nt,nt,t->n", exp_xy, cos_z, ja[:, 2])
        e_th_sum = e_th_sum - st * base_fac * jz_f

    pref = -1j * k0 * ETA0 / (4.0 * math.pi)
    e_th = pref * e_th_sum
    e_ph = pref * e_ph_sum

    below = ct < -1.0e-12
    e_th = np.where(below, 0.0 + 0.0j, e_th)
    e_ph = np.where(below, 0.0 + 0.0j, e_ph)
    return e_th, e_ph


def compute_tm0_surface_wave_power(
    cents: np.ndarray,
    areas: np.ndarray,
    j_tri: np.ndarray,
    slab: GroundedMultilayerSlab,
    *,
    tm0_pole: float | None = None,
    n_phi: int = 72,
) -> float:
    """Exact power launched into the ``TM_0`` surface-wave mode [W] via Cauchy residue."""
    kp = slab.find_tm0_pole() if tm0_pole is None else tm0_pole
    if kp is None:
        return 0.0

    # Numerical derivative of D(k_rho) = 1 / V_i^{TM}(k_rho) at k_rho = kp gives exact residue:
    #   Res_{kp}[V_i^{TM}(k_rho)] = 1 / (d/dk_rho [1 / V_i^{TM}])|_{kp}
    # For a lossless slab with e^{+jωt}, at real k_rho > k_0:
    #   V_i^{TM}(k_rho) is purely imaginary, and the causal pole at kp - j0+ gives
    #   real radiated surface-wave power:
    #     P_sw = (1 / 4π) * ∫_0^{2π} (π * kp * |Res[V_i^{TM}]|) * |J_rho(kp, φ)|² / (2) ...
    # Check exact prefactor:
    #   P_acc = (1/8π²) ∫ dφ ∫_0^∞ Re[V_i^{TM}(k_ρ)] |J_ρ(k_ρ, φ)|² k_ρ dk_ρ
    #   By Sokhotski–Plemelj around pole kp - j0+ where V_i^{TM}(kr) ≈ R_v / (kr - kp + j0+):
    #     1 / (kr - kp + j0+) = P.V. - j π δ(kr - kp)
    #   Since V_i^{TM} = j X(kr) on real axis > k0, R_v = j r_v (purely imaginary with r_v real),
    #   so Re[-j π (j r_v)] = +π r_v!
    #   Wait: check sign! P_sw MUST be >= 0:
    #     P_sw = (1 / 8π²) * π * kp * |R_v| * ∫_0^{2π} |J_rho(kp, φ)|² dφ
    #          = (kp * |R_v| / (8π)) * ∫_0^{2π} |J_rho(kp, φ)|² dφ
    dk = 1e-6 * kp
    kr_pair = np.array([kp - dk, kp + dk], dtype=np.complex128)
    _, gtm, _, z0_tm, _ = slab.reflection_te_tm(kr_pair)
    v_tm = 0.5 * z0_tm * (1.0 + gtm)
    inv_v = 1.0 / v_tm
    d_inv_v = (inv_v[1] - inv_v[0]) / (2.0 * dk)
    if abs(d_inv_v) < 1e-30:
        return 0.0
    res_v = 1.0 / d_inv_v

    phis = np.linspace(0.0, 2.0 * math.pi, n_phi, endpoint=False)
    cp, sp = np.cos(phis), np.sin(phis)
    ja = j_tri * areas[:, None]
    k_xy = np.stack([kp * cp, kp * sp], axis=-1)
    exp_xy = np.exp(1j * (k_xy @ cents[:, :2].T))

    # Weight each horizontal conductor elevation by its exact TM_0 modal profile V(z_g)/V(H)
    h_mag = np.hypot(np.abs(ja[:, 0]), np.abs(ja[:, 1]))
    h_idx = np.flatnonzero(h_mag > 1e-24)
    if h_idx.size == 0:
        return 0.0
    hz = cents[h_idx, 2]
    order = np.argsort(hz)
    z_groups: list[tuple[float, np.ndarray]] = []
    cur: list[int] = [int(h_idx[order[0]])]
    cz = float(hz[order[0]])
    for k_o in order[1:]:
        ti = int(h_idx[k_o])
        zv = float(hz[k_o])
        if abs(zv - cz) > 1.0e-6:
            arr = np.asarray(cur, dtype=np.int64)
            z_groups.append((float(np.mean(cents[arr, 2])), arr))
            cur = [ti]
            cz = zv
        else:
            cur.append(ti)
    arr = np.asarray(cur, dtype=np.int64)
    z_groups.append((float(np.mean(cents[arr, 2])), arr))

    eff_slab, iface_ids = slab.with_conductor_elevations([zg for zg, _ in z_groups])
    n_eff = len(eff_slab.layers)
    c_pole = eff_slab._tl_cascade(np.array([kp + dk + 0j], dtype=np.complex128))
    v_top = eff_slab._vi_pair_from_cascade(c_pole, n_eff, n_eff, "tm")[0]

    j_rho = np.zeros(n_phi, dtype=np.complex128)
    for (_, g_idx), iface in zip(z_groups, iface_ids, strict=True):
        if iface == n_eff:
            ratio = 1.0 + 0.0j
        else:
            v_g = eff_slab._vi_pair_from_cascade(c_pole, iface, n_eff, "tm")[0]
            ratio = v_g / v_top if abs(v_top) > 1e-30 else 1.0 + 0.0j
        exp_g = exp_xy[:, g_idx]
        j_rho = j_rho + ratio * (cp * (exp_g @ ja[g_idx, 0]) + sp * (exp_g @ ja[g_idx, 1]))

    dphi = 2.0 * math.pi / n_phi
    p_sw = float((kp * abs(res_v) / (8.0 * math.pi)) * np.sum(np.abs(j_rho) ** 2) * dphi)
    return max(0.0, p_sw)


# ---------------------------------------------------------------------------
# 5. Planar Inset-Fed Microstrip Patch Mesh Builder (Pure Horizontal at z = H)
# ---------------------------------------------------------------------------


def build_inset_microstrip_patch(
    freq_hz: float,
    *,
    patch_l_m: float | None = None,
    patch_w_m: float | None = None,
    height_m: float = 0.001575,
    inset_depth_m: float | None = None,
    feed_line_w_m: float | None = None,
    feed_line_l_m: float | None = None,
    inset_gap_m: float | None = None,
    nx_patch: int = 10,
    ny_patch: int = 8,
    eps_r: float = 2.2,
) -> tuple[np.ndarray, np.ndarray, list[RwgEdge], list[tuple[int, complex]], dict[str, Any]]:
    """Build a pure-planar inset-fed microstrip patch mesh at ``z = height_m``.

    All copper triangles lie strictly on the substrate top interface ``z = height_m``
    above the infinite 2.5D PEC ground plane at ``z = 0`` (Carver & Mink 1981 /
    Balanis §14.2 canonical inset-fed patch topology):
    - Radiating patch along X (length ``patch_l_m``) and Y (width ``patch_w_m``)
    - Twin inset notches cut into the ``-X`` radiating edge of depth ``inset_depth_m``
      and slot gap ``inset_gap_m`` flanking the central 50 Ω microstrip feed line of
      width ``feed_line_w_m`` and external stub length ``feed_line_l_m``
    - Delta-gap excitation across the transverse edges near the outer end of the
      50 Ω microstrip feed line (directed along ``+X`` into the patch).
    """
    lam0 = C0 / float(freq_hz)
    er = max(1.0, float(eps_r))
    h = max(1e-5, float(height_m))

    # Default Balanis §14.2 dimensions if not specified
    pw = (
        float(patch_w_m)
        if patch_w_m is not None
        else (C0 / (2.0 * freq_hz)) * math.sqrt(2.0 / (er + 1.0))
    )
    eps_eff = 0.5 * (er + 1.0) + 0.5 * (er - 1.0) / math.sqrt(1.0 + 12.0 * h / pw)
    dl = 0.412 * h * ((eps_eff + 0.3) * (pw / h + 0.264)) / ((eps_eff - 0.258) * (pw / h + 0.8))
    pl = (
        float(patch_l_m)
        if patch_l_m is not None
        else (C0 / (2.0 * freq_hz * math.sqrt(eps_eff)) - 2.0 * dl)
    )

    # Hammerstad 50 Ω microstrip width if not provided
    if feed_line_w_m is None:
        # Approximate 50 Ω W/h for ε_r ∈ [1, 12]
        a_h = (50.0 / 60.0) * math.sqrt(0.5 * (er + 1.0)) + (
            (er - 1.0) / (er + 1.0)
        ) * (0.23 + 0.11 / er)
        wh = 8.0 * math.exp(a_h) / (math.exp(2.0 * a_h) - 2.0)
        if wh > 2.0:
            b_h = 377.0 * math.pi / (2.0 * 50.0 * math.sqrt(er))
            wh = (2.0 / math.pi) * (
                b_h - 1.0 - math.log(2.0 * b_h - 1.0)
                + ((er - 1.0) / (2.0 * er)) * (math.log(b_h - 1.0) + 0.39 - 0.61 / er)
            )
        w_line = max(0.05 * pw, min(0.25 * pw, wh * h))
    else:
        w_line = float(feed_line_w_m)

    gap = (
        float(inset_gap_m)
        if inset_gap_m is not None
        else max(0.001, min(0.5 * w_line, 0.04 * pw))
    )
    y_in = float(inset_depth_m) if inset_depth_m is not None else 0.30 * pl
    y_in = max(0.0, min(0.45 * pl, y_in))
    l_line = float(feed_line_l_m) if feed_line_l_m is not None else max(0.12 * pl, 2.5 * w_line)

    # Build conformal rectilinear X/Y grid covering:
    #   x ∈ [-pl/2 - l_line, -pl/2]                 (external 50 Ω feed stub)
    #   x ∈ [-pl/2, -pl/2 + y_in]                   (inset notch region: center strip + outer wings)
    #   x ∈ [-pl/2 + y_in, +pl/2]                   (solid main patch body)
    #   y ∈ [-pw/2, -w_line/2 - gap, -w_line/2, +w_line/2, +w_line/2 + gap, +pw/2]
    nx_tot = max(6, int(nx_patch))
    ny_tot = max(6, int(ny_patch))

    nx_stub = max(2, int(round(nx_tot * l_line / max(pl, 1e-6))))
    nx_in = max(2, int(round(nx_tot * y_in / max(pl, 1e-6)))) if y_in > 1e-6 else 0
    nx_body = max(4, nx_tot - nx_in)

    x_stub = np.linspace(-0.5 * pl - l_line, -0.5 * pl, nx_stub + 1)
    if nx_in > 0:
        x_in = np.linspace(-0.5 * pl, -0.5 * pl + y_in, nx_in + 1)[1:]
        x_body = np.linspace(-0.5 * pl + y_in, 0.5 * pl, nx_body + 1)[1:]
        xs = np.concatenate([x_stub, x_in, x_body])
    else:
        x_body = np.linspace(-0.5 * pl, 0.5 * pl, nx_body + 1)[1:]
        xs = np.concatenate([x_stub, x_body])

    ix_edge = nx_stub  # x == -pl/2
    ix_inset_end = nx_stub + nx_in  # x == -pl/2 + y_in

    # Y grid: exact boundaries at ±w_line/2 and ±(w_line/2 + gap)
    y_l = 0.5 * w_line
    y_g = y_l + gap
    y_max = 0.5 * pw
    if y_g >= 0.92 * y_max:
        y_g = 0.85 * y_max
        y_l = min(y_l, 0.65 * y_max)
    ny_wing = max(2, (ny_tot - 2) // 2)
    ny_line = 2
    y_neg_wing = np.linspace(-y_max, -y_g, ny_wing + 1)
    y_line_pts = np.linspace(-y_l, y_l, ny_line + 1)
    y_pos_wing = np.linspace(y_g, y_max, ny_wing + 1)
    ys = np.concatenate([y_neg_wing, y_line_pts, y_pos_wing])

    iy_neg_gap = ny_wing           # cell [ny_wing, ny_wing+1] is the -Y notch gap (-y_g .. -y_l)
    iy_line_lo = ny_wing + 1       # y == -y_l
    iy_line_hi = iy_line_lo + ny_line  # y == +y_l
    iy_pos_gap = iy_line_hi        # cell [iy_line_hi, iy_line_hi+1] is +Y notch gap (+y_l..+y_g)

    # Create cells selectively:
    # - ix < ix_edge (external stub): keep ONLY center feed line iy ∈ [iy_line_lo, iy_line_hi)
    # - ix_edge <= ix < ix_inset_end (inset zone): skip notch gap strips iy_neg_gap / iy_pos_gap
    # - ix >= ix_inset_end (solid patch body): keep ALL iy cells
    v_map: dict[tuple[int, int], int] = {}
    verts_l: list[tuple[float, float, float]] = []

    def _vid(ix: int, iy: int) -> int:
        k = (ix, iy)
        idx = v_map.get(k)
        if idx is None:
            idx = len(verts_l)
            v_map[k] = idx
            verts_l.append((float(xs[ix]), float(ys[iy]), h))
        return idx

    tris_l: list[tuple[int, int, int]] = []
    nx_cells = len(xs) - 1
    ny_cells = len(ys) - 1
    for ix in range(nx_cells):
        for iy in range(ny_cells):
            if ix < ix_edge:
                if not (iy_line_lo <= iy < iy_line_hi):
                    continue
            elif ix < ix_inset_end and iy in (iy_neg_gap, iy_pos_gap):
                continue
            v00 = _vid(ix, iy)
            v10 = _vid(ix + 1, iy)
            v11 = _vid(ix + 1, iy + 1)
            v01 = _vid(ix, iy + 1)
            tris_l.append((v00, v10, v11))
            tris_l.append((v00, v11, v01))

    # Add vertical SMA edge-launch ground-return tab at x = xs[0] connecting z = 0 PEC ground
    # to the outer edge of the 50 Ω microstrip feed line at z = h (zero floating-stub capacitance!).
    x_end = float(xs[0])
    gnd_vids: list[int] = []
    for iy in range(iy_line_lo, iy_line_hi + 1):
        gnd_vids.append(len(verts_l))
        verts_l.append((x_end, float(ys[iy]), 0.0))
    for k_seg in range(iy_line_hi - iy_line_lo):
        iy = iy_line_lo + k_seg
        g0 = gnd_vids[k_seg]
        g1 = gnd_vids[k_seg + 1]
        t0 = _vid(0, iy)
        t1 = _vid(0, iy + 1)
        tris_l.append((g0, g1, t1))
        tris_l.append((g0, t1, t0))

    verts = np.asarray(verts_l, dtype=np.float64)
    tris = np.asarray(tris_l, dtype=np.int64)
    edges = build_rwg_basis(verts, tris, grounded_z0=True, z0_tol=1e-8)

    # Delta-gap excitation across the grounded z = 0 SMA launcher half-RWG base edges
    # (current driven upward +z from ground into the microstrip feed line!)
    cents = (verts[tris[:, 0]] + verts[tris[:, 1]] + verts[tris[:, 2]]) / 3.0
    feeds: list[tuple[int, complex]] = []
    for idx, e in enumerate(edges):
        if e.t_minus < 0 and abs(float(verts[e.u, 2])) < 1e-8 and abs(float(verts[e.v, 2])) < 1e-8:
            emid = 0.5 * (verts[e.u] + verts[e.v])
            # For half-RWG (t_minus == -1), f_n flows from opp_plus toward edge (downward -z),
            # so +z excitation from ground into line has sign opposite to (emid - centroid)_z!
            flow = emid - cents[e.t_plus]
            sgn = 1.0 if float(flow[2]) >= 0.0 else -1.0
            feeds.append((idx, complex(sgn, 0.0)))

    meta = {
        "kind": "patch_inset_substrate",
        "patch_l_m": pl,
        "patch_w_m": pw,
        "height_m": h,
        "inset_depth_m": y_in,
        "feed_line_w_m": w_line,
        "feed_line_l_m": l_line,
        "inset_gap_m": gap,
        "wavelength_m": lam0,
    }
    return verts, tris, edges, feeds, meta


def build_stacked_substrate_patch(
    freq_hz: float,
    *,
    patch_l_m: float | None = None,
    patch_w_m: float | None = None,
    height_m: float = 0.000508,
    par_l_m: float | None = None,
    par_w_m: float | None = None,
    spacer_h_m: float = 0.0016,
    inset_depth_m: float | None = None,
    feed_line_w_m: float | None = None,
    feed_line_l_m: float | None = None,
    inset_gap_m: float | None = None,
    nx_patch: int = 12,
    ny_patch: int = 8,
    eps_r: float = 3.48,
) -> tuple[np.ndarray, np.ndarray, list[RwgEdge], list[tuple[int, complex]], dict[str, Any]]:
    """Build a Dual-PCB Stacked Parasitic Microstrip Patch mesh.

    Topology (Waterhouse / Pozar wideband stacked dual-PCB microstrip patch):
    - **Bottom Driven PCB (``z = height_m``)**: inset-fed microstrip patch + vertical SMA
      edge-launch return tab (``0 <= z <= height_m``) printed on Layer 1.
    - **Upper Parasitic PCB (``z = height_m + spacer_h_m``)**: electromagnetically coupled
      rectangular parasitic patch positioned directly above the driven patch across a
      foam/air/prepreg spacer (and optionally covered by an inverted top PCB radome layer).
    """
    v_drv, t_drv, _, _, meta_drv = build_inset_microstrip_patch(
        freq_hz,
        patch_l_m=patch_l_m,
        patch_w_m=patch_w_m,
        height_m=height_m,
        inset_depth_m=inset_depth_m,
        feed_line_w_m=feed_line_w_m,
        feed_line_l_m=feed_line_l_m,
        inset_gap_m=inset_gap_m,
        nx_patch=nx_patch,
        ny_patch=ny_patch,
        eps_r=eps_r,
    )

    h1 = float(meta_drv["height_m"])
    dh = max(1e-4, float(spacer_h_m))
    z_par = h1 + dh
    pl_par = float(par_l_m) if par_l_m is not None else float(meta_drv["patch_l_m"]) * 1.12
    pw_par = float(par_w_m) if par_w_m is not None else float(meta_drv["patch_w_m"]) * 1.05

    nx_p = max(6, int(nx_patch))
    ny_p = max(6, int(ny_patch))
    px = np.linspace(-0.5 * pl_par, 0.5 * pl_par, nx_p + 1)
    py = np.linspace(-0.5 * pw_par, 0.5 * pw_par, ny_p + 1)
    v_off = len(v_drv)
    par_verts: list[tuple[float, float, float]] = []
    for ix in range(nx_p + 1):
        for iy in range(ny_p + 1):
            par_verts.append((float(px[ix]), float(py[iy]), z_par))

    def _pvid(ix: int, iy: int) -> int:
        return v_off + ix * (ny_p + 1) + iy

    par_tris: list[tuple[int, int, int]] = []
    for ix in range(nx_p):
        for iy in range(ny_p):
            v00 = _pvid(ix, iy)
            v10 = _pvid(ix + 1, iy)
            v11 = _pvid(ix + 1, iy + 1)
            v01 = _pvid(ix, iy + 1)
            par_tris.append((v00, v10, v11))
            par_tris.append((v00, v11, v01))

    verts = np.vstack([v_drv, np.asarray(par_verts, dtype=np.float64)])
    tris = np.vstack([t_drv, np.asarray(par_tris, dtype=np.int64)])
    edges = build_rwg_basis(verts, tris, grounded_z0=True, z0_tol=1e-8)

    cents = (verts[tris[:, 0]] + verts[tris[:, 1]] + verts[tris[:, 2]]) / 3.0
    feeds: list[tuple[int, complex]] = []
    for idx, e in enumerate(edges):
        if e.t_minus < 0 and abs(float(verts[e.u, 2])) < 1e-8 and abs(float(verts[e.v, 2])) < 1e-8:
            emid = 0.5 * (verts[e.u] + verts[e.v])
            flow = emid - cents[e.t_plus]
            sgn = 1.0 if float(flow[2]) >= 0.0 else -1.0
            feeds.append((idx, complex(sgn, 0.0)))

    meta = {
        **meta_drv,
        "kind": "patch_stacked_substrate",
        "par_l_m": pl_par,
        "par_w_m": pw_par,
        "spacer_h_m": dh,
        "parasitic_z_m": z_par,
    }
    return verts, tris, edges, feeds, meta
