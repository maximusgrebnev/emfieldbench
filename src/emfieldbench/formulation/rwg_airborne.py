"""Airborne, Conformal, Dual-Pol Egg-Crate Vivaldi & Adaptive Null-Steering 3D RWG Builders.

Pure headless NumPy/SciPy watertight mesh constructors for ``AFB-EFIE-RWG-3D-1.0``
(zero GUI/VTK imports), paired with :mod:`emfieldbench.formulation.rwg_meshes`:

1. ``circular_taylor_weights`` — Circular 2D Taylor aperture illumination via
   exact ``J_1`` zeros (Mailloux §3.1.4; Skolnik *Radar Handbook*).
2. ``lcmv_null_weights`` — Closed-form Linearly Constrained Minimum Variance
   (LCMV) complex weights maintaining unity main-beam gain while placing a deep
   spatial null at ``null_theta_deg``.
3. ``build_conformal_cyl_patch`` — Conformal 4-element cylindrical UAV fuselage
   patch array with true curved 3D metallic shell, radial feed probes, and
   geometric path-length curvature phase compensation.
4. ``build_vivaldi_eggcrate`` — Watertight orthogonal intersecting ("egg-crate")
   dual-polarized wideband Vivaldi tapered-slot array (6–18 GHz, V/H/±45°/CP).
5. ``build_adaptive_null_array`` — 8-element linear 3D microstrip patch array
   over a continuous finite ground plane with live LCMV spatial null steering
   and 8-port Multi-Port / MIMO exportability.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..analysis.array_taper import circular_taylor_weights
from ..constants import C0
from .rwg import RwgEdge
from .rwg_satcom import (
    _edge_lookup,
    _MeshBuilder,
    _orient_single_edge,
    _symmetric_patch_stations,
)

__all__ = [
    "build_adaptive_null_array",
    "build_conformal_cyl_patch",
    "build_vivaldi_eggcrate",
    "circular_taylor_weights",
    "lcmv_null_weights",
]


def lcmv_null_weights(
    positions_m: np.ndarray,
    freq_hz: float,
    *,
    steer_theta_deg: float = 0.0,
    steer_phi_deg: float = 0.0,
    null_theta_deg: float = 28.0,
    null_phi_deg: float = 0.0,
    null_enable: bool = True,
    null_derivative: bool = True,
    taper_db: float = 0.0,
) -> np.ndarray:
    """Closed-form LCMV complex weights ``w`` with unity beam at ``steer`` and
    deep spatial null at ``null_theta_deg`` (optional 1st-order derivative null).

    Uses far-field convention ``E(u) ~ sum_k w_k exp(+j k0 r_k · u)``, so the
    constraint row is ``s(u)^H w = g`` where ``s_k(u) = exp(-j k0 r_k · u)``.
    """
    pos = np.asarray(positions_m, dtype=np.float64)
    n = len(pos)
    if n == 0:
        return np.empty(0, dtype=np.complex128)
    k0 = 2.0 * math.pi * float(freq_hz) / C0

    def _uvec(th_d: float, ph_d: float) -> np.ndarray:
        th = math.radians(float(th_d))
        ph = math.radians(float(ph_d))
        return np.array(
            [math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)],
            dtype=np.float64,
        )

    def _svec(th_d: float, ph_d: float) -> np.ndarray:
        u = _uvec(th_d, ph_d)
        return np.exp(-1j * k0 * (pos @ u))

    s0 = _svec(steer_theta_deg, steer_phi_deg)
    if not null_enable or n < 2:
        w = s0.copy()
    else:
        sn = _svec(null_theta_deg, null_phi_deg)
        cols = [s0, sn]
        rhs_g = [1.0 + 0.0j, 0.0 + 0.0j]
        if null_derivative and n >= 4:
            # Derivative of phase wrt theta at (null_theta, null_phi) widens the
            # null notch so mutual coupling does not fill the spatial null.
            th_n = math.radians(float(null_theta_deg))
            ph_n = math.radians(float(null_phi_deg))
            du_dth = np.array(
                [
                    math.cos(th_n) * math.cos(ph_n),
                    math.cos(th_n) * math.sin(ph_n),
                    -math.sin(th_n),
                ],
                dtype=np.float64,
            )
            dn = (-1j * k0 * (pos @ du_dth)) * sn
            dn_norm = float(np.linalg.norm(dn))
            if dn_norm > 1e-12:
                cols.append(dn / dn_norm * math.sqrt(float(n)))
                rhs_g.append(0.0 + 0.0j)
        c_mat = np.column_stack(cols)
        g_vec = np.asarray(rhs_g, dtype=np.complex128)
        gram = c_mat.conj().T @ c_mat
        # Tiny diagonal loading prevents singular Gram when null == steer
        gram = gram + 1e-9 * float(n) * np.eye(gram.shape[0], dtype=np.complex128)
        w = c_mat @ np.linalg.solve(gram, g_vec)

    if taper_db > 0.0 and n >= 3:
        r_c = np.linalg.norm(pos - np.mean(pos, axis=0), axis=-1)
        r_m = max(float(np.max(r_c)), 1e-12)
        amp = 10.0 ** (-(float(taper_db) / 20.0) * (r_c / r_m) ** 2)
        w = w * amp

    peak = float(np.max(np.abs(w)))
    return w / peak if peak > 1e-15 else np.ones(n, dtype=np.complex128)


# ---------------------------------------------------------------------------
# 1. Conformal Cylindrical UAV Patch Array (true curved 3D shell + probes)
# ---------------------------------------------------------------------------


def build_conformal_cyl_patch(
    freq_hz: float,
    *,
    n_elements: int = 4,
    cyl_radius_m: float = 0.120,
    angular_pitch_deg: float = 21.0,
    patch_arc_m: float | None = None,
    patch_w_m: float | None = None,
    height_m: float | None = None,
    phase_comp: int = 1,
    steer_theta_deg: float = 0.0,
    mesh_subdiv: int = 3,
) -> tuple[
    np.ndarray,
    np.ndarray,
    list[RwgEdge],
    list[tuple[int, complex]],
    dict[str, Any],
]:
    """Conformal curved metallic patch array mounted on a cylindrical fuselage.

    Cylinder axis runs along ``Y`` with the array apex centered at ``(0, 0, 0)``
    facing ``+Z``: ``(phi, y, r) -> (r sin phi, y, r cos phi - R_cyl)``.
    Each curved patch connects to the curved ground shell via a radial feed
    probe along the local surface normal ``(sin phi_k, 0, cos phi_k)``.
    """
    lam = C0 / float(freq_hz)
    k0 = 2.0 * math.pi / lam
    n_el = max(2, min(8, int(round(n_elements))))
    r_cyl = max(0.03, float(cyl_radius_m))
    h = float(height_m) if height_m is not None else 0.048 * lam
    r_pat = r_cyl + h
    dphi_deg = max(8.0, min(42.0, float(angular_pitch_deg)))
    dphi = math.radians(dphi_deg)
    max_arc = 0.80 * r_pat * dphi
    p_arc = min(float(patch_arc_m) if patch_arc_m is not None else 0.445 * lam, max_arc)
    p_w = float(patch_w_m) if patch_w_m is not None else 0.52 * lam
    m = max(2, min(4, int(round(mesh_subdiv))))
    use_comp = int(round(phase_comp)) != 0
    th_steer = math.radians(float(steer_theta_deg))

    phi_centers = [(k - 0.5 * (n_el - 1)) * dphi for k in range(n_el)]
    dphi_patch = p_arc / r_pat

    # Build unified angular & axial stations so ground shell is 100% watertight
    # and shares exact vertex coordinates at every radial feed probe base!
    phi_breaks: list[float] = []
    elem_phi_info: list[tuple[np.ndarray, int, int, int]] = []
    for pc in phi_centers:
        p_coords, f_ip, m_lo, m_hi = _symmetric_patch_stations(
            pc, dphi_patch, m, feed_frac=0.25, side=-1
        )
        elem_phi_info.append((p_coords, f_ip, m_lo, m_hi))
        phi_breaks.extend(float(v) for v in p_coords)

    margin_phi = max(0.60 * dphi_patch, math.radians(8.0))
    phi_min = phi_centers[0] - 0.5 * dphi_patch - margin_phi
    phi_max = phi_centers[-1] + 0.5 * dphi_patch + margin_phi
    phi_breaks.extend([phi_min, phi_max])

    # Sort & deduplicate angular stations, inserting midpoint in wide gaps
    raw_phi = sorted(phi_breaks)
    g_phis_list: list[float] = []
    for val in raw_phi:
        if not g_phis_list or abs(val - g_phis_list[-1]) > 1e-6:
            g_phis_list.append(val)
    refined_phi = [g_phis_list[0]]
    max_phi_step = max(0.42 * dphi_patch, math.radians(6.5))
    for a, b in zip(g_phis_list[:-1], g_phis_list[1:], strict=True):
        n_seg = max(1, int(math.ceil((b - a) / max_phi_step)))
        for s in range(1, n_seg + 1):
            refined_phi.append(a + (b - a) * (s / n_seg))
    g_phis = np.array(refined_phi, dtype=np.float64)

    ys_patch, _fy, y_mlo, y_mhi = _symmetric_patch_stations(0.0, p_w, m, feed_frac=0.25)
    g_margin_y = max(0.32 * lam, 0.55 * p_w)
    y_min = float(ys_patch[0]) - g_margin_y
    y_max = float(ys_patch[-1]) + g_margin_y
    g_ys = np.concatenate(
        [
            np.linspace(y_min, float(ys_patch[0]), 3)[:-1],
            ys_patch,
            np.linspace(float(ys_patch[-1]), y_max, 3)[1:],
        ]
    )

    def _cyl_xyz(phi_rad: float, y_val: float, radius: float) -> tuple[float, float, float]:
        return (
            radius * math.sin(phi_rad),
            float(y_val),
            radius * math.cos(phi_rad) - r_cyl,
        )

    mb = _MeshBuilder(tol=1e-7)

    # 1. Continuous curved cylindrical ground shell at r = R_cyl
    g_grid: list[list[int]] = []
    for yv in g_ys:
        row = [mb.add_vertex(*_cyl_xyz(float(ph), float(yv), r_cyl)) for ph in g_phis]
        g_grid.append(row)
    for j in range(len(g_ys) - 1):
        for i in range(len(g_phis) - 1):
            mb.add_quad(
                g_grid[j][i],
                g_grid[j][i + 1],
                g_grid[j + 1][i + 1],
                g_grid[j + 1][i],
            )

    # Map ground indices for exact probe base attachment
    def _find_idx(arr: np.ndarray, val: float) -> int:
        return int(np.argmin(np.abs(arr - val)))

    gy_lo = _find_idx(g_ys, float(ys_patch[y_mlo]))
    gy_hi = _find_idx(g_ys, float(ys_patch[y_mhi]))

    # 2. Curved conformal patches at r = R_cyl + h + radial feed probes
    raw_ports: list[tuple[tuple[int, int], np.ndarray, complex]] = []
    for pc, (p_coords, f_ip, _mlo, _mhi) in zip(
        phi_centers, elem_phi_info, strict=True
    ):
        p_grid: list[list[int]] = []
        for yv in ys_patch:
            row = [
                mb.add_vertex(*_cyl_xyz(float(ph), float(yv), r_pat))
                for ph in p_coords
            ]
            p_grid.append(row)
        for j in range(len(ys_patch) - 1):
            for i in range(len(p_coords) - 1):
                mb.add_quad(
                    p_grid[j][i],
                    p_grid[j][i + 1],
                    p_grid[j + 1][i + 1],
                    p_grid[j + 1][i],
                )

        # Radial feed probe at phi = p_coords[f_ip], y in [ys_patch[y_mlo], ys_patch[y_mhi]]
        gp_i = _find_idx(g_phis, float(p_coords[f_ip]))
        e_pair = mb.add_vertical_probe(
            g_grid[gy_lo][gp_i],
            g_grid[gy_hi][gp_i],
            p_grid[y_mlo][f_ip],
            p_grid[y_mhi][f_ip],
        )
        # Element center in 3D for exact curvature path-length phase compensation
        xk, _yk, zk = _cyl_xyz(pc, 0.0, r_pat)
        # Far-field phase along (sin th_steer, 0, cos th_steer) is +k0*(x*sin + z*cos);
        # driving with exp(-j k0 (x*sin + z*cos)) co-phases the curved aperture!
        psi = -k0 * (xk * math.sin(th_steer) + zk * math.cos(th_steer)) if use_comp else 0.0
        v_k = complex(math.cos(psi), math.sin(psi))
        n_rad = np.array([math.sin(pc), 0.0, math.cos(pc)], dtype=np.float64)
        raw_ports.append((e_pair, n_rad, v_k))

    verts, tris, edges = mb.finalize()
    emap = _edge_lookup(edges)
    feeds: list[tuple[int, complex]] = []
    port_groups: list[list[tuple[int, complex]]] = []
    for (u_v, v_v), axis_n, volt in raw_ports:
        key = (u_v, v_v) if u_v < v_v else (v_v, u_v)
        ei = emap[key]
        fe = _orient_single_edge(verts, tris, edges, ei, axis_n, volt)
        feeds.append(fe)
        port_groups.append([fe])

    return verts, tris, edges, feeds, {
        "kind": "conformal_cyl_patch",
        "n_elements": n_el,
        "cyl_radius_m": r_cyl,
        "angular_pitch_deg": dphi_deg,
        "patch_arc_m": p_arc,
        "patch_w_m": p_w,
        "height_m": h,
        "phase_comp": use_comp,
        "wavelength_m": lam,
        "port_edge_groups": port_groups,
    }


# ---------------------------------------------------------------------------
# 2. Orthogonal Intersecting Dual-Pol Vivaldi Notch Array ("Egg-Crate", UWB)
# ---------------------------------------------------------------------------


def build_vivaldi_eggcrate(
    freq_hz: float,
    *,
    nx: int = 3,
    ny: int = 3,
    pitch_m: float | None = None,
    flare_len_m: float | None = None,
    mouth_w_m: float | None = None,
    throat_w_m: float | None = None,
    back_len_m: float | None = None,
    exp_rate: float = 3.6,
    pol_mode: int = 3,
    steer_theta_deg: float = 0.0,
    steer_phi_deg: float = 0.0,
    n_axial: int = 6,
) -> tuple[
    np.ndarray,
    np.ndarray,
    list[RwgEdge],
    list[tuple[int, complex]],
    dict[str, Any],
]:
    """Watertight orthogonal intersecting ("egg-crate") dual-pol Vivaldi array.

    - ``nx × ny`` unit cells (default ``3 × 3``, ``pitch_m = 11.5 mm`` at 12 GHz)
      with exponentially flared metallic notch blades opening toward ``+Z``
      above a shorted solid rear metallic backplane at ``z = -back_len_m``.
    - X-polarized XZ walls sit at cell boundaries ``y_j`` and Y-polarized YZ
      walls sit at cell boundaries ``x_i``, intersecting strictly at shared
      vertical corner fin posts with identical ``z`` stations (zero crossing
      triangles, 100% watertight RWG topology).
    - ``pol_mode``: ``0 = X-Pol (V)``, ``1 = Y-Pol (H)``, ``2 = +45° Slant``,
      ``3 = RHCP``, ``-3 = LHCP``.
    """
    lam = C0 / float(freq_hz)
    k0 = 2.0 * math.pi / lam
    ncx = max(2, min(4, int(round(nx))))
    ncy = max(2, min(4, int(round(ny))))
    pitch = float(pitch_m) if pitch_m is not None else 0.46 * lam
    flen = float(flare_len_m) if flare_len_m is not None else 1.12 * lam
    mouth = min(
        float(mouth_w_m) if mouth_w_m is not None else 0.90 * pitch,
        0.92 * pitch,
    )
    throat = float(throat_w_m) if throat_w_m is not None else min(0.024 * lam, 0.22 * mouth)
    throat = max(2e-4, min(throat, 0.42 * mouth))
    blen = float(back_len_m) if back_len_m is not None else 0.16 * lam
    rate = max(0.6, min(7.5, float(exp_rate)))
    na = max(4, min(10, int(round(n_axial))))
    pmode = int(round(pol_mode))

    # Shared Z stations for EVERY wall so intersecting posts weld cleanly
    feed_dz = max(1.6 * throat, 0.08 * flen)
    z_flare = np.concatenate([[0.0], np.linspace(feed_dz, flen, na)])
    u_fl = z_flare / flen
    denom = math.exp(rate) - 1.0
    half_slot = 0.5 * throat + 0.5 * (mouth - throat) * (np.exp(rate * u_fl) - 1.0) / denom
    z_cav = np.linspace(-blen, 0.0, 3)
    half_cav = min(0.22 * pitch, 0.5 * pitch - max(0.10 * pitch, 0.0012))

    # Corner post coordinates (ncx+1) x (ncy+1)
    x_posts = [(i - 0.5 * ncx) * pitch for i in range(ncx + 1)]
    y_posts = [(j - 0.5 * ncy) * pitch for j in range(ncy + 1)]

    th_r = math.radians(float(steer_theta_deg))
    ph_r = math.radians(float(steer_phi_deg))
    ux = math.sin(th_r) * math.cos(ph_r)
    uy = math.sin(th_r) * math.sin(ph_r)

    # Polarization excitation weights for (X-pol slot, Y-pol slot)
    if pmode == 0:
        wx_pol, wy_pol = 1.0 + 0.0j, 0.0 + 0.0j
    elif pmode == 1:
        wx_pol, wy_pol = 0.0 + 0.0j, 1.0 + 0.0j
    elif pmode == 2:
        wx_pol, wy_pol = 1.0 + 0.0j, 1.0 + 0.0j
    elif pmode < 0:
        wx_pol, wy_pol = 1.0 + 0.0j, 1.0j  # LHCP
    else:
        wx_pol, wy_pol = 1.0 + 0.0j, -1.0j  # RHCP

    mb = _MeshBuilder(tol=max(1e-8, pitch * 1e-5))
    raw_ports: list[tuple[tuple[int, int], np.ndarray, complex]] = []

    def _add_vivaldi_blade_slot(
        *,
        c_along: float,
        a_lo: float,
        a_hi: float,
        fixed_coord: float,
        along_x: bool,
        pol_w: complex,
    ) -> None:
        def _pt(a_val: float, z_val: float) -> int:
            if along_x:
                return mb.add_vertex(a_val, fixed_coord, z_val)
            return mb.add_vertex(fixed_coord, a_val, z_val)

        # Lower fin [a_lo, c_along - half_slot(z)] and upper fin [c_along + half_slot(z), a_hi]
        lo_fl: list[tuple[int, int]] = []
        hi_fl: list[tuple[int, int]] = []
        for iz, zv in enumerate(z_flare):
            hs = float(half_slot[iz])
            lo_fl.append((_pt(a_lo, float(zv)), _pt(c_along - hs, float(zv))))
            hi_fl.append((_pt(c_along + hs, float(zv)), _pt(a_hi, float(zv))))
        for iz in range(len(z_flare) - 1):
            mb.add_quad(lo_fl[iz][0], lo_fl[iz][1], lo_fl[iz + 1][1], lo_fl[iz + 1][0])
            mb.add_quad(hi_fl[iz][0], hi_fl[iz][1], hi_fl[iz + 1][1], hi_fl[iz + 1][0])

        # Rear slotline cavity walls z in [-blen, 0]
        lo_cv: list[tuple[int, int]] = []
        hi_cv: list[tuple[int, int]] = []
        for ic, zv in enumerate(z_cav):
            if ic == len(z_cav) - 1:
                lo_cv.append(lo_fl[0])
                hi_cv.append(hi_fl[0])
            else:
                lo_cv.append((_pt(a_lo, float(zv)), _pt(c_along - half_cav, float(zv))))
                hi_cv.append((_pt(c_along + half_cav, float(zv)), _pt(a_hi, float(zv))))
        for ic in range(len(z_cav) - 1):
            mb.add_quad(lo_cv[ic][0], lo_cv[ic][1], lo_cv[ic + 1][1], lo_cv[ic + 1][0])
            mb.add_quad(hi_cv[ic][0], hi_cv[ic][1], hi_cv[ic + 1][1], hi_cv[ic + 1][0])

        # Throat feed bridge across [c_along - throat/2, c_along + throat/2] on z in [0, feed_dz]
        m0 = _pt(c_along, float(z_flare[0]))
        m1 = _pt(c_along, float(z_flare[1]))
        mb.add_quad(lo_fl[0][1], m0, m1, lo_fl[1][1])
        mb.add_quad(m0, hi_fl[0][0], hi_fl[1][0], m1)

        if abs(pol_w) > 1e-9:
            xc = c_along if along_x else fixed_coord
            yc = fixed_coord if along_x else c_along
            phase = -k0 * (xc * ux + yc * uy)
            v_drv = pol_w * complex(math.cos(phase), math.sin(phase))
            axis = np.array([1.0, 0.0, 0.0] if along_x else [0.0, 1.0, 0.0], dtype=np.float64)
            raw_ports.append(((m0, m1), axis, v_drv))

    # 1. X-polarized XZ walls at every y_post (ncx slots per wall)
    for yw in y_posts:
        for i in range(ncx):
            _add_vivaldi_blade_slot(
                c_along=0.5 * (x_posts[i] + x_posts[i + 1]),
                a_lo=x_posts[i],
                a_hi=x_posts[i + 1],
                fixed_coord=yw,
                along_x=True,
                pol_w=wx_pol,
            )

    # 2. Y-polarized YZ walls at every x_post (ncy slots per wall)
    for xw in x_posts:
        for j in range(ncy):
            _add_vivaldi_blade_slot(
                c_along=0.5 * (y_posts[j] + y_posts[j + 1]),
                a_lo=y_posts[j],
                a_hi=y_posts[j + 1],
                fixed_coord=xw,
                along_x=False,
                pol_w=wy_pol,
            )

    # 3. Solid metallic rear backplane at z = -blen welded along every cavity bottom!
    # Subdivide each cell backplane along the exact cavity bottom stations
    # [a_lo, c - half_cav, c + half_cav, a_hi] so EVERY back edge welds cleanly!
    x_bp: list[float] = []
    for i in range(ncx):
        cx = 0.5 * (x_posts[i] + x_posts[i + 1])
        x_bp.extend([x_posts[i], cx - half_cav, cx + half_cav])
    x_bp.append(x_posts[-1])
    y_bp: list[float] = []
    for j in range(ncy):
        cy = 0.5 * (y_posts[j] + y_posts[j + 1])
        y_bp.extend([y_posts[j], cy - half_cav, cy + half_cav])
    y_bp.append(y_posts[-1])
    mb.add_grid(np.array(x_bp, dtype=np.float64), np.array(y_bp, dtype=np.float64), -blen)

    verts, tris, edges = mb.finalize()
    emap = _edge_lookup(edges)
    feeds: list[tuple[int, complex]] = []
    port_groups: list[list[tuple[int, complex]]] = []
    for (u_v, v_v), axis, volt in raw_ports:
        key = (u_v, v_v) if u_v < v_v else (v_v, u_v)
        ei = emap[key]
        fe = _orient_single_edge(verts, tris, edges, ei, axis, volt)
        feeds.append(fe)
        port_groups.append([fe])

    return verts, tris, edges, feeds, {
        "kind": "vivaldi_eggcrate",
        "nx": ncx,
        "ny": ncy,
        "pitch_m": pitch,
        "flare_len_m": flen,
        "mouth_w_m": mouth,
        "throat_w_m": throat,
        "back_len_m": blen,
        "pol_mode": pmode,
        "wavelength_m": lam,
        "port_edge_groups": port_groups,
    }


# ---------------------------------------------------------------------------
# 3. Adaptive LCMV Null-Steering Linear Patch Array (8-El, 2.45 GHz)
# ---------------------------------------------------------------------------


def build_adaptive_null_array(
    freq_hz: float,
    *,
    n_elements: int = 8,
    pitch_m: float | None = None,
    patch_l_m: float | None = None,
    patch_w_m: float | None = None,
    height_m: float | None = None,
    steer_theta_deg: float = 0.0,
    null_theta_deg: float = 28.0,
    null_enable: int = 1,
    taper_db: float = 0.0,
    mesh_subdiv: int = 3,
) -> tuple[
    np.ndarray,
    np.ndarray,
    list[RwgEdge],
    list[tuple[int, complex]],
    dict[str, Any],
]:
    """Linear 3D metallic patch array over a continuous finite ground plane
    with closed-form LCMV interference null-steering complex element weights."""
    lam = C0 / float(freq_hz)
    n_el = max(4, min(12, int(round(n_elements))))
    pitch = float(pitch_m) if pitch_m is not None else 0.556 * lam
    pl = min(float(patch_l_m) if patch_l_m is not None else 0.450 * lam, 0.86 * pitch)
    pw = float(patch_w_m) if patch_w_m is not None else 0.523 * lam
    h = float(height_m) if height_m is not None else 0.041 * lam
    m = max(2, min(4, int(round(mesh_subdiv))))
    en_null = int(round(null_enable)) != 0

    x_centers = [(k - 0.5 * (n_el - 1)) * pitch for k in range(n_el)]
    pos_3d = np.array([[xc, 0.0, h] for xc in x_centers], dtype=np.float64)
    weights = lcmv_null_weights(
        pos_3d,
        freq_hz,
        steer_theta_deg=steer_theta_deg,
        steer_phi_deg=0.0,
        null_theta_deg=null_theta_deg,
        null_phi_deg=0.0,
        null_enable=en_null,
        null_derivative=True,
        taper_db=taper_db,
    )

    # Continuous watertight ground plane aligned to every patch & probe station
    x_breaks: list[float] = []
    elem_x_info: list[tuple[np.ndarray, int, int, int]] = []
    for xc in x_centers:
        xs_p, f_ix, m_lo, m_hi = _symmetric_patch_stations(
            xc, pl, m, feed_frac=0.25, side=-1
        )
        elem_x_info.append((xs_p, f_ix, m_lo, m_hi))
        x_breaks.extend(float(v) for v in xs_p)

    gx_margin = max(0.28 * lam, 0.50 * pl)
    x_breaks.extend([x_centers[0] - 0.5 * pl - gx_margin, x_centers[-1] + 0.5 * pl + gx_margin])
    raw_x = sorted(x_breaks)
    gx_dedup: list[float] = []
    for v in raw_x:
        if not gx_dedup or abs(v - gx_dedup[-1]) > 1e-7:
            gx_dedup.append(v)
    gx_ref = [gx_dedup[0]]
    max_x_step = max(0.45 * pl, 0.16 * lam)
    for a, b in zip(gx_dedup[:-1], gx_dedup[1:], strict=True):
        ns = max(1, int(math.ceil((b - a) / max_x_step)))
        for s in range(1, ns + 1):
            gx_ref.append(a + (b - a) * (s / ns))
    g_xs = np.array(gx_ref, dtype=np.float64)

    ys_p, _fy, y_mlo, y_mhi = _symmetric_patch_stations(0.0, pw, m, feed_frac=0.25)
    gy_margin = max(0.32 * lam, 0.55 * pw)
    g_ys = np.concatenate(
        [
            np.linspace(float(ys_p[0]) - gy_margin, float(ys_p[0]), 3)[:-1],
            ys_p,
            np.linspace(float(ys_p[-1]), float(ys_p[-1]) + gy_margin, 3)[1:],
        ]
    )

    mb = _MeshBuilder(tol=1e-7)
    g_grid = mb.add_grid(g_xs, g_ys, 0.0)

    def _fidx(arr: np.ndarray, val: float) -> int:
        return int(np.argmin(np.abs(arr - val)))

    gy_lo = _fidx(g_ys, float(ys_p[y_mlo]))
    gy_hi = _fidx(g_ys, float(ys_p[y_mhi]))

    raw_ports: list[tuple[tuple[int, int], complex]] = []
    for k, (xs_p, f_ix, _mlo, _mhi) in enumerate(elem_x_info):
        p_grid = mb.add_grid(xs_p, ys_p, h)
        gx_i = _fidx(g_xs, float(xs_p[f_ix]))
        e_pair = mb.add_vertical_probe(
            g_grid[gy_lo][gx_i],
            g_grid[gy_hi][gx_i],
            p_grid[y_mlo][f_ix],
            p_grid[y_mhi][f_ix],
        )
        raw_ports.append((e_pair, complex(weights[k])))

    verts, tris, edges = mb.finalize()
    emap = _edge_lookup(edges)
    z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    feeds: list[tuple[int, complex]] = []
    port_groups: list[list[tuple[int, complex]]] = []
    for (u_v, v_v), volt in raw_ports:
        key = (u_v, v_v) if u_v < v_v else (v_v, u_v)
        ei = emap[key]
        fe = _orient_single_edge(verts, tris, edges, ei, z_axis, volt)
        feeds.append(fe)
        port_groups.append([fe])

    return verts, tris, edges, feeds, {
        "kind": "adaptive_null_array",
        "n_elements": n_el,
        "pitch_m": pitch,
        "patch_l_m": pl,
        "patch_w_m": pw,
        "height_m": h,
        "steer_theta_deg": float(steer_theta_deg),
        "null_theta_deg": float(null_theta_deg),
        "null_enable": en_null,
        "lcmv_weights": [complex(w) for w in weights],
        "wavelength_m": lam,
        "port_edge_groups": port_groups,
    }
