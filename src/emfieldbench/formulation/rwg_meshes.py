"""True 3D Solid Metallic Surface Antenna Mesh Builders for ``AFB-EFIE-RWG-3D-1.0``.

Constructs watertight 3D triangular surface meshes that go beyond thin-wire
approximations:
1. **Air-Dielectric Microstrip Patch over Finite 3D Ground Plane** (solid
   radiating patch + solid finite ground sheet + vertical coax feed strip);
2. **Solid Planar Bowtie Plate Antenna** (wideband flared triangular wings);
3. **Solid Metal Strip / Flat Blade Dipole**;
4. **Solid 90° Corner Reflector Sheet + Driven Strip** (continuous metal walls);
5. **Solid Parabolic Reflector Dish + Focal Feed Strip**.

Every builder returns ``(verts, tris, edges, feed_edge_specs, meta)`` ready
for :func:`~emfieldbench.formulation.rwg.solve_rwg_surface_problem`.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..constants import C0
from .rwg import RwgEdge, build_rwg_basis
from .rwg_airborne import (
    build_adaptive_null_array,
    build_conformal_cyl_patch,
    build_vivaldi_eggcrate,
)
from .rwg_arrays_patches import (
    build_corporate_power_divider,
    build_patch_corp_array,
    build_patch_eshaped,
    build_patch_seq_rot_array,
    build_patch_truncated_cp,
    build_radar_series_patch,
    build_vivaldi_tsa,
)
from .rwg_satcom import (
    build_cubesat_turnstile,
    build_gnss_choke_patch,
    build_hex_patch_aesa,
    build_isoflux_ttc,
    build_offset_reflector_horn,
    build_sotm_phased_array,
    build_stacked_patch_array,
)


def _orient_feed_edges(
    verts: np.ndarray,
    tris: np.ndarray,
    edges: list[RwgEdge],
    edge_indices: list[int],
    axis: np.ndarray,
    voltage: complex = 1.0 + 0.0j,
) -> list[tuple[int, complex]]:
    cents = (verts[tris[:, 0]] + verts[tris[:, 1]] + verts[tris[:, 2]]) / 3.0
    out: list[tuple[int, complex]] = []
    for ei in edge_indices:
        e = edges[ei]
        emid = 0.5 * (verts[e.u] + verts[e.v])
        flow = (
            cents[e.t_minus] - cents[e.t_plus]
            if e.t_minus >= 0
            else emid - cents[e.t_plus]
        )
        sgn = 1.0 if float(np.dot(flow, axis)) >= 0.0 else -1.0
        out.append((ei, complex(sgn * voltage)))
    return out


def _make_grid_quads(
    xs: np.ndarray,
    ys: np.ndarray,
    z_fn,
    *,
    vertex_offset: int = 0,
) -> tuple[np.ndarray, list[tuple[int, int, int]]]:
    nx = len(xs) - 1
    ny = len(ys) - 1
    verts = np.empty(((ny + 1) * (nx + 1), 3), dtype=np.float64)
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            idx = j * (nx + 1) + i
            verts[idx] = (float(x), float(y), float(z_fn(float(x), float(y))))
    tris: list[tuple[int, int, int]] = []
    stride = nx + 1
    for j in range(ny):
        for i in range(nx):
            v00 = vertex_offset + j * stride + i
            v10 = vertex_offset + j * stride + i + 1
            v01 = vertex_offset + (j + 1) * stride + i
            v11 = vertex_offset + (j + 1) * stride + i + 1
            tris.append((v00, v10, v11))
            tris.append((v00, v11, v01))
    return verts, tris


def build_solid_strip_dipole(
    freq_hz: float,
    *,
    length_m: float | None = None,
    width_m: float | None = None,
    n_along: int = 20,
    n_across: int = 2,
) -> tuple[np.ndarray, np.ndarray, list[RwgEdge], list[tuple[int, complex]], dict[str, Any]]:
    """Solid flat metallic blade / strip dipole along Y in the XY plane."""
    lam = C0 / float(freq_hz)
    length = float(length_m) if length_m is not None else 0.465 * lam
    width = float(width_m) if width_m is not None else 0.025 * lam
    na = max(int(n_along), 6)
    if na % 2 == 1:
        na += 1
    nw = max(int(n_across), 1)
    xs = np.linspace(-0.5 * width, 0.5 * width, nw + 1)
    ys = np.linspace(-0.5 * length, 0.5 * length, na + 1)
    verts, tri_list = _make_grid_quads(xs, ys, lambda _x, _y: 0.0)
    tris = np.array(tri_list, dtype=np.int64)
    edges = build_rwg_basis(verts, tris)
    f_idxs = [
        i
        for i, e in enumerate(edges)
        if abs(float(verts[e.u, 1])) < 1.0e-7 and abs(float(verts[e.v, 1])) < 1.0e-7
    ]
    feeds = _orient_feed_edges(verts, tris, edges, f_idxs, np.array([0.0, 1.0, 0.0]))
    return verts, tris, edges, feeds, {
        "kind": "strip_dipole",
        "length_m": length,
        "width_m": width,
        "wavelength_m": lam,
    }


def build_solid_bowtie_plate(
    freq_hz: float,
    *,
    arm_len_m: float | None = None,
    flare_deg: float = 60.0,
    neck_w_m: float | None = None,
    n_radial: int = 8,
    n_across: int = 3,
) -> tuple[np.ndarray, np.ndarray, list[RwgEdge], list[tuple[int, complex]], dict[str, Any]]:
    """Wideband solid metallic bowtie plate antenna (flared wings along ±Y)."""
    lam = C0 / float(freq_hz)
    arm = float(arm_len_m) if arm_len_m is not None else 0.24 * lam
    neck = float(neck_w_m) if neck_w_m is not None else 0.02 * lam
    half_flare = math.radians(max(10.0, min(140.0, float(flare_deg))) * 0.5)
    nr = max(int(n_radial), 4)
    nw = max(int(n_across), 2)

    ys = np.linspace(-arm, arm, 2 * nr + 1)
    u_frac = np.linspace(-0.5, 0.5, nw + 1)
    verts = np.empty(((2 * nr + 1) * (nw + 1), 3), dtype=np.float64)
    for j, y in enumerate(ys):
        w_y = neck + 2.0 * abs(float(y)) * math.tan(half_flare)
        for i, uf in enumerate(u_frac):
            verts[j * (nw + 1) + i] = (float(uf * w_y), float(y), 0.0)
    tris_l: list[tuple[int, int, int]] = []
    stride = nw + 1
    for j in range(2 * nr):
        for i in range(nw):
            v00 = j * stride + i
            v10 = j * stride + i + 1
            v01 = (j + 1) * stride + i
            v11 = (j + 1) * stride + i + 1
            tris_l.append((v00, v10, v11))
            tris_l.append((v00, v11, v01))
    tris = np.array(tris_l, dtype=np.int64)
    edges = build_rwg_basis(verts, tris)
    f_idxs = [
        i
        for i, e in enumerate(edges)
        if abs(float(verts[e.u, 1])) < 1.0e-7 and abs(float(verts[e.v, 1])) < 1.0e-7
    ]
    feeds = _orient_feed_edges(verts, tris, edges, f_idxs, np.array([0.0, 1.0, 0.0]))
    return verts, tris, edges, feeds, {
        "kind": "bowtie",
        "arm_len_m": arm,
        "flare_deg": flare_deg,
        "neck_w_m": neck,
        "wavelength_m": lam,
    }


def build_solid_patch_over_ground(
    freq_hz: float,
    *,
    patch_l_m: float | None = None,
    patch_w_m: float | None = None,
    height_m: float | None = None,
    ground_l_m: float | None = None,
    ground_w_m: float | None = None,
    feed_offset_frac: float = 0.34,
    nx_patch: int = 8,
    ny_patch: int = 8,
) -> tuple[np.ndarray, np.ndarray, list[RwgEdge], list[tuple[int, complex]], dict[str, Any]]:
    """True 3D Air-Dielectric Microstrip Patch over a Finite 3D Metal Ground Plane.

    The patch sits at ``z = height_m`` centered at ``(0, 0)``, resonant along X
    (length ``patch_l_m ≈ 0.450 λ``). A vertical metallic feed strip joins the
    finite ground plate (``z = 0``) to the patch at ``x = -feed_offset_frac * L``,
    with the delta-gap feed applied across the probe base edge.
    """
    lam = C0 / float(freq_hz)
    pl = float(patch_l_m) if patch_l_m is not None else 0.450 * lam
    pw = float(patch_w_m) if patch_w_m is not None else 0.56 * lam
    h = float(height_m) if height_m is not None else 0.045 * lam
    gl = float(ground_l_m) if ground_l_m is not None else max(1.6 * pl, 0.80 * lam)
    gw = float(ground_w_m) if ground_w_m is not None else max(1.6 * pw, 0.85 * lam)

    # Construct aligned X and Y node coordinates shared by ground and patch so the
    # vertical feed strip shares exact vertices with both plates (watertight!).
    nxp = max(int(nx_patch), 4)
    nyp = max(int(ny_patch), 4)
    if nxp % 2 == 1:
        nxp += 1
    if nyp % 2 == 1:
        nyp += 1

    # Patch X nodes: place the feed station smoothly at exact x_target with
    # piecewise-uniform spacing on each side so triangles stay well-conditioned
    # and feed_offset_frac tunes input impedance continuously (no grid snapping).
    x_target = -max(0.05, min(0.45, float(feed_offset_frac))) * pl
    fx_i = int(round(((x_target + 0.5 * pl) / pl) * nxp))
    fx_i = max(1, min(nxp - 1, fx_i))
    x_left = np.linspace(-0.5 * pl, x_target, fx_i + 1)
    x_right = np.linspace(x_target, 0.5 * pl, nxp - fx_i + 1)[1:]
    x_patch = np.concatenate([x_left, x_right])
    y_patch = np.linspace(-0.5 * pw, 0.5 * pw, nyp + 1)
    # Narrow probe strip centered at y = 0: fixed physical width (independent of
    # ny_patch) so mesh refinement does not shrink the pin and inflate probe X_L.
    probe_w = min(0.04 * lam, 0.065 * pw)
    y_half = np.linspace(0.5 * probe_w, 0.5 * pw, nyp // 2)
    y_patch = np.concatenate([-y_half[::-1], y_half])  # odd cells, central = probe_w
    fy_lo = (len(y_patch) // 2) - 1
    fy_hi = fy_lo + 1

    # Ground plate nodes extend smoothly beyond patch edges by 2 rings on each side
    x_g_l = np.linspace(-0.5 * gl, -0.5 * pl, 3)[:-1]
    x_g_r = np.linspace(0.5 * pl, 0.5 * gl, 3)[1:]
    x_gnd = np.concatenate([x_g_l, x_patch, x_g_r])
    y_g_l = np.linspace(-0.5 * gw, -0.5 * pw, 3)[:-1]
    y_g_r = np.linspace(0.5 * pw, 0.5 * gw, 3)[1:]
    y_gnd = np.concatenate([y_g_l, y_patch, y_g_r])

    # 1. Patch mesh at z = h
    v_p, t_p = _make_grid_quads(x_patch, y_patch, lambda _x, _y: h, vertex_offset=0)
    # 2. Ground plate mesh at z = 0
    off_g = len(v_p)
    v_g, t_g = _make_grid_quads(x_gnd, y_gnd, lambda _x, _y: 0.0, vertex_offset=off_g)

    # 3. Vertical feed strip (2 vertical segments from z=0 to z=h) sharing exact
    #    bottom vertices on ground plate and exact top vertices on patch!
    px_stride = len(x_patch)
    gx_stride = len(x_gnd)
    gx_feed = len(x_g_l) + fx_i
    gy_lo = len(y_g_l) + fy_lo
    gy_hi = len(y_g_l) + fy_hi

    p_lo = fy_lo * px_stride + fx_i
    p_hi = fy_hi * px_stride + fx_i
    g_lo = off_g + gy_lo * gx_stride + gx_feed
    g_hi = off_g + gy_hi * gx_stride + gx_feed

    # Add 1 midpoint row at z = 0.5 * h so feed edge sits cleanly between two vertical probe quads
    off_mid = off_g + len(v_g)
    x_f = float(x_patch[fx_i])
    v_mid = np.array(
        [
            [x_f, float(y_patch[fy_lo]), 0.5 * h],
            [x_f, float(y_patch[fy_hi]), 0.5 * h],
        ],
        dtype=np.float64,
    )
    m_lo = off_mid
    m_hi = off_mid + 1
    t_probe = [
        (g_lo, g_hi, m_hi),
        (g_lo, m_hi, m_lo),
        (m_lo, m_hi, p_hi),
        (m_lo, p_hi, p_lo),
    ]

    verts = np.vstack([v_p, v_g, v_mid])
    tris = np.array(t_p + t_g + t_probe, dtype=np.int64)
    edges = build_rwg_basis(verts, tris)

    # Feed edge is the horizontal probe midpoint edge (m_lo, m_hi)
    f_idxs = [
        i
        for i, e in enumerate(edges)
        if {e.u, e.v} == {m_lo, m_hi}
    ]
    feeds = _orient_feed_edges(verts, tris, edges, f_idxs, np.array([0.0, 0.0, 1.0]))
    return verts, tris, edges, feeds, {
        "kind": "patch_ground",
        "patch_l_m": pl,
        "patch_w_m": pw,
        "height_m": h,
        "ground_l_m": gl,
        "ground_w_m": gw,
        "feed_x_m": x_f,
        "wavelength_m": lam,
    }


def build_solid_corner_reflector(
    freq_hz: float,
    *,
    dipole_len_m: float | None = None,
    spacing_m: float | None = None,
    wall_len_m: float | None = None,
    wall_h_m: float | None = None,
    angle_deg: float = 90.0,
    n_wall_r: int = 6,
    n_wall_z: int = 7,
) -> tuple[np.ndarray, np.ndarray, list[RwgEdge], list[tuple[int, complex]], dict[str, Any]]:
    """Solid 3D metal corner reflector (2 continuous sheets at ``angle_deg``) + driven strip."""
    lam = C0 / float(freq_hz)
    dlen = float(dipole_len_m) if dipole_len_m is not None else 0.465 * lam
    dw = 0.02 * lam
    sp = float(spacing_m) if spacing_m is not None else 0.35 * lam
    wlen = float(wall_len_m) if wall_len_m is not None else 0.70 * lam
    wh = float(wall_h_m) if wall_h_m is not None else 0.65 * lam
    half_a = math.radians(max(45.0, min(150.0, float(angle_deg))) * 0.5)

    # 1. Driven vertical strip at x = sp, y = 0, z in [-dlen/2, +dlen/2]
    ys_d = np.linspace(-0.5 * dw, 0.5 * dw, 2)
    zs_d = np.linspace(-0.5 * dlen, 0.5 * dlen, 17)
    v_d = np.empty((len(zs_d) * len(ys_d), 3), dtype=np.float64)
    for j, z in enumerate(zs_d):
        for i, y in enumerate(ys_d):
            v_d[j * 2 + i] = (sp, float(y), float(z))
    t_d: list[tuple[int, int, int]] = []
    for j in range(len(zs_d) - 1):
        v00, v10, v01, v11 = 2 * j, 2 * j + 1, 2 * (j + 1), 2 * (j + 1) + 1
        t_d.extend([(v00, v10, v11), (v00, v11, v01)])

    # 2. Continuous corner reflector walls sharing the apex crease along Z at (0, 0, z)
    nr = max(int(n_wall_r), 3)
    nz = max(int(n_wall_z), 3)
    zs_w = np.linspace(-0.5 * wh, 0.5 * wh, nz + 1)
    rs_w = np.linspace(0.0, wlen, nr + 1)
    # Unified unfolded sheet parameter s in [-nr, +nr] so apex (s=0) shares vertices!
    s_idx = np.arange(-nr, nr + 1)
    off_w = len(v_d)
    v_w = np.empty(((nz + 1) * len(s_idx), 3), dtype=np.float64)
    stride = len(s_idx)
    for j, z in enumerate(zs_w):
        for i, si in enumerate(s_idx):
            r = float(rs_w[abs(int(si))])
            x = r * math.cos(half_a)
            y = (1.0 if si >= 0 else -1.0) * r * math.sin(half_a)
            v_w[j * stride + i] = (x, y, float(z))
    t_w: list[tuple[int, int, int]] = []
    for j in range(nz):
        for i in range(stride - 1):
            v00 = off_w + j * stride + i
            v10 = off_w + j * stride + i + 1
            v01 = off_w + (j + 1) * stride + i
            v11 = off_w + (j + 1) * stride + i + 1
            t_w.extend([(v00, v10, v11), (v00, v11, v01)])

    verts = np.vstack([v_d, v_w])
    tris = np.array(t_d + t_w, dtype=np.int64)
    edges = build_rwg_basis(verts, tris)
    f_idxs = [
        i
        for i, e in enumerate(edges)
        if e.u < off_w
        and e.v < off_w
        and abs(float(verts[e.u, 2])) < 1.0e-7
        and abs(float(verts[e.v, 2])) < 1.0e-7
    ]
    feeds = _orient_feed_edges(verts, tris, edges, f_idxs, np.array([0.0, 0.0, 1.0]))
    return verts, tris, edges, feeds, {
        "kind": "corner_reflector",
        "dipole_len_m": dlen,
        "spacing_m": sp,
        "wall_len_m": wlen,
        "wall_h_m": wh,
        "angle_deg": angle_deg,
        "wavelength_m": lam,
    }


def build_solid_parabolic_dish(
    freq_hz: float,
    *,
    diameter_m: float | None = None,
    focal_m: float | None = None,
    n_rings: int = 5,
    n_az: int = 16,
) -> tuple[np.ndarray, np.ndarray, list[RwgEdge], list[tuple[int, complex]], dict[str, Any]]:
    """True 3D curved solid parabolic dish reflector (pointing +X) + focal feed strip."""
    lam = C0 / float(freq_hz)
    diam = float(diameter_m) if diameter_m is not None else 1.5 * lam
    foc = float(focal_m) if focal_m is not None else 0.42 * diam
    rad = 0.5 * diam

    # 1. Focal feed strip at x = foc, along Y
    dlen = 0.465 * lam
    dw = 0.02 * lam
    xs_d = np.linspace(-0.5 * dw, 0.5 * dw, 2)
    ys_d = np.linspace(-0.5 * dlen, 0.5 * dlen, 15)
    v_d = np.empty((len(ys_d) * 2, 3), dtype=np.float64)
    for j, y in enumerate(ys_d):
        for i, dz in enumerate(xs_d):
            v_d[j * 2 + i] = (foc, float(y), float(dz))
    t_d: list[tuple[int, int, int]] = []
    for j in range(len(ys_d) - 1):
        v00, v10, v01, v11 = 2 * j, 2 * j + 1, 2 * (j + 1), 2 * (j + 1) + 1
        t_d.extend([(v00, v10, v11), (v00, v11, v01)])

    # 2. Curved solid parabolic surface x = (y^2 + z^2) / (4 f)
    off_dish = len(v_d)
    nr = max(int(n_rings), 3)
    na = max(int(n_az), 8)
    v_list: list[list[float]] = [[0.0, 0.0, 0.0]]  # apex vertex
    phis = np.linspace(0.0, 2.0 * math.pi, na, endpoint=False)
    for ri in range(1, nr + 1):
        rr = rad * (ri / nr)
        x_r = (rr * rr) / (4.0 * foc)
        for phi in phis:
            v_list.append([x_r, rr * math.cos(phi), rr * math.sin(phi)])
    v_dish = np.array(v_list, dtype=np.float64)

    t_dish: list[tuple[int, int, int]] = []
    # Apex fan
    for k in range(na):
        kn = (k + 1) % na
        t_dish.append((off_dish, off_dish + 1 + k, off_dish + 1 + kn))
    # Concentric quads
    for ri in range(1, nr):
        b0 = off_dish + 1 + (ri - 1) * na
        b1 = off_dish + 1 + ri * na
        for k in range(na):
            kn = (k + 1) % na
            t_dish.append((b0 + k, b1 + k, b1 + kn))
            t_dish.append((b0 + k, b1 + kn, b0 + kn))

    verts = np.vstack([v_d, v_dish])
    tris = np.array(t_d + t_dish, dtype=np.int64)
    edges = build_rwg_basis(verts, tris)
    f_idxs = [
        i
        for i, e in enumerate(edges)
        if e.u < off_dish
        and e.v < off_dish
        and abs(float(verts[e.u, 1])) < 1.0e-7
        and abs(float(verts[e.v, 1])) < 1.0e-7
    ]
    feeds = _orient_feed_edges(verts, tris, edges, f_idxs, np.array([0.0, 1.0, 0.0]))
    return verts, tris, edges, feeds, {
        "kind": "parabolic_dish",
        "diameter_m": diam,
        "focal_m": foc,
        "wavelength_m": lam,
    }


SURFACE_TEMPLATES: tuple[str, ...] = (
    "patch_ground",
    "bowtie",
    "strip_dipole",
    "corner_reflector",
    "parabolic_dish",
    "hex_patch_aesa",
    "stacked_patch_array",
    "sotm_phased_array",
    "isoflux_ttc",
    "cubesat_turnstile",
    "offset_reflector_horn",
    "gnss_choke_patch",
    "vivaldi_tsa",
    "patch_eshaped",
    "patch_truncated_cp",
    "patch_seq_rot_array",
    "radar_series_patch",
    "conformal_cyl_patch",
    "vivaldi_eggcrate",
    "adaptive_null_array",
    "patch_corp_array",
    "corporate_power_divider",
    "patch_inset_substrate",
    "patch_stacked_substrate",
    "dielectric_dra",
)

#: Default design frequency [MHz] for each solid 3D surface template.
SURFACE_DEFAULT_FREQ_MHZ: dict[str, float] = {
    "patch_ground": 2450.0,
    "bowtie": 2450.0,
    "strip_dipole": 144.0,
    "corner_reflector": 435.0,
    "parabolic_dish": 2450.0,
    "hex_patch_aesa": 11700.0,
    "stacked_patch_array": 12500.0,
    "sotm_phased_array": 20000.0,
    "isoflux_ttc": 2250.0,
    "cubesat_turnstile": 435.5,
    "offset_reflector_horn": 8400.0,
    "gnss_choke_patch": 1575.42,
    "vivaldi_tsa": 6000.0,
    "patch_eshaped": 5800.0,
    "patch_truncated_cp": 915.0,
    "patch_seq_rot_array": 5800.0,
    "radar_series_patch": 77000.0,
    "conformal_cyl_patch": 5800.0,
    "vivaldi_eggcrate": 12000.0,
    "adaptive_null_array": 2450.0,
    "patch_corp_array": 5800.0,
    "corporate_power_divider": 5800.0,
    "patch_inset_substrate": 2450.0,
    "patch_stacked_substrate": 5800.0,
    "dielectric_dra": 3500.0,
}

#: Headless parameter schema per solid 3D surface template.
#: Each tuple: ``(key, i18n_label_key, unit_kind, lo_disp, hi_disp, decimals,
#: step_disp, default_si_fn(lam_m))`` where ``unit_kind`` is ``"mm"`` (stored
#: as metres in ``SurfaceSpec.params``, edited as mm in the UI), ``"deg"``
#: (degrees), or ``"frac"`` (dimensionless ratio).
SURFACE_PARAM_SPECS: dict[
    str, list[tuple[str, str, str, float, float, int, float, Any]]
] = {
    "patch_ground": [
        ("patch_l_m", "s3d_p_patch_l", "mm", 2.0, 5000.0, 2, 1.0, lambda lam: 0.450 * lam),
        ("patch_w_m", "s3d_p_patch_w", "mm", 2.0, 5000.0, 2, 1.0, lambda lam: 0.560 * lam),
        ("height_m", "s3d_p_height", "mm", 0.5, 1000.0, 2, 0.5, lambda lam: 0.045 * lam),
        ("ground_l_m", "s3d_p_ground_l", "mm", 5.0, 10000.0, 2, 2.0, lambda lam: 0.800 * lam),
        ("ground_w_m", "s3d_p_ground_w", "mm", 5.0, 10000.0, 2, 2.0, lambda lam: 0.850 * lam),
        ("feed_offset_frac", "s3d_p_feed_off", "frac", 0.05, 0.45, 2, 0.02, lambda _lam: 0.34),
        ("nx_patch", "s3d_p_nx_patch", "int", 4, 24, 0, 2, lambda _lam: 8),
        ("ny_patch", "s3d_p_ny_patch", "int", 4, 24, 0, 2, lambda _lam: 8),
    ],
    "bowtie": [
        ("arm_len_m", "s3d_p_arm_len", "mm", 2.0, 5000.0, 2, 1.0, lambda lam: 0.240 * lam),
        ("flare_deg", "s3d_p_flare", "deg", 15.0, 130.0, 1, 5.0, lambda _lam: 60.0),
        ("neck_w_m", "s3d_p_neck_w", "mm", 0.5, 1000.0, 2, 0.5, lambda lam: 0.020 * lam),
        ("n_radial", "s3d_p_n_radial", "int", 4, 24, 0, 1, lambda _lam: 8),
        ("n_across", "s3d_p_n_across", "int", 2, 12, 0, 1, lambda _lam: 3),
    ],
    "strip_dipole": [
        ("length_m", "s3d_p_length", "mm", 5.0, 25000.0, 1, 5.0, lambda lam: 0.465 * lam),
        ("width_m", "s3d_p_width", "mm", 0.5, 5000.0, 1, 2.0, lambda lam: 0.025 * lam),
        ("n_along", "s3d_p_n_along", "int", 6, 64, 0, 2, lambda _lam: 20),
        ("n_across", "s3d_p_n_across", "int", 1, 10, 0, 1, lambda _lam: 2),
    ],
    "corner_reflector": [
        ("dipole_len_m", "s3d_p_length", "mm", 5.0, 15000.0, 1, 5.0, lambda lam: 0.465 * lam),
        ("spacing_m", "s3d_p_spacing", "mm", 2.0, 10000.0, 1, 5.0, lambda lam: 0.350 * lam),
        ("wall_len_m", "s3d_p_wall_len", "mm", 5.0, 15000.0, 1, 5.0, lambda lam: 0.700 * lam),
        ("wall_h_m", "s3d_p_wall_h", "mm", 5.0, 15000.0, 1, 5.0, lambda lam: 0.650 * lam),
        ("angle_deg", "s3d_p_angle", "deg", 45.0, 150.0, 1, 5.0, lambda _lam: 90.0),
        ("n_wall_r", "s3d_p_n_wall_r", "int", 3, 20, 0, 1, lambda _lam: 6),
        ("n_wall_z", "s3d_p_n_wall_z", "int", 3, 24, 0, 1, lambda _lam: 7),
    ],
    "parabolic_dish": [
        ("diameter_m", "s3d_p_diameter", "mm", 10.0, 20000.0, 1, 5.0, lambda lam: 1.50 * lam),
        ("focal_m", "s3d_p_focal", "mm", 5.0, 20000.0, 1, 5.0, lambda lam: 0.45 * lam),
        ("n_rings", "s3d_p_n_rings", "int", 3, 16, 0, 1, lambda _lam: 5),
        ("n_az", "s3d_p_n_az", "int", 8, 48, 0, 2, lambda _lam: 16),
    ],
    "hex_patch_aesa": [
        ("n_rings", "s3d_p_hex_rings", "int", 1, 12, 0, 1, lambda _lam: 2),
        ("pitch_m", "s3d_p_pitch", "mm", 2.0, 5000.0, 2, 0.5, lambda lam: 0.566 * lam),
        ("patch_size_m", "s3d_p_patch_size", "mm", 1.5, 4500.0, 2, 0.5, lambda lam: 0.437 * lam),
        ("height_m", "s3d_p_height", "mm", 0.2, 1000.0, 2, 0.2, lambda lam: 0.037 * lam),
        ("feed_offset_frac", "s3d_p_feed_off", "frac", 0.18, 0.42, 2, 0.02, lambda _lam: 0.38),
        ("steer_theta_deg", "s3d_p_steer_th", "deg", -75.0, 75.0, 1, 5.0, lambda _lam: 0.0),
        ("steer_phi_deg", "s3d_p_steer_ph", "deg", -180.0, 180.0, 1, 15.0, lambda _lam: 0.0),
        ("beam_sep_deg", "s3d_p_beam_sep", "deg", 0.0, 45.0, 1, 5.0, lambda _lam: 0.0),
        ("pol_sense", "s3d_p_pol_sense", "int", -1, 1, 0, 1, lambda _lam: 1),
        ("taper_db", "s3d_p_taper_db", "frac", 0.0, 35.0, 1, 2.0, lambda _lam: 0.0),
        ("taylor_sll_db", "s3d_p_taylor_sll", "frac", 0.0, 50.0, 1, 2.0, lambda _lam: 0.0),
        ("taylor_nbar", "s3d_p_taylor_nbar", "int", 2, 10, 0, 1, lambda _lam: 5),
        ("monopulse_mode", "s3d_p_monopulse", "int", 0, 2, 0, 1, lambda _lam: 0),
        ("chassis_depth_m", "s3d_p_chassis_d", "mm", 0.0, 500.0, 1, 2.0, lambda _lam: 0.0),
        ("mesh_subdiv", "s3d_p_mesh_sub", "int", 1, 4, 0, 1, lambda _lam: 2),
    ],
    "stacked_patch_array": [
        ("nx", "s3d_p_nx_el", "int", 1, 6, 0, 1, lambda _lam: 4),
        ("ny", "s3d_p_ny_el", "int", 1, 6, 0, 1, lambda _lam: 4),
        ("pitch_m", "s3d_p_pitch", "mm", 2.0, 5000.0, 2, 0.5, lambda lam: 0.625 * lam),
        ("lower_patch_m", "s3d_p_lower_l", "mm", 1.5, 4500.0, 2, 0.2, lambda lam: 0.484 * lam),
        ("upper_patch_m", "s3d_p_upper_l", "mm", 1.5, 4500.0, 2, 0.2, lambda lam: 0.384 * lam),
        ("h_lower_m", "s3d_p_h_lower", "mm", 0.1, 500.0, 2, 0.1, lambda lam: 0.058 * lam),
        ("h_upper_m", "s3d_p_h_upper", "mm", 0.2, 1000.0, 2, 0.2, lambda lam: 0.158 * lam),
        ("feed_offset_frac", "s3d_p_feed_off", "frac", 0.18, 0.42, 2, 0.02, lambda _lam: 0.34),
        ("pol_sense", "s3d_p_pol_sense", "int", -1, 1, 0, 1, lambda _lam: 1),
        ("mesh_subdiv", "s3d_p_mesh_sub", "int", 2, 4, 0, 1, lambda _lam: 2),
    ],
    "sotm_phased_array": [
        ("nx", "s3d_p_nx_el", "int", 2, 8, 0, 1, lambda _lam: 6),
        ("ny", "s3d_p_ny_el", "int", 2, 8, 0, 1, lambda _lam: 6),
        ("pitch_m", "s3d_p_pitch", "mm", 1.5, 5000.0, 2, 0.2, lambda lam: 0.547 * lam),
        ("patch_size_m", "s3d_p_patch_size", "mm", 1.0, 4500.0, 2, 0.2, lambda lam: 0.444 * lam),
        ("height_m", "s3d_p_height", "mm", 0.1, 1000.0, 2, 0.1, lambda lam: 0.050 * lam),
        ("feed_offset_frac", "s3d_p_feed_off", "frac", 0.18, 0.42, 2, 0.02, lambda _lam: 0.38),
        ("taylor_sll_db", "s3d_p_taylor_sll", "frac", 13.5, 40.0, 1, 2.0, lambda _lam: 28.0),
        ("steer_theta_deg", "s3d_p_steer_th", "deg", -45.0, 45.0, 1, 5.0, lambda _lam: 0.0),
        ("steer_phi_deg", "s3d_p_steer_ph", "deg", -180.0, 180.0, 1, 15.0, lambda _lam: 0.0),
        ("pol_sense", "s3d_p_pol_sense", "int", -1, 1, 0, 1, lambda _lam: 1),
        ("mesh_subdiv", "s3d_p_mesh_sub", "int", 2, 4, 0, 1, lambda _lam: 2),
    ],
    "isoflux_ttc": [
        ("ground_diam_m", "s3d_p_gnd_diam", "mm", 20.0, 10000.0, 1, 5.0, lambda lam: 1.55 * lam),
        ("rim_height_m", "s3d_p_rim_h", "mm", 2.0, 2000.0, 1, 2.0, lambda lam: 0.16 * lam),
        ("ring_radius_m", "s3d_p_ring_r", "mm", 5.0, 4000.0, 1, 2.0, lambda lam: 0.44 * lam),
        ("nadir_weight", "s3d_p_nadir_w", "frac", 0.0, 1.5, 2, 0.05, lambda _lam: 0.65),
        ("pol_sense", "s3d_p_pol_sense", "int", -1, 1, 0, 1, lambda _lam: 1),
        ("n_az", "s3d_p_n_az", "int", 12, 32, 0, 2, lambda _lam: 16),
        ("n_rings", "s3d_p_n_rings", "int", 3, 8, 0, 1, lambda _lam: 4),
    ],
    "cubesat_turnstile": [
        ("chassis_w_m", "s3d_p_bus_w", "mm", 50.0, 1000.0, 1, 10.0, lambda _lam: 0.100),
        ("chassis_d_m", "s3d_p_bus_d", "mm", 50.0, 1000.0, 1, 10.0, lambda _lam: 0.100),
        ("chassis_h_m", "s3d_p_bus_h", "mm", 50.0, 2000.0, 1, 10.0, lambda _lam: 0.3405),
        ("rod_len_m", "s3d_p_rod_len", "mm", 20.0, 5000.0, 1, 2.0, lambda lam: 0.210 * lam),
        ("rod_width_m", "s3d_p_rod_w", "mm", 2.0, 100.0, 1, 1.0, lambda _lam: 0.012),
        ("cant_deg", "s3d_p_cant_deg", "deg", 5.0, 85.0, 1, 5.0, lambda _lam: 45.0),
        ("pol_sense", "s3d_p_pol_sense", "int", -1, 1, 0, 1, lambda _lam: 1),
        ("n_rod_seg", "s3d_p_n_rod", "int", 4, 16, 0, 2, lambda _lam: 8),
        ("n_body_z", "s3d_p_n_body", "int", 3, 12, 0, 1, lambda _lam: 5),
    ],
    "offset_reflector_horn": [
        ("diameter_m", "s3d_p_diameter", "mm", 10.0, 20000.0, 1, 2.0, lambda lam: 2.40 * lam),
        ("focal_m", "s3d_p_focal", "mm", 5.0, 20000.0, 1, 2.0, lambda lam: 1.80 * lam),
        ("offset_z_m", "s3d_p_offset_z", "mm", 5.0, 20000.0, 1, 2.0, lambda lam: 1.56 * lam),
        ("horn_aperture_m", "s3d_p_horn_ap", "mm", 2.0, 5000.0, 1, 1.0, lambda lam: 0.85 * lam),
        ("horn_len_m", "s3d_p_horn_len", "mm", 2.0, 5000.0, 1, 1.0, lambda lam: 0.90 * lam),
        ("pol_sense", "s3d_p_pol_sense", "int", -1, 1, 0, 1, lambda _lam: 1),
        ("n_rings", "s3d_p_n_rings", "int", 4, 12, 0, 1, lambda _lam: 6),
        ("n_az", "s3d_p_n_az", "int", 12, 36, 0, 2, lambda _lam: 20),
    ],
    "gnss_choke_patch": [
        ("patch_size_m", "s3d_p_patch_size", "mm", 5.0, 5000.0, 1, 1.0, lambda lam: 0.455 * lam),
        ("patch_height_m", "s3d_p_height", "mm", 0.5, 500.0, 2, 0.5, lambda lam: 0.045 * lam),
        ("ground_diam_m", "s3d_p_gnd_diam", "mm", 20.0, 10000.0, 1, 5.0, lambda lam: 1.78 * lam),
        ("n_chokes", "s3d_p_n_chokes", "int", 1, 4, 0, 1, lambda _lam: 2),
        ("choke_height_m", "s3d_p_choke_h", "mm", 2.0, 2000.0, 1, 2.0, lambda lam: 0.25 * lam),
        ("pol_sense", "s3d_p_pol_sense", "int", -1, 1, 0, 1, lambda _lam: 1),
        ("n_az", "s3d_p_n_az", "int", 12, 36, 0, 2, lambda _lam: 20),
        ("n_patch", "s3d_p_n_patch", "int", 2, 6, 0, 2, lambda _lam: 4),
    ],
    "vivaldi_tsa": [
        ("n_elements", "s3d_p_n_elements", "int", 1, 8, 0, 1, lambda _lam: 4),
        ("pitch_m", "s3d_p_pitch", "mm", 2.0, 5000.0, 2, 1.0, lambda lam: 0.48 * lam),
        ("flare_len_m", "s3d_p_flare_len", "mm", 5.0, 10000.0, 2, 2.0, lambda lam: 1.30 * lam),
        ("mouth_w_m", "s3d_p_mouth_w", "mm", 2.0, 4800.0, 2, 1.0, lambda lam: 0.44 * lam),
        ("throat_w_m", "s3d_p_throat_w", "mm", 0.2, 500.0, 2, 0.2, lambda lam: 0.024 * lam),
        ("back_len_m", "s3d_p_back_len", "mm", 1.0, 3000.0, 2, 1.0, lambda lam: 0.32 * lam),
        ("exp_rate", "s3d_p_exp_rate", "frac", 0.5, 8.0, 2, 0.2, lambda _lam: 2.9),
        ("steer_az_deg", "s3d_p_steer_az", "deg", -45.0, 45.0, 1, 5.0, lambda _lam: 0.0),
        ("n_axial", "s3d_p_n_axial", "int", 5, 16, 0, 1, lambda _lam: 8),
        ("n_fin", "s3d_p_n_fin", "int", 1, 4, 0, 1, lambda _lam: 2),
    ],
    "patch_eshaped": [
        ("patch_l_m", "s3d_p_patch_l", "mm", 2.0, 5000.0, 2, 0.5, lambda lam: 0.397 * lam),
        ("patch_w_m", "s3d_p_patch_w", "mm", 2.0, 5000.0, 2, 0.5, lambda lam: 0.561 * lam),
        ("height_m", "s3d_p_height", "mm", 0.5, 1000.0, 2, 0.2, lambda lam: 0.081 * lam),
        ("ground_l_m", "s3d_p_ground_l", "mm", 5.0, 10000.0, 2, 2.0, lambda lam: 1.16 * lam),
        ("ground_w_m", "s3d_p_ground_w", "mm", 5.0, 10000.0, 2, 2.0, lambda lam: 1.16 * lam),
        ("slot_len_m", "s3d_p_slot_len", "mm", 1.0, 4000.0, 2, 0.5, lambda lam: 0.271 * lam),
        ("slot_w_m", "s3d_p_slot_w", "mm", 0.2, 500.0, 2, 0.2, lambda lam: 0.039 * lam),
        ("slot_spacing_m", "s3d_p_slot_sp", "mm", 1.0, 4000.0, 2, 0.5, lambda lam: 0.174 * lam),
        ("feed_offset_frac", "s3d_p_feed_off", "frac", 0.04, 0.42, 2, 0.02, lambda _lam: 0.24),
        ("mesh_subdiv", "s3d_p_mesh_sub", "int", 1, 4, 0, 1, lambda _lam: 1),
    ],
    "patch_truncated_cp": [
        ("patch_size_m", "s3d_p_patch_size", "mm", 3.0, 5000.0, 2, 1.0, lambda lam: 0.455 * lam),
        ("chamfer_m", "s3d_p_chamfer", "mm", 0.5, 1500.0, 2, 0.5, lambda lam: 0.067 * lam),
        ("height_m", "s3d_p_height", "mm", 0.3, 1000.0, 2, 0.5, lambda lam: 0.029 * lam),
        ("ground_size_m", "s3d_p_gnd_size", "mm", 8.0, 10000.0, 2, 5.0, lambda lam: 0.794 * lam),
        ("feed_offset_frac", "s3d_p_feed_off", "frac", 0.06, 0.42, 2, 0.02, lambda _lam: 0.24),
        ("pol_sense", "s3d_p_pol_sense", "int", -1, 1, 0, 1, lambda _lam: 1),
        ("n_patch", "s3d_p_n_patch", "int", 3, 10, 0, 1, lambda _lam: 5),
    ],
    "patch_seq_rot_array": [
        ("pitch_m", "s3d_p_pitch", "mm", 3.0, 5000.0, 2, 0.5, lambda lam: 0.658 * lam),
        ("patch_size_m", "s3d_p_patch_size", "mm", 2.0, 4500.0, 2, 0.5, lambda lam: 0.460 * lam),
        ("chamfer_m", "s3d_p_chamfer", "mm", 0.2, 1500.0, 2, 0.2, lambda lam: 0.068 * lam),
        ("height_m", "s3d_p_height", "mm", 0.2, 1000.0, 2, 0.2, lambda lam: 0.0426 * lam),
        ("ground_size_m", "s3d_p_gnd_size", "mm", 10.0, 15000.0, 2, 2.0, lambda lam: 1.838 * lam),
        ("feed_offset_frac", "s3d_p_feed_off", "frac", 0.06, 0.42, 2, 0.02, lambda _lam: 0.22),
        ("pol_sense", "s3d_p_pol_sense", "int", -1, 1, 0, 1, lambda _lam: 1),
        ("mesh_subdiv", "s3d_p_mesh_sub", "int", 2, 5, 0, 1, lambda _lam: 3),
    ],
    "radar_series_patch": [
        ("n_elements", "s3d_p_n_elements", "int", 3, 12, 0, 1, lambda _lam: 8),
        ("patch_l_m", "s3d_p_patch_l", "mm", 0.5, 5000.0, 3, 0.05, lambda lam: 0.450 * lam),
        ("max_patch_w_m", "s3d_p_patch_w", "mm", 0.5, 5000.0, 3, 0.05, lambda lam: 0.591 * lam),
        ("pitch_m", "s3d_p_pitch", "mm", 1.0, 8000.0, 3, 0.05, lambda lam: 0.835 * lam),
        ("line_w_m", "s3d_p_line_w", "mm", 0.05, 500.0, 3, 0.02, lambda lam: 0.057 * lam),
        ("height_m", "s3d_p_height", "mm", 0.05, 500.0, 3, 0.01, lambda lam: 0.0334 * lam),
        ("ground_w_m", "s3d_p_ground_w", "mm", 1.5, 10000.0, 2, 0.5, lambda lam: 1.67 * lam),
        ("taper_sll_db", "s3d_p_taylor_sll", "frac", 13.5, 40.0, 1, 2.0, lambda _lam: 32.0),
    ],
    "conformal_cyl_patch": [
        ("n_elements", "s3d_p_n_elements", "int", 2, 8, 0, 1, lambda _lam: 4),
        ("cyl_radius_m", "s3d_p_cyl_r", "mm", 30.0, 5000.0, 1, 5.0, lambda _lam: 0.120),
        ("angular_pitch_deg", "s3d_p_ang_pitch", "deg", 8.0, 42.0, 1, 1.0, lambda _lam: 21.0),
        ("patch_arc_m", "s3d_p_patch_arc", "mm", 2.0, 2000.0, 2, 0.5, lambda lam: 0.445 * lam),
        ("patch_w_m", "s3d_p_patch_w", "mm", 2.0, 2000.0, 2, 0.5, lambda lam: 0.518 * lam),
        ("height_m", "s3d_p_height", "mm", 0.2, 200.0, 2, 0.2, lambda lam: 0.048 * lam),
        ("phase_comp", "s3d_p_phase_comp", "int", 0, 1, 0, 1, lambda _lam: 1),
        ("steer_theta_deg", "s3d_p_steer_th", "deg", -45.0, 45.0, 1, 5.0, lambda _lam: 0.0),
        ("mesh_subdiv", "s3d_p_mesh_sub", "int", 2, 4, 0, 1, lambda _lam: 3),
    ],
    "vivaldi_eggcrate": [
        ("nx", "s3d_p_nx_el", "int", 2, 4, 0, 1, lambda _lam: 3),
        ("ny", "s3d_p_ny_el", "int", 2, 4, 0, 1, lambda _lam: 3),
        ("pitch_m", "s3d_p_pitch", "mm", 2.0, 2000.0, 2, 0.5, lambda lam: 0.460 * lam),
        ("flare_len_m", "s3d_p_flare_len", "mm", 4.0, 5000.0, 2, 1.0, lambda lam: 1.120 * lam),
        ("mouth_w_m", "s3d_p_mouth_w", "mm", 2.0, 1900.0, 2, 0.5, lambda lam: 0.414 * lam),
        ("throat_w_m", "s3d_p_throat_w", "mm", 0.2, 200.0, 2, 0.1, lambda lam: 0.024 * lam),
        ("back_len_m", "s3d_p_back_len", "mm", 0.5, 1000.0, 2, 0.2, lambda lam: 0.160 * lam),
        ("exp_rate", "s3d_p_exp_rate", "frac", 0.6, 7.5, 2, 0.2, lambda _lam: 3.6),
        ("pol_mode", "s3d_p_pol_mode", "int", -3, 3, 0, 1, lambda _lam: 3),
        ("steer_theta_deg", "s3d_p_steer_th", "deg", -45.0, 45.0, 1, 5.0, lambda _lam: 0.0),
        ("steer_phi_deg", "s3d_p_steer_ph", "deg", -180.0, 180.0, 1, 15.0, lambda _lam: 0.0),
        ("n_axial", "s3d_p_n_axial", "int", 4, 10, 0, 1, lambda _lam: 6),
    ],
    "adaptive_null_array": [
        ("n_elements", "s3d_p_n_elements", "int", 4, 12, 0, 1, lambda _lam: 8),
        ("pitch_m", "s3d_p_pitch", "mm", 5.0, 5000.0, 2, 1.0, lambda lam: 0.556 * lam),
        ("patch_l_m", "s3d_p_patch_l", "mm", 2.0, 4000.0, 2, 0.5, lambda lam: 0.450 * lam),
        ("patch_w_m", "s3d_p_patch_w", "mm", 2.0, 4000.0, 2, 0.5, lambda lam: 0.523 * lam),
        ("height_m", "s3d_p_height", "mm", 0.2, 500.0, 2, 0.2, lambda lam: 0.041 * lam),
        ("steer_theta_deg", "s3d_p_steer_th", "deg", -45.0, 45.0, 1, 5.0, lambda _lam: 0.0),
        ("null_theta_deg", "s3d_p_null_th", "deg", -75.0, 75.0, 1, 1.0, lambda _lam: 28.0),
        ("null_enable", "s3d_p_null_en", "int", 0, 1, 0, 1, lambda _lam: 1),
        ("taper_db", "s3d_p_taper_db", "frac", 0.0, 30.0, 1, 2.0, lambda _lam: 0.0),
        ("mesh_subdiv", "s3d_p_mesh_sub", "int", 2, 4, 0, 1, lambda _lam: 3),
    ],
    "patch_corp_array": [
        ("layout", "s3d_p_corp_layout", "int", 0, 2, 0, 1, lambda _lam: 1),
        ("patch_l_m", "s3d_p_patch_l", "mm", 1.0, 5000.0, 2, 0.2, lambda lam: 0.468 * lam),
        ("patch_w_m", "s3d_p_patch_w", "mm", 1.0, 5000.0, 2, 0.2, lambda lam: 0.500 * lam),
        ("pitch_x_m", "s3d_p_pitch_x", "mm", 2.0, 8000.0, 2, 0.5, lambda lam: 0.720 * lam),
        ("pitch_y_m", "s3d_p_pitch_y", "mm", 2.0, 8000.0, 2, 0.5, lambda lam: 0.900 * lam),
        ("qwt_len_m", "s3d_p_qwt_len", "mm", 0.5, 4000.0, 2, 0.2, lambda lam: 0.240 * lam),
        ("line_w_m", "s3d_p_line_w", "mm", 0.2, 1000.0, 2, 0.2, lambda lam: 0.1316 * lam),
        ("qwt_w_m", "s3d_p_qwt_w", "mm", 0.1, 800.0, 2, 0.1, lambda lam: 0.0387 * lam),
        ("height_m", "s3d_p_height", "mm", 0.1, 500.0, 2, 0.1, lambda lam: 0.0271 * lam),
        ("ground_pad_m", "s3d_p_gnd_pad", "mm", 1.0, 4000.0, 2, 0.5, lambda lam: 0.250 * lam),
        ("mesh_subdiv", "s3d_p_mesh_sub", "int", 1, 3, 0, 1, lambda _lam: 1),
    ],
    "corporate_power_divider": [
        ("n_ways", "s3d_p_n_ways", "int", 2, 4, 0, 2, lambda _lam: 2),
        ("qwt_len_m", "s3d_p_qwt_len", "mm", 0.5, 4000.0, 2, 0.2, lambda lam: 0.250 * lam),
        (
            "branch_pitch_m",
            "s3d_p_branch_pitch",
            "mm",
            1.0,
            5000.0,
            2,
            0.5,
            lambda lam: 0.300 * lam,
        ),
        ("line_w_m", "s3d_p_line_w", "mm", 0.2, 1000.0, 2, 0.2, lambda lam: 0.0948 * lam),
        ("qwt_w_m", "s3d_p_qwt_w", "mm", 0.1, 800.0, 2, 0.1, lambda lam: 0.0542 * lam),
        ("height_m", "s3d_p_height", "mm", 0.1, 500.0, 2, 0.1, lambda lam: 0.01935 * lam),
        ("ground_pad_m", "s3d_p_gnd_pad", "mm", 1.0, 4000.0, 2, 0.5, lambda lam: 0.220 * lam),
        ("mesh_subdiv", "s3d_p_mesh_sub", "int", 1, 3, 0, 1, lambda _lam: 1),
    ],
    "patch_inset_substrate": [
        ("patch_l_m", "s3d_p_patch_l", "mm", 1.0, 5000.0, 2, 0.2, lambda lam: 0.3314 * lam),
        ("patch_w_m", "s3d_p_patch_w", "mm", 1.0, 5000.0, 2, 0.2, lambda lam: 0.3955 * lam),
        ("height_m", "s3d_p_sub_h", "mm", 0.1, 500.0, 3, 0.1, lambda _lam: 0.001575),
        ("inset_depth_m", "s3d_p_inset_d", "mm", 0.0, 2000.0, 2, 0.2, lambda lam: 0.0940 * lam),
        ("inset_gap_m", "s3d_p_inset_g", "mm", 0.1, 500.0, 2, 0.1, lambda _lam: 0.0012),
        ("feed_line_w_m", "s3d_p_line_w", "mm", 0.1, 500.0, 2, 0.1, lambda _lam: 0.0048),
        ("feed_line_l_m", "s3d_p_feed_l", "mm", 0.5, 2000.0, 2, 0.5, lambda _lam: 0.0050),
        ("nx_patch", "s3d_p_nx_patch", "int", 6, 36, 0, 2, lambda _lam: 18),
        ("ny_patch", "s3d_p_ny_patch", "int", 6, 36, 0, 2, lambda _lam: 10),
    ],
    "patch_stacked_substrate": [
        ("patch_l_m", "s3d_p_patch_l", "mm", 1.0, 5000.0, 2, 0.2, lambda lam: 0.2600 * lam),
        ("patch_w_m", "s3d_p_patch_w", "mm", 1.0, 5000.0, 2, 0.2, lambda lam: 0.3300 * lam),
        ("height_m", "s3d_p_sub_h", "mm", 0.1, 500.0, 3, 0.05, lambda _lam: 0.000508),
        ("par_l_m", "s3d_p_par_l", "mm", 1.0, 5000.0, 2, 0.2, lambda lam: 0.3350 * lam),
        ("par_w_m", "s3d_p_par_w", "mm", 1.0, 5000.0, 2, 0.2, lambda lam: 0.3800 * lam),
        ("spacer_h_m", "s3d_p_spacer_h", "mm", 0.1, 500.0, 3, 0.1, lambda _lam: 0.001600),
        ("inset_depth_m", "s3d_p_inset_d", "mm", 0.0, 2000.0, 2, 0.2, lambda lam: 0.0650 * lam),
        ("inset_gap_m", "s3d_p_inset_g", "mm", 0.05, 500.0, 2, 0.1, lambda _lam: 0.0005),
        ("feed_line_w_m", "s3d_p_line_w", "mm", 0.1, 500.0, 2, 0.1, lambda _lam: 0.0011),
        ("feed_line_l_m", "s3d_p_feed_l", "mm", 0.5, 2000.0, 2, 0.5, lambda _lam: 0.0025),
        ("nx_patch", "s3d_p_nx_patch", "int", 6, 36, 0, 2, lambda _lam: 12),
        ("ny_patch", "s3d_p_ny_patch", "int", 6, 36, 0, 2, lambda _lam: 8),
    ],
    "dielectric_dra": [
        ("dra_radius_m", "s3d_p_dra_r", "mm", 1.0, 2000.0, 2, 0.5, lambda lam: 0.1325 * lam),
        ("dra_height_m", "s3d_p_dra_h", "mm", 1.0, 2000.0, 2, 0.5, lambda lam: 0.2510 * lam),
        ("probe_height_m", "s3d_p_probe_h", "mm", 0.5, 2000.0, 2, 0.2, lambda lam: 0.2405 * lam),
        ("probe_gap_m", "s3d_p_probe_g", "mm", 0.05, 500.0, 2, 0.1, lambda _lam: 0.0004),
        ("probe_width_m", "s3d_p_probe_w", "mm", 0.2, 500.0, 2, 0.1, lambda _lam: 0.0010),
        ("n_az", "s3d_p_n_az", "int", 8, 32, 0, 2, lambda _lam: 16),
        ("n_z", "s3d_p_n_z", "int", 2, 10, 0, 1, lambda _lam: 5),
    ],
}


def default_surface_params(template: str, freq_hz: float) -> dict[str, float]:
    """Return canonical SI defaults for ``template`` scaled to ``freq_hz``."""
    if template not in SURFACE_PARAM_SPECS:
        raise ValueError(f"Unknown 3D surface template: {template!r}")
    f = float(freq_hz)
    if not math.isfinite(f) or f <= 0.0:
        raise ValueError(f"freq_hz must be finite and > 0, got {freq_hz!r}")
    lam = C0 / f
    out: dict[str, float] = {}
    for key, _lbl, unit_kind, lo_d, hi_d, dec, _step, def_fn in SURFACE_PARAM_SPECS[template]:
        val = float(def_fn(lam))
        scale = 1e-3 if unit_kind == "mm" else 1.0
        lo_si, hi_si = lo_d * scale, hi_d * scale
        val = max(lo_si, min(hi_si, val))
        # Round cleanly so CLI replay & JSON serialization are bit-exact
        out[key] = (
            float(int(round(val)))
            if unit_kind == "int"
            else round(val, dec + (3 if unit_kind == "mm" else 0))
        )
    return out


_OPTIONAL_SURFACE_PARAM_SPECS: dict[str, dict[str, tuple[str, float, float]]] = {
    "hex_patch_aesa": {
        "lattice_mode": ("int", 0.0, 2.0),
        "taper_mode": ("int", 0.0, 3.0),
        "element_mode": ("int", 0.0, 2.0),
        "port_mode": ("int", 0.0, 1.0),
    },
    "radar_series_patch": {
        "mesh_subdiv": ("int", 1.0, 3.0),
    },
}


def validate_surface_params(template: str, params: dict[str, float]) -> list[str]:
    """Validate ``params`` against ``SURFACE_PARAM_SPECS[template]``.

    Returns a list of human-readable error strings (empty when valid).
    """
    if template == "imported_mesh":
        return []
    if template not in SURFACE_PARAM_SPECS:
        return [f"unknown surface template {template!r}"]
    specs = {s[0]: s for s in SURFACE_PARAM_SPECS[template]}
    opt_specs = _OPTIONAL_SURFACE_PARAM_SPECS.get(template, {})
    errors: list[str] = []
    for k, v in params.items():
        if k in opt_specs:
            _uk, lo_si, hi_si = opt_specs[k]
            vf = float(v)
            if not math.isfinite(vf):
                errors.append(f"{k}: non-finite value {v!r}")
            elif vf < lo_si - 1e-12 or vf > hi_si + 1e-12:
                errors.append(f"{k}: {vf:g} outside valid range [{lo_si:g}, {hi_si:g}]")
            continue
        if k not in specs:
            errors.append(
                f"unknown parameter {k!r} for {template!r} (allowed: {sorted(specs)})"
            )
            continue
        _key, _lbl, unit_kind, lo_d, hi_d, _dec, _step, _fn = specs[k]
        vf = float(v)
        scale = 1e-3 if unit_kind == "mm" else 1.0
        lo_si, hi_si = lo_d * scale, hi_d * scale
        if not math.isfinite(vf):
            errors.append(f"{k}: non-finite value {v!r}")
        elif vf < lo_si - 1e-12 or vf > hi_si + 1e-12:
            errors.append(f"{k}: {vf:g} outside valid range [{lo_si:g}, {hi_si:g}]")
    if template in ("patch_ground", "patch_eshaped"):
        pl = params.get("patch_l_m")
        gl = params.get("ground_l_m")
        pw = params.get("patch_w_m")
        gw = params.get("ground_w_m")
        if pl is not None and gl is not None and gl <= pl:
            errors.append("ground_l_m must exceed patch_l_m")
        if pw is not None and gw is not None and gw <= pw:
            errors.append("ground_w_m must exceed patch_w_m")
    elif template == "patch_truncated_cp":
        ps = params.get("patch_size_m")
        gs = params.get("ground_size_m")
        if ps is not None and gs is not None and gs <= ps:
            errors.append("ground_size_m must exceed patch_size_m")
    elif template == "patch_seq_rot_array":
        ps = params.get("patch_size_m")
        pitch = params.get("pitch_m")
        gs = params.get("ground_size_m")
        if ps is not None and pitch is not None and gs is not None and gs <= pitch + ps:
            errors.append("ground_size_m must exceed pitch_m + patch_size_m")
    return errors


def _euler_zyx_matrix(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    rx, ry, rz = math.radians(rx_deg), math.radians(ry_deg), math.radians(rz_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return Rz @ Ry @ Rx


def build_surface_mesh_from_spec(
    spec: Any,
    design_freq_hz: float,
) -> tuple[np.ndarray, np.ndarray, list[RwgEdge], list[tuple[int, complex]], dict[str, Any]]:
    """Build a rigid-transformed 3D triangle mesh from a :class:`SurfaceSpec` or dict.

    ``design_freq_hz`` supplies the reference wavelength for any omitted
    parameter or auxiliary mesh width (kept constant across frequency sweeps
    so the physical metal antenna does not resize with sweep frequency).
    """
    if isinstance(spec, dict):
        tpl = str(spec["template"])
        raw_params = dict(spec.get("params") or {})
        offset = tuple(float(x) for x in (spec.get("offset_m") or (0.0, 0.0, 0.0)))
        rot = tuple(float(x) for x in (spec.get("rotation_deg") or (0.0, 0.0, 0.0)))
    else:
        tpl = str(spec.template)
        raw_params = dict(spec.params)
        offset = tuple(float(x) for x in spec.offset_m)
        rot = tuple(float(x) for x in spec.rotation_deg)

    if tpl == "imported_mesh":
        from ..io.cad_mesh import decode_mesh_arrays_b64, validate_rwg_mesh
        from ..model.errors import MeshValidationError

        def _get(k: str) -> Any:
            return spec.get(k) if isinstance(spec, dict) else getattr(spec, k, None)

        vb64 = _get("vertices_b64")
        tb64 = _get("triangles_b64")
        if vb64 is not None and tb64 is not None:
            verts, tris = decode_mesh_arrays_b64(str(vb64), str(tb64))
        else:
            verts = np.asarray(_get("vertices_m"), dtype=np.float64)
            tris = np.asarray(_get("triangles"), dtype=np.int64)
        edges, report = validate_rwg_mesh(verts, tris, freq_hz=float(design_freq_hz))
        raw_feeds = list(_get("feeds") or [])
        feeds = []
        for fi, fdict in enumerate(raw_feeds):
            ei = int(fdict["edge_idx"])
            if not (0 <= ei < len(edges)):
                raise MeshValidationError(
                    f"imported_mesh feed[{fi}].edge_idx={ei} out of range "
                    f"[0, {len(edges) - 1}]"
                )
            vmag = float(fdict.get("voltage_v", 1.0))
            ph_deg = float(fdict.get("phase_deg", 0.0))
            v_c = complex(vmag * np.exp(1j * math.radians(ph_deg)))
            feeds.append((ei, v_c))
        # Group contiguous feed edges sharing a vertex into one parallel slit port,
        # while keeping spatially disjoint feed edges as independent multi-ports.
        port_groups: list[list[tuple[int, complex]]] = []
        if feeds:
            n_f = len(feeds)
            f_parent = list(range(n_f))

            def _f_find(x: int) -> int:
                while f_parent[x] != x:
                    f_parent[x] = f_parent[f_parent[x]]
                    x = f_parent[x]
                return x

            vert_owner: dict[int, int] = {}
            for fi, (ei, _vc) in enumerate(feeds):
                e = edges[ei]
                for vid in (int(e.u), int(e.v)):
                    if vid in vert_owner:
                        ra, rb = _f_find(vert_owner[vid]), _f_find(fi)
                        if ra != rb:
                            f_parent[max(ra, rb)] = min(ra, rb)
                    else:
                        vert_owner[vid] = fi
            grouped: dict[int, list[tuple[int, complex]]] = {}
            for fi, item in enumerate(feeds):
                grouped.setdefault(_f_find(fi), []).append(item)
            port_groups = [grouped[k] for k in sorted(grouped)]
        verts = np.array(verts, dtype=np.float64, copy=True)
        if any(abs(a) > 1e-12 for a in rot):
            center = 0.5 * (verts.min(axis=0) + verts.max(axis=0))
            r_mat = _euler_zyx_matrix(rot[0], rot[1], rot[2])
            verts = (verts - center[None, :]) @ r_mat.T + center[None, :]
        if any(abs(d) > 1e-12 for d in offset):
            verts = verts + np.array(offset, dtype=np.float64)[None, :]
        verts = np.where(np.abs(verts) < 1e-13, 0.0, verts)
        meta: dict[str, Any] = {
            "kind": "imported_mesh",
            "source_format": _get("source_format") or "stl",
            "unit_scale_m": float(_get("unit_scale_m") or 1.0),
            "n_triangles": int(report.n_triangles),
            "n_rwg_edges": int(report.n_rwg_edges),
            "warnings": list(report.warnings),
            "matrix_mb": float(report.matrix_mb),
            "wavelength_m": C0 / float(design_freq_hz),
            "port_edge_groups": port_groups,
            "offset_m": list(offset),
            "rotation_deg": list(rot),
            "params": dict(raw_params),
        }
        return verts, tris, edges, feeds, meta

    defaults = default_surface_params(tpl, design_freq_hz)
    p = {**defaults, **{k: float(v) for k, v in raw_params.items()}}
    errs = validate_surface_params(tpl, p)
    if errs:
        raise ValueError(f"invalid {tpl!r} surface parameters: {'; '.join(errs)}")

    if tpl == "patch_ground":
        verts, tris, edges, feeds, meta = build_solid_patch_over_ground(
            design_freq_hz,
            patch_l_m=p["patch_l_m"],
            patch_w_m=p["patch_w_m"],
            height_m=p["height_m"],
            ground_l_m=p["ground_l_m"],
            ground_w_m=p["ground_w_m"],
            feed_offset_frac=p["feed_offset_frac"],
            nx_patch=int(round(p["nx_patch"])),
            ny_patch=int(round(p["ny_patch"])),
        )
    elif tpl == "bowtie":
        verts, tris, edges, feeds, meta = build_solid_bowtie_plate(
            design_freq_hz,
            arm_len_m=p["arm_len_m"],
            flare_deg=p["flare_deg"],
            neck_w_m=p["neck_w_m"],
            n_radial=int(round(p["n_radial"])),
            n_across=int(round(p["n_across"])),
        )
    elif tpl == "strip_dipole":
        verts, tris, edges, feeds, meta = build_solid_strip_dipole(
            design_freq_hz,
            length_m=p["length_m"],
            width_m=p["width_m"],
            n_along=int(round(p["n_along"])),
            n_across=int(round(p["n_across"])),
        )
    elif tpl == "corner_reflector":
        verts, tris, edges, feeds, meta = build_solid_corner_reflector(
            design_freq_hz,
            dipole_len_m=p["dipole_len_m"],
            spacing_m=p["spacing_m"],
            wall_len_m=p["wall_len_m"],
            wall_h_m=p["wall_h_m"],
            angle_deg=p["angle_deg"],
            n_wall_r=int(round(p["n_wall_r"])),
            n_wall_z=int(round(p["n_wall_z"])),
        )
    elif tpl == "parabolic_dish":
        verts, tris, edges, feeds, meta = build_solid_parabolic_dish(
            design_freq_hz,
            diameter_m=p["diameter_m"],
            focal_m=p["focal_m"],
            n_rings=int(round(p["n_rings"])),
            n_az=int(round(p["n_az"])),
        )
    elif tpl == "hex_patch_aesa":
        verts, tris, edges, feeds, meta = build_hex_patch_aesa(
            design_freq_hz,
            n_rings=int(round(p["n_rings"])),
            pitch_m=p["pitch_m"],
            patch_size_m=p["patch_size_m"],
            height_m=p["height_m"],
            feed_offset_frac=p["feed_offset_frac"],
            steer_theta_deg=p["steer_theta_deg"],
            steer_phi_deg=p["steer_phi_deg"],
            beam_sep_deg=p["beam_sep_deg"],
            pol_sense=int(round(p["pol_sense"])),
            taper_db=p["taper_db"],
            taylor_sll_db=p["taylor_sll_db"],
            taylor_nbar=int(round(p["taylor_nbar"])),
            monopulse_mode=int(round(p["monopulse_mode"])),
            chassis_depth_m=p["chassis_depth_m"],
            mesh_subdiv=int(round(p["mesh_subdiv"])),
            lattice=int(round(p.get("lattice_mode", 0))),
            taper_type=int(round(p.get("taper_mode", 0))),
            element_type=int(round(p.get("element_mode", 0))),
            port_mode=int(round(p.get("port_mode", 0))),
        )
    elif tpl == "stacked_patch_array":
        verts, tris, edges, feeds, meta = build_stacked_patch_array(
            design_freq_hz,
            nx=int(round(p["nx"])),
            ny=int(round(p["ny"])),
            pitch_m=p["pitch_m"],
            lower_patch_m=p["lower_patch_m"],
            upper_patch_m=p["upper_patch_m"],
            h_lower_m=p["h_lower_m"],
            h_upper_m=p["h_upper_m"],
            feed_offset_frac=p["feed_offset_frac"],
            pol_sense=int(round(p["pol_sense"])),
            mesh_subdiv=int(round(p["mesh_subdiv"])),
        )
    elif tpl == "sotm_phased_array":
        verts, tris, edges, feeds, meta = build_sotm_phased_array(
            design_freq_hz,
            nx=int(round(p["nx"])),
            ny=int(round(p["ny"])),
            pitch_m=p["pitch_m"],
            patch_size_m=p["patch_size_m"],
            height_m=p["height_m"],
            feed_offset_frac=p["feed_offset_frac"],
            taylor_sll_db=p["taylor_sll_db"],
            steer_theta_deg=p["steer_theta_deg"],
            steer_phi_deg=p["steer_phi_deg"],
            pol_sense=int(round(p["pol_sense"])),
            mesh_subdiv=int(round(p["mesh_subdiv"])),
        )
    elif tpl == "isoflux_ttc":
        verts, tris, edges, feeds, meta = build_isoflux_ttc(
            design_freq_hz,
            ground_diam_m=p["ground_diam_m"],
            rim_height_m=p["rim_height_m"],
            ring_radius_m=p["ring_radius_m"],
            nadir_weight=p["nadir_weight"],
            pol_sense=int(round(p["pol_sense"])),
            n_az=int(round(p["n_az"])),
            n_rings=int(round(p["n_rings"])),
        )
    elif tpl == "cubesat_turnstile":
        verts, tris, edges, feeds, meta = build_cubesat_turnstile(
            design_freq_hz,
            chassis_w_m=p["chassis_w_m"],
            chassis_d_m=p["chassis_d_m"],
            chassis_h_m=p["chassis_h_m"],
            rod_len_m=p["rod_len_m"],
            rod_width_m=p["rod_width_m"],
            cant_deg=p["cant_deg"],
            pol_sense=int(round(p["pol_sense"])),
            n_rod_seg=int(round(p["n_rod_seg"])),
            n_body_z=int(round(p["n_body_z"])),
        )
    elif tpl == "offset_reflector_horn":
        verts, tris, edges, feeds, meta = build_offset_reflector_horn(
            design_freq_hz,
            diameter_m=p["diameter_m"],
            focal_m=p["focal_m"],
            offset_z_m=p["offset_z_m"],
            horn_aperture_m=p["horn_aperture_m"],
            horn_len_m=p["horn_len_m"],
            pol_sense=int(round(p["pol_sense"])),
            n_rings=int(round(p["n_rings"])),
            n_az=int(round(p["n_az"])),
        )
    elif tpl == "gnss_choke_patch":
        verts, tris, edges, feeds, meta = build_gnss_choke_patch(
            design_freq_hz,
            patch_size_m=p["patch_size_m"],
            patch_height_m=p["patch_height_m"],
            ground_diam_m=p["ground_diam_m"],
            n_chokes=int(round(p["n_chokes"])),
            choke_height_m=p["choke_height_m"],
            pol_sense=int(round(p["pol_sense"])),
            n_az=int(round(p["n_az"])),
            n_patch=int(round(p["n_patch"])),
        )
    elif tpl == "vivaldi_tsa":
        verts, tris, edges, feeds, meta = build_vivaldi_tsa(
            design_freq_hz,
            n_elements=int(round(p["n_elements"])),
            pitch_m=p["pitch_m"],
            flare_len_m=p["flare_len_m"],
            mouth_w_m=p["mouth_w_m"],
            throat_w_m=p["throat_w_m"],
            back_len_m=p["back_len_m"],
            exp_rate=p["exp_rate"],
            steer_az_deg=p["steer_az_deg"],
            n_axial=int(round(p["n_axial"])),
            n_fin=int(round(p["n_fin"])),
        )
    elif tpl == "patch_eshaped":
        verts, tris, edges, feeds, meta = build_patch_eshaped(
            design_freq_hz,
            patch_l_m=p["patch_l_m"],
            patch_w_m=p["patch_w_m"],
            height_m=p["height_m"],
            ground_l_m=p["ground_l_m"],
            ground_w_m=p["ground_w_m"],
            slot_len_m=p["slot_len_m"],
            slot_w_m=p["slot_w_m"],
            slot_spacing_m=p["slot_spacing_m"],
            feed_offset_frac=p["feed_offset_frac"],
            mesh_subdiv=int(round(p["mesh_subdiv"])),
        )
    elif tpl == "patch_truncated_cp":
        verts, tris, edges, feeds, meta = build_patch_truncated_cp(
            design_freq_hz,
            patch_size_m=p["patch_size_m"],
            chamfer_m=p["chamfer_m"],
            height_m=p["height_m"],
            ground_size_m=p["ground_size_m"],
            feed_offset_frac=p["feed_offset_frac"],
            pol_sense=int(round(p["pol_sense"])),
            n_patch=int(round(p["n_patch"])),
        )
    elif tpl == "patch_seq_rot_array":
        verts, tris, edges, feeds, meta = build_patch_seq_rot_array(
            design_freq_hz,
            pitch_m=p["pitch_m"],
            patch_size_m=p["patch_size_m"],
            chamfer_m=p["chamfer_m"],
            height_m=p["height_m"],
            ground_size_m=p["ground_size_m"],
            feed_offset_frac=p["feed_offset_frac"],
            pol_sense=int(round(p["pol_sense"])),
            mesh_subdiv=int(round(p["mesh_subdiv"])),
        )
    elif tpl == "radar_series_patch":
        verts, tris, edges, feeds, meta = build_radar_series_patch(
            design_freq_hz,
            n_elements=int(round(p["n_elements"])),
            patch_l_m=p["patch_l_m"],
            max_patch_w_m=p["max_patch_w_m"],
            pitch_m=p["pitch_m"],
            line_w_m=p["line_w_m"],
            height_m=p["height_m"],
            ground_w_m=p["ground_w_m"],
            taper_sll_db=p["taper_sll_db"],
            mesh_subdiv=int(round(p.get("mesh_subdiv", 1))),
        )
    elif tpl == "conformal_cyl_patch":
        verts, tris, edges, feeds, meta = build_conformal_cyl_patch(
            design_freq_hz,
            n_elements=int(round(p["n_elements"])),
            cyl_radius_m=p["cyl_radius_m"],
            angular_pitch_deg=p["angular_pitch_deg"],
            patch_arc_m=p["patch_arc_m"],
            patch_w_m=p["patch_w_m"],
            height_m=p["height_m"],
            phase_comp=int(round(p["phase_comp"])),
            steer_theta_deg=p["steer_theta_deg"],
            mesh_subdiv=int(round(p["mesh_subdiv"])),
        )
    elif tpl == "vivaldi_eggcrate":
        verts, tris, edges, feeds, meta = build_vivaldi_eggcrate(
            design_freq_hz,
            nx=int(round(p["nx"])),
            ny=int(round(p["ny"])),
            pitch_m=p["pitch_m"],
            flare_len_m=p["flare_len_m"],
            mouth_w_m=p["mouth_w_m"],
            throat_w_m=p["throat_w_m"],
            back_len_m=p["back_len_m"],
            exp_rate=p["exp_rate"],
            pol_mode=int(round(p["pol_mode"])),
            steer_theta_deg=p["steer_theta_deg"],
            steer_phi_deg=p["steer_phi_deg"],
            n_axial=int(round(p["n_axial"])),
        )
    elif tpl == "adaptive_null_array":
        verts, tris, edges, feeds, meta = build_adaptive_null_array(
            design_freq_hz,
            n_elements=int(round(p["n_elements"])),
            pitch_m=p["pitch_m"],
            patch_l_m=p["patch_l_m"],
            patch_w_m=p["patch_w_m"],
            height_m=p["height_m"],
            steer_theta_deg=p["steer_theta_deg"],
            null_theta_deg=p["null_theta_deg"],
            null_enable=int(round(p["null_enable"])),
            taper_db=p["taper_db"],
            mesh_subdiv=int(round(p["mesh_subdiv"])),
        )
    elif tpl == "patch_corp_array":
        verts, tris, edges, feeds, meta = build_patch_corp_array(
            design_freq_hz,
            layout=int(round(p["layout"])),
            patch_l_m=p["patch_l_m"],
            patch_w_m=p["patch_w_m"],
            pitch_x_m=p["pitch_x_m"],
            pitch_y_m=p["pitch_y_m"],
            qwt_len_m=p["qwt_len_m"],
            line_w_m=p["line_w_m"],
            qwt_w_m=p["qwt_w_m"],
            height_m=p["height_m"],
            ground_pad_m=p["ground_pad_m"],
            mesh_subdiv=int(round(p["mesh_subdiv"])),
        )
    elif tpl == "corporate_power_divider":
        verts, tris, edges, feeds, meta = build_corporate_power_divider(
            design_freq_hz,
            n_ways=int(round(p["n_ways"])),
            qwt_len_m=p["qwt_len_m"],
            branch_pitch_m=p["branch_pitch_m"],
            line_w_m=p["line_w_m"],
            qwt_w_m=p["qwt_w_m"],
            height_m=p["height_m"],
            ground_pad_m=p["ground_pad_m"],
            mesh_subdiv=int(round(p["mesh_subdiv"])),
        )
    elif tpl == "patch_inset_substrate":
        from .substrate_25d import build_inset_microstrip_patch

        sub_obj = (
            spec.get("substrate") if isinstance(spec, dict) else getattr(spec, "substrate", None)
        )
        eps_r_hint = 2.2
        if sub_obj is not None:
            layers_s = (
                sub_obj.get("layers")
                if isinstance(sub_obj, dict)
                else getattr(sub_obj, "layers", None)
            )
            if layers_s:
                eps_r_hint = float(layers_s[0].get("eps_r", 2.2))
        verts, tris, edges, feeds, meta = build_inset_microstrip_patch(
            design_freq_hz,
            patch_l_m=p["patch_l_m"],
            patch_w_m=p["patch_w_m"],
            height_m=p["height_m"],
            inset_depth_m=p["inset_depth_m"],
            inset_gap_m=p["inset_gap_m"],
            feed_line_w_m=p["feed_line_w_m"],
            feed_line_l_m=p["feed_line_l_m"],
            nx_patch=int(round(p["nx_patch"])),
            ny_patch=int(round(p["ny_patch"])),
            eps_r=eps_r_hint,
        )
    elif tpl == "patch_stacked_substrate":
        from .substrate_25d import build_stacked_substrate_patch

        sub_obj = (
            spec.get("substrate") if isinstance(spec, dict) else getattr(spec, "substrate", None)
        )
        eps_r_hint = 3.48
        if sub_obj is not None:
            layers_s = (
                sub_obj.get("layers")
                if isinstance(sub_obj, dict)
                else getattr(sub_obj, "layers", None)
            )
            if layers_s:
                eps_r_hint = float(layers_s[0].get("eps_r", 3.48))
        verts, tris, edges, feeds, meta = build_stacked_substrate_patch(
            design_freq_hz,
            patch_l_m=p["patch_l_m"],
            patch_w_m=p["patch_w_m"],
            height_m=p["height_m"],
            par_l_m=p["par_l_m"],
            par_w_m=p["par_w_m"],
            spacer_h_m=p["spacer_h_m"],
            inset_depth_m=p["inset_depth_m"],
            inset_gap_m=p["inset_gap_m"],
            feed_line_w_m=p["feed_line_w_m"],
            feed_line_l_m=p["feed_line_l_m"],
            nx_patch=int(round(p["nx_patch"])),
            ny_patch=int(round(p["ny_patch"])),
            eps_r=eps_r_hint,
        )
    elif tpl == "dielectric_dra":
        from .pmchwt import build_dra_over_ground_mesh

        vd, td, ed, vp, tp, ep, feeds_p, meta = build_dra_over_ground_mesh(
            design_freq_hz,
            dra_radius_m=p["dra_radius_m"],
            dra_height_m=p["dra_height_m"],
            probe_height_m=p["probe_height_m"],
            probe_gap_m=p["probe_gap_m"],
            probe_width_m=p["probe_width_m"],
            n_az=int(round(p["n_az"])),
            n_z=int(round(p["n_z"])),
        )
        # Combined mesh for 3D viewer / audit; PMCHWT backend uses exact separated components
        v_off = len(vd)
        t_off = len(td)
        verts = np.vstack([vd, vp])
        tris = np.vstack([td, tp + v_off])
        edges = list(ed) + [
            RwgEdge(
                e.u + v_off,
                e.v + v_off,
                e.t_plus + t_off,
                e.opp_plus + v_off,
                (e.t_minus + t_off) if e.t_minus >= 0 else -1,
                (e.opp_minus + v_off) if e.opp_minus >= 0 else -1,
                e.length,
            )
            for e in ep
        ]
        feeds = [(len(ed) + ei, vc) for ei, vc in feeds_p]
        meta = dict(meta)
        meta["dra_split"] = {
            "n_d_verts": int(v_off),
            "n_d_tris": int(t_off),
            "n_d_edges": int(len(ed)),
            "n_p_edges": int(len(ep)),
        }
    else:  # pragma: no cover
        raise ValueError(f"Unknown 3D surface template: {tpl!r}")

    verts = np.array(verts, dtype=np.float64, copy=True)
    if any(abs(a) > 1e-12 for a in rot):
        center = 0.5 * (verts.min(axis=0) + verts.max(axis=0))
        r_mat = _euler_zyx_matrix(rot[0], rot[1], rot[2])
        verts = (verts - center[None, :]) @ r_mat.T + center[None, :]
    if any(abs(d) > 1e-12 for d in offset):
        verts = verts + np.array(offset, dtype=np.float64)[None, :]
    verts = np.where(np.abs(verts) < 1e-13, 0.0, verts)

    meta = dict(meta)
    meta["offset_m"] = list(offset)
    meta["rotation_deg"] = list(rot)
    meta["params"] = dict(p)
    return verts, tris, edges, feeds, meta


__all__ = [
    "SURFACE_DEFAULT_FREQ_MHZ",
    "SURFACE_PARAM_SPECS",
    "SURFACE_TEMPLATES",
    "build_solid_bowtie_plate",
    "build_solid_corner_reflector",
    "build_solid_parabolic_dish",
    "build_solid_patch_over_ground",
    "build_solid_strip_dipole",
    "build_surface_mesh_from_spec",
    "default_surface_params",
    "validate_surface_params",
]
