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
for :func:`~antfieldbench.formulation.rwg.solve_rwg_surface_problem`.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..constants import C0
from .rwg import RwgEdge, build_rwg_basis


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
    feed_offset_frac: float = 0.28,
    nx_patch: int = 8,
    ny_patch: int = 8,
) -> tuple[np.ndarray, np.ndarray, list[RwgEdge], list[tuple[int, complex]], dict[str, Any]]:
    """True 3D Air-Dielectric Microstrip Patch over a Finite 3D Metal Ground Plane.

    The patch sits at ``z = height_m`` centered at ``(0, 0)``, resonant along X
    (length ``patch_l_m ≈ 0.455 λ``). A vertical metallic feed strip joins the
    finite ground plate (``z = 0``) to the patch at ``x = -feed_offset_frac * L``,
    with the delta-gap feed applied across the probe base edge.
    """
    lam = C0 / float(freq_hz)
    pl = float(patch_l_m) if patch_l_m is not None else 0.455 * lam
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

    # Patch X nodes: ensure feed station exists cleanly at x_feed
    x_patch = np.linspace(-0.5 * pl, 0.5 * pl, nxp + 1)
    y_patch = np.linspace(-0.5 * pw, 0.5 * pw, nyp + 1)
    # Pick feed column closest to -feed_offset_frac * pl
    x_target = -max(0.05, min(0.45, float(feed_offset_frac))) * pl
    fx_i = int(np.argmin(np.abs(x_patch - x_target)))
    fx_i = max(1, min(nxp - 1, fx_i))
    # Narrow probe strip centered at y = 0: replace central y band with explicit probe width
    probe_w = min(0.04 * lam, 0.25 * pw / max(nyp // 2, 1))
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
)

#: Default design frequency [MHz] for each solid 3D surface template.
SURFACE_DEFAULT_FREQ_MHZ: dict[str, float] = {
    "patch_ground": 2450.0,
    "bowtie": 2450.0,
    "strip_dipole": 144.0,
    "corner_reflector": 435.0,
    "parabolic_dish": 2450.0,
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
        ("patch_l_m", "s3d_p_patch_l", "mm", 2.0, 5000.0, 2, 1.0, lambda lam: 0.455 * lam),
        ("patch_w_m", "s3d_p_patch_w", "mm", 2.0, 5000.0, 2, 1.0, lambda lam: 0.560 * lam),
        ("height_m", "s3d_p_height", "mm", 0.5, 1000.0, 2, 0.5, lambda lam: 0.045 * lam),
        ("ground_l_m", "s3d_p_ground_l", "mm", 5.0, 10000.0, 2, 2.0, lambda lam: 0.800 * lam),
        ("ground_w_m", "s3d_p_ground_w", "mm", 5.0, 10000.0, 2, 2.0, lambda lam: 0.850 * lam),
        ("feed_offset_frac", "s3d_p_feed_off", "frac", 0.05, 0.45, 2, 0.02, lambda _lam: 0.28),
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


def validate_surface_params(template: str, params: dict[str, float]) -> list[str]:
    """Validate ``params`` against ``SURFACE_PARAM_SPECS[template]``.

    Returns a list of human-readable error strings (empty when valid).
    """
    if template not in SURFACE_PARAM_SPECS:
        return [f"unknown surface template {template!r}"]
    specs = {s[0]: s for s in SURFACE_PARAM_SPECS[template]}
    errors: list[str] = []
    for k, v in params.items():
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
    if template == "patch_ground":
        pl = params.get("patch_l_m")
        gl = params.get("ground_l_m")
        pw = params.get("patch_w_m")
        gw = params.get("ground_w_m")
        if pl is not None and gl is not None and gl <= pl:
            errors.append("ground_l_m must exceed patch_l_m")
        if pw is not None and gw is not None and gw <= pw:
            errors.append("ground_w_m must exceed patch_w_m")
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
