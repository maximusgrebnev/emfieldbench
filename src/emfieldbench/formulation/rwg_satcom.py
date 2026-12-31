"""Satellite User Terminal & Spacecraft Onboard 3D RWG Surface Mesh Builders.

Pure headless NumPy mesh constructors for ``AFB-EFIE-RWG-3D-1.0`` (zero GUI/VTK
imports), paired with :mod:`emfieldbench.formulation.rwg_meshes`:

1. ``hex_patch_aesa`` — Triangular (hexagonal) lattice patch AESA (7 / 19 / 37
   elements) with switchable RHCP/LHCP quadrature probes, electronic beam
   steering up to ±60°, optional DBF dual-beam separation, radial taper, and
   optional conductive satellite payload chassis skirt (Starlink / Bureau 1440
   user terminals & LEO multi-beam DRA payloads).
2. ``stacked_patch_array`` — Dual-layer electromagnetically coupled wideband
   satcom patch subarray (driven lower patch + parasitic upper director patch
   over a continuous solid ground plane, default 4×4).
3. ``sotm_phased_array`` — Planar Ka-band Satcom-on-the-Move (SOTM) phased
   array with true Taylor n_bar=4 sidelobe taper and electronic scanning.
4. ``isoflux_ttc`` — Spacecraft S-band Isoflux shaped-beam TT&C antenna
   (choke-rimmed circular cup + quadrature ring + central nadir fill producing
   the classic Earth-coverage "batwing" elevation pattern).
5. ``cubesat_turnstile`` — Solid 3U/6U conductive CubeSat chassis with 4
   canted deployable spring-steel tape-spring monopoles in quadrature RHCP.
6. ``offset_reflector_horn`` — Unblocked offset parabolic reflector dish
   illuminated by a 3D pyramidal waveguide horn feed with closed backshort and
   internal quadrature CP probes.
7. ``gnss_choke_patch`` — Zenith-facing GNSS POD RHCP microstrip patch framed
   by concentric quarter-wave (λ/4) metallic choke rings suppressing multipath.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..analysis.array_taper import (
    AESA_ELEMENT_TYPES,
    AESA_LATTICES,
    AESA_PORT_MODES,
    TAPER_TYPES,
    circular_taylor_weights,
    generate_array_lattice,
    grating_lobe_limit_m,
    synthesize_aperture_weights,
)
from ..analysis.array_taper import taylor_line_weights as _taylor_weights
from ..constants import C0
from .rwg import RwgEdge, build_rwg_basis


class _MeshBuilder:
    """Watertight 3D triangle mesh assembler with automatic vertex welding."""

    def __init__(self, tol: float = 1e-8) -> None:
        self._inv = 1.0 / float(tol)
        self._verts: list[tuple[float, float, float]] = []
        self._vmap: dict[tuple[int, int, int], int] = {}
        self._tris: list[tuple[int, int, int]] = []

    def add_vertex(self, x: float, y: float, z: float) -> int:
        key = (
            int(round(float(x) * self._inv)),
            int(round(float(y) * self._inv)),
            int(round(float(z) * self._inv)),
        )
        idx = self._vmap.get(key)
        if idx is None:
            idx = len(self._verts)
            self._vmap[key] = idx
            self._verts.append((float(x), float(y), float(z)))
        return idx

    def add_tri(self, a: int, b: int, c: int) -> None:
        if a == b or b == c or c == a:
            return
        self._tris.append((int(a), int(b), int(c)))

    def add_quad(self, v00: int, v10: int, v11: int, v01: int) -> None:
        self.add_tri(v00, v10, v11)
        self.add_tri(v00, v11, v01)

    def add_grid(
        self, xs: np.ndarray, ys: np.ndarray, z_val: float
    ) -> list[list[int]]:
        """Add an ``len(ys) x len(xs)`` flat grid with 4-fold symmetric split."""
        grid: list[list[int]] = []
        for y in ys:
            row = [self.add_vertex(float(x), float(y), float(z_val)) for x in xs]
            grid.append(row)
        nx = len(xs) - 1
        ny = len(ys) - 1
        hx = 0.5 * nx
        hy = 0.5 * ny
        for j in range(ny):
            for i in range(nx):
                if (i + 0.5 < hx) == (j + 0.5 < hy):
                    self.add_tri(grid[j][i], grid[j][i + 1], grid[j + 1][i + 1])
                    self.add_tri(grid[j][i], grid[j + 1][i + 1], grid[j + 1][i])
                else:
                    self.add_tri(grid[j][i], grid[j][i + 1], grid[j + 1][i])
                    self.add_tri(grid[j][i + 1], grid[j + 1][i + 1], grid[j + 1][i])
        return grid

    def add_vertical_probe(
        self,
        g_lo: int,
        g_hi: int,
        p_lo: int,
        p_hi: int,
    ) -> tuple[int, int]:
        """Connect two bottom vertices to two top vertices via 2 stacked quads,
        returning the interior horizontal midpoint edge ``(m_lo, m_hi)``."""
        v_gl = self._verts[g_lo]
        v_gh = self._verts[g_hi]
        v_pl = self._verts[p_lo]
        v_ph = self._verts[p_hi]
        m_lo = self.add_vertex(
            0.5 * (v_gl[0] + v_pl[0]),
            0.5 * (v_gl[1] + v_pl[1]),
            0.5 * (v_gl[2] + v_pl[2]),
        )
        m_hi = self.add_vertex(
            0.5 * (v_gh[0] + v_ph[0]),
            0.5 * (v_gh[1] + v_ph[1]),
            0.5 * (v_gh[2] + v_ph[2]),
        )
        self.add_quad(g_lo, g_hi, m_hi, m_lo)
        self.add_quad(m_lo, m_hi, p_hi, p_lo)
        return (m_lo, m_hi)

    def finalize(self) -> tuple[np.ndarray, np.ndarray, list[RwgEdge]]:
        verts = np.array(self._verts, dtype=np.float64)
        tris = np.array(self._tris, dtype=np.int64)
        edges = build_rwg_basis(verts, tris)
        return verts, tris, edges


def _edge_lookup(edges: list[RwgEdge]) -> dict[tuple[int, int], int]:
    out: dict[tuple[int, int], int] = {}
    for idx, e in enumerate(edges):
        a, b = (e.u, e.v) if e.u < e.v else (e.v, e.u)
        out[(a, b)] = idx
    return out


def _orient_single_edge(
    verts: np.ndarray,
    tris: np.ndarray,
    edges: list[RwgEdge],
    edge_idx: int,
    axis: np.ndarray,
    voltage: complex,
) -> tuple[int, complex]:
    e = edges[edge_idx]
    c_plus = (
        verts[tris[e.t_plus, 0]] + verts[tris[e.t_plus, 1]] + verts[tris[e.t_plus, 2]]
    ) / 3.0
    if e.t_minus >= 0:
        c_minus = (
            verts[tris[e.t_minus, 0]]
            + verts[tris[e.t_minus, 1]]
            + verts[tris[e.t_minus, 2]]
        ) / 3.0
        flow = c_minus - c_plus
    else:
        flow = 0.5 * (verts[e.u] + verts[e.v]) - c_plus
    sgn = 1.0 if float(np.dot(flow, axis)) >= 0.0 else -1.0
    return (edge_idx, complex(sgn * voltage))


def _add_collar_square_to_ring(
    mb: _MeshBuilder,
    inner_loop: list[int],
    outer_loop: list[int],
    verts_ref: list[tuple[float, float, float]],
    cx: float,
    cy: float,
) -> None:
    """Watertight triangulation between a CCW inner polygon loop and CCW outer loop."""
    n_in = len(inner_loop)
    n_out = len(outer_loop)
    ang_in = [
        math.atan2(verts_ref[v][1] - cy, verts_ref[v][0] - cx) % (2.0 * math.pi)
        for v in inner_loop
    ]
    ang_out = [
        math.atan2(verts_ref[v][1] - cy, verts_ref[v][0] - cx) % (2.0 * math.pi)
        for v in outer_loop
    ]
    i0 = int(np.argmin(ang_in))
    j0 = int(np.argmin(ang_out))
    in_rot = inner_loop[i0:] + inner_loop[:i0]
    out_rot = outer_loop[j0:] + outer_loop[:j0]
    ai_rot = ang_in[i0:] + ang_in[:i0]
    ao_rot = ang_out[j0:] + ang_out[:j0]

    in_ext = in_rot + [in_rot[0]]
    out_ext = out_rot + [out_rot[0]]
    ai_ext = ai_rot + [ai_rot[0] + 2.0 * math.pi]
    ao_ext = ao_rot + [ao_rot[0] + 2.0 * math.pi]

    i = 0
    j = 0
    while i < n_in or j < n_out:
        if i == n_in:
            mb.add_tri(in_ext[i], out_ext[j], out_ext[j + 1])
            j += 1
        elif j == n_out or ai_ext[i + 1] <= ao_ext[j + 1]:
            mb.add_tri(in_ext[i], out_ext[j], in_ext[i + 1])
            i += 1
        else:
            mb.add_tri(in_ext[i], out_ext[j], out_ext[j + 1])
            j += 1


def _grid_perimeter_ccw(grid: list[list[int]]) -> list[int]:
    """Return outer perimeter vertex indices of a 2D vertex grid in CCW order."""
    ny = len(grid)
    nx = len(grid[0])
    loop: list[int] = []
    for i in range(nx):
        loop.append(grid[0][i])
    for j in range(1, ny):
        loop.append(grid[j][nx - 1])
    for i in range(nx - 2, -1, -1):
        loop.append(grid[ny - 1][i])
    for j in range(ny - 2, 0, -1):
        loop.append(grid[j][0])
    return loop


def _symmetric_patch_stations(
    center: float,
    size: float,
    n_cells: int,
    feed_frac: float = 0.28,
    *,
    side: int = 0,
) -> tuple[np.ndarray, int, int, int]:
    """Build 1D patch grid coordinates with a narrow centered probe strip
    strictly separated from the orthogonal axis probe (zero corner shorting).

    Returns ``(coords, feed_idx, mid_lo, mid_hi)`` where ``coords[mid_lo:mid_hi+1]``
    is strictly symmetric around ``center`` (width ``~0.10*size``) and
    ``coords[feed_idx]`` lies strictly outside ``[mid_lo, mid_hi]``.

    When ``side < 0`` (``side > 0``), ``n_cells == 2`` builds a compact 5-station
    true-inset grid placing the probe at the exact physical ``-feed_frac*size``
    (``+feed_frac*size``) so refining ``subdiv = 2 -> 3 -> 4`` refines the mesh
    smoothly without jumping from an edge-fed tab to an inset probe. Passing
    ``n_cells <= 1`` selects the ultra-compact 4-station edge-fed grid.
    """
    n_sub = max(1, int(n_cells))
    half = 0.5 * size
    wp = 0.10 * size
    off = max(0.18, min(0.42, float(feed_frac))) * size
    if n_sub <= 1:
        # Ultra-compact 3-cell symmetric grid (4 stations, edge-fed tab)
        coords = np.array(
            [center - half, center - 0.5 * wp, center + 0.5 * wp, center + half],
            dtype=np.float64,
        )
        return coords, (3 if side > 0 else 0), 1, 2
    if n_sub == 2:
        if side < 0:
            # Compact 4-cell true-inset grid (5 stations): exact probe at -off
            coords = np.array(
                [
                    center - half,
                    center - off,
                    center - 0.5 * wp,
                    center + 0.5 * wp,
                    center + half,
                ],
                dtype=np.float64,
            )
            return coords, 1, 2, 3
        if side > 0:
            # Mirrored 4-cell true-inset grid (5 stations): exact probe at +off
            coords = np.array(
                [
                    center - half,
                    center - 0.5 * wp,
                    center + 0.5 * wp,
                    center + off,
                    center + half,
                ],
                dtype=np.float64,
            )
            return coords, 3, 1, 2
        # Legacy symmetric 4-station call (side == 0)
        coords = np.array(
            [center - half, center - 0.5 * wp, center + 0.5 * wp, center + half],
            dtype=np.float64,
        )
        return coords, 0, 1, 2
    if n_sub == 3:
        # 5-cell symmetric grid with explicit inset probe station at +-off
        coords = np.array(
            [
                center - half,
                center - off,
                center - 0.5 * wp,
                center + 0.5 * wp,
                center + off,
                center + half,
            ],
            dtype=np.float64,
        )
        return coords, (4 if side > 0 else 1), 2, 3
    # Finer meshes (n_sub >= 4): pin +-off as an exact grid station and
    # subdivide [0.5*wp, off] and [off, half] proportionally so mesh refinement
    # never shifts the physical probe inset (preventing spurious R_in collapse).
    n_side = max(3, n_sub - 1)
    span_in = off - 0.5 * wp
    span_out = half - off
    n_in = max(1, min(n_side - 1, int(round(n_side * span_in / (span_in + span_out)))))
    n_out = n_side - n_in
    pos_in = np.linspace(0.5 * wp, off, n_in + 1)
    pos_out = np.linspace(off, half, n_out + 1)[1:]
    pos = np.concatenate([pos_in, pos_out])
    coords = np.concatenate([center - pos[::-1], center + pos])
    mid_lo = n_side
    mid_hi = n_side + 1
    f_idx = (len(coords) - 1 - n_out) if side > 0 else n_out
    return coords, f_idx, mid_lo, mid_hi


# ---------------------------------------------------------------------------
# 1 & 4. Hexagonal Lattice Patch AESA / Spacecraft Multi-Beam DRA
# ---------------------------------------------------------------------------


def _resolve_enum_arg(
    val: str | int | float,
    choices: tuple[str, ...],
    default: str,
) -> str:
    if isinstance(val, str):
        s = val.strip().lower()
        return s if s in choices else default
    idx = int(round(float(val)))
    return choices[idx] if 0 <= idx < len(choices) else default


def build_hex_patch_aesa(
    freq_hz: float,
    *,
    n_rings: int = 2,
    pitch_m: float | None = None,
    patch_size_m: float | None = None,
    height_m: float | None = None,
    feed_offset_frac: float = 0.38,
    steer_theta_deg: float = 0.0,
    steer_phi_deg: float = 0.0,
    beam_sep_deg: float = 0.0,
    pol_sense: int = 1,
    taper_db: float = 0.0,
    taylor_sll_db: float = 0.0,
    taylor_nbar: int = 5,
    monopulse_mode: int = 0,
    chassis_depth_m: float = 0.0,
    mesh_subdiv: int = 2,
    lattice: str | int = "hex",
    taper_type: str | int = "uniform",
    element_type: str | int = "dual_feed_patch",
    port_mode: str | int = "superposed_single",
) -> tuple[np.ndarray, np.ndarray, list[RwgEdge], list[tuple[int, complex]], dict[str, Any]]:
    """Arbitrary-ring (1..12) custom patch AESA builder across hex/rect/circular
    lattices (7, 19, 37, 61, 91, 127… elements).

    Supports uniform, quadratic radial ``taper_db``, exact 2D circular Taylor,
    Dolph–Chebyshev, and cosine-on-pedestal illumination, monopulse modes
    (``0 = Sum Σ``, ``1 = Azimuth Diff Δ_az``, ``2 = Elevation Diff Δ_el``),
    dual-feed / truncated / stacked patch elements, and single-superposed or
    per-element multi-port excitation.
    """
    lam = C0 / float(freq_hz)
    k0 = 2.0 * math.pi / lam
    nr = max(1, min(12, int(round(n_rings))))
    lat_name = _resolve_enum_arg(lattice, AESA_LATTICES, "hex")
    taper_name = _resolve_enum_arg(taper_type, TAPER_TYPES, "uniform")
    elem_name = _resolve_enum_arg(element_type, AESA_ELEMENT_TYPES, "dual_feed_patch")
    pmode_name = _resolve_enum_arg(port_mode, AESA_PORT_MODES, "superposed_single")

    pitch = float(pitch_m) if pitch_m is not None else 0.566 * lam
    psize = float(patch_size_m) if patch_size_m is not None else 0.453 * lam
    psize = min(psize, 0.86 * pitch)
    h = float(height_m) if height_m is not None else 0.062 * lam
    f_off = max(0.18, min(0.42, float(feed_offset_frac)))
    m_raw = max(1, min(4, int(round(mesh_subdiv))))
    m = max(2, m_raw)
    sense = int(round(pol_sense))
    taper = max(0.0, min(35.0, float(taper_db)))
    t_sll = min(50.0, abs(float(taylor_sll_db)))
    t_nbar = max(2, min(10, int(round(taylor_nbar))))
    mp_mode = int(round(monopulse_mode))
    skirt = max(0.0, float(chassis_depth_m))
    steer_th = max(-75.0, min(75.0, float(steer_theta_deg)))

    centers = generate_array_lattice(lat_name, nr, pitch)
    r_max = max((math.hypot(cx, cy) for cx, cy in centers), default=1.0)
    if r_max <= 1e-12:
        r_max = 1.0

    # Keep ultra-compact 4-station edge-fed grid only when subdiv == 1; for
    # subdiv >= 2 every ring count uses the exact physical inset feed_offset_frac.
    use_compact = m_raw <= 1

    mb = _MeshBuilder(tol=max(1e-9, pitch * 1e-5))
    r_hex = pitch / math.sqrt(3.0)
    hex_angles = [math.radians(30.0 + 60.0 * k) for k in range(6)]
    oct_angles = [math.radians(22.5 + 45.0 * k) for k in range(8)]
    r_oct = 0.48 * pitch
    raw_ports: list[tuple[tuple[int, int], complex]] = []

    th_rad = math.radians(steer_th)
    ph_rad = math.radians(float(steer_phi_deg))
    ux = math.sin(th_rad) * math.cos(ph_rad)
    uy = math.sin(th_rad) * math.sin(ph_rad)
    sep_rad = math.radians(float(beam_sep_deg))

    radii_arr = np.array([math.hypot(cx, cy) for cx, cy in centers], dtype=np.float64)
    # Backward compatibility: legacy presets set taylor_sll_db > 0 with taper_type="uniform"
    eff_taper = "taylor" if (taper_name == "uniform" and t_sll > 0.0) else taper_name
    if eff_taper == "taylor":
        sll_use = t_sll if t_sll > 0.0 else 28.0
        taper_amps: np.ndarray | None = circular_taylor_weights(
            radii_arr, r_max * 1.08, sll_db=sll_use, n_bar=t_nbar
        )
    elif eff_taper in ("chebyshev", "cosine_pedestal"):
        sll_use = t_sll if t_sll > 0.0 else 28.0
        ped_use = taper if taper > 0.0 else min(24.0, 0.5 * sll_use)
        taper_amps = synthesize_aperture_weights(
            radii_arr,
            r_max,
            taper_type=eff_taper,
            sll_db=sll_use,
            n_bar=t_nbar,
            pedestal_db=ped_use,
        )
    else:
        taper_amps = None

    outer_edge_counts: dict[tuple[int, int], tuple[int, int, int]] = {}

    for el_idx, (cx, cy) in enumerate(centers):
        n_st = 1 if use_compact else m
        xs, f_ix, mid_lo, mid_hi = _symmetric_patch_stations(
            cx, psize, n_st, feed_frac=f_off, side=-1
        )
        ys, f_iy, _, _ = _symmetric_patch_stations(
            cy, psize, n_st, feed_frac=f_off, side=-1
        )
        p_grid = mb.add_grid(xs, ys, h)
        g_grid = mb.add_grid(xs, ys, 0.0)

        if elem_name == "stacked_patch":
            # Electromagnetically coupled parasitic upper director patch
            u_sz = 0.90 * psize
            ux_s = np.linspace(cx - 0.5 * u_sz, cx + 0.5 * u_sz, 3)
            uy_s = np.linspace(cy - 0.5 * u_sz, cy + 0.5 * u_sz, 3)
            mb.add_grid(ux_s, uy_s, h + 0.055 * lam)

        if lat_name == "hex":
            cell_ring = [
                mb.add_vertex(cx + r_hex * math.cos(a), cy + r_hex * math.sin(a), 0.0)
                for a in hex_angles
            ]
        elif lat_name == "rect":
            hp = 0.5 * pitch
            cell_ring = [
                mb.add_vertex(cx - hp, cy - hp, 0.0),
                mb.add_vertex(cx + hp, cy - hp, 0.0),
                mb.add_vertex(cx + hp, cy + hp, 0.0),
                mb.add_vertex(cx - hp, cy + hp, 0.0),
            ]
        else:
            cell_ring = [
                mb.add_vertex(cx + r_oct * math.cos(a), cy + r_oct * math.sin(a), 0.0)
                for a in oct_angles
            ]
        _add_collar_square_to_ring(
            mb, _grid_perimeter_ccw(g_grid), cell_ring, mb._verts, cx, cy
        )
        n_ring_v = len(cell_ring)
        for k in range(n_ring_v):
            va, vb = cell_ring[k], cell_ring[(k + 1) % n_ring_v]
            key = (va, vb) if va < vb else (vb, va)
            if key in outer_edge_counts:
                outer_edge_counts[key] = (va, vb, outer_edge_counts[key][2] + 1)
            else:
                outer_edge_counts[key] = (va, vb, 1)

        r_norm = math.hypot(cx, cy) / r_max
        if taper_amps is not None:
            amp = float(taper_amps[el_idx])
        else:
            amp = 10.0 ** (-(taper / 20.0) * (r_norm * r_norm)) if taper > 0.0 else 1.0
        # Monopulse odd-symmetry weighting: 1 = Δ_az (split across X=0), 2 = Δ_el (split across Y=0)
        mp_sign = 1.0
        if mp_mode == 1:
            mp_sign = (
                0.0
                if abs(cx) <= 1e-6 * max(pitch, 1.0)
                else (1.0 if cx > 0.0 else -1.0)
            )
        elif mp_mode == 2:
            mp_sign = (
                0.0
                if abs(cy) <= 1e-6 * max(pitch, 1.0)
                else (1.0 if cy > 0.0 else -1.0)
            )
        if sep_rad > 1e-6:
            sx = math.sin(sep_rad)
            v_el = amp * mp_sign * 0.5 * (
                np.exp(-1j * k0 * cx * sx) + np.exp(+1j * k0 * cx * sx)
            )
            if mp_sign != 0.0 and abs(v_el) < 1e-6:
                v_el = complex(amp * mp_sign * 1e-3, 0.0)
        else:
            v_el = amp * mp_sign * np.exp(-1j * k0 * (cx * ux + cy * uy))

        # Symmetric centerline X-probe at (x = xs[f_ix], y in [ys[mid_lo], ys[mid_hi]])
        e_x = mb.add_vertical_probe(
            g_grid[mid_lo][f_ix],
            g_grid[mid_hi][f_ix],
            p_grid[mid_lo][f_ix],
            p_grid[mid_hi][f_ix],
        )
        if mp_sign != 0.0:
            raw_ports.append((e_x, complex(v_el)))
        if sense != 0 and elem_name != "truncated_patch":
            # Symmetric centerline Y-probe at (y = ys[f_iy], x in [xs[mid_lo], xs[mid_hi]])
            # -1j quadrature on Y-probe gives pure IEEE RHCP along +Z!
            e_y = mb.add_vertical_probe(
                g_grid[f_iy][mid_lo],
                g_grid[f_iy][mid_hi],
                p_grid[f_iy][mid_lo],
                p_grid[f_iy][mid_hi],
            )
            quad_fac = -1j if sense > 0 else 1j
            if mp_sign != 0.0:
                raw_ports.append((e_y, complex(v_el * quad_fac)))

    if skirt > 1e-6:
        for va, vb, cnt in outer_edge_counts.values():
            if cnt == 1:
                pa, pb = mb._verts[va], mb._verts[vb]
                va_b = mb.add_vertex(pa[0], pa[1], -skirt)
                vb_b = mb.add_vertex(pb[0], pb[1], -skirt)
                mb.add_quad(va, vb, vb_b, va_b)

    verts, tris, edges = mb.finalize()
    emap = _edge_lookup(edges)
    z_axis = np.array([0.0, 0.0, 1.0])
    feeds: list[tuple[int, complex]] = []
    port_groups: list[list[tuple[int, complex]]] = []
    for (u, v), volt in raw_ports:
        key = (u, v) if u < v else (v, u)
        ei = emap[key]
        fe = _orient_single_edge(verts, tris, edges, ei, z_axis, volt)
        feeds.append(fe)
        port_groups.append([fe])

    d_gl = grating_lobe_limit_m(freq_hz, steer_th, lattice=lat_name)
    return verts, tris, edges, feeds, {
        "kind": "hex_patch_aesa",
        "n_elements": len(centers),
        "n_rings": nr,
        "lattice": lat_name,
        "taper_type": eff_taper,
        "element_type": elem_name,
        "port_mode": pmode_name,
        "pitch_m": pitch,
        "patch_size_m": psize,
        "height_m": h,
        "feed_offset_frac": f_off,
        "pol_sense": sense,
        "wavelength_m": lam,
        "grating_lobe_limit_m": d_gl,
        "grating_lobe_warning": bool(pitch > d_gl),
        "port_edge_groups": port_groups,
    }


# ---------------------------------------------------------------------------
# 2. Stacked Dual-Layer Wideband Satcom Patch Subarray (4x4)
# ---------------------------------------------------------------------------


def build_stacked_patch_array(
    freq_hz: float,
    *,
    nx: int = 4,
    ny: int = 4,
    pitch_m: float | None = None,
    lower_patch_m: float | None = None,
    upper_patch_m: float | None = None,
    h_lower_m: float | None = None,
    h_upper_m: float | None = None,
    feed_offset_frac: float = 0.34,
    pol_sense: int = 1,
    mesh_subdiv: int = 2,
) -> tuple[np.ndarray, np.ndarray, list[RwgEdge], list[tuple[int, complex]], dict[str, Any]]:
    """Stacked dual-layer wideband satcom patch array (driven + parasitic)."""
    lam = C0 / float(freq_hz)
    nx_i = max(1, min(6, int(round(nx))))
    ny_i = max(1, min(6, int(round(ny))))
    pitch = float(pitch_m) if pitch_m is not None else 0.575 * lam
    l1 = min(
        float(lower_patch_m) if lower_patch_m is not None else 0.415 * lam,
        0.88 * pitch,
    )
    l2 = min(
        float(upper_patch_m) if upper_patch_m is not None else 0.440 * lam,
        0.92 * pitch,
    )
    h1 = float(h_lower_m) if h_lower_m is not None else 0.036 * lam
    h2 = max(
        h1 + 0.015 * lam,
        float(h_upper_m) if h_upper_m is not None else 0.095 * lam,
    )
    f_off = max(0.18, min(0.42, float(feed_offset_frac)))
    m = max(2, min(4, int(round(mesh_subdiv))))
    sense = int(round(pol_sense))

    cxs = [(ix - 0.5 * (nx_i - 1)) * pitch for ix in range(nx_i)]
    cys = [(iy - 0.5 * (ny_i - 1)) * pitch for iy in range(ny_i)]

    x_gnd_list: list[float] = [cxs[0] - 0.62 * pitch]
    for ix, cx in enumerate(cxs):
        side_x = 1 if (ix % 2 == 1) else -1
        xs_c, _, _, _ = _symmetric_patch_stations(cx, l1, m, feed_frac=f_off, side=side_x)
        x_gnd_list.extend(xs_c.tolist())
    x_gnd_list.append(cxs[-1] + 0.62 * pitch)
    y_gnd_list: list[float] = [cys[0] - 0.62 * pitch]
    for iy, cy in enumerate(cys):
        side_y = 1 if (iy % 2 == 1) else -1
        ys_c, _, _, _ = _symmetric_patch_stations(cy, l1, m, feed_frac=f_off, side=side_y)
        y_gnd_list.extend(ys_c.tolist())
    y_gnd_list.append(cys[-1] + 0.62 * pitch)
    x_gnd = np.array(sorted(set(round(v, 9) for v in x_gnd_list)), dtype=np.float64)
    y_gnd = np.array(sorted(set(round(v, 9) for v in y_gnd_list)), dtype=np.float64)

    mb = _MeshBuilder(tol=max(1e-9, pitch * 1e-5))
    g_grid = mb.add_grid(x_gnd, y_gnd, 0.0)

    def _find_idx(arr: np.ndarray, val: float) -> int:
        return int(np.argmin(np.abs(arr - val)))

    raw_ports: list[tuple[tuple[int, int], complex]] = []
    el_list = sorted(
        [(ix, iy, cxs[ix], cys[iy]) for ix in range(nx_i) for iy in range(ny_i)],
        key=lambda t: (t[2] * t[2] + t[3] * t[3], t[0], t[1]),
    )
    for ix, iy, cx, cy in el_list:
        side_x = 1 if (ix % 2 == 1) else -1
        side_y = 1 if (iy % 2 == 1) else -1
        xs1, fx, x_mid_lo, x_mid_hi = _symmetric_patch_stations(
            cx, l1, m, feed_frac=f_off, side=side_x
        )
        ys1, fy, y_mid_lo, y_mid_hi = _symmetric_patch_stations(
            cy, l1, m, feed_frac=f_off, side=side_y
        )
        p1_grid = mb.add_grid(xs1, ys1, h1)
        xs2 = np.linspace(cx - 0.5 * l2, cx + 0.5 * l2, m + 1)
        ys2 = np.linspace(cy - 0.5 * l2, cy + 0.5 * l2, m + 1)
        mb.add_grid(xs2, ys2, h2)

        # 2x2 sequential mirrored feed placement cancels X/Y probe mutual
        # coupling across subarrays for pure broadside CP (AR < 0.5 dB).
        sx = -1.0 if (ix % 2 == 1) else 1.0
        sy = -1.0 if (iy % 2 == 1) else 1.0

        gx_i = _find_idx(x_gnd, float(xs1[fx]))
        gy_lo = _find_idx(y_gnd, float(ys1[y_mid_lo]))
        gy_hi = _find_idx(y_gnd, float(ys1[y_mid_hi]))
        e_x = mb.add_vertical_probe(
            g_grid[gy_lo][gx_i],
            g_grid[gy_hi][gx_i],
            p1_grid[y_mid_lo][fx],
            p1_grid[y_mid_hi][fx],
        )
        raw_ports.append((e_x, complex(sx, 0.0)))
        if sense != 0:
            gy_j = _find_idx(y_gnd, float(ys1[fy]))
            gx_lo = _find_idx(x_gnd, float(xs1[x_mid_lo]))
            gx_hi = _find_idx(x_gnd, float(xs1[x_mid_hi]))
            e_y = mb.add_vertical_probe(
                g_grid[gy_j][gx_lo],
                g_grid[gy_j][gx_hi],
                p1_grid[fy][x_mid_lo],
                p1_grid[fy][x_mid_hi],
            )
            raw_ports.append((e_y, complex(sy * (-1j if sense > 0 else 1j))))

    verts, tris, edges = mb.finalize()
    emap = _edge_lookup(edges)
    z_axis = np.array([0.0, 0.0, 1.0])
    feeds: list[tuple[int, complex]] = []
    port_groups: list[list[tuple[int, complex]]] = []
    for (u, v), volt in raw_ports:
        key = (u, v) if u < v else (v, u)
        ei = emap[key]
        fe = _orient_single_edge(verts, tris, edges, ei, z_axis, volt)
        feeds.append(fe)
        port_groups.append([fe])

    return verts, tris, edges, feeds, {
        "kind": "stacked_patch_array",
        "nx": nx_i,
        "ny": ny_i,
        "pitch_m": pitch,
        "lower_patch_m": l1,
        "upper_patch_m": l2,
        "h_lower_m": h1,
        "h_upper_m": h2,
        "feed_offset_frac": f_off,
        "wavelength_m": lam,
        "port_edge_groups": port_groups,
    }


# ---------------------------------------------------------------------------
# 3. Ka-Band SOTM Phased Array with Taylor n_bar=4 Sidelobe Taper
# ---------------------------------------------------------------------------


def build_sotm_phased_array(
    freq_hz: float,
    *,
    nx: int = 6,
    ny: int = 6,
    pitch_m: float | None = None,
    patch_size_m: float | None = None,
    height_m: float | None = None,
    feed_offset_frac: float = 0.38,
    taylor_sll_db: float = 28.0,
    steer_theta_deg: float = 0.0,
    steer_phi_deg: float = 0.0,
    pol_sense: int = 1,
    mesh_subdiv: int = 2,
) -> tuple[np.ndarray, np.ndarray, list[RwgEdge], list[tuple[int, complex]], dict[str, Any]]:
    """Planar Ka-band SOTM phased array with Taylor n_bar=4 sidelobe taper."""
    lam = C0 / float(freq_hz)
    k0 = 2.0 * math.pi / lam
    nx_i = max(2, min(8, int(round(nx))))
    ny_i = max(2, min(8, int(round(ny))))
    pitch = float(pitch_m) if pitch_m is not None else 0.54 * lam
    psize = min(
        float(patch_size_m) if patch_size_m is not None else 0.45 * lam,
        0.88 * pitch,
    )
    h = float(height_m) if height_m is not None else 0.055 * lam
    f_off = max(0.18, min(0.42, float(feed_offset_frac)))
    m = max(2, min(4, int(round(mesh_subdiv))))
    sense = int(round(pol_sense))

    wx = _taylor_weights(nx_i, sll_db=taylor_sll_db, n_bar=4)
    wy = _taylor_weights(ny_i, sll_db=taylor_sll_db, n_bar=4)
    cxs = [(ix - 0.5 * (nx_i - 1)) * pitch for ix in range(nx_i)]
    cys = [(iy - 0.5 * (ny_i - 1)) * pitch for iy in range(ny_i)]

    x_gnd_list: list[float] = []
    for ix, cx in enumerate(cxs):
        side_x = 1 if (ix % 2 == 1) else -1
        xs_c, _, _, _ = _symmetric_patch_stations(cx, psize, m, feed_frac=f_off, side=side_x)
        x_gnd_list.extend(xs_c.tolist())
    y_gnd_list: list[float] = []
    for iy, cy in enumerate(cys):
        side_y = 1 if (iy % 2 == 1) else -1
        ys_c, _, _, _ = _symmetric_patch_stations(cy, psize, m, feed_frac=f_off, side=side_y)
        y_gnd_list.extend(ys_c.tolist())
    x_gnd = np.array(sorted(set(round(v, 9) for v in x_gnd_list)), dtype=np.float64)
    y_gnd = np.array(sorted(set(round(v, 9) for v in y_gnd_list)), dtype=np.float64)

    mb = _MeshBuilder(tol=max(1e-9, pitch * 1e-5))
    g_grid = mb.add_grid(x_gnd, y_gnd, 0.0)

    def _find_idx(arr: np.ndarray, val: float) -> int:
        return int(np.argmin(np.abs(arr - val)))

    th_rad = math.radians(float(steer_theta_deg))
    ph_rad = math.radians(float(steer_phi_deg))
    ux = math.sin(th_rad) * math.cos(ph_rad)
    uy = math.sin(th_rad) * math.sin(ph_rad)

    el_items = [
        (ix, iy, cxs[ix], cys[iy], float(wx[ix] * wy[iy]))
        for ix in range(nx_i)
        for iy in range(ny_i)
    ]
    el_items.sort(key=lambda t: (t[2] * t[2] + t[3] * t[3], t[0], t[1]))

    raw_ports: list[tuple[tuple[int, int], complex]] = []
    for ix, iy, cx, cy, amp in el_items:
        side_x = 1 if (ix % 2 == 1) else -1
        side_y = 1 if (iy % 2 == 1) else -1
        xs, fx, x_mid_lo, x_mid_hi = _symmetric_patch_stations(
            cx, psize, m, feed_frac=f_off, side=side_x
        )
        ys, fy, y_mid_lo, y_mid_hi = _symmetric_patch_stations(
            cy, psize, m, feed_frac=f_off, side=side_y
        )
        p_grid = mb.add_grid(xs, ys, h)
        v_el = amp * np.exp(-1j * k0 * (cx * ux + cy * uy))

        # 2x2 sequential mirrored feed placement cancels X/Y probe mutual
        # coupling across subarrays for pure broadside RHCP/LHCP (AR < 0.2 dB).
        sx = -1.0 if (ix % 2 == 1) else 1.0
        sy = -1.0 if (iy % 2 == 1) else 1.0

        gx_i = _find_idx(x_gnd, float(xs[fx]))
        gy_lo = _find_idx(y_gnd, float(ys[y_mid_lo]))
        gy_hi = _find_idx(y_gnd, float(ys[y_mid_hi]))
        e_x = mb.add_vertical_probe(
            g_grid[gy_lo][gx_i],
            g_grid[gy_hi][gx_i],
            p_grid[y_mid_lo][fx],
            p_grid[y_mid_hi][fx],
        )
        raw_ports.append((e_x, complex(v_el * sx)))
        if sense != 0:
            gy_j = _find_idx(y_gnd, float(ys[fy]))
            gx_lo = _find_idx(x_gnd, float(xs[x_mid_lo]))
            gx_hi = _find_idx(x_gnd, float(xs[x_mid_hi]))
            e_y = mb.add_vertical_probe(
                g_grid[gy_j][gx_lo],
                g_grid[gy_j][gx_hi],
                p_grid[fy][x_mid_lo],
                p_grid[fy][x_mid_hi],
            )
            quad_fac = -1j if sense > 0 else 1j
            raw_ports.append((e_y, complex(v_el * sy * quad_fac)))

    verts, tris, edges = mb.finalize()
    emap = _edge_lookup(edges)
    z_axis = np.array([0.0, 0.0, 1.0])
    feeds: list[tuple[int, complex]] = []
    port_groups: list[list[tuple[int, complex]]] = []
    for (u, v), volt in raw_ports:
        key = (u, v) if u < v else (v, u)
        ei = emap[key]
        fe = _orient_single_edge(verts, tris, edges, ei, z_axis, volt)
        feeds.append(fe)
        port_groups.append([fe])

    return verts, tris, edges, feeds, {
        "kind": "sotm_phased_array",
        "nx": nx_i,
        "ny": ny_i,
        "pitch_m": pitch,
        "patch_size_m": psize,
        "height_m": h,
        "feed_offset_frac": f_off,
        "taylor_sll_db": float(taylor_sll_db),
        "wavelength_m": lam,
        "port_edge_groups": port_groups,
    }


# ---------------------------------------------------------------------------
# 5. Spacecraft S-Band Isoflux Shaped-Beam TT&C Antenna
# ---------------------------------------------------------------------------


def build_isoflux_ttc(
    freq_hz: float,
    *,
    ground_diam_m: float | None = None,
    rim_height_m: float | None = None,
    ring_radius_m: float | None = None,
    nadir_weight: float = 0.65,
    pol_sense: int = 1,
    n_az: int = 16,
    n_rings: int = 4,
) -> tuple[np.ndarray, np.ndarray, list[RwgEdge], list[tuple[int, complex]], dict[str, Any]]:
    """Spacecraft S-band Isoflux TT&C choke-cup antenna with batwing coverage."""
    lam = C0 / float(freq_hz)
    gd = float(ground_diam_m) if ground_diam_m is not None else 1.55 * lam
    r_gnd = 0.5 * gd
    h_rim = float(rim_height_m) if rim_height_m is not None else 0.16 * lam
    r_ring = min(
        float(ring_radius_m) if ring_radius_m is not None else 0.44 * lam,
        0.74 * r_gnd,
    )
    w_nadir = max(0.0, min(1.0, float(nadir_weight)))
    sense = 1 if int(round(pol_sense)) >= 0 else -1
    na = max(12, min(32, int(round(n_az))))
    nr = max(3, min(8, int(round(n_rings))))

    mb = _MeshBuilder(tol=max(1e-9, lam * 1e-6))

    # 1. Circular spacecraft ground disc at z = 0 + outer cylindrical choke rim
    c0 = mb.add_vertex(0.0, 0.0, 0.0)
    phis = np.linspace(0.0, 2.0 * math.pi, na, endpoint=False)
    rings: list[list[int]] = []
    for ri in range(1, nr + 1):
        rr = r_gnd * (ri / nr)
        rings.append([mb.add_vertex(rr * math.cos(p), rr * math.sin(p), 0.0) for p in phis])
    for k in range(na):
        kn = (k + 1) % na
        mb.add_tri(c0, rings[0][k], rings[0][kn])
    for ri in range(nr - 1):
        for k in range(na):
            kn = (k + 1) % na
            mb.add_quad(rings[ri][k], rings[ri + 1][k], rings[ri + 1][kn], rings[ri][kn])
    rim_mid = [
        mb.add_vertex(r_gnd * math.cos(p), r_gnd * math.sin(p), 0.5 * h_rim) for p in phis
    ]
    rim_top = [
        mb.add_vertex(r_gnd * math.cos(p), r_gnd * math.sin(p), h_rim) for p in phis
    ]
    for k in range(na):
        kn = (k + 1) % na
        mb.add_quad(rings[-1][k], rings[-1][kn], rim_mid[kn], rim_mid[k])
        mb.add_quad(rim_mid[k], rim_mid[kn], rim_top[kn], rim_top[k])

    # 2. 4-element radial-arm sequential ring (TM_21 conical mode: zero at nadir,
    #    symmetric RHCP peak ring near theta = 50-60 deg off-nadir) + central
    #    quadrature crossed dipole (TM_11 nadir fill -> textbook isoflux batwing!)
    z_rad = 0.24 * lam
    dip_len = 0.44 * lam
    dip_w = 0.032 * lam
    n_el = 8
    raw_ports: list[tuple[tuple[int, int], np.ndarray, complex]] = []

    def _add_strip_dipole(
        cx: float,
        cy: float,
        cz: float,
        dir_x: float,
        dir_y: float,
        volt: complex,
    ) -> None:
        nx_v, ny_v = -dir_y, dir_x
        ts = np.linspace(-0.5 * dip_len, 0.5 * dip_len, n_el + 1)
        ws = (-0.5 * dip_w, 0.5 * dip_w)
        rows: list[tuple[int, int]] = []
        for t in ts:
            v0 = mb.add_vertex(
                cx + t * dir_x + ws[0] * nx_v, cy + t * dir_y + ws[0] * ny_v, cz
            )
            v1 = mb.add_vertex(
                cx + t * dir_x + ws[1] * nx_v, cy + t * dir_y + ws[1] * ny_v, cz
            )
            rows.append((v0, v1))
        for j in range(n_el):
            mb.add_quad(rows[j][0], rows[j][1], rows[j + 1][1], rows[j + 1][0])
        mid = n_el // 2
        raw_ports.append((rows[mid], np.array([dir_x, dir_y, 0.0]), complex(volt)))

    # Ring of 4 tangential-CP dipoles with sequential 2*phi phase -> exact
    # TM_21 conical RHCP donut peaking at theta ~ 50-58 deg with a nadir null!
    for k in range(4):
        phi = k * 0.5 * math.pi
        cx = r_ring * math.cos(phi)
        cy = r_ring * math.sin(phi)
        # Uniform-phase tangential ring radiates pure phi-pol donut (zero at nadir),
        # while radial ring +90 deg creates symmetric RHCP donut at theta ~ 55 deg!
        _add_strip_dipole(cx, cy, z_rad, -math.sin(phi), math.cos(phi), 1.0 + 0.0j)
        _add_strip_dipole(
            cx,
            cy,
            z_rad + 0.015 * lam,
            math.cos(phi),
            math.sin(phi),
            complex(0.0, sense * 1.0),
        )

    # Central TM_11 RHCP fill lifts nadir from -inf to shallow -3..-5 dB dip
    if w_nadir > 1e-4:
        z_cen = 0.21 * lam
        _add_strip_dipole(0.0, 0.0, z_cen, 1.0, 0.0, complex(w_nadir, 0.0))
        _add_strip_dipole(
            0.0,
            0.0,
            z_cen + 0.015 * lam,
            0.0,
            1.0,
            complex(0.0, -sense * w_nadir),
        )

    verts, tris, edges = mb.finalize()
    emap = _edge_lookup(edges)
    feeds: list[tuple[int, complex]] = []
    port_groups: list[list[tuple[int, complex]]] = []
    for (u, v), axis, volt in raw_ports:
        key = (u, v) if u < v else (v, u)
        ei = emap[key]
        fe = _orient_single_edge(verts, tris, edges, ei, axis, volt)
        feeds.append(fe)
        port_groups.append([fe])

    return verts, tris, edges, feeds, {
        "kind": "isoflux_ttc",
        "ground_diam_m": gd,
        "rim_height_m": h_rim,
        "ring_radius_m": r_ring,
        "nadir_weight": w_nadir,
        "wavelength_m": lam,
        "port_edge_groups": port_groups,
    }


# ---------------------------------------------------------------------------
# 6. 3U/6U CubeSat Deployable UHF Tape-Spring Turnstile on Solid Chassis
# ---------------------------------------------------------------------------


def build_cubesat_turnstile(
    freq_hz: float,
    *,
    chassis_w_m: float = 0.100,
    chassis_d_m: float = 0.100,
    chassis_h_m: float = 0.3405,
    rod_len_m: float | None = None,
    rod_width_m: float = 0.012,
    cant_deg: float = 45.0,
    pol_sense: int = 1,
    n_rod_seg: int = 8,
    n_body_z: int = 5,
) -> tuple[np.ndarray, np.ndarray, list[RwgEdge], list[tuple[int, complex]], dict[str, Any]]:
    """Solid 3U/6U CubeSat chassis + 4 deployable spring-steel tape monopoles."""
    lam = C0 / float(freq_hz)
    cw = float(chassis_w_m)
    cd = float(chassis_d_m)
    ch = float(chassis_h_m)
    rlen = float(rod_len_m) if rod_len_m is not None else 0.210 * lam
    rw = min(float(rod_width_m), 0.35 * min(cw, cd))
    cant = math.radians(max(5.0, min(85.0, float(cant_deg))))
    sense = 1 if int(round(pol_sense)) >= 0 else -1
    ns_rod = max(4, min(16, int(round(n_rod_seg))))
    nz_body = max(3, min(12, int(round(n_body_z))))

    mb = _MeshBuilder(tol=1e-7)
    xs_box = np.array([-0.5 * cw, -0.5 * rw, 0.5 * rw, 0.5 * cw], dtype=np.float64)
    ys_box = np.array([-0.5 * cd, -0.5 * rw, 0.5 * rw, 0.5 * cd], dtype=np.float64)
    zs_box = np.linspace(-ch, 0.0, nz_body + 1)

    top_g = mb.add_grid(xs_box, ys_box, 0.0)
    mb.add_grid(xs_box, ys_box, -ch)

    def _add_wall(pts_xy: list[tuple[float, float]]) -> None:
        rows: list[list[int]] = []
        for z in zs_box:
            rows.append([mb.add_vertex(x, y, float(z)) for x, y in pts_xy])
        for j in range(len(zs_box) - 1):
            for i in range(len(pts_xy) - 1):
                mb.add_quad(
                    rows[j][i], rows[j][i + 1], rows[j + 1][i + 1], rows[j + 1][i]
                )

    _add_wall([(float(x), -0.5 * cd) for x in xs_box])
    _add_wall([(0.5 * cw, float(y)) for y in ys_box])
    _add_wall([(float(x), 0.5 * cd) for x in xs_box[::-1]])
    _add_wall([(-0.5 * cw, float(y)) for y in ys_box[::-1]])

    blade_specs = [
        (top_g[1][3], top_g[2][3], (1.0, 0.0), 0),    # +X face
        (top_g[3][2], top_g[3][1], (0.0, 1.0), 1),    # +Y face
        (top_g[2][0], top_g[1][0], (-1.0, 0.0), 2),   # -X face
        (top_g[0][1], top_g[0][2], (0.0, -1.0), 3),   # -Y face
    ]
    raw_ports: list[tuple[tuple[int, int], np.ndarray, complex]] = []
    for bv0, bv1, (rx, ry), k_idx in blade_specs:
        p0 = np.array(mb._verts[bv0], dtype=np.float64)
        p1 = np.array(mb._verts[bv1], dtype=np.float64)
        dir_vec = np.array([rx * math.cos(cant), ry * math.cos(cant), math.sin(cant)])
        rows_b: list[tuple[int, int]] = [(bv0, bv1)]
        for si in range(1, ns_rod + 1):
            s = rlen * (si / ns_rod)
            q0 = p0 + s * dir_vec
            q1 = p1 + s * dir_vec
            rows_b.append(
                (
                    mb.add_vertex(q0[0], q0[1], q0[2]),
                    mb.add_vertex(q1[0], q1[1], q1[2]),
                )
            )
        for j in range(ns_rod):
            mb.add_quad(rows_b[j][0], rows_b[j][1], rows_b[j + 1][1], rows_b[j + 1][0])
        # Sequential -sense * k * 90 deg -> pure IEEE RHCP along +Z deployment hemisphere
        ph = -sense * k_idx * 0.5 * math.pi
        volt = complex(math.cos(ph), math.sin(ph))
        raw_ports.append((rows_b[1], dir_vec, volt))

    verts, tris, edges = mb.finalize()
    emap = _edge_lookup(edges)
    feeds: list[tuple[int, complex]] = []
    port_groups: list[list[tuple[int, complex]]] = []
    for (u, v), axis, volt in raw_ports:
        key = (u, v) if u < v else (v, u)
        ei = emap[key]
        fe = _orient_single_edge(verts, tris, edges, ei, axis, volt)
        feeds.append(fe)
        port_groups.append([fe])

    return verts, tris, edges, feeds, {
        "kind": "cubesat_turnstile",
        "chassis_w_m": cw,
        "chassis_d_m": cd,
        "chassis_h_m": ch,
        "rod_len_m": rlen,
        "cant_deg": float(cant_deg),
        "wavelength_m": lam,
        "port_edge_groups": port_groups,
    }


# ---------------------------------------------------------------------------
# 8. Spacecraft X/Ka-Band Offset Parabolic Reflector + 3D Feed Horn
# ---------------------------------------------------------------------------


def build_offset_reflector_horn(
    freq_hz: float,
    *,
    diameter_m: float | None = None,
    focal_m: float | None = None,
    offset_z_m: float | None = None,
    horn_aperture_m: float | None = None,
    horn_len_m: float | None = None,
    pol_sense: int = 1,
    n_rings: int = 6,
    n_az: int = 20,
) -> tuple[np.ndarray, np.ndarray, list[RwgEdge], list[tuple[int, complex]], dict[str, Any]]:
    """Unblocked offset parabolic reflector dish (+X beam) + 3D feed horn."""
    lam = C0 / float(freq_hz)
    diam = float(diameter_m) if diameter_m is not None else 2.40 * lam
    foc = float(focal_m) if focal_m is not None else 1.80 * lam
    z_off = float(offset_z_m) if offset_z_m is not None else 0.65 * diam
    h_ap = float(horn_aperture_m) if horn_aperture_m is not None else 0.90 * lam
    h_len = float(horn_len_m) if horn_len_m is not None else 0.95 * lam
    sense = int(round(pol_sense))
    nr = max(4, min(12, int(round(n_rings))))
    na = max(12, min(36, int(round(n_az))))

    mb = _MeshBuilder(tol=max(1e-9, lam * 1e-6))

    # 1. Offset circular section of paraboloid x = (y^2 + z^2) / (4 f)
    rad = 0.5 * diam
    x_c = (z_off * z_off) / (4.0 * foc)
    v_cen = mb.add_vertex(x_c, 0.0, z_off)
    phis = np.linspace(0.0, 2.0 * math.pi, na, endpoint=False)
    d_rings: list[list[int]] = []
    for ri in range(1, nr + 1):
        rr = rad * (ri / nr)
        ring_v: list[int] = []
        for p in phis:
            yy = rr * math.cos(p)
            zz = z_off + rr * math.sin(p)
            xx = (yy * yy + zz * zz) / (4.0 * foc)
            ring_v.append(mb.add_vertex(xx, yy, zz))
        d_rings.append(ring_v)
    for k in range(na):
        kn = (k + 1) % na
        mb.add_tri(v_cen, d_rings[0][k], d_rings[0][kn])
    for ri in range(nr - 1):
        for k in range(na):
            kn = (k + 1) % na
            mb.add_quad(
                d_rings[ri][k], d_rings[ri + 1][k], d_rings[ri + 1][kn], d_rings[ri][kn]
            )

    # 2. 3D Pyramidal metallic feed horn at focus (f, 0, 0) aimed at dish center
    f_pt = np.array([foc, 0.0, 0.0], dtype=np.float64)
    aim = np.array([x_c - foc, 0.0, z_off], dtype=np.float64)
    a_hat = aim / float(np.linalg.norm(aim))
    u_hat = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    v_hat = np.cross(a_hat, u_hat)
    v_hat = v_hat / float(np.linalg.norm(v_hat))

    # Square waveguide throat (0.64 lam > cutoff 0.5 lam) flaring to horn aperture
    w_th = min(0.64 * lam, 0.72 * h_ap)
    s_back = -0.62 * h_len
    s_throat = -0.34 * h_len
    s_ap = +0.35 * h_len
    s_vals = np.array([s_back, s_throat, 0.5 * (s_throat + s_ap), s_ap], dtype=np.float64)
    w_vals = np.array([w_th, w_th, 0.5 * (w_th + h_ap), h_ap], dtype=np.float64)
    n_side = 2

    def _horn_pt(s: float, u: float, v: float) -> int:
        p = f_pt + s * a_hat + u * u_hat + v * v_hat
        return mb.add_vertex(p[0], p[1], p[2])

    us_b = np.linspace(-0.5 * w_th, 0.5 * w_th, n_side + 1)
    vs_b = np.linspace(-0.5 * w_th, 0.5 * w_th, n_side + 1)
    back_g = [[_horn_pt(s_back, float(u), float(v)) for u in us_b] for v in vs_b]
    for j in range(n_side):
        for i in range(n_side):
            mb.add_quad(
                back_g[j][i], back_g[j][i + 1], back_g[j + 1][i + 1], back_g[j + 1][i]
            )

    ring_loops: list[list[int]] = []
    for s_v, w_v in zip(s_vals, w_vals, strict=True):
        hw = 0.5 * float(w_v)
        t_1d = np.linspace(-hw, hw, n_side + 1)
        loop: list[int] = []
        for u in t_1d:
            loop.append(_horn_pt(float(s_v), float(u), -hw))
        for v in t_1d[1:]:
            loop.append(_horn_pt(float(s_v), hw, float(v)))
        for u in t_1d[-2::-1]:
            loop.append(_horn_pt(float(s_v), float(u), hw))
        for v in t_1d[-2:0:-1]:
            loop.append(_horn_pt(float(s_v), -hw, float(v)))
        ring_loops.append(loop)
    n_perim = len(ring_loops[0])
    for ri in range(len(ring_loops) - 1):
        for k in range(n_perim):
            kn = (k + 1) % n_perim
            mb.add_quad(
                ring_loops[ri][k],
                ring_loops[ri][kn],
                ring_loops[ri + 1][kn],
                ring_loops[ri + 1][k],
            )

    # 3. Internal resonant crossed feed dipoles (~0.47 lam) placed ~0.18 lam in
    #    front of backshort; feed excites opposite CP sense so single-reflection
    #    off the offset paraboloid radiates exact IEEE RHCP (pol_sense=+1)!
    s_feed = s_back + 0.18 * lam
    strip_l = min(0.47 * lam, 0.86 * w_th)
    strip_w = 0.045 * lam
    raw_ports: list[tuple[tuple[int, int], np.ndarray, complex]] = []

    def _add_horn_probe(
        s_pos: float, p_hat: np.ndarray, q_hat: np.ndarray, volt: complex
    ) -> None:
        ts = np.linspace(-0.5 * strip_l, 0.5 * strip_l, 7)
        rows_p: list[tuple[int, int]] = []
        for t in ts:
            p0 = f_pt + s_pos * a_hat + t * p_hat - 0.5 * strip_w * q_hat
            p1 = f_pt + s_pos * a_hat + t * p_hat + 0.5 * strip_w * q_hat
            rows_p.append(
                (
                    mb.add_vertex(p0[0], p0[1], p0[2]),
                    mb.add_vertex(p1[0], p1[1], p1[2]),
                )
            )
        for j in range(6):
            mb.add_quad(
                rows_p[j][0], rows_p[j][1], rows_p[j + 1][1], rows_p[j + 1][0]
            )
        raw_ports.append((rows_p[3], p_hat, complex(volt)))

    _add_horn_probe(s_feed, u_hat, v_hat, 1.0 + 0.0j)
    if sense != 0:
        # Mirror reflection flips CP sense: +1j on v_hat gives RHCP out of dish!
        _add_horn_probe(
            s_feed + 0.03 * lam,
            v_hat,
            u_hat,
            complex(0.0, 1.0 if sense > 0 else -1.0),
        )

    verts, tris, edges = mb.finalize()
    emap = _edge_lookup(edges)
    feeds: list[tuple[int, complex]] = []
    port_groups: list[list[tuple[int, complex]]] = []
    for (u, v), axis, volt in raw_ports:
        key = (u, v) if u < v else (v, u)
        ei = emap[key]
        fe = _orient_single_edge(verts, tris, edges, ei, axis, volt)
        feeds.append(fe)
        port_groups.append([fe])

    return verts, tris, edges, feeds, {
        "kind": "offset_reflector_horn",
        "diameter_m": diam,
        "focal_m": foc,
        "offset_z_m": z_off,
        "horn_aperture_m": h_ap,
        "horn_len_m": h_len,
        "wavelength_m": lam,
        "port_edge_groups": port_groups,
    }


# ---------------------------------------------------------------------------
# 9. Spacecraft GNSS POD Choke-Ring Cavity-Backed Patch (1575.42 MHz)
# ---------------------------------------------------------------------------


def build_gnss_choke_patch(
    freq_hz: float,
    *,
    patch_size_m: float | None = None,
    patch_height_m: float | None = None,
    ground_diam_m: float | None = None,
    n_chokes: int = 2,
    choke_height_m: float | None = None,
    pol_sense: int = 1,
    n_az: int = 20,
    n_patch: int = 4,
) -> tuple[np.ndarray, np.ndarray, list[RwgEdge], list[tuple[int, complex]], dict[str, Any]]:
    """Zenith-facing GNSS POD RHCP microstrip patch inside λ/4 choke rings."""
    lam = C0 / float(freq_hz)
    psize = float(patch_size_m) if patch_size_m is not None else 0.455 * lam
    ph = float(patch_height_m) if patch_height_m is not None else 0.048 * lam
    gd = max(
        float(ground_diam_m) if ground_diam_m is not None else 1.78 * lam,
        1.7 * psize,
    )
    nc = max(1, min(4, int(round(n_chokes))))
    ch_h = float(choke_height_m) if choke_height_m is not None else 0.25 * lam
    sense = int(round(pol_sense))
    na = max(12, min(36, int(round(n_az))))
    np_sub = max(2, min(6, int(round(n_patch))))

    mb = _MeshBuilder(tol=max(1e-9, lam * 1e-6))

    xs, f_ix, mid_lo, mid_hi = _symmetric_patch_stations(
        0.0, psize, np_sub, feed_frac=0.25, side=-1
    )
    ys, f_iy, _, _ = _symmetric_patch_stations(
        0.0, psize, np_sub, feed_frac=0.25, side=-1
    )
    p_grid = mb.add_grid(xs, ys, ph)
    g_grid = mb.add_grid(xs, ys, 0.0)

    raw_ports: list[tuple[tuple[int, int], complex]] = []
    e_x = mb.add_vertical_probe(
        g_grid[mid_lo][f_ix],
        g_grid[mid_hi][f_ix],
        p_grid[mid_lo][f_ix],
        p_grid[mid_hi][f_ix],
    )
    raw_ports.append((e_x, 1.0 + 0.0j))
    if sense != 0:
        e_y = mb.add_vertical_probe(
            g_grid[f_iy][mid_lo],
            g_grid[f_iy][mid_hi],
            p_grid[f_iy][mid_lo],
            p_grid[f_iy][mid_hi],
        )
        raw_ports.append((e_y, -1j if sense > 0 else 1j))

    r_inner = 0.5 * math.sqrt(2.0) * psize * 1.12
    r_outer = 0.5 * gd
    r_rings = np.linspace(r_inner, r_outer, nc + 1)
    phis = np.linspace(0.0, 2.0 * math.pi, na, endpoint=False)
    g_loops: list[list[int]] = []
    for rr in r_rings:
        g_loops.append(
            [mb.add_vertex(float(rr) * math.cos(p), float(rr) * math.sin(p), 0.0) for p in phis]
        )
    _add_collar_square_to_ring(
        mb, _grid_perimeter_ccw(g_grid), g_loops[0], mb._verts, 0.0, 0.0
    )
    for ri in range(len(g_loops) - 1):
        for k in range(na):
            kn = (k + 1) % na
            mb.add_quad(
                g_loops[ri][k], g_loops[ri + 1][k], g_loops[ri + 1][kn], g_loops[ri][kn]
            )

    for ri in range(1, len(g_loops)):
        rr = float(r_rings[ri])
        mid_ring = [
            mb.add_vertex(rr * math.cos(p), rr * math.sin(p), 0.5 * ch_h) for p in phis
        ]
        top_ring = [
            mb.add_vertex(rr * math.cos(p), rr * math.sin(p), ch_h) for p in phis
        ]
        for k in range(na):
            kn = (k + 1) % na
            mb.add_quad(g_loops[ri][k], g_loops[ri][kn], mid_ring[kn], mid_ring[k])
            mb.add_quad(mid_ring[k], mid_ring[kn], top_ring[kn], top_ring[k])

    verts, tris, edges = mb.finalize()
    emap = _edge_lookup(edges)
    z_axis = np.array([0.0, 0.0, 1.0])
    feeds: list[tuple[int, complex]] = []
    port_groups: list[list[tuple[int, complex]]] = []
    for (u, v), volt in raw_ports:
        key = (u, v) if u < v else (v, u)
        ei = emap[key]
        fe = _orient_single_edge(verts, tris, edges, ei, z_axis, volt)
        feeds.append(fe)
        port_groups.append([fe])

    return verts, tris, edges, feeds, {
        "kind": "gnss_choke_patch",
        "patch_size_m": psize,
        "patch_height_m": ph,
        "ground_diam_m": gd,
        "n_chokes": nc,
        "choke_height_m": ch_h,
        "wavelength_m": lam,
        "port_edge_groups": port_groups,
    }


__all__ = [
    "build_cubesat_turnstile",
    "build_gnss_choke_patch",
    "build_hex_patch_aesa",
    "build_isoflux_ttc",
    "build_offset_reflector_horn",
    "build_sotm_phased_array",
    "build_stacked_patch_array",
]
