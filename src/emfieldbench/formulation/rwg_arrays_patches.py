"""Driven Array & Microstrip Patch 3D RWG Surface Mesh Builders.

Pure headless NumPy watertight mesh constructors for ``AFB-EFIE-RWG-3D-1.0``
(zero GUI/VTK imports), paired with :mod:`emfieldbench.formulation.rwg_meshes`:

1. ``vivaldi_tsa`` — Linear Vivaldi Tapered Slot Array (TSA) with exponential
   flare blades, shorted back cavities, and optional azimuth beam scan.
2. ``patch_eshaped`` — Wideband E-shaped dual-slot air-dielectric microstrip
   patch over a finite metallic ground plane with central-arm probe feed.
3. ``patch_truncated_cp`` — Single-feed square air-dielectric patch with exact
   diagonal corner truncations generating RHCP/LHCP at boresight.
4. ``patch_seq_rot_array`` — 2×2 sequential-rotation (0°/90°/180°/270°)
   corner-truncated CP patch subarray over a common finite ground plane.
5. ``radar_series_patch`` — Amplitude-tapered 1×N series-fed microstrip patch
   comb array for 77 GHz automotive radar fan beams with suppressed sidelobes.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..constants import C0
from .rwg import RwgEdge
from .rwg_satcom import (
    _edge_lookup,
    _MeshBuilder,
    _orient_single_edge,
    _taylor_weights,
)


def _unique_sorted(vals: list[float], tol: float = 1e-7) -> np.ndarray:
    arr = sorted(float(v) for v in vals)
    out: list[float] = []
    for v in arr:
        if not out or abs(v - out[-1]) > tol:
            out.append(v)
    return np.array(out, dtype=np.float64)


def _refine_breaks(
    breaks: list[float],
    max_step: float,
    *,
    keep_unsplit: tuple[tuple[float, float], ...] = (),
) -> np.ndarray:
    pts = _unique_sorted(breaks)
    out: list[float] = []
    for a, b in zip(pts[:-1], pts[1:], strict=True):
        # Never subdivide inside a protected probe-foot span [lo, hi]: inserting
        # an intermediate vertex along the patch or ground edge while the vertical
        # probe strip spans (lo, hi) as a single edge creates a non-conforming
        # T-junction (severing current flow into the probe on finer meshes).
        if any(a >= lo - 1e-9 and b <= hi + 1e-9 for lo, hi in keep_unsplit):
            n = 1
        else:
            n = max(1, int(math.ceil((b - a) / max(max_step, 1e-6))))
        seg = np.linspace(a, b, n + 1)
        if not out:
            out.extend(float(v) for v in seg)
        else:
            out.extend(float(v) for v in seg[1:])
    return np.array(out, dtype=np.float64)


# ---------------------------------------------------------------------------
# 1. Vivaldi Tapered Slot Array (TSA) — UWB End-Fire Driven Array
# ---------------------------------------------------------------------------


def build_vivaldi_tsa(
    freq_hz: float,
    *,
    n_elements: int = 4,
    pitch_m: float | None = None,
    flare_len_m: float | None = None,
    mouth_w_m: float | None = None,
    throat_w_m: float | None = None,
    back_len_m: float | None = None,
    exp_rate: float = 4.2,
    steer_az_deg: float = 0.0,
    n_axial: int = 8,
    n_fin: int = 2,
) -> tuple[
    np.ndarray,
    np.ndarray,
    list[RwgEdge],
    list[tuple[int, complex]],
    dict[str, Any],
]:
    """Connected linear Vivaldi Tapered Slot Array (TSA) in the XY plane.

    Elements are arrayed along Y (``pitch_m``) with exponentially flared slots
    opening along ``+X`` from ``throat_w_m`` at ``x = 0`` to ``mouth_w_m`` at
    ``x = flare_len_m``, backed by shorted resonant rear cavities extending to
    ``x = -back_len_m``. Each throat is driven by a thin metallic feed bridge
    oriented along ``+Y`` with optional progressive phase scan ``steer_az_deg``.
    """
    lam = C0 / float(freq_hz)
    n_el = max(1, min(8, int(round(n_elements))))
    req_pitch = float(pitch_m) if pitch_m is not None else 0.48 * lam
    pitch = req_pitch
    flen = float(flare_len_m) if flare_len_m is not None else 1.30 * lam
    req_mouth = float(mouth_w_m) if mouth_w_m is not None else min(0.44 * lam, 0.92 * pitch)
    mouth = req_mouth
    clamped_params: dict[str, dict[str, Any]] = {}
    if mouth > 0.94 * pitch:
        if n_el == 1 and mouth_w_m is not None:
            # Isolated single element has no neighboring blades to overlap:
            # expand fin envelope so requested mouth_w_m is genuinely honored.
            pitch = max(pitch, mouth / 0.92)
            clamped_params["pitch_m"] = {
                "requested": req_pitch,
                "effective": pitch,
                "reason": (
                    f"single-element blade width auto-expanded from {req_pitch:.6g} m "
                    f"to {pitch:.6g} m to fit mouth_w_m={mouth:.6g} m inside fins"
                ),
            }
        else:
            mouth = 0.94 * pitch
            clamped_params["mouth_w_m"] = {
                "requested": req_mouth,
                "effective": mouth,
                "reason": (
                    f"clamped to 0.94 * pitch_m ({mouth:.6g} m) so adjacent array "
                    "elements do not overlap; increase pitch_m to widen mouth_w_m"
                ),
            }
    req_throat = float(throat_w_m) if throat_w_m is not None else min(0.024 * lam, 0.25 * mouth)
    throat = max(1e-4, min(req_throat, 0.45 * mouth))
    if abs(throat - req_throat) > max(1e-7, 1e-4 * abs(req_throat)):
        clamped_params["throat_w_m"] = {
            "requested": req_throat,
            "effective": throat,
            "reason": f"clamped to valid throat slot range [0.0001, {0.45 * mouth:.6g}] m",
        }
    blen = float(back_len_m) if back_len_m is not None else 0.32 * lam
    req_rate = float(exp_rate)
    rate = max(0.5, min(8.0, req_rate))
    if abs(rate - req_rate) > 1e-6:
        clamped_params["exp_rate"] = {
            "requested": req_rate,
            "effective": rate,
            "reason": "clamped to [0.5, 8.0]",
        }
    na = max(5, min(18, int(round(n_axial))))
    nf = max(1, min(4, int(round(n_fin))))

    # Axial stations along flare [0, flen]: dedicated throat bridge [0, feed_dx]
    # followed by uniform exponential flare steps out to flen.
    feed_dx = max(1.5 * throat, 0.10 * flen)
    x_flare = np.concatenate([[0.0], np.linspace(feed_dx, flen, na)])
    u_flare = x_flare / flen
    denom = math.exp(rate) - 1.0
    half_slot = 0.5 * throat + 0.5 * (mouth - throat) * (np.exp(rate * u_flare) - 1.0) / denom

    # Open slotline back-cavity behind throat (x in [-blen, 0]) closed by a
    # solid metallic rear rim (x in [-blen - rim_x, -blen]).
    half_blade = 0.5 * pitch
    half_cav = min(0.23 * pitch, half_blade - max(0.08 * pitch, 0.002))
    rim_x = max(0.25 * blen, 0.08 * pitch)
    x_cav = np.linspace(-blen, 0.0, 3)
    x_rim = -blen - rim_x
    extra_guard = 0.50 * pitch if n_el > 1 else 0.0

    k0 = 2.0 * math.pi / lam
    sin_az = math.sin(math.radians(float(steer_az_deg)))

    mb = _MeshBuilder(tol=1e-7)
    feed_specs_raw: list[tuple[tuple[int, int], complex]] = []
    yc_list = [(m - 0.5 * (n_el - 1)) * pitch for m in range(n_el)]

    for elem_idx, yc in enumerate(yc_list):
        y_bot = yc - half_blade - (extra_guard if elem_idx == 0 else 0.0)
        y_top = yc + half_blade + (extra_guard if elem_idx == n_el - 1 else 0.0)

        # 1. Exponentially tapered lower & upper metallic fins on x in [0, flen]
        lo_rows: list[list[int]] = []
        hi_rows: list[list[int]] = []
        for ix, x in enumerate(x_flare):
            hs = float(half_slot[ix])
            ys_lo = np.linspace(y_bot, yc - hs, nf + 1)
            ys_hi = np.linspace(yc + hs, y_top, nf + 1)
            lo_rows.append([mb.add_vertex(float(x), float(y), 0.0) for y in ys_lo])
            hi_rows.append([mb.add_vertex(float(x), float(y), 0.0) for y in ys_hi])
        for ix in range(len(x_flare) - 1):
            for jy in range(nf):
                mb.add_quad(
                    lo_rows[ix][jy],
                    lo_rows[ix + 1][jy],
                    lo_rows[ix + 1][jy + 1],
                    lo_rows[ix][jy + 1],
                )
                mb.add_quad(
                    hi_rows[ix][jy],
                    hi_rows[ix + 1][jy],
                    hi_rows[ix + 1][jy + 1],
                    hi_rows[ix][jy + 1],
                )

        # 2. Rear slotline cavity sidewalls (x in [-blen, 0]) opening to 2*half_cav
        c_lo: list[list[int]] = []
        c_hi: list[list[int]] = []
        for ci, x in enumerate(x_cav):
            if ci == len(x_cav) - 1:
                c_lo.append(lo_rows[0])
                c_hi.append(hi_rows[0])
            else:
                ys_lo = np.linspace(y_bot, yc - half_cav, nf + 1)
                ys_hi = np.linspace(yc + half_cav, y_top, nf + 1)
                c_lo.append([mb.add_vertex(float(x), float(y), 0.0) for y in ys_lo])
                c_hi.append([mb.add_vertex(float(x), float(y), 0.0) for y in ys_hi])
        for ci in range(len(x_cav) - 1):
            for jy in range(nf):
                mb.add_quad(
                    c_lo[ci][jy],
                    c_lo[ci + 1][jy],
                    c_lo[ci + 1][jy + 1],
                    c_lo[ci][jy + 1],
                )
                mb.add_quad(
                    c_hi[ci][jy],
                    c_hi[ci + 1][jy],
                    c_hi[ci + 1][jy + 1],
                    c_hi[ci][jy + 1],
                )

        # 3. Solid metallic rear rim closing the back of the cavity (x in [x_rim, -blen])
        y_rim_all = np.concatenate(
            [
                np.linspace(y_bot, yc - half_cav, nf + 1),
                np.linspace(yc + half_cav, y_top, nf + 1),
            ]
        )
        r_back = [mb.add_vertex(float(x_rim), float(y), 0.0) for y in y_rim_all]
        r_front = c_lo[0] + c_hi[0]
        for jy in range(len(y_rim_all) - 1):
            mb.add_quad(r_back[jy], r_front[jy], r_front[jy + 1], r_back[jy + 1])

        # 4. Metallic feed bridge across throat slot [0, feed_dx] — unshorted at x = 0!
        x0_f = float(x_flare[0])
        x1_f = float(x_flare[1])
        v_bl = lo_rows[0][-1]
        v_br = lo_rows[1][-1]
        v_tl = hi_rows[0][0]
        v_tr = hi_rows[1][0]
        v_ml = mb.add_vertex(x0_f, float(yc), 0.0)
        v_mr = mb.add_vertex(x1_f, float(yc), 0.0)
        mb.add_quad(v_bl, v_br, v_mr, v_ml)
        mb.add_quad(v_ml, v_mr, v_tr, v_tl)

        phase_rad = -k0 * yc * sin_az
        v_c = complex(math.cos(phase_rad), math.sin(phase_rad))
        feed_specs_raw.append(((v_ml, v_mr), v_c))

    verts, tris, edges = mb.finalize()
    emap = _edge_lookup(edges)
    feeds: list[tuple[int, complex]] = []
    port_groups: list[list[tuple[int, complex]]] = []
    y_axis = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    for (u, v), volt in feed_specs_raw:
        key = (u, v) if u < v else (v, u)
        ei = emap[key]
        f_pair = _orient_single_edge(verts, tris, edges, ei, y_axis, volt)
        feeds.append(f_pair)
        port_groups.append([f_pair])

    # Order the central active element first as the canonical embedded-port reference Zin
    c_idx = n_el // 2
    ordered_ports = [port_groups[c_idx]] + [
        g for idx, g in enumerate(port_groups) if idx != c_idx
    ]

    meta_out: dict[str, Any] = {
        "kind": "vivaldi_tsa",
        "n_elements": n_el,
        "pitch_m": pitch,
        "flare_len_m": flen,
        "mouth_w_m": mouth,
        "throat_w_m": throat,
        "back_len_m": blen,
        "exp_rate": rate,
        "steer_az_deg": float(steer_az_deg),
        "port_edge_groups": ordered_ports,
        "wavelength_m": lam,
    }
    if clamped_params:
        meta_out["clamped_params"] = clamped_params
    return verts, tris, edges, feeds, meta_out


# ---------------------------------------------------------------------------
# 2. E-Shaped Wideband Patch Antenna (Dual-Slot Coupled Resonance)
# ---------------------------------------------------------------------------


def build_patch_eshaped(
    freq_hz: float,
    *,
    patch_l_m: float | None = None,
    patch_w_m: float | None = None,
    height_m: float | None = None,
    ground_l_m: float | None = None,
    ground_w_m: float | None = None,
    slot_len_m: float | None = None,
    slot_w_m: float | None = None,
    slot_spacing_m: float | None = None,
    feed_offset_frac: float = 0.24,
    mesh_subdiv: int = 1,
) -> tuple[
    np.ndarray,
    np.ndarray,
    list[RwgEdge],
    list[tuple[int, complex]],
    dict[str, Any],
]:
    """Wideband E-shaped air-dielectric microstrip patch over finite 3D ground.

    Two symmetric longitudinal slots cut inward from the ``-X`` radiating edge
    produce a coupled dual-mode resonance (>18% fractional bandwidth vs ~3%
    for a plain rectangular patch). Fed via a vertical probe strip on the
    central arm sharing exact vertices with both plates.
    """
    lam = C0 / float(freq_hz)
    pl = float(patch_l_m) if patch_l_m is not None else 0.397 * lam
    pw = float(patch_w_m) if patch_w_m is not None else 0.561 * lam
    h = float(height_m) if height_m is not None else 0.081 * lam
    gl = float(ground_l_m) if ground_l_m is not None else max(1.6 * pl, 1.16 * lam)
    gw = float(ground_w_m) if ground_w_m is not None else max(1.6 * pw, 1.16 * lam)
    sl = float(slot_len_m) if slot_len_m is not None else 0.683 * pl
    sl = max(0.15 * pl, min(0.85 * pl, sl))
    sw = float(slot_w_m) if slot_w_m is not None else 0.069 * pw
    sw = max(0.02 * pw, min(0.18 * pw, sw))
    ss = float(slot_spacing_m) if slot_spacing_m is not None else 0.310 * pw
    # Keep slots cleanly inside patch and clear of central probe strip
    probe_w = min(0.032 * lam, 0.14 * pw)
    s_in = max(0.5 * probe_w + 0.02 * pw, 0.5 * ss - 0.5 * sw)
    s_out = min(0.5 * pw - 0.04 * pw, s_in + sw)
    if s_out <= s_in + 1e-5:
        s_out = min(0.5 * pw - 0.02 * pw, s_in + 0.04 * pw)

    x_slot_end = -0.5 * pl + sl
    # Feed point sits on central arm between slot open end and patch center
    x_feed = -max(0.04, min(0.42, float(feed_offset_frac))) * pl
    if abs(x_feed - x_slot_end) < 0.05 * pl:
        x_feed = max(-0.42 * pl, x_slot_end - 0.08 * pl)

    nsub = max(1, min(4, int(round(mesh_subdiv))))
    max_dx = pl / (6.0 * nsub)
    max_dy = pw / (8.0 * nsub)
    x_patch = _refine_breaks([-0.5 * pl, x_feed, x_slot_end, 0.5 * pl], max_dx)
    y_patch = _refine_breaks(
        [
            -0.5 * pw,
            -s_out,
            -s_in,
            -0.5 * probe_w,
            0.5 * probe_w,
            s_in,
            s_out,
            0.5 * pw,
        ],
        max_dy,
        keep_unsplit=((-0.5 * probe_w, 0.5 * probe_w),),
    )

    # Extend ground plate by 2 smooth rings around patch
    x_gnd = np.concatenate([
        np.linspace(-0.5 * gl, -0.5 * pl, 3)[:-1],
        x_patch,
        np.linspace(0.5 * pl, 0.5 * gl, 3)[1:],
    ])
    y_gnd = np.concatenate([
        np.linspace(-0.5 * gw, -0.5 * pw, 3)[:-1],
        y_patch,
        np.linspace(0.5 * pw, 0.5 * gw, 3)[1:],
    ])

    mb = _MeshBuilder(tol=1e-7)

    # 1. E-shaped patch at z = h (omit quads falling inside the two slots)
    p_grid: list[list[int]] = []
    for y in y_patch:
        p_grid.append([mb.add_vertex(float(x), float(y), h) for x in x_patch])
    for j in range(len(y_patch) - 1):
        yc = 0.5 * (float(y_patch[j]) + float(y_patch[j + 1]))
        in_slot_y = s_in < abs(yc) < s_out
        for i in range(len(x_patch) - 1):
            xc = 0.5 * (float(x_patch[i]) + float(x_patch[i + 1]))
            if in_slot_y and xc < x_slot_end:
                continue  # longitudinal slot cut from -X radiating edge
            mb.add_quad(
                p_grid[j][i],
                p_grid[j][i + 1],
                p_grid[j + 1][i + 1],
                p_grid[j + 1][i],
            )

    # 2. Finite ground plane at z = 0
    g_grid = mb.add_grid(x_gnd, y_gnd, 0.0)

    # 3. Vertical coaxial probe strip joining ground (z=0) to central arm (z=h)
    fx_p = int(np.argmin(np.abs(x_patch - x_feed)))
    fy_lo_p = int(np.argmin(np.abs(y_patch - (-0.5 * probe_w))))
    fy_hi_p = int(np.argmin(np.abs(y_patch - (0.5 * probe_w))))
    fx_g = int(np.argmin(np.abs(x_gnd - float(x_patch[fx_p]))))
    fy_lo_g = int(np.argmin(np.abs(y_gnd - float(y_patch[fy_lo_p]))))
    fy_hi_g = int(np.argmin(np.abs(y_gnd - float(y_patch[fy_hi_p]))))
    m_lo, m_hi = mb.add_vertical_probe(
        g_grid[fy_lo_g][fx_g],
        g_grid[fy_hi_g][fx_g],
        p_grid[fy_lo_p][fx_p],
        p_grid[fy_hi_p][fx_p],
    )

    verts, tris, edges = mb.finalize()
    emap = _edge_lookup(edges)
    ek = (m_lo, m_hi) if m_lo < m_hi else (m_hi, m_lo)
    ei = emap[ek]
    feeds = [
        _orient_single_edge(
            verts, tris, edges, ei, np.array([0.0, 0.0, 1.0]), 1.0 + 0.0j
        )
    ]
    return verts, tris, edges, feeds, {
        "kind": "patch_eshaped",
        "patch_l_m": pl,
        "patch_w_m": pw,
        "height_m": h,
        "ground_l_m": gl,
        "ground_w_m": gw,
        "slot_len_m": sl,
        "slot_w_m": sw,
        "slot_spacing_m": ss,
        "feed_x_m": float(x_patch[fx_p]),
        "port_edge_groups": [list(feeds)],
        "wavelength_m": lam,
    }


# ---------------------------------------------------------------------------
# 3. Single-Feed Truncated-Corner Circularly Polarized Patch (RHCP / LHCP)
# ---------------------------------------------------------------------------


def _add_truncated_patch_on_builder(
    mb: _MeshBuilder,
    *,
    cx: float,
    cy: float,
    size_m: float,
    chamfer_m: float,
    height_m: float,
    feed_offset_frac: float,
    probe_w: float,
    pol_sense: int,
    rot_90_steps: int,
    n_interior: int,
) -> tuple[tuple[int, int], tuple[float, float, float, float]]:
    """Build one exact corner-truncated square patch rotated by ``90*rot_90_steps``
    deg around ``(cx, cy)``, returning ``((p_lo, p_hi), (x_lo, y_lo, x_hi, y_hi))``
    for the patch-side probe attachment vertices and their ground XY footprints.
    """
    half = 0.5 * size_m
    ch = max(0.02 * size_m, min(0.35 * size_m, chamfer_m))
    xf = -max(0.06, min(0.42, feed_offset_frac)) * size_m
    # Keep xf safely inside [-half + ch, +half - ch]
    xf = max(-half + ch + 0.02 * size_m, min(half - ch - 0.02 * size_m, xf))
    max_step = max((size_m - 2.0 * ch) / max(n_interior, 2), 1e-5)

    # Local coordinates (before rotation): chamfer at two opposite corners;
    # feed along local -X centerline (y in [-pw/2, +pw/2]).
    xs_loc = _refine_breaks([-half, -half + ch, xf, half - ch, half], max_step)
    ys_loc = _refine_breaks(
        [-half, -half + ch, -0.5 * probe_w, 0.5 * probe_w, half - ch, half],
        max_step,
        keep_unsplit=((-0.5 * probe_w, 0.5 * probe_w),),
    )

    step = int(rot_90_steps) % 4
    cos_r = (1.0, 0.0, -1.0, 0.0)[step]
    sin_r = (0.0, 1.0, 0.0, -1.0)[step]

    def _to_world(xl: float, yl: float) -> tuple[float, float]:
        return (
            cx + xl * cos_r - yl * sin_r,
            cy + xl * sin_r + yl * cos_r,
        )

    # Local grid vertices (we only emit vertices referenced by triangles)
    nx = len(xs_loc) - 1
    ny = len(ys_loc) - 1
    vid: list[list[int | None]] = [[None] * (nx + 1) for _ in range(ny + 1)]

    def _v(i: int, j: int) -> int:
        cur = vid[j][i]
        if cur is None:
            wx, wy = _to_world(float(xs_loc[i]), float(ys_loc[j]))
            cur = mb.add_vertex(wx, wy, height_m)
            vid[j][i] = cur
        return cur

    # Which diagonal corners are truncated?
    # For probe at local (-xf, 0), truncating (-X, +Y) and (+X, -Y) corners
    # splits TM10/TM01 into quadrature with Ey lagging Ex by +90° (or -90°);
    # pol_sense = +1 -> IEEE RHCP, -1 -> LHCP.
    rhcp_diag = pol_sense >= 0

    for j in range(ny):
        y0, y1 = float(ys_loc[j]), float(ys_loc[j + 1])
        yc = 0.5 * (y0 + y1)
        for i in range(nx):
            x0, x1 = float(xs_loc[i]), float(xs_loc[i + 1])
            xc = 0.5 * (x0 + x1)
            # Check if this cell lies inside one of the two truncated corner squares
            in_bl = (xc < -half + ch) and (yc < -half + ch)
            in_tr = (xc > half - ch) and (yc > half - ch)
            in_tl = (xc < -half + ch) and (yc > half - ch)
            in_br = (xc > half - ch) and (yc < -half + ch)

            if rhcp_diag and in_tl:
                # Truncate top-left corner (-half, +half) along y - x = 2*half - ch
                s = (yc - xc) - (2.0 * half - ch)
                if s > 1e-9:
                    continue
                if abs(s) <= 1e-9:
                    mb.add_tri(_v(i, j), _v(i + 1, j), _v(i + 1, j + 1))
                    continue
            if rhcp_diag and in_br:
                # Truncate bottom-right corner (+half, -half) along x - y = 2*half - ch
                s = (xc - yc) - (2.0 * half - ch)
                if s > 1e-9:
                    continue
                if abs(s) <= 1e-9:
                    mb.add_tri(_v(i, j), _v(i + 1, j + 1), _v(i, j + 1))
                    continue
            if (not rhcp_diag) and in_bl:
                # Truncate bottom-left corner (-half, -half) along -x - y = 2*half - ch
                s = (-xc - yc) - (2.0 * half - ch)
                if s > 1e-9:
                    continue
                if abs(s) <= 1e-9:
                    mb.add_tri(_v(i + 1, j), _v(i + 1, j + 1), _v(i, j + 1))
                    continue
            if (not rhcp_diag) and in_tr:
                # Truncate top-right corner (+half, +half) along x + y = 2*half - ch
                s = (xc + yc) - (2.0 * half - ch)
                if s > 1e-9:
                    continue
                if abs(s) <= 1e-9:
                    mb.add_tri(_v(i, j), _v(i + 1, j), _v(i, j + 1))
                    continue

            # Regular square cell: keep symmetric diagonal split
            if (xc < 0.0) == (yc < 0.0):
                mb.add_tri(_v(i, j), _v(i + 1, j), _v(i + 1, j + 1))
                mb.add_tri(_v(i, j), _v(i + 1, j + 1), _v(i, j + 1))
            else:
                mb.add_tri(_v(i, j), _v(i + 1, j), _v(i, j + 1))
                mb.add_tri(_v(i + 1, j), _v(i + 1, j + 1), _v(i, j + 1))

    fi = int(np.argmin(np.abs(xs_loc - xf)))
    fj_lo = int(np.argmin(np.abs(ys_loc - (-0.5 * probe_w))))
    fj_hi = int(np.argmin(np.abs(ys_loc - (0.5 * probe_w))))
    p_lo = _v(fi, fj_lo)
    p_hi = _v(fi, fj_hi)
    x_lo, y_lo = _to_world(float(xs_loc[fi]), float(ys_loc[fj_lo]))
    x_hi, y_hi = _to_world(float(xs_loc[fi]), float(ys_loc[fj_hi]))
    return (p_lo, p_hi), (x_lo, y_lo, x_hi, y_hi)


def build_patch_truncated_cp(
    freq_hz: float,
    *,
    patch_size_m: float | None = None,
    chamfer_m: float | None = None,
    height_m: float | None = None,
    ground_size_m: float | None = None,
    feed_offset_frac: float = 0.24,
    pol_sense: int = 1,
    n_patch: int = 5,
) -> tuple[
    np.ndarray,
    np.ndarray,
    list[RwgEdge],
    list[tuple[int, complex]],
    dict[str, Any],
]:
    """Single-feed truncated-corner square microstrip patch for RHCP/LHCP."""
    lam = C0 / float(freq_hz)
    ps = float(patch_size_m) if patch_size_m is not None else 0.455 * lam
    ch = float(chamfer_m) if chamfer_m is not None else 0.067 * lam
    h = float(height_m) if height_m is not None else 0.029 * lam
    gs = float(ground_size_m) if ground_size_m is not None else max(1.6 * ps, 0.794 * lam)
    pol = 1 if int(round(pol_sense)) >= 0 else -1
    np_int = max(3, min(10, int(round(n_patch))))
    probe_w = min(0.055 * lam, 0.14 * ps)

    mb = _MeshBuilder(tol=1e-7)
    (p_lo, p_hi), (x_lo, y_lo, x_hi, y_hi) = _add_truncated_patch_on_builder(
        mb,
        cx=0.0,
        cy=0.0,
        size_m=ps,
        chamfer_m=ch,
        height_m=h,
        feed_offset_frac=feed_offset_frac,
        probe_w=probe_w,
        pol_sense=pol,
        rot_90_steps=0,
        n_interior=np_int,
    )

    # Watertight finite ground plane sharing exact probe-foot coordinates
    half_g = 0.5 * gs
    g_step = max(gs / 8.0, 0.10 * lam)
    xg_keep = ((min(x_lo, x_hi), max(x_lo, x_hi)),) if abs(x_hi - x_lo) > 1e-9 else ()
    yg_keep = ((min(y_lo, y_hi), max(y_lo, y_hi)),) if abs(y_hi - y_lo) > 1e-9 else ()
    xg = _refine_breaks(
        [-half_g, -0.5 * ps, x_lo, x_hi, 0.5 * ps, half_g],
        g_step,
        keep_unsplit=xg_keep,
    )
    yg = _refine_breaks(
        [-half_g, -0.5 * ps, y_lo, y_hi, 0.5 * ps, half_g],
        g_step,
        keep_unsplit=yg_keep,
    )
    g_grid = mb.add_grid(xg, yg, 0.0)

    gx_lo = int(np.argmin(np.abs(xg - x_lo)))
    gy_lo = int(np.argmin(np.abs(yg - y_lo)))
    gx_hi = int(np.argmin(np.abs(xg - x_hi)))
    gy_hi = int(np.argmin(np.abs(yg - y_hi)))
    m_lo, m_hi = mb.add_vertical_probe(
        g_grid[gy_lo][gx_lo],
        g_grid[gy_hi][gx_hi],
        p_lo,
        p_hi,
    )

    verts, tris, edges = mb.finalize()
    emap = _edge_lookup(edges)
    ek = (m_lo, m_hi) if m_lo < m_hi else (m_hi, m_lo)
    ei = emap[ek]
    feeds = [
        _orient_single_edge(
            verts, tris, edges, ei, np.array([0.0, 0.0, 1.0]), 1.0 + 0.0j
        )
    ]
    return verts, tris, edges, feeds, {
        "kind": "patch_truncated_cp",
        "patch_size_m": ps,
        "chamfer_m": ch,
        "height_m": h,
        "ground_size_m": gs,
        "pol_sense": pol,
        "port_edge_groups": [list(feeds)],
        "wavelength_m": lam,
    }


# ---------------------------------------------------------------------------
# 4. 2×2 Sequential-Rotation CP Patch Array (0°/90°/180°/270°)
# ---------------------------------------------------------------------------


def build_patch_seq_rot_array(
    freq_hz: float,
    *,
    pitch_m: float | None = None,
    patch_size_m: float | None = None,
    chamfer_m: float | None = None,
    height_m: float | None = None,
    ground_size_m: float | None = None,
    feed_offset_frac: float = 0.35,
    pol_sense: int = 1,
    mesh_subdiv: int = 3,
) -> tuple[
    np.ndarray,
    np.ndarray,
    list[RwgEdge],
    list[tuple[int, complex]],
    dict[str, Any],
]:
    """2×2 sequential-rotation corner-truncated CP patch subarray over finite ground.

    Elements are physically rotated by ``0°, 90°, 180°, 270°`` and excited with
    matching sequential quadrature phases so co-polarized CP waves add in phase
    at boresight while higher-order cross-polarized modes cancel broadband.
    """
    lam = C0 / float(freq_hz)
    pitch = float(pitch_m) if pitch_m is not None else 0.658 * lam
    ps = float(patch_size_m) if patch_size_m is not None else 0.460 * lam
    ps = min(ps, 0.90 * pitch)
    ch = float(chamfer_m) if chamfer_m is not None else 0.068 * lam
    h = float(height_m) if height_m is not None else 0.0426 * lam
    gs = (
        float(ground_size_m)
        if ground_size_m is not None
        else max(pitch + ps + 0.30 * lam, 1.84 * lam)
    )
    pol = 1 if int(round(pol_sense)) >= 0 else -1
    nsub = max(2, min(5, int(round(mesh_subdiv))))
    probe_w = min(0.032 * lam, 0.12 * ps)

    mb = _MeshBuilder(tol=1e-7)
    half_p = 0.5 * pitch
    # Counter-clockwise element order around the 2×2 square:
    # (0,0) -> 0°, (1,0) -> 90°, (1,1) -> 180°, (0,1) -> 270°
    elem_layout = (
        (-half_p, -half_p, 0),
        (+half_p, -half_p, 1),
        (+half_p, +half_p, 2),
        (-half_p, +half_p, 3),
    )

    patch_probes: list[tuple[tuple[int, int], tuple[float, float, float, float], complex]] = []
    xg_breaks: list[float] = [-0.5 * gs, 0.5 * gs]
    yg_breaks: list[float] = [-0.5 * gs, 0.5 * gs]
    xg_keep_list: list[tuple[float, float]] = []
    yg_keep_list: list[tuple[float, float]] = []

    for cx, cy, rot_step in elem_layout:
        p_pair, (x_lo, y_lo, x_hi, y_hi) = _add_truncated_patch_on_builder(
            mb,
            cx=cx,
            cy=cy,
            size_m=ps,
            chamfer_m=ch,
            height_m=h,
            feed_offset_frac=feed_offset_frac,
            probe_w=probe_w,
            pol_sense=pol,
            rot_90_steps=rot_step,
            n_interior=nsub,
        )
        # Rotating a radiator +90° CCW in XY advances RHCP (E_theta + j*E_phi)
        # by -90° (or +90°); exciting at -pol*90°*rot_step aligns co-pol in phase
        # and cancels cross-pol by 180° across opposite pairs!
        ph_deg = -pol * 90.0 * rot_step
        ph_rad = math.radians(ph_deg)
        volt = complex(math.cos(ph_rad), math.sin(ph_rad))
        patch_probes.append((p_pair, (x_lo, y_lo, x_hi, y_hi), volt))
        xg_breaks.extend([cx - 0.5 * ps, x_lo, x_hi, cx + 0.5 * ps])
        yg_breaks.extend([cy - 0.5 * ps, y_lo, y_hi, cy + 0.5 * ps])
        if abs(x_hi - x_lo) > 1e-9:
            xg_keep_list.append((min(x_lo, x_hi), max(x_lo, x_hi)))
        if abs(y_hi - y_lo) > 1e-9:
            yg_keep_list.append((min(y_lo, y_hi), max(y_lo, y_hi)))

    g_step = max(gs / 10.0, 0.16 * lam)
    xg = _refine_breaks(xg_breaks, g_step, keep_unsplit=tuple(xg_keep_list))
    yg = _refine_breaks(yg_breaks, g_step, keep_unsplit=tuple(yg_keep_list))
    g_grid = mb.add_grid(xg, yg, 0.0)

    feed_specs_raw: list[tuple[tuple[int, int], complex]] = []
    for (p_lo, p_hi), (x_lo, y_lo, x_hi, y_hi), volt in patch_probes:
        gx_lo = int(np.argmin(np.abs(xg - x_lo)))
        gy_lo = int(np.argmin(np.abs(yg - y_lo)))
        gx_hi = int(np.argmin(np.abs(xg - x_hi)))
        gy_hi = int(np.argmin(np.abs(yg - y_hi)))
        m_lo, m_hi = mb.add_vertical_probe(
            g_grid[gy_lo][gx_lo],
            g_grid[gy_hi][gx_hi],
            p_lo,
            p_hi,
        )
        feed_specs_raw.append(((m_lo, m_hi), volt))

    verts, tris, edges = mb.finalize()
    emap = _edge_lookup(edges)
    feeds: list[tuple[int, complex]] = []
    port_groups: list[list[tuple[int, complex]]] = []
    z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    for (u, v), volt in feed_specs_raw:
        ek = (u, v) if u < v else (v, u)
        ei = emap[ek]
        f_pair = _orient_single_edge(verts, tris, edges, ei, z_axis, volt)
        feeds.append(f_pair)
        port_groups.append([f_pair])

    return verts, tris, edges, feeds, {
        "kind": "patch_seq_rot_array",
        "pitch_m": pitch,
        "patch_size_m": ps,
        "chamfer_m": ch,
        "height_m": h,
        "ground_size_m": gs,
        "pol_sense": pol,
        "port_edge_groups": port_groups,
        "wavelength_m": lam,
    }


# ---------------------------------------------------------------------------
# 5. 77 GHz Automotive Radar Series-Fed Width-Tapered Patch Array (1×N)
# ---------------------------------------------------------------------------


def build_radar_series_patch(
    freq_hz: float,
    *,
    n_elements: int = 8,
    patch_l_m: float | None = None,
    max_patch_w_m: float | None = None,
    pitch_m: float | None = None,
    line_w_m: float | None = None,
    height_m: float | None = None,
    ground_w_m: float | None = None,
    taper_sll_db: float = 32.0,
    mesh_subdiv: int = 1,
) -> tuple[
    np.ndarray,
    np.ndarray,
    list[RwgEdge],
    list[tuple[int, complex]],
    dict[str, Any],
]:
    """Amplitude-tapered 1×N series-fed microstrip patch comb over finite ground.

    Elements spaced by ``pitch_m ≈ λ_g`` along ``X`` are width-tapered using
    Taylor weights (``taper_sll_db``) and interconnected by narrow high-Z
    microstrip strips so all patches radiate in phase at broadside (``+Z``)
    with a narrow elevation fan-beam and suppressed first sidelobes.
    """
    lam = C0 / float(freq_hz)
    n_el = max(3, min(12, int(round(n_elements))))
    pl = float(patch_l_m) if patch_l_m is not None else 0.450 * lam
    w_max = float(max_patch_w_m) if max_patch_w_m is not None else 0.591 * lam
    pitch = float(pitch_m) if pitch_m is not None else 0.835 * lam
    pitch = max(pitch, pl + 0.12 * lam)
    lw = float(line_w_m) if line_w_m is not None else min(0.057 * lam, 0.22 * w_max)
    h = float(height_m) if height_m is not None else 0.0334 * lam
    gw = float(ground_w_m) if ground_w_m is not None else max(1.67 * lam, 2.2 * w_max)
    sll = max(13.5, min(40.0, float(taper_sll_db)))
    nsub = max(1, min(3, int(round(mesh_subdiv))))

    weights = _taylor_weights(n_el, sll_db=sll, n_bar=4)
    # Map amplitude weights to physical patch widths (radiating conductance G ∝ W)
    # keeping minimum patch width comfortably above the series feed line width.
    w_min = max(lw * 1.85, 0.24 * w_max)
    patch_ws = [max(w_min, float(w_max * wt)) for wt in weights]

    x_centers = [(m - 0.5 * (n_el - 1)) * pitch for m in range(n_el)]
    x_feed = x_centers[0] - 0.5 * pl
    x_g_lo = x_feed - 0.35 * lam
    x_g_hi = x_centers[-1] + 0.5 * pl + 0.35 * lam

    mb = _MeshBuilder(tol=1e-7)

    # 1. Build series-fed patch comb at z = h (end-fed directly at leading edge
    #    of Patch 1 to avoid parasitic stub radiation and achieve clean ~50 Ω match)
    hlw = 0.5 * lw
    ys_line = np.array([-hlw, hlw], dtype=np.float64)
    p_lo = -1
    p_hi = -1

    for m, (xc, pw) in enumerate(zip(x_centers, patch_ws, strict=True)):
        hpw = 0.5 * pw
        xp = np.linspace(xc - 0.5 * pl, xc + 0.5 * pl, 3 * nsub + 1)
        if nsub == 1:
            yp = np.array([-hpw, -hlw, hlw, hpw], dtype=np.float64)
            i_lo, i_hi = 1, 2
        else:
            side_n = nsub + 1
            y_neg = np.linspace(-hpw, -hlw, side_n)[:-1]
            y_pos = np.linspace(hlw, hpw, side_n)[1:]
            yp = np.concatenate([y_neg, np.array([-hlw, hlw]), y_pos])
            i_lo, i_hi = len(y_neg), len(y_neg) + 1
        pg = mb.add_grid(xp, yp, h)
        if m == 0:
            p_lo = pg[i_lo][0]
            p_hi = pg[i_hi][0]
        if m < n_el - 1:
            x_a = xc + 0.5 * pl
            x_b = x_centers[m + 1] - 0.5 * pl
            xl = np.linspace(x_a, x_b, 3 * nsub + 1)
            mb.add_grid(xl, ys_line, h)

    # 2. Continuous finite metallic ground plane at z = 0 (shares exact feed XY)
    xg_breaks = [x_g_lo, x_feed]
    for xc in x_centers:
        xg_breaks.extend([xc - 0.5 * pl, xc + 0.5 * pl])
    xg_breaks.append(x_g_hi)
    xg = _refine_breaks(xg_breaks, max(0.32 * lam, 0.7 * pl) / nsub)
    if nsub == 1:
        yg = np.array([-0.5 * gw, -0.25 * gw, -hlw, hlw, 0.25 * gw, 0.5 * gw], dtype=np.float64)
    else:
        y_g_neg = np.linspace(-0.5 * gw, -hlw, 2 * nsub + 1)[:-1]
        y_g_pos = np.linspace(hlw, 0.5 * gw, 2 * nsub + 1)[1:]
        yg = np.concatenate([y_g_neg, np.array([-hlw, hlw]), y_g_pos])
    g_grid = mb.add_grid(xg, yg, 0.0)

    gx_f = int(np.argmin(np.abs(xg - x_feed)))
    gy_lo = int(np.argmin(np.abs(yg - (-hlw))))
    gy_hi = int(np.argmin(np.abs(yg - hlw)))
    m_lo, m_hi = mb.add_vertical_probe(
        g_grid[gy_lo][gx_f],
        g_grid[gy_hi][gx_f],
        p_lo,
        p_hi,
    )

    verts, tris, edges = mb.finalize()
    emap = _edge_lookup(edges)
    ek = (m_lo, m_hi) if m_lo < m_hi else (m_hi, m_lo)
    ei = emap[ek]
    feeds = [
        _orient_single_edge(
            verts, tris, edges, ei, np.array([0.0, 0.0, 1.0]), 1.0 + 0.0j
        )
    ]
    return verts, tris, edges, feeds, {
        "kind": "radar_series_patch",
        "n_elements": n_el,
        "patch_l_m": pl,
        "max_patch_w_m": w_max,
        "pitch_m": pitch,
        "line_w_m": lw,
        "height_m": h,
        "ground_w_m": gw,
        "taper_sll_db": sll,
        "port_edge_groups": [list(feeds)],
        "wavelength_m": lam,
    }


# ---------------------------------------------------------------------------
# 6. Corporate-Fed Microstrip Patch Array & Planar Corporate Power Divider
# ---------------------------------------------------------------------------


def _build_conformal_microstrip_mesh(
    rects: list[tuple[float, float, float, float]],
    port_specs: list[tuple[float, float, float, complex]],
    *,
    height_m: float,
    ground_pad_m: float,
    max_step_top_m: float,
    max_step_gnd_m: float,
    single_port_group: bool = False,
) -> tuple[
    np.ndarray,
    np.ndarray,
    list[RwgEdge],
    list[tuple[int, complex]],
    list[list[tuple[int, complex]]],
]:
    """Build a watertight conformal microstrip trace + finite-ground RWG mesh.

    ``rects`` are ``(x0, x1, y0, y1)`` copper regions at ``z = height_m``.
    ``port_specs`` are ``(px0, px1, py, voltage_complex)`` vertical probe ribbons
    connecting ``z = 0`` to ``z = height_m``. Every station is unified onto a
    shared grid so all T-junctions, transformers, and patches are strictly
    conformal with zero T-junction cracks.
    """
    mb = _MeshBuilder(tol=1e-7)

    xs_raw: list[float] = []
    ys_raw: list[float] = []
    for x0, x1, y0, y1 in rects:
        xs_raw.extend([float(x0), float(x1)])
        ys_raw.extend([float(y0), float(y1)])
    for px0, px1, py, _v in port_specs:
        xs_raw.extend([float(px0), float(px1)])
        ys_raw.append(float(py))

    xs = _refine_breaks(xs_raw, max_step_top_m)
    ys = _refine_breaks(ys_raw, max_step_top_m)

    top_v: dict[tuple[int, int], int] = {}

    def _get_top(ix: int, iy: int) -> int:
        k = (ix, iy)
        vid = top_v.get(k)
        if vid is None:
            vid = mb.add_vertex(float(xs[ix]), float(ys[iy]), float(height_m))
            top_v[k] = vid
        return vid

    for ix in range(len(xs) - 1):
        mx = 0.5 * (float(xs[ix]) + float(xs[ix + 1]))
        for iy in range(len(ys) - 1):
            my = 0.5 * (float(ys[iy]) + float(ys[iy + 1]))
            if any(
                r[0] - 1e-9 <= mx <= r[1] + 1e-9
                and r[2] - 1e-9 <= my <= r[3] + 1e-9
                for r in rects
            ):
                mb.add_quad(
                    _get_top(ix, iy),
                    _get_top(ix + 1, iy),
                    _get_top(ix + 1, iy + 1),
                    _get_top(ix, iy + 1),
                )

    # Resolve each port to an exact single adjacent station interval [ix_a, ix_a+1]
    # on the top copper sheet so the ground grid shares identical probe endpoints.
    resolved_ports: list[tuple[int, int, int, float, float, float, complex]] = []
    xg_raw: list[float] = [float(xs[0]) - ground_pad_m, float(xs[-1]) + ground_pad_m]
    yg_raw: list[float] = [float(ys[0]) - ground_pad_m, float(ys[-1]) + ground_pad_m]
    for px0, px1, py, volt in port_specs:
        ix0 = int(np.argmin(np.abs(xs - px0)))
        ix1 = int(np.argmin(np.abs(xs - px1)))
        iy0 = int(np.argmin(np.abs(ys - py)))
        if ix1 <= ix0:
            ix1 = min(len(xs) - 1, ix0 + 1)
        # If the strip spans multiple top cells, pick the central cell that exists
        mid_a = (ix0 + ix1) // 2
        if mid_a >= ix1:
            mid_a = ix0
        if (mid_a, iy0) not in top_v or (mid_a + 1, iy0) not in top_v:
            for cand in range(ix0, ix1):
                if (cand, iy0) in top_v and (cand + 1, iy0) in top_v:
                    mid_a = cand
                    break
        xa = float(xs[mid_a])
        xb = float(xs[mid_a + 1])
        yp = float(ys[iy0])
        xg_raw.extend([xa, xb])
        yg_raw.append(yp)
        resolved_ports.append((mid_a, mid_a + 1, iy0, xa, xb, yp, complex(volt)))

    xg = _refine_breaks(xg_raw, max_step_gnd_m)
    yg = _refine_breaks(yg_raw, max_step_gnd_m)
    g_grid = mb.add_grid(xg, yg, 0.0)

    raw_ports: list[tuple[tuple[int, int], complex]] = []
    for ix_a, ix_b, iy0, xa, xb, yp, volt in resolved_ports:
        gix0 = int(np.argmin(np.abs(xg - xa)))
        gix1 = int(np.argmin(np.abs(xg - xb)))
        giy0 = int(np.argmin(np.abs(yg - yp)))
        # Add vertical probe across [gix0, gix1] (single cell since xa, xb are adjacent)
        if gix1 == gix0 + 1:
            m_lo, m_hi = mb.add_vertical_probe(
                g_grid[giy0][gix0],
                g_grid[giy0][gix1],
                top_v[(ix_a, iy0)],
                top_v[(ix_b, iy0)],
            )
        else:
            m_lo, m_hi = mb.add_vertical_probe(
                g_grid[giy0][gix0],
                g_grid[giy0][gix0 + 1],
                top_v[(ix_a, iy0)],
                top_v[(ix_b, iy0)],
            )
        raw_ports.append(((m_lo, m_hi), volt))

    verts, tris, edges = mb.finalize()
    emap = _edge_lookup(edges)
    z_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    feeds: list[tuple[int, complex]] = []
    for (ml, mh), volt in raw_ports:
        ek = (ml, mh) if ml < mh else (mh, ml)
        feeds.append(_orient_single_edge(verts, tris, edges, emap[ek], z_up, volt))

    port_groups = [list(feeds)] if single_port_group else [[f] for f in feeds]
    return verts, tris, edges, feeds, port_groups


def build_patch_corp_array(
    freq_hz: float,
    *,
    layout: int = 1,
    patch_l_m: float | None = None,
    patch_w_m: float | None = None,
    pitch_x_m: float | None = None,
    pitch_y_m: float | None = None,
    qwt_len_m: float | None = None,
    line_w_m: float | None = None,
    qwt_w_m: float | None = None,
    height_m: float | None = None,
    ground_pad_m: float | None = None,
    mesh_subdiv: int = 1,
) -> tuple[
    np.ndarray,
    np.ndarray,
    list[RwgEdge],
    list[tuple[int, complex]],
    dict[str, Any],
]:
    """Single-port corporate-fed microstrip patch array (1×2, 1×4, or 2×2).

    ``layout`` selects the physical corporate feed network topology:
    ``0 = 1×2 Corporate Pair``, ``1 = 1×4 Binary Corporate Tree`` (exact equal
    path length to all 4 elements), ``2 = 2×2 Planar Corporate Array``.
    """
    lam = C0 / float(freq_hz)
    lay = max(0, min(2, int(round(layout))))
    pl = float(patch_l_m) if patch_l_m is not None else 0.468 * lam
    pw = float(patch_w_m) if patch_w_m is not None else 0.500 * lam
    h = float(height_m) if height_m is not None else 0.0271 * lam
    w50 = float(line_w_m) if line_w_m is not None else 0.1316 * lam
    w_qwt = float(qwt_w_m) if qwt_w_m is not None else 0.0387 * lam
    w70 = max(w_qwt * 1.15, min(w50 * 0.85, 0.56 * w50))
    w_qwt = min(w_qwt, w70 * 0.85)
    q_len = float(qwt_len_m) if qwt_len_m is not None else 0.240 * lam
    q_len = max(q_len, w70 * 1.6)
    px = max(
        float(pitch_x_m) if pitch_x_m is not None else 0.720 * lam,
        pw + max(0.08 * lam, w70 * 1.4),
    )
    py = max(
        float(pitch_y_m) if pitch_y_m is not None else 0.900 * lam,
        pl + q_len + max(0.08 * lam, w70 * 1.4),
    )
    gpad = float(ground_pad_m) if ground_pad_m is not None else 0.250 * lam
    stub_in = 0.140 * lam

    rects: list[tuple[float, float, float, float]] = []
    if lay == 0:
        # 1x2 single-stage corporate pair
        dx = 0.5 * px
        rects.append((-0.5 * w50, 0.5 * w50, -stub_in, 0.5 * w70))
        rects.append((-dx - 0.5 * w70, dx + 0.5 * w70, -0.5 * w70, 0.5 * w70))
        for cx in (-dx, dx):
            rects.append((cx - 0.5 * w_qwt, cx + 0.5 * w_qwt, 0.5 * w70, q_len))
            rects.append((cx - 0.5 * pw, cx + 0.5 * pw, q_len, q_len + pl))
        n_elements = 2
        layout_label = "1x2"
    elif lay == 1:
        # 1x4 equal-path binary H-tree corporate array
        dx1 = px
        dy1 = max(0.140 * lam, w70 * 2.0)
        dx2 = 0.5 * px
        y1 = dy1
        y_pbot = y1 + q_len
        rects.append((-0.5 * w50, 0.5 * w50, -stub_in, 0.5 * w70))
        rects.append((-dx1 - 0.5 * w70, dx1 + 0.5 * w70, -0.5 * w70, 0.5 * w70))
        for sx in (-dx1, dx1):
            rects.append((sx - 0.5 * w50, sx + 0.5 * w50, 0.5 * w70, y1 + 0.5 * w70))
            rects.append(
                (sx - dx2 - 0.5 * w70, sx + dx2 + 0.5 * w70, y1 - 0.5 * w70, y1 + 0.5 * w70)
            )
            for cx in (sx - dx2, sx + dx2):
                rects.append((cx - 0.5 * w_qwt, cx + 0.5 * w_qwt, y1 + 0.5 * w70, y_pbot))
                rects.append((cx - 0.5 * pw, cx + 0.5 * pw, y_pbot, y_pbot + pl))
        n_elements = 4
        layout_label = "1x4"
    else:
        # 2x2 planar corporate-fed patch array (two 1x2 corporate rows fed in phase)
        dx = 0.5 * px
        rects.append((-0.5 * w50, 0.5 * w50, -stub_in, py + 0.5 * w70))
        for yb in (0.0, py):
            rects.append((-dx - 0.5 * w70, dx + 0.5 * w70, yb - 0.5 * w70, yb + 0.5 * w70))
            for cx in (-dx, dx):
                rects.append((cx - 0.5 * w_qwt, cx + 0.5 * w_qwt, yb + 0.5 * w70, yb + q_len))
                rects.append((cx - 0.5 * pw, cx + 0.5 * pw, yb + q_len, yb + q_len + pl))
        n_elements = 4
        layout_label = "2x2"

    ports = [(-0.5 * w70, 0.5 * w70, -stub_in, 1.0 + 0.0j)]
    sub = max(1, min(3, int(round(mesh_subdiv))))
    scale_step = 1.0 / (0.55 + 0.45 * float(sub))
    verts, tris, edges, feeds, port_groups = _build_conformal_microstrip_mesh(
        rects,
        ports,
        height_m=h,
        ground_pad_m=gpad,
        max_step_top_m=0.115 * lam * scale_step,
        max_step_gnd_m=0.165 * lam * scale_step,
        single_port_group=True,
    )
    return verts, tris, edges, feeds, {
        "kind": "patch_corp_array",
        "layout": lay,
        "layout_label": layout_label,
        "n_elements": n_elements,
        "patch_l_m": pl,
        "patch_w_m": pw,
        "pitch_x_m": px,
        "pitch_y_m": py,
        "qwt_len_m": q_len,
        "line_w_m": w50,
        "qwt_w_m": w_qwt,
        "height_m": h,
        "ground_pad_m": gpad,
        "mesh_subdiv": sub,
        "port_edge_groups": port_groups,
        "wavelength_m": lam,
    }


def build_corporate_power_divider(
    freq_hz: float,
    *,
    n_ways: int = 2,
    qwt_len_m: float | None = None,
    branch_pitch_m: float | None = None,
    line_w_m: float | None = None,
    qwt_w_m: float | None = None,
    height_m: float | None = None,
    ground_pad_m: float | None = None,
    mesh_subdiv: int = 1,
) -> tuple[
    np.ndarray,
    np.ndarray,
    list[RwgEdge],
    list[tuple[int, complex]],
    dict[str, Any],
]:
    """Full-wave 3D RWG planar 1-to-2 (3-port) or 1-to-4 (5-port) microstrip
    corporate power divider with quarter-wave ``70.7 Ω`` impedance transformers.

    Port 1 is the common ``50 Ω`` input probe; Ports ``2..n_ways+1`` are equal-path
    ``50 Ω`` output probes extracted as independent multi-port S-parameter ports.
    """
    lam = C0 / float(freq_hz)
    nw = 4 if int(round(n_ways)) >= 3 else 2
    h = float(height_m) if height_m is not None else 0.01935 * lam
    w50 = float(line_w_m) if line_w_m is not None else 0.0948 * lam
    w70 = float(qwt_w_m) if qwt_w_m is not None else 0.0542 * lam
    w70 = max(0.012 * lam, min(w70, w50 * 0.85))
    q_len = float(qwt_len_m) if qwt_len_m is not None else 0.250 * lam
    bp = float(branch_pitch_m) if branch_pitch_m is not None else (
        0.300 * lam if nw == 2 else 0.220 * lam
    )
    bp = max(bp, w50 * 1.8)
    gpad = float(ground_pad_m) if ground_pad_m is not None else 0.220 * lam

    stub_in = 0.140 * lam
    stub_out = 0.140 * lam
    v_out = complex(1.0 / math.sqrt(float(nw)), 0.0)

    rects: list[tuple[float, float, float, float]] = []
    ports: list[tuple[float, float, float, complex]] = [
        (-0.5 * w70, 0.5 * w70, -stub_in, 1.0 + 0.0j)
    ]

    if nw == 2:
        dx = 0.5 * bp
        dy_arm = max(w70 * 1.6, q_len - dx)
        rects.append((-0.5 * w50, 0.5 * w50, -stub_in, 0.5 * w70))
        rects.append((-dx - 0.5 * w70, dx + 0.5 * w70, -0.5 * w70, 0.5 * w70))
        for ox in (-dx, dx):
            rects.append((ox - 0.5 * w70, ox + 0.5 * w70, 0.5 * w70, dy_arm))
            rects.append((ox - 0.5 * w50, ox + 0.5 * w50, dy_arm, dy_arm + stub_out))
            ports.append((ox - 0.5 * w70, ox + 0.5 * w70, dy_arm + stub_out, v_out))
    else:
        dx2 = 0.5 * bp
        dx1 = bp
        dy1 = max(w70 * 1.6, q_len - dx1)
        mid_stub = 0.080 * lam
        dy2 = max(w70 * 1.6, q_len - dx2)
        y1 = dy1 + mid_stub
        y2 = y1 + dy2
        rects.append((-0.5 * w50, 0.5 * w50, -stub_in, 0.5 * w70))
        rects.append((-dx1 - 0.5 * w70, dx1 + 0.5 * w70, -0.5 * w70, 0.5 * w70))
        for sx in (-dx1, dx1):
            rects.append((sx - 0.5 * w70, sx + 0.5 * w70, 0.5 * w70, dy1))
            rects.append((sx - 0.5 * w50, sx + 0.5 * w50, dy1, y1 + 0.5 * w70))
            rects.append(
                (sx - dx2 - 0.5 * w70, sx + dx2 + 0.5 * w70, y1 - 0.5 * w70, y1 + 0.5 * w70)
            )
            for ox in (sx - dx2, sx + dx2):
                rects.append((ox - 0.5 * w70, ox + 0.5 * w70, y1 + 0.5 * w70, y2))
                rects.append((ox - 0.5 * w50, ox + 0.5 * w50, y2, y2 + stub_out))
                ports.append((ox - 0.5 * w70, ox + 0.5 * w70, y2 + stub_out, v_out))

    sub = max(1, min(3, int(round(mesh_subdiv))))
    scale_step = 1.0 / (0.55 + 0.45 * float(sub))
    verts, tris, edges, feeds, port_groups = _build_conformal_microstrip_mesh(
        rects,
        ports,
        height_m=h,
        ground_pad_m=gpad,
        max_step_top_m=0.095 * lam * scale_step,
        max_step_gnd_m=0.145 * lam * scale_step,
        single_port_group=False,
    )
    return verts, tris, edges, feeds, {
        "kind": "corporate_power_divider",
        "n_ways": nw,
        "n_ports": nw + 1,
        "qwt_len_m": q_len,
        "branch_pitch_m": bp,
        "line_w_m": w50,
        "qwt_w_m": w70,
        "height_m": h,
        "ground_pad_m": gpad,
        "mesh_subdiv": sub,
        "port_edge_groups": port_groups,
        "wavelength_m": lam,
    }


__all__ = [
    "build_corporate_power_divider",
    "build_patch_corp_array",
    "build_patch_eshaped",
    "build_patch_seq_rot_array",
    "build_patch_truncated_cp",
    "build_radar_series_patch",
    "build_vivaldi_tsa",
]
