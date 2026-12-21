"""M8i 3D viewport scene builders (PyVista/VTK) — data first.

The scene objects are built from the CANONICAL engine outputs
(DiscretizedModel / FieldDataset), never the reverse; VTK objects stay
confined to ``ui/`` (headless-core rule, gated against ``pyvista``
leaking into core imports).

The ``*_scene`` builders return plain dicts that carry BOTH the pyvista
meshes (for the Qt-embedded widget when an OpenGL platform exists) and
the raw numpy arrays + quantitative metrics (peak gain, peak (theta, phi),
HPBW azimuth/elevation, sidelobe peaks, dB floor, reference coordinate
net, quad/triangulated meshes, optional scaled antenna overlay).

Pattern radius convention (documented, not implied): radius maps gain
linearly in dB between ``gmax`` (radius ``rmax``) and ``gmax - db_floor``
(radius ``rmin``), clamped below the floor (default ``db_floor = 20.0`` dB;
GUI toolbar lets users select 20 / 30 / 40 dB dynamic range).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pyvista as pv

__all__ = [
    "DB_FLOOR",
    "pattern_scene",
    "reference_net_scene",
    "wires_overlay_scene",
    "wires_scene",
]

DB_FLOOR = 20.0  # default dB below max at which pattern radius bottoms out


def wires_scene(model, currents: np.ndarray | None = None) -> dict[str, Any]:
    """Wire geometry (optionally |I|-colored) from a DiscretizedModel.

    ``currents`` must be the solved vector in solve order; per-wire
    slicing uses ``model.wire_of`` — no re-derivation, no guessing.
    """
    blocks = pv.MultiBlock()
    per_wire_mag: list[np.ndarray] = []
    all_pts: list[np.ndarray] = []
    for wi, w in enumerate(model.wires):
        n = len(w.los)
        # continuous tiling: share endpoints exactly
        pts = np.vstack([w.los[0][None, :], w.his])
        all_pts.append(pts)
        lines = np.column_stack(
            [np.full(n, 2), np.arange(n), np.arange(1, n + 1)]).ravel()
        poly = pv.PolyData(pts, lines=lines)
        if currents is not None:
            mask = np.asarray(model.wire_of) == wi
            mag = np.abs(np.asarray(currents)[mask])
            poly.cell_data["|I|"] = mag
            per_wire_mag.append(mag)
        blocks.append(poly, f"wire_{w.wire_id}")

    cur_all = np.concatenate(per_wire_mag) if currents is not None else None
    if all_pts:
        cat = np.vstack(all_pts)
        span = np.ptp(cat, axis=0)
        bbox_m = (float(span[0]), float(span[1]), float(span[2]))
    else:
        bbox_m = (0.0, 0.0, 0.0)
    return {
        "kind": "wires",
        "blocks": blocks,
        "wire_ids": [int(w.wire_id) for w in model.wires],
        "wire_segments": [
            {
                "wire_id": int(w.wire_id),
                "p1": w.los[0].tolist(),
                "p2": w.his[-1].tolist(),
                "mid": (0.5 * (w.los[0] + w.his[-1])).tolist(),
            }
            for w in model.wires
        ],
        "n_wires": len(model.wires),
        "n_segments": int(model.n_segments),
        "current_mag": cur_all,
        "max_current_a": (float(np.max(cur_all))
                          if (cur_all is not None and cur_all.size) else None),
        "min_current_a": (float(np.min(cur_all))
                          if (cur_all is not None and cur_all.size) else None),
        "bbox_m": bbox_m,
        # editable handles: wire schema id + endpoint index (0=p1,1=p2)
        # + world coords — the shared contract for 3D dragging (M9g)
        "endpoints": [
            {"wire_id": w.wire_id, "idx": i,
             "xyz": (w.los[0] if i == 0 else w.his[-1]).tolist()}
            for w in model.wires for i in (0, 1)
        ],
    }


def wires_overlay_scene(model, *, scale: float = 0.34) -> pv.MultiBlock | None:
    """Normalized wire geometry centered at the origin for overlay inside
    a 3D radiation pattern surface."""
    if model is None or not getattr(model, "wires", None):
        return None
    raw_pts = [np.vstack([w.los[0][None, :], w.his]) for w in model.wires]
    cat = np.vstack(raw_pts)
    center = 0.5 * (cat.min(axis=0) + cat.max(axis=0))
    half_ext = float(np.max(np.abs(cat - center)))
    factor = (scale / half_ext) if half_ext > 1e-12 else 1.0

    blocks = pv.MultiBlock()
    for w, pts in zip(model.wires, raw_pts, strict=True):
        n = len(w.los)
        spts = (pts - center) * factor
        lines = np.column_stack(
            [np.full(n, 2), np.arange(n), np.arange(1, n + 1)]).ravel()
        blocks.append(pv.PolyData(spts, lines=lines), f"overlay_{w.wire_id}")
    return blocks


def _poly_lines(segments: list[np.ndarray]) -> pv.PolyData:
    """Pack a list of polylines (each ``(M, 3)``) into a single PolyData."""
    pts_list: list[np.ndarray] = []
    conn_list: list[np.ndarray] = []
    offset = 0
    for seg in segments:
        arr = np.asarray(seg, dtype=float)
        m = len(arr)
        if m < 2:
            continue
        pts_list.append(arr)
        conn_list.append(np.concatenate(([m], np.arange(offset, offset + m))))
        offset += m
    if not pts_list:
        return pv.PolyData()
    return pv.PolyData(np.vstack(pts_list), lines=np.concatenate(conn_list))


def reference_net_scene(
    *,
    rmin: float = 0.25,
    rmax: float = 1.0,
    db_floor: float = DB_FLOOR,
    gmax_dbi: float | None = None,
) -> dict[str, Any]:
    """3D spherical coordinate scene: X/Y/Z axes, equatorial azimuth ring,
    concentric dB reference rings, radial spokes, and XZ/YZ meridian rings.
    """
    ax_len = 1.24 * rmax
    axis_x = pv.Line((-ax_len, 0.0, 0.0), (ax_len, 0.0, 0.0))
    axis_y = pv.Line((0.0, -ax_len, 0.0), (0.0, ax_len, 0.0))
    axis_z = pv.Line((0.0, 0.0, -ax_len), (0.0, 0.0, ax_len))

    phi = np.linspace(0.0, 2.0 * np.pi, 145)
    c_phi, s_phi = np.cos(phi), np.sin(phi)

    # Outer equatorial circle + concentric dB rings every 10 dB
    ring_segs: list[np.ndarray] = [
        np.column_stack([rmax * c_phi, rmax * s_phi, np.zeros_like(phi)])
    ]
    db_labels: list[tuple[tuple[float, float, float], str]] = []
    top_txt = (f"{gmax_dbi:+.1f} dBi"
               if (gmax_dbi is not None and math.isfinite(gmax_dbi))
               else "0 dB")
    diag_ang = math.radians(135.0)
    db_labels.append((
        (rmax * math.cos(diag_ang), rmax * math.sin(diag_ang), 0.0),
        top_txt,
    ))
    step_db = 10.0
    drop = step_db
    while drop < db_floor - 1e-6:
        t = 1.0 - drop / db_floor
        rr = rmin + (rmax - rmin) * t
        ring_segs.append(
            np.column_stack([rr * c_phi, rr * s_phi, np.zeros_like(phi)])
        )
        lbl = (f"{gmax_dbi - drop:+.0f} dBi"
               if (gmax_dbi is not None and math.isfinite(gmax_dbi))
               else f"-{drop:.0f} dB")
        db_labels.append((
            (rr * math.cos(diag_ang), rr * math.sin(diag_ang), 0.0),
            lbl,
        ))
        drop += step_db

    # Radial spokes every 30 degrees on z = 0
    spoke_segs: list[np.ndarray] = []
    for deg in range(0, 360, 30):
        rad = math.radians(deg)
        spoke_segs.append(np.array([
            [rmin * math.cos(rad), rmin * math.sin(rad), 0.0],
            [rmax * math.cos(rad), rmax * math.sin(rad), 0.0],
        ]))

    # XZ (phi=0/180) and YZ (phi=90/270) meridian circles
    mer_segs = [
        np.column_stack([rmax * c_phi, np.zeros_like(phi), rmax * s_phi]),
        np.column_stack([np.zeros_like(phi), rmax * c_phi, rmax * s_phi]),
    ]

    axis_labels = [
        ((1.28 * rmax, 0.0, 0.0), "+X (az 0°)"),
        ((0.0, 1.28 * rmax, 0.0), "+Y (az 90°)"),
        ((0.0, 0.0, 1.28 * rmax), "+Z (zenith)"),
    ]
    angle_labels = [
        ((-1.26 * rmax, 0.0, 0.0), "-X (180°)"),
        ((0.0, -1.26 * rmax, 0.0), "-Y (270°)"),
    ]

    return {
        "axis_x": axis_x,
        "axis_y": axis_y,
        "axis_z": axis_z,
        "eq_rings": _poly_lines(ring_segs),
        "eq_spokes": _poly_lines(spoke_segs),
        "meridian_rings": _poly_lines(mer_segs),
        "axis_labels": axis_labels,
        "angle_labels": angle_labels,
        "db_labels": db_labels,
    }


def _compute_hpbw_1d(angles_deg: np.ndarray, gains_db: np.ndarray,
                     peak_idx: int, *, periodic: bool) -> float | None:
    """Compute -3 dB half-power beamwidth around ``peak_idx`` in degrees."""
    n = len(gains_db)
    if n < 3 or not np.isfinite(gains_db[peak_idx]):
        return None
    thresh = float(gains_db[peak_idx]) - 3.0
    if periodic:
        step = 360.0 / n
        # Walk forward and backward from peak_idx up to n//2 steps
        max_steps = n // 2
        d_plus = None
        for k in range(1, max_steps + 1):
            cur = gains_db[(peak_idx + k) % n]
            prev = gains_db[(peak_idx + k - 1) % n]
            if not np.isfinite(cur) or cur <= thresh:
                frac = ((prev - thresh) / max(prev - cur, 1e-12)
                        if (np.isfinite(cur) and np.isfinite(prev)) else 0.5)
                d_plus = (k - 1 + float(np.clip(frac, 0.0, 1.0))) * step
                break
        d_minus = None
        for k in range(1, max_steps + 1):
            cur = gains_db[(peak_idx - k) % n]
            prev = gains_db[(peak_idx - k + 1) % n]
            if not np.isfinite(cur) or cur <= thresh:
                frac = ((prev - thresh) / max(prev - cur, 1e-12)
                        if (np.isfinite(cur) and np.isfinite(prev)) else 0.5)
                d_minus = (k - 1 + float(np.clip(frac, 0.0, 1.0))) * step
                break
        if d_plus is None or d_minus is None:
            return None
        return float(d_plus + d_minus)

    # Non-periodic (zenith 0..180)
    a_hi = None
    for k in range(peak_idx + 1, n):
        cur, prev = gains_db[k], gains_db[k - 1]
        if not np.isfinite(cur) or cur <= thresh:
            frac = ((prev - thresh) / max(prev - cur, 1e-12)
                    if (np.isfinite(cur) and np.isfinite(prev)) else 0.5)
            a_hi = float(angles_deg[k - 1]
                         + np.clip(frac, 0.0, 1.0)
                         * (angles_deg[k] - angles_deg[k - 1]))
            break
    a_lo = None
    for k in range(peak_idx - 1, -1, -1):
        cur, prev = gains_db[k], gains_db[k + 1]
        if not np.isfinite(cur) or cur <= thresh:
            frac = ((prev - thresh) / max(prev - cur, 1e-12)
                    if (np.isfinite(cur) and np.isfinite(prev)) else 0.5)
            a_lo = float(angles_deg[k + 1]
                         - np.clip(frac, 0.0, 1.0)
                         * (angles_deg[k + 1] - angles_deg[k]))
            break
    if a_hi is None or a_lo is None:
        return None
    return float(a_hi - a_lo)


def _find_sidelobes(
    grid_g: np.ndarray,
    grid_valid: np.ndarray,
    grid_pts: np.ndarray,
    grid_dirs: np.ndarray,
    u_az: np.ndarray,
    u_zen: np.ndarray,
    peak_dir: np.ndarray,
    gfloor: float,
    *,
    max_lobes: int = 3,
    min_sep_deg: float = 28.0,
) -> list[dict[str, Any]]:
    """Find top secondary local maxima separated from the main peak."""
    n_az, n_zen = grid_g.shape
    cos_sep = math.cos(math.radians(min_sep_deg))
    cands: list[tuple[float, int, int]] = []
    min_gain = gfloor + 2.0
    for i in range(n_az):
        im = (i - 1) % n_az
        ip = (i + 1) % n_az
        for j in range(1, n_zen - 1):
            if not grid_valid[i, j]:
                continue
            val = float(grid_g[i, j])
            if not math.isfinite(val) or val <= min_gain:
                continue
            # Local maximum vs 8 neighbors (strictly higher than at least one)
            nbrs = [
                grid_g[im, j - 1], grid_g[im, j], grid_g[im, j + 1],
                grid_g[i, j - 1], grid_g[i, j + 1],
                grid_g[ip, j - 1], grid_g[ip, j], grid_g[ip, j + 1],
            ]
            fin_nbrs = [float(x) for x in nbrs if np.isfinite(x)]
            if not fin_nbrs:
                continue
            if val >= max(fin_nbrs) - 1e-9 and val > min(fin_nbrs) + 0.25:
                cands.append((val, i, j))

    cands.sort(key=lambda x: x[0], reverse=True)
    accepted_dirs: list[np.ndarray] = [peak_dir]
    lobes: list[dict[str, Any]] = []
    for val, i, j in cands:
        d = grid_dirs[i, j]
        if any(float(np.dot(d, prev)) > cos_sep for prev in accepted_dirs):
            continue
        accepted_dirs.append(d)
        lobes.append({
            "gain_dbi": float(val),
            "zenith_deg": float(u_zen[j]),
            "azimuth_deg": float(u_az[i]),
            "xyz": grid_pts[i, j].tolist(),
        })
        if len(lobes) >= max_lobes:
            break
    return lobes


def pattern_scene(
    ds,
    gain_db: np.ndarray,
    *,
    rmin: float = 0.25,
    rmax: float = 1.0,
    db_floor: float = DB_FLOOR,
    wires_model=None,
) -> dict[str, Any]:
    """Closed gain surface from a far-field FieldDataset grid.

    ``ds`` must come from explicit parallel ``zenith_deg``/``azimuth_deg``
    arrays on a regular (n_zen x n_az) grid with azimuth spanning
    [0, 360) — exactly what the workbench requests; anything else is a
    refusal by name (never a silent resample).
    """
    db_floor = float(db_floor)
    if not math.isfinite(db_floor) or db_floor <= 0.0:
        raise ValueError(f"pattern_scene needs finite db_floor > 0, got "
                         f"{db_floor!r}")
    zen = np.asarray(ds.zenith_deg, dtype=float)
    az = np.asarray(ds.azimuth_deg, dtype=float)
    g = np.asarray(gain_db, dtype=float)
    if zen.shape != az.shape or zen.shape != g.shape:
        raise ValueError("pattern_scene needs parallel zen/az/gain arrays")
    u_zen = np.unique(zen)
    u_az = np.unique(az)
    n_zen, n_az = len(u_zen), len(u_az)
    if n_zen * n_az != zen.size:
        raise ValueError(
            f"pattern grid is not a full {n_zen}x{n_az} product")
    if n_az < 2:
        raise ValueError("pattern_scene needs at least 2 azimuth samples")
    if not np.isclose(u_az.min(), 0.0) or u_az.max() >= 360.0 \
            or np.ptp(u_az) + (u_az[1] - u_az[0]) * 1e-9 >= 360.0:
        raise ValueError(
            "pattern_scene needs azimuth covering [0,360) on a regular "
            f"grid, got [{u_az.min()}, {u_az.max()}]")

    valid = np.asarray(ds.valid, dtype=bool) & np.isfinite(g)
    if not valid.any():
        raise ValueError("pattern grid has no valid gain samples")
    gmax = float(np.max(g[valid]))
    gmin = float(np.min(g[valid]))
    gfloor = gmax - db_floor
    t = np.clip((g - gfloor) / (gmax - gfloor), 0.0, 1.0)
    t[~valid] = 0.0
    r = rmin + (rmax - rmin) * t

    coords = np.asarray(ds.coords, dtype=float)
    pts = coords * r[:, None]

    # reshape sample order to (az, zen) columns (the order the workbench
    # builds): verify the mapping against the engine coords themselves
    order_az = np.searchsorted(u_az, az)
    order_zen = np.searchsorted(u_zen, zen)
    grid_r = np.empty((n_az, n_zen), dtype=float)
    grid_pts = np.empty((n_az, n_zen, 3), dtype=float)
    grid_dirs = np.empty((n_az, n_zen, 3), dtype=float)
    grid_g = np.empty((n_az, n_zen), dtype=float)
    grid_valid = np.zeros((n_az, n_zen), dtype=bool)
    grid_r[order_az, order_zen] = r
    grid_pts[order_az, order_zen] = pts
    grid_dirs[order_az, order_zen] = coords
    grid_g[order_az, order_zen] = g
    grid_valid[order_az, order_zen] = valid

    # wrap azimuth: duplicate the 0-deg column at 360 for a closed mesh
    # and wrap scalars on the SAME (n_az + 1, n_zen) Fortran grid so every
    # vertex scalar matches its exact (az, zen) sample.
    wp = np.empty((n_az + 1, n_zen, 3), dtype=float)
    wp[:n_az] = grid_pts
    wp[n_az] = grid_pts[0]
    wg_grid = np.empty((n_az + 1, n_zen), dtype=float)
    wg_grid[:n_az] = grid_g
    wg_grid[n_az] = grid_g[0]
    wg = wg_grid.ravel(order="F")
    mesh = pv.StructuredGrid(wp[:, :, 0], wp[:, :, 1], wp[:, :, 2])
    mesh["gain_dbi"] = wg
    surface = mesh.extract_surface(algorithm="dataset_surface")
    triangulated = surface.triangulate()

    # Peak & quantitative beam metrics
    g_masked = np.where(grid_valid, grid_g, -np.inf)
    peak_flat = int(np.argmax(g_masked))
    pi, pj = divmod(peak_flat, n_zen)
    peak_zen = float(u_zen[pj])
    peak_az = float(u_az[pi])
    peak_xyz = grid_pts[pi, pj].tolist()
    peak_dir = grid_dirs[pi, pj]

    hpbw_az = _compute_hpbw_1d(u_az, grid_g[:, pj], pi, periodic=True)
    hpbw_el = _compute_hpbw_1d(u_zen, grid_g[pi, :], pj, periodic=False)
    sidelobes = _find_sidelobes(
        grid_g, grid_valid, grid_pts, grid_dirs, u_az, u_zen,
        peak_dir, gfloor,
    )

    extras = getattr(ds, "extras", None) or {}
    fb_raw = extras.get("fb_db")
    fb_db = (float(fb_raw)
             if (fb_raw is not None and math.isfinite(float(fb_raw)))
             else None)
    step_zen = float(u_zen[1] - u_zen[0]) if n_zen > 1 else 0.0
    step_az = float(u_az[1] - u_az[0]) if n_az > 1 else 0.0

    return {
        "kind": "pattern",
        "mesh": mesh,
        "surface": surface,
        "triangulated": triangulated,
        "gain_flat": wg,
        "radius": r,
        "gmax_dbi": gmax,
        "gmin_dbi": gmin,
        "gfloor_dbi": gfloor,
        "db_floor": db_floor,
        "rmin": float(rmin),
        "rmax": float(rmax),
        "n_zen": n_zen,
        "n_az": n_az,
        "step_zen_deg": step_zen,
        "step_az_deg": step_az,
        "peak_zenith_deg": peak_zen,
        "peak_azimuth_deg": peak_az,
        "peak_xyz": peak_xyz,
        "fb_db": fb_db,
        "hpbw_az_deg": hpbw_az,
        "hpbw_el_deg": hpbw_el,
        "sidelobes": sidelobes,
        "antenna_overlay": wires_overlay_scene(wires_model, scale=0.45 * rmax),
    }
