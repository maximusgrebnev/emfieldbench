"""M8i 3D viewport scene builders (PyVista/VTK) — data first.

The scene objects are built from the CANONICAL engine outputs
(DiscretizedModel / FieldDataset), never the reverse; VTK objects stay
confined to ``ui/`` (headless-core rule, now also gated against
``pyvista`` leaking into core imports).

The ``*_scene`` builders return plain dicts that carry BOTH the pyvista
meshes (for the Qt-embedded widget when an OpenGL platform exists) and
the raw numpy arrays (the test seam: offscreen runs validate scene ==
engine data even where windowed GL is unavailable, e.g.
QT_QPA_PLATFORM=offscreen).

Pattern radius convention (documented, not implied): radius maps gain
linearly in dB between ``gmax`` (radius ``rmax``) and ``gmax - 20 dB``
(radius ``rmin``), clamped below the floor. PRO-parity surface options
(scales, slices, overlays): follow-on.
"""
from __future__ import annotations

import numpy as np
import pyvista as pv

__all__ = ["pattern_scene", "wires_scene"]

DB_FLOOR = 20.0  # dB below max at which the pattern radius bottoms out


def wires_scene(model, currents: np.ndarray | None = None) -> dict:
    """Wire geometry (optionally |I|-colored) from a DiscretizedModel.

    ``currents`` must be the solved vector in solve order; per-wire
    slicing uses ``model.wire_of`` — no re-derivation, no guessing.
    """
    blocks = pv.MultiBlock()
    per_wire_mag: list[np.ndarray] = []
    for wi, w in enumerate(model.wires):
        n = len(w.los)
        # continuous tiling: share endpoints exactly
        pts = np.vstack([w.los[0][None, :], w.his])
        lines = np.column_stack(
            [np.full(n, 2), np.arange(n), np.arange(1, n + 1)]).ravel()
        poly = pv.PolyData(pts, lines=lines)
        if currents is not None:
            mask = np.asarray(model.wire_of) == wi
            mag = np.abs(np.asarray(currents)[mask])
            poly.cell_data["|I|"] = mag
            per_wire_mag.append(mag)
        blocks.append(poly, f"wire_{w.wire_id}")
    return {
        "kind": "wires",
        "blocks": blocks,
        "n_wires": len(model.wires),
        "n_segments": int(model.n_segments),
        "current_mag": (np.concatenate(per_wire_mag)
                        if currents is not None else None),
        # editable handles: wire schema id + endpoint index (0=p1,1=p2)
        # + world coords — the shared contract for 3D dragging (M9g)
        "endpoints": [
            {"wire_id": w.wire_id, "idx": i,
             "xyz": (w.los[0] if i == 0 else w.his[-1]).tolist()}
            for w in model.wires for i in (0, 1)
        ],
    }


def pattern_scene(ds, gain_db: np.ndarray, *, rmin: float = 0.25,
                  rmax: float = 1.0) -> dict:
    """Closed gain surface from a far-field FieldDataset grid.

    ``ds`` must come from explicit parallel ``zenith_deg``/``azimuth_deg``
    arrays on a regular (n_zen x n_az) grid with azimuth spanning
    [0, 360) — exactly what the workbench requests; anything else is a
    refusal by name (never a silent resample).
    """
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
    if not np.isclose(u_az.min(), 0.0) or u_az.max() >= 360.0 \
            or np.ptp(u_az) + (u_az[1] - u_az[0]) * 1e-9 >= 360.0:
        raise ValueError(
            "pattern_scene needs azimuth covering [0,360) on a regular "
            f"grid, got [{u_az.min()}, {u_az.max()}]")

    valid = np.asarray(ds.valid, dtype=bool) & np.isfinite(g)
    if not valid.any():
        raise ValueError("pattern grid has no valid gain samples")
    gmax = float(np.max(g[valid]))
    gfloor = gmax - DB_FLOOR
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
    grid_g = np.empty((n_az, n_zen), dtype=float)
    grid_r[order_az, order_zen] = r
    grid_pts[order_az, order_zen] = pts
    grid_g[order_az, order_zen] = g

    # wrap azimuth: duplicate the 0-deg column at 360 for a closed mesh
    wp = np.empty((n_az + 1, n_zen, 3), dtype=float)
    wp[:n_az] = grid_pts
    wp[n_az] = grid_pts[0]
    wg = np.empty((n_az + 1) * n_zen, dtype=float)
    wg[:n_az * n_zen] = grid_g.ravel(order="F")
    wg[n_az * n_zen:] = grid_g[0].ravel(order="F")
    mesh = pv.StructuredGrid(wp[:, :, 0], wp[:, :, 1], wp[:, :, 2])
    mesh["gain_dbi"] = wg
    return {
        "kind": "pattern",
        "mesh": mesh,
        "gain_flat": wg,
        "radius": r,
        "gmax_dbi": gmax,
        "db_floor": DB_FLOOR,
        "n_zen": n_zen,
        "n_az": n_az,
    }
