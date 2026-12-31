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
from collections import deque
from typing import Any

import numpy as np
import pyvista as pv

__all__ = [
    "DB_FLOOR",
    "ground_plane_scene",
    "pattern_scene",
    "reference_net_scene",
    "surface_overlay_scene",
    "surface_scene",
    "waterfall_scene",
    "wires_overlay_scene",
    "wires_scene",
]

DB_FLOOR = 20.0  # default dB below max at which pattern radius bottoms out


def _model_orientation_summary(model) -> tuple[str | None, float | None]:
    """Lightweight length-weighted orientation summary directly from a
    DiscretizedModel (``(state, angle_deg)`` relative to ``z = 0``)."""
    if model is None or not getattr(model, "wires", None):
        return None, None
    segs: list[tuple[np.ndarray, np.ndarray, float]] = []
    tot_l = 0.0
    com = np.zeros(3, dtype=float)
    for w in model.wires:
        a = np.asarray(w.los[0], dtype=float)
        b = np.asarray(w.his[-1], dtype=float)
        ell = float(np.linalg.norm(b - a))
        if ell <= 1e-12:
            continue
        segs.append((a, b, ell))
        com += ell * 0.5 * (a + b)
        tot_l += ell
    if tot_l <= 1e-12:
        return None, None
    com /= tot_l
    cov = np.zeros((3, 3), dtype=float)
    for a, b, ell in segs:
        u = a - com
        v = b - com
        cov += (ell / 6.0) * (
            2.0 * np.outer(u, u)
            + np.outer(u, v)
            + np.outer(v, u)
            + 2.0 * np.outer(v, v)
        )
    cov = 0.5 * (cov + cov.T) / tot_l
    vals, vecs = np.linalg.eigh(cov)
    s0, s1, s2 = (float(math.sqrt(max(v, 0.0))) for v in vals)
    if s2 <= 1e-12:
        return None, None
    if s1 < 0.08 * s2:
        mode, ref = "axis", vecs[:, 2].copy()
    elif s0 < 0.12 * s2 or (s1 / max(s0, 1e-12)) > (s2 / max(s1, 1e-12)):
        mode, ref = "normal", vecs[:, 0].copy()
    else:
        mode, ref = "axis", vecs[:, 2].copy()
    if ref[2] < 0.0:
        ref = -ref
    nz = float(np.clip(ref[2], 0.0, 1.0))
    ang = float(math.degrees(math.asin(nz) if mode == "axis" else math.acos(nz)))
    if ang <= 10.0:
        st = "parallel"
    elif ang >= 80.0:
        st = "perpendicular"
    elif abs(ang - 45.0) <= 10.0:
        st = "slant_45"
    else:
        st = "tilted"
    return st, ang


def wires_scene(model, currents: np.ndarray | None = None) -> dict[str, Any]:
    """Wire geometry (optionally |I|, |Q|, complex I_re/I_im) from a DiscretizedModel.

    ``currents`` must be the solved vector in solve order; per-wire
    slicing uses ``model.wire_of`` — no re-derivation, no guessing.
    """
    from ..analysis.hotspots import (
        complex_charge_density_per_wire,
        find_hotspots,
    )

    blocks = pv.MultiBlock()
    per_wire_mag: list[np.ndarray] = []
    all_pts: list[np.ndarray] = []
    cur_complex: np.ndarray | None = None
    q_complex: np.ndarray | None = None
    q_all: np.ndarray | None = None
    hotspots_dict: dict[str, Any] | None = None
    if currents is not None:
        cur_complex = np.asarray(currents, dtype=np.complex128).ravel()
        try:
            q_complex = complex_charge_density_per_wire(model, cur_complex)
            q_all = np.abs(q_complex).astype(np.float64, copy=False)
            hotspots_dict = find_hotspots(model, cur_complex, top_n=3).to_dict()
        except ValueError:
            q_complex = None
            q_all = None
            hotspots_dict = None
    for wi, w in enumerate(model.wires):
        n = len(w.los)
        # continuous tiling: share endpoints exactly
        pts = np.vstack([w.los[0][None, :], w.his])
        all_pts.append(pts)
        lines = np.column_stack(
            [np.full(n, 2), np.arange(n), np.arange(1, n + 1)]).ravel()
        poly = pv.PolyData(pts, lines=lines)
        if cur_complex is not None:
            mask = np.asarray(model.wire_of) == wi
            c_w = cur_complex[mask]
            mag = np.abs(c_w)
            poly.cell_data["|I|"] = mag
            poly.cell_data["I_re"] = np.real(c_w).astype(np.float64)
            poly.cell_data["I_im"] = np.imag(c_w).astype(np.float64)
            if q_all is not None and q_complex is not None:
                q_w = q_complex[mask]
                poly.cell_data["|Q|"] = np.asarray(q_all[mask], dtype=np.float64)
                poly.cell_data["Q_re"] = np.real(q_w).astype(np.float64)
                poly.cell_data["Q_im"] = np.imag(q_w).astype(np.float64)
            per_wire_mag.append(mag)
        blocks.append(poly, f"wire_{w.wire_id}")

    cur_all = np.concatenate(per_wire_mag) if currents is not None else None
    if all_pts:
        cat = np.vstack(all_pts)
        mins = cat.min(axis=0)
        maxs = cat.max(axis=0)
        span = maxs - mins
        bbox_m = (float(span[0]), float(span[1]), float(span[2]))
        wire_bounds = (
            float(mins[0]), float(maxs[0]),
            float(mins[1]), float(maxs[1]),
            float(mins[2]), float(maxs[2]),
        )
        alt_m = (float(mins[2]), float(maxs[2]))
    else:
        bbox_m = (0.0, 0.0, 0.0)
        wire_bounds = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        alt_m = (0.0, 0.0)
    k_val = float(getattr(model, "k", 0.0) or 0.0)
    lam_m = (2.0 * math.pi / k_val) if k_val > 0.0 else None
    ori_state, ori_deg = _model_orientation_summary(model)
    mids_arr = np.asarray(model.mids, dtype=float)
    feed_markers: list[dict[str, Any]] = []
    for f in getattr(model, "feeds", []) or []:
        seg_i = int(f.segment)
        if not (0 <= seg_i < len(mids_arr)):
            continue
        vc = complex(f.voltage)
        vm = abs(vc)
        vp = math.degrees(math.atan2(vc.imag, vc.real))
        refdes = f"V{int(f.source_index) + 1}"
        val_s = f"{vm:g}V" + (f" ∠{vp:g}°" if abs(vp) > 1e-3 else "")
        feed_markers.append({
            "refdes": refdes,
            "label": f"{refdes} · {val_s}",
            "xyz": mids_arr[seg_i].tolist(),
            "wire_id": int(f.wire_id),
            "segment": seg_i,
            "voltage_v": float(vm),
            "phase_deg": float(vp),
        })
    load_markers: list[dict[str, Any]] = []
    for ld in getattr(model, "loads", []) or []:
        seg_i = int(ld.segment)
        if not (0 <= seg_i < len(mids_arr)):
            continue
        z = complex(ld.impedance)
        k_s = str(ld.kind).lower()
        pref = {"trap": "T", "laplace": "H", "rlc": "RLC", "rjx": "Z"}.get(k_s, "Z")
        refdes = f"{pref}{int(ld.load_index) + 1}"
        if abs(z.imag) < 1e-6:
            z_s = f"{z.real:.3g}Ω"
        elif abs(z.real) < 1e-6:
            z_s = f"{z.imag:+.3g}jΩ"
        else:
            z_s = f"{z.real:.3g}{z.imag:+.3g}jΩ"
        lbl = f"{refdes} · {z_s}"
        load_markers.append({
            "refdes": refdes,
            "label": lbl,
            "xyz": mids_arr[seg_i].tolist(),
            "wire_id": int(ld.wire_id),
            "segment": seg_i,
            "kind": k_s,
            "z_ohm": [float(z.real), float(z.imag)],
        })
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
        "n_feeds": len(feed_markers),
        "n_loads": len(load_markers),
        "feed_markers": feed_markers,
        "load_markers": load_markers,
        "current_mag": cur_all,
        "currents_complex": cur_complex,
        "charge_density": q_all,
        "max_charge": (float(np.max(q_all))
                       if (q_all is not None and q_all.size) else None),
        "hotspots": hotspots_dict,
        "max_current_a": (float(np.max(cur_all))
                          if (cur_all is not None and cur_all.size) else None),
        "min_current_a": (float(np.min(cur_all))
                          if (cur_all is not None and cur_all.size) else None),
        "bbox_m": bbox_m,
        "wire_bounds": wire_bounds,
        "ground_mode": str(getattr(model, "ground_mode", "free")),
        "ground_z": float(getattr(model, "ground_z", 0.0)),
        "ground_eps_r": getattr(model, "ground_eps_r", None),
        "ground_sigma_s_per_m": getattr(model, "ground_sigma_s_per_m", None),
        "altitude_m": alt_m,
        "wavelength_m": lam_m,
        "orient_state": ori_state,
        "orient_angle_deg": ori_deg,
        # editable handles: wire schema id + endpoint index (0=p1,1=p2)
        # + world coords — the shared contract for 3D dragging (M9g)
        "endpoints": [
            {"wire_id": w.wire_id, "idx": i,
             "xyz": (w.los[0] if i == 0 else w.his[-1]).tolist()}
            for w in model.wires for i in (0, 1)
        ],
    }


def _surface_polydata(verts: np.ndarray, tris: np.ndarray) -> pv.PolyData:
    """Pack ``(V, 3)`` vertices and ``(T, 3)`` triangle indices into ``pv.PolyData``."""
    v = np.asarray(verts, dtype=float)
    t = np.asarray(tris, dtype=np.int64)
    if len(t) == 0:
        return pv.PolyData(v)
    faces = np.hstack([np.full((len(t), 1), 3, dtype=np.int64), t]).ravel()
    return pv.PolyData(v, faces)


def _surface_orientation_summary(
    verts: np.ndarray, tris: np.ndarray
) -> tuple[str | None, float | None]:
    """Area-weighted orientation summary ``(state, angle_deg)`` for a 3D surface mesh."""
    if len(tris) == 0 or len(verts) == 0:
        return None, None
    v = np.asarray(verts, dtype=float)
    t = np.asarray(tris, dtype=np.int64)
    p0, p1, p2 = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=-1)
    tot_a = float(np.sum(areas))
    if tot_a <= 1e-15:
        return None, None
    cents = (p0 + p1 + p2) / 3.0
    com = np.sum(cents * areas[:, None], axis=0) / tot_a
    d0, d1, d2 = p0 - com[None, :], p1 - com[None, :], p2 - com[None, :]
    w_a = (areas / (12.0 * tot_a))[:, None, None]
    cov = np.sum(
        w_a * (
            2.0 * (
                d0[:, :, None] * d0[:, None, :]
                + d1[:, :, None] * d1[:, None, :]
                + d2[:, :, None] * d2[:, None, :]
            )
            + (d0[:, :, None] * d1[:, None, :] + d1[:, :, None] * d0[:, None, :])
            + (d1[:, :, None] * d2[:, None, :] + d2[:, :, None] * d1[:, None, :])
            + (d2[:, :, None] * d0[:, None, :] + d0[:, :, None] * d2[:, None, :])
        ),
        axis=0,
    )
    cov = 0.5 * (cov + cov.T)
    vals, vecs = np.linalg.eigh(cov)
    s0, s1, s2 = (float(math.sqrt(max(val, 0.0))) for val in vals)
    if s2 <= 1e-12:
        return None, None
    if s1 < 0.08 * s2:
        mode, ref = "axis", vecs[:, 2].copy()
    elif s0 < 0.12 * s2 or (s1 / max(s0, 1e-12)) > (s2 / max(s1, 1e-12)):
        mode, ref = "normal", vecs[:, 0].copy()
    else:
        mode, ref = "axis", vecs[:, 2].copy()
    if ref[2] < 0.0:
        ref = -ref
    nz = float(np.clip(ref[2], 0.0, 1.0))
    ang = float(math.degrees(math.asin(nz) if mode == "axis" else math.acos(nz)))
    if ang <= 10.0:
        st = "parallel"
    elif ang >= 80.0:
        st = "perpendicular"
    elif abs(ang - 45.0) <= 10.0:
        st = "slant_45"
    else:
        st = "tilted"
    return st, ang


def surface_scene(
    verts: np.ndarray,
    tris: np.ndarray,
    *,
    j_mag: np.ndarray | None = None,
    j_tri: np.ndarray | None = None,
    rho_tri: np.ndarray | None = None,
    centroids: np.ndarray | None = None,
    hotspots: dict[str, Any] | None = None,
    edges: list[Any] | None = None,
    feeds: list[tuple[int, complex]] | None = None,
    n_edges: int = 0,
    ground_mode: str = "free",
    ground_z: float = 0.0,
    ground_eps_r: float | None = None,
    ground_sigma_s_per_m: float | None = None,
    wavelength_m: float | None = None,
    template: str = "",
) -> dict[str, Any]:
    """3D metallic triangle-mesh scene (structural layers, static ``|J_s|``/``|rho_s|``,
    and phase-animatable)."""
    from ..formulation.surface_layers import analyze_surface_topology

    v = np.asarray(verts, dtype=float)
    t = np.asarray(tris, dtype=np.int64)
    mesh = _surface_polydata(v, t)
    topo = analyze_surface_topology(v, t, edges, feeds)

    layer_infos: list[dict[str, Any]] = []
    layer_meshes: dict[str, pv.PolyData] = {}
    layer_outlines: dict[str, pv.PolyData | None] = {}
    layer_z_rank: dict[str, float] = {}
    if len(topo.layers) > 0 and len(t) > 0:
        z_means = [float(lyr.z_mean_m) for lyr in topo.layers]
        z_order = np.argsort(z_means)
        n_l = len(topo.layers)
        rank_map = {
            int(idx): (float(pos) / max(n_l - 1, 1))
            for pos, idx in enumerate(z_order)
        }
        for lid, lyr in enumerate(topo.layers):
            t_mask = topo.tri_layer_ids == lid
            t_sub = t[t_mask]
            layer_meshes[lyr.key] = _surface_polydata(v, t_sub)
            layer_z_rank[lyr.key] = rank_map.get(lid, 0.0)
            # Extract crease (1) + open boundary (2) edges touching this layer
            if len(topo.edge_verts) > 0:
                t0 = topo.edge_tris[:, 0]
                t1 = topo.edge_tris[:, 1]
                touch0 = (t0 >= 0) & (topo.tri_layer_ids[np.maximum(t0, 0)] == lid)
                touch1 = (t1 >= 0) & (topo.tri_layer_ids[np.maximum(t1, 0)] == lid)
                e_mask = (touch0 | touch1) & (
                    (topo.edge_tiers == 1) | (topo.edge_tiers == 2)
                )
                ev_sub = topo.edge_verts[e_mask]
                if len(ev_sub) > 0:
                    segs = [np.vstack([v[u_i], v[v_i]]) for u_i, v_i in ev_sub]
                    layer_outlines[lyr.key] = _poly_lines(segs)
                else:
                    layer_outlines[lyr.key] = None
            else:
                layer_outlines[lyr.key] = None
            layer_infos.append(
                {
                    "key": lyr.key,
                    "label_en": lyr.label_en,
                    "label_ru": lyr.label_ru,
                    "color_dark": lyr.color_dark,
                    "color_light": lyr.color_light,
                    "tri_count": int(lyr.tri_count),
                    "z_mean_m": float(lyr.z_mean_m),
                    "z_rank": float(rank_map.get(lid, 0.0)),
                }
            )

    feed_edges_mesh: pv.PolyData | None = None
    if len(topo.feed_edge_verts) > 0:
        f_segs = [np.vstack([v[u_i], v[v_i]]) for u_i, v_i in topo.feed_edge_verts]
        feed_edges_mesh = _poly_lines(f_segs)
    feed_points = [list(pt) for pt in topo.feed_points]

    j_tri_re: np.ndarray | None = None
    j_tri_im: np.ndarray | None = None
    if j_tri is not None and len(j_tri) == len(t):
        jt = np.asarray(j_tri, dtype=np.complex128)
        j_tri_re = np.ascontiguousarray(jt.real, dtype=float)
        j_tri_im = np.ascontiguousarray(jt.imag, dtype=float)
        if j_mag is None:
            j_mag = np.linalg.norm(jt, axis=-1)

    j_arr = None
    if j_mag is not None and len(j_mag) == len(t):
        j_arr = np.asarray(j_mag, dtype=float)
        mesh.cell_data["|J_s|"] = j_arr

    rho_re: np.ndarray | None = None
    rho_im: np.ndarray | None = None
    rho_mag: np.ndarray | None = None
    if rho_tri is not None and len(rho_tri) == len(t):
        rt = np.asarray(rho_tri, dtype=np.complex128)
        rho_re = np.ascontiguousarray(rt.real, dtype=float)
        rho_im = np.ascontiguousarray(rt.imag, dtype=float)
        rho_mag = np.ascontiguousarray(np.abs(rt), dtype=float)
        mesh.cell_data["|rho_s|"] = rho_mag

    tri_cents: np.ndarray | None = None
    tri_norms: np.ndarray | None = None
    if len(t) > 0 and len(v) > 0:
        p0, p1, p2 = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
        tri_cents = (
            np.asarray(centroids, dtype=float)
            if (centroids is not None and len(centroids) == len(t))
            else (p0 + p1 + p2) / 3.0
        )
        cr = np.cross(p1 - p0, p2 - p0)
        cl = np.linalg.norm(cr, axis=-1)
        tri_norms = cr / np.where(cl > 1e-18, cl, 1.0)[:, None]

    if len(v) > 0:
        mins = v.min(axis=0)
        maxs = v.max(axis=0)
        span = maxs - mins
        bbox_m = (float(span[0]), float(span[1]), float(span[2]))
        wire_bounds = (
            float(mins[0]), float(maxs[0]),
            float(mins[1]), float(maxs[1]),
            float(mins[2]), float(maxs[2]),
        )
        alt_m = (float(mins[2]), float(maxs[2]))
    else:
        bbox_m = (0.0, 0.0, 0.0)
        wire_bounds = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        alt_m = (0.0, 0.0)

    ori_state, ori_deg = _surface_orientation_summary(v, t)
    return {
        "kind": "surface",
        "mesh": mesh,
        "template": str(template),
        "n_triangles": int(len(t)),
        "n_edges": int(n_edges),
        "n_vertices": int(len(v)),
        "j_mag": j_arr,
        "j_tri_re": j_tri_re,
        "j_tri_im": j_tri_im,
        "rho_re": rho_re,
        "rho_im": rho_im,
        "rho_mag": rho_mag,
        "tri_centroids": tri_cents,
        "tri_normals": tri_norms,
        "hotspots": hotspots,
        "topology": topo,
        "layer_infos": layer_infos,
        "layer_meshes": layer_meshes,
        "layer_outlines": layer_outlines,
        "layer_z_rank": layer_z_rank,
        "feed_edges_mesh": feed_edges_mesh,
        "feed_points": feed_points,
        "max_j_a_per_m": (
            float(np.max(j_arr)) if (j_arr is not None and j_arr.size) else None
        ),
        "min_j_a_per_m": (
            float(np.min(j_arr)) if (j_arr is not None and j_arr.size) else None
        ),
        "bbox_m": bbox_m,
        "wire_bounds": wire_bounds,
        "ground_mode": str(ground_mode),
        "ground_z": float(ground_z),
        "ground_eps_r": ground_eps_r,
        "ground_sigma_s_per_m": ground_sigma_s_per_m,
        "altitude_m": alt_m,
        "wavelength_m": wavelength_m,
        "orient_state": ori_state,
        "orient_angle_deg": ori_deg,
    }


def _surface_overlay_metrics(
    verts: np.ndarray, *, scale: float, ground_mode: str = "free", ground_z: float = 0.0,
    wavelength_m: float | None = None,
) -> dict[str, Any] | None:
    v = np.asarray(verts, dtype=float)
    if v.size == 0:
        return None
    pmin = v.min(axis=0)
    pmax = v.max(axis=0)
    center = 0.5 * (pmin + pmax)
    gmode = str(ground_mode or "free")
    out: dict[str, Any] = {
        "pmin": pmin,
        "pmax": pmax,
        "center": center,
        "gmode": gmode,
    }
    if gmode in ("perfect", "real"):
        gz = float(ground_z)
        r_xy = 0.5 * max(float(pmax[0] - pmin[0]), float(pmax[1] - pmin[1]))
        z_bot = max(float(pmin[2]) - gz, 0.0)
        z_top = max(float(pmax[2]) - gz, 0.0)
        ant_span = max(float(np.max(pmax - pmin)), 1e-6)
        ant_h = max(z_top - z_bot, 0.0)
        is_compressed = z_top > 6.0 * ant_span
        if not is_compressed:
            total_phys = max(r_xy, z_top, 1e-6)
            factor = scale / total_phys
            stem_h = z_bot * factor
            z_origin = gz
            z_offset = 0.0
        else:
            factor = (0.18 * scale) / ant_span
            scaled_h = ant_h * factor
            stem_h = max(scale - scaled_h, 0.25 * scale)
            z_origin = float(pmin[2])
            z_offset = stem_h
        out.update({
            "gz": gz,
            "z_bot": z_bot,
            "z_top": z_top,
            "factor": factor,
            "stem_h": stem_h,
            "z_origin": z_origin,
            "z_offset": z_offset,
            "is_compressed": is_compressed,
            "wavelength_m": wavelength_m,
        })
    return out


def surface_overlay_scene(
    verts: np.ndarray,
    tris: np.ndarray,
    *,
    scale: float = 0.45,
    ground_mode: str = "free",
    ground_z: float = 0.0,
) -> pv.PolyData | None:
    """Normalized solid 3D metallic surface mesh for overlay inside ``Pattern 3D``."""
    v = np.asarray(verts, dtype=float)
    t = np.asarray(tris, dtype=np.int64)
    if v.size == 0 or t.size == 0:
        return None
    m = _surface_overlay_metrics(v, scale=scale, ground_mode=ground_mode, ground_z=ground_z)
    if m is None:
        return None
    center = m["center"]
    if m["gmode"] in ("perfect", "real"):
        cx, cy = float(center[0]), float(center[1])
        factor = float(m["factor"])
        z_origin = float(m["z_origin"])
        z_offset = float(m["z_offset"])
        sv = np.empty_like(v, dtype=float)
        sv[:, 0] = (v[:, 0] - cx) * factor
        sv[:, 1] = (v[:, 1] - cy) * factor
        sv[:, 2] = (v[:, 2] - z_origin) * factor + z_offset
        return _surface_polydata(sv, t)
    half_ext = float(np.max(np.abs(v - center)))
    factor = (scale / half_ext) if half_ext > 1e-12 else 1.0
    sv = (v - center) * factor
    return _surface_polydata(sv, t)


def surface_height_indicator_scene(
    verts: np.ndarray,
    *,
    scale: float = 0.45,
    ground_mode: str = "free",
    ground_z: float = 0.0,
    wavelength_m: float | None = None,
) -> dict[str, Any] | None:
    """CAD-style height dimension annotation for a solid 3D surface over ground."""
    m = _surface_overlay_metrics(
        verts, scale=scale, ground_mode=ground_mode, ground_z=ground_z,
        wavelength_m=wavelength_m,
    )
    if m is None or m["gmode"] not in ("perfect", "real"):
        return None
    stem_h = float(m["stem_h"])
    z_bot = float(m["z_bot"])
    if stem_h <= 1e-4 or z_bot <= 1e-6:
        return None
    off = max(0.11 * scale, 0.045)
    p0 = np.array([-off, off, 0.0], dtype=float)
    p1 = np.array([-off, off, stem_h], dtype=float)
    cap_vec = np.array([0.028 * scale, 0.028 * scale, 0.0], dtype=float)
    lines = _dashed_dimension_lines(
        p0, p1,
        cap_vec=cap_vec,
        n_dashes=10,
        witness_p0=np.array([0.0, 0.0, 0.0], dtype=float),
        witness_p1=np.array([0.0, 0.0, stem_h], dtype=float),
    )
    h_num = f"{z_bot:.4g}"
    if wavelength_m and wavelength_m > 0.0:
        lbl = f"Height: {h_num} m ({z_bot / wavelength_m:.2f} λ)"
    else:
        lbl = f"Height: {h_num} m"
    if m["is_compressed"]:
        lbl += " [scaled]"
    mid = np.array([-off * 1.15, off * 1.15, 0.5 * stem_h], dtype=float)
    return {
        "lines": lines,
        "anchor_pts": np.array([[0.0, 0.0, 0.0], [0.0, 0.0, stem_h]], dtype=float),
        "label_pos": mid.tolist(),
        "label_text": lbl,
        "height_m": z_bot,
        "is_compressed": bool(m["is_compressed"]),
    }


def _dashed_dimension_lines(
    p0: np.ndarray,
    p1: np.ndarray,
    *,
    cap_vec: np.ndarray,
    n_dashes: int = 11,
    witness_p0: np.ndarray | None = None,
    witness_p1: np.ndarray | None = None,
) -> pv.PolyData:
    """Build a crisp CAD-style dashed vertical dimension line with top/bottom
    T-cap ticks and optional horizontal witness leaders (visually unmistakable
    from solid antenna wires)."""
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    cv = np.asarray(cap_vec, dtype=float)
    segs: list[np.ndarray] = []
    n = max(3, int(n_dashes))
    duty = 0.56
    for i in range(n):
        t0 = i / n
        t1 = min(1.0, (i + duty) / n)
        if t1 > t0 + 1e-6:
            segs.append(np.vstack([p0 + t0 * (p1 - p0), p0 + t1 * (p1 - p0)]))
    # Top and bottom T-cap ticks perpendicular to the shaft
    segs.append(np.vstack([p0 - cv, p0 + cv]))
    segs.append(np.vstack([p1 - cv, p1 + cv]))
    if witness_p0 is not None:
        segs.append(np.vstack([np.asarray(witness_p0, dtype=float), p0]))
    if witness_p1 is not None:
        segs.append(np.vstack([np.asarray(witness_p1, dtype=float), p1]))
    return _poly_lines(segs)


def _overlay_ground_metrics(
    model, *, scale: float, ground_mode: str | None = None
) -> dict[str, Any] | None:
    """Shared scaling geometry for ``wires_overlay_scene`` and
    ``height_indicator_scene`` so the height dimension lines up 1:1 with the
    antenna bottom in ``Pattern 3D``."""
    if model is None or not getattr(model, "wires", None):
        return None
    raw_pts = [np.vstack([w.los[0][None, :], w.his]) for w in model.wires]
    cat = np.vstack(raw_pts)
    pmin = cat.min(axis=0)
    pmax = cat.max(axis=0)
    center = 0.5 * (pmin + pmax)
    gmode = (
        str(ground_mode)
        if ground_mode is not None
        else str(getattr(model, "ground_mode", "free"))
    )
    out: dict[str, Any] = {
        "raw_pts": raw_pts,
        "cat": cat,
        "pmin": pmin,
        "pmax": pmax,
        "center": center,
        "gmode": gmode,
    }
    if gmode in ("perfect", "real"):
        gz = float(getattr(model, "ground_z", 0.0))
        r_xy = 0.5 * max(float(pmax[0] - pmin[0]), float(pmax[1] - pmin[1]))
        z_bot = max(float(pmin[2]) - gz, 0.0)
        z_top = max(float(pmax[2]) - gz, 0.0)
        ant_span = max(float(np.max(pmax - pmin)), 1e-6)
        ant_h = max(z_top - z_bot, 0.0)
        is_compressed = z_top > 6.0 * ant_span
        if not is_compressed:
            total_phys = max(r_xy, z_top, 1e-6)
            factor = scale / total_phys
            stem_h = z_bot * factor
            z_origin = gz
            z_offset = 0.0
        else:
            factor = (0.18 * scale) / ant_span
            scaled_h = ant_h * factor
            stem_h = max(scale - scaled_h, 0.25 * scale)
            z_origin = float(pmin[2])
            z_offset = stem_h
        k_val = float(getattr(model, "k", 0.0) or 0.0)
        lam_m = (2.0 * math.pi / k_val) if k_val > 0.0 else None
        out.update({
            "gz": gz,
            "z_bot": z_bot,
            "z_top": z_top,
            "factor": factor,
            "stem_h": stem_h,
            "z_origin": z_origin,
            "z_offset": z_offset,
            "is_compressed": is_compressed,
            "wavelength_m": lam_m,
        })
    return out


def height_indicator_scene(
    model, *, scale: float = 0.45, ground_mode: str | None = None
) -> dict[str, Any] | None:
    """CAD-style dashed height dimension annotation for ``Pattern 3D``.

    Offset slightly from the ``+Z`` axis with witness ticks and a midpoint
    value label (e.g. ``Height: 5 m (40.9 λ)``) so users never mistake the
    altitude stem for an antenna wire or axis line.
    """
    m = _overlay_ground_metrics(model, scale=scale, ground_mode=ground_mode)
    if m is None or m["gmode"] not in ("perfect", "real"):
        return None
    stem_h = float(m["stem_h"])
    z_bot = float(m["z_bot"])
    if stem_h <= 1e-4 or z_bot <= 1e-6:
        return None
    # Place dimension shaft slightly off-axis so it stays clear of the blue +Z axis
    off = max(0.11 * scale, 0.045)
    p0 = np.array([-off, off, 0.0], dtype=float)
    p1 = np.array([-off, off, stem_h], dtype=float)
    cap_vec = np.array([0.028 * scale, 0.028 * scale, 0.0], dtype=float)
    lines = _dashed_dimension_lines(
        p0, p1,
        cap_vec=cap_vec,
        n_dashes=10,
        witness_p0=np.array([0.0, 0.0, 0.0], dtype=float),
        witness_p1=np.array([0.0, 0.0, stem_h], dtype=float),
    )
    h_num = f"{z_bot:.4g}"
    lam_m = m.get("wavelength_m")
    if lam_m and lam_m > 0.0:
        lbl = f"Height: {h_num} m ({z_bot / lam_m:.2f} λ)"
    else:
        lbl = f"Height: {h_num} m"
    if m["is_compressed"]:
        lbl += " [scaled]"
    mid = np.array([-off * 1.15, off * 1.15, 0.5 * stem_h], dtype=float)
    return {
        "lines": lines,
        "anchor_pts": np.array([[0.0, 0.0, 0.0], [0.0, 0.0, stem_h]], dtype=float),
        "label_pos": mid.tolist(),
        "label_text": lbl,
        "height_m": z_bot,
        "is_compressed": bool(m["is_compressed"]),
    }


def wires_overlay_scene(
    model, *, scale: float = 0.34, ground_mode: str | None = None
) -> pv.MultiBlock | None:
    """Normalized wire geometry for overlay inside a 3D radiation pattern.

    Contains ONLY the physical antenna conductors (the separate CAD-style
    altitude dimension indicator is provided by :func:`height_indicator_scene`
    so it renders in a distinct color with a height value label).
    """
    m = _overlay_ground_metrics(model, scale=scale, ground_mode=ground_mode)
    if m is None:
        return None
    raw_pts = m["raw_pts"]
    cat = m["cat"]
    center = m["center"]
    blocks = pv.MultiBlock()
    if m["gmode"] in ("perfect", "real"):
        cx, cy = float(center[0]), float(center[1])
        factor = float(m["factor"])
        z_origin = float(m["z_origin"])
        z_offset = float(m["z_offset"])
        for w, pts in zip(model.wires, raw_pts, strict=True):
            n = len(w.los)
            spts = np.empty_like(pts, dtype=float)
            spts[:, 0] = (pts[:, 0] - cx) * factor
            spts[:, 1] = (pts[:, 1] - cy) * factor
            spts[:, 2] = (pts[:, 2] - z_origin) * factor + z_offset
            lines = np.column_stack(
                [np.full(n, 2), np.arange(n), np.arange(1, n + 1)]).ravel()
            blocks.append(pv.PolyData(spts, lines=lines), f"overlay_{w.wire_id}")
        return blocks

    half_ext = float(np.max(np.abs(cat - center)))
    factor = (scale / half_ext) if half_ext > 1e-12 else 1.0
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
    unit: str = "dBi",
    upper_hemisphere: bool = False,
) -> dict[str, Any]:
    """3D spherical coordinate scene: X/Y/Z axes, equatorial azimuth ring,
    concentric dB reference rings, radial spokes, and XZ/YZ meridian rings.

    When ``upper_hemisphere=True`` (used whenever a PEC or real ground plane is
    active at ``z = 0``), clips the Z axis and XZ/YZ meridian rings strictly to
    ``z >= 0`` so nothing hangs underground or drags the camera down below the
    horizon.
    """
    ax_len = 1.24 * rmax
    axis_x = pv.Line((-ax_len, 0.0, 0.0), (ax_len, 0.0, 0.0))
    axis_y = pv.Line((0.0, -ax_len, 0.0), (0.0, ax_len, 0.0))
    axis_z = pv.Line(
        (0.0, 0.0, 0.0 if upper_hemisphere else -ax_len),
        (0.0, 0.0, ax_len),
    )

    phi = np.linspace(0.0, 2.0 * np.pi, 145)
    c_phi, s_phi = np.cos(phi), np.sin(phi)

    # Outer equatorial circle + concentric dB rings every 10 dB
    ring_segs: list[np.ndarray] = [
        np.column_stack([rmax * c_phi, rmax * s_phi, np.zeros_like(phi)])
    ]
    db_labels: list[tuple[tuple[float, float, float], str]] = []
    top_txt = (f"{gmax_dbi:+.1f} {unit}"
               if (gmax_dbi is not None and math.isfinite(gmax_dbi))
               else "0 dB")
    diag_ang = math.radians(135.0)
    db_labels.append((
        (rmax * math.cos(diag_ang), rmax * math.sin(diag_ang), 0.0),
        top_txt,
    ))
    if db_floor <= 15.0 + 1e-6:
        step_db = 5.0
    elif db_floor >= 55.0 - 1e-6:
        step_db = 15.0
    else:
        step_db = 10.0
    drop = step_db
    while drop < db_floor - 1e-6:
        t = 1.0 - drop / db_floor
        rr = rmin + (rmax - rmin) * t
        ring_segs.append(
            np.column_stack([rr * c_phi, rr * s_phi, np.zeros_like(phi)])
        )
        lbl = (f"{gmax_dbi - drop:+.0f} {unit}"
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

    # XZ (phi=0/180) and YZ (phi=90/270) meridian rings (upper dome only over ground)
    if upper_hemisphere:
        arc = np.linspace(0.0, np.pi, 73)
        c_arc, s_arc = np.cos(arc), np.sin(arc)
        mer_segs = [
            np.column_stack([rmax * c_arc, np.zeros_like(arc), rmax * s_arc]),
            np.column_stack([np.zeros_like(arc), rmax * c_arc, rmax * s_arc]),
        ]
    else:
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


def ground_plane_scene(
    *,
    kind: str,
    ground_mode: str = "real",
    rmax: float = 1.0,
    wire_bounds: tuple[float, float, float, float, float, float] | None = None,
    wire_segments: list[dict[str, Any]] | None = None,
    ground_z: float = 0.0,
    wavelength_m: float | None = None,
) -> dict[str, Any]:
    """Build a translucent 3D ground plane + grid lines at ``z = ground_z``.

    - ``kind == "pattern"``: circular horizon disk at ``z = 0`` (radius
      ``1.16 * rmax``) with clean Cartesian grid clipped to the disk.
    - ``kind == "wires"``: physical rectangular ground plane at ``z = ground_z``
      spanning the antenna's horizontal footprint, with an exact orthographic
      wire shadow projected onto the ground plane, vertical height/elevation
      drop lines, cardinal ``+X / +Y`` ground reference labels, and a dual-unit
      altitude stem label (``m`` and ``λ``). For extreme far-field altitudes
      (``h > 6 * span``), renders a clearly labeled broken-axis ground reference
      sheet beneath the antenna so the wire orientation remains clearly visible.
    """
    gz = float(ground_z)
    if kind == "pattern":
        rad = 1.16 * float(rmax)
        disk = pv.Disc(
            center=(0.0, 0.0, gz - 0.002),
            inner=0.0,
            outer=rad,
            normal=(0.0, 0.0, 1.0),
            r_res=1,
            c_res=72,
        )
        grid_segs: list[np.ndarray] = []
        n_half = 4
        step = rad / n_half
        for k in range(-n_half + 1, n_half):
            c = k * step
            half_chord = math.sqrt(max(rad * rad - c * c, 0.0))
            if half_chord > 1e-6:
                grid_segs.append(np.array([
                    [c, -half_chord, gz - 0.001],
                    [c, half_chord, gz - 0.001],
                ]))
                grid_segs.append(np.array([
                    [-half_chord, c, gz - 0.001],
                    [half_chord, c, gz - 0.001],
                ]))
        return {
            "surface": disk,
            "grid": _poly_lines(grid_segs),
            "shadow": None,
            "drop_lines": None,
            "stem": None,
            "stem_label": None,
            "ground_labels": [],
            "ground_mode": ground_mode,
        }

    # Physical world-coordinate ground plane for Wires / Currents views
    if wire_bounds is not None:
        x0, x1, y0, y1, z0, z1 = wire_bounds
    else:
        x0 = y0 = -1.0
        x1 = y1 = 1.0
        z0 = z1 = 0.0
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    span_xy = max(x1 - x0, y1 - y0)
    span_3d = max(span_xy, z1 - z0, 1e-4)
    h_clear = z0 - gz
    # Keep true 1:1 physical height up to 25× antenna span (e.g. 0..15 m on a
    # 62 cm UHF antenna, 0..250 m on a 10 m HF dipole, and proportional mm-scale
    # ground sheets for 2.45–5.8 GHz patches/DRAs); only switch to a broken
    # reference sheet for truly extreme far-field heights (e.g. h = 1000 m on
    # a 24 cm UHF dish).
    is_broken = h_clear > 25.0 * span_3d
    if is_broken:
        z_vis = z0 - 1.35 * span_3d
        half = max(0.95 * span_3d, 1e-4)
    else:
        z_vis = gz
        alt_span = max(abs(z0 - gz), abs(z1 - gz))
        half = min(
            max(0.75 * span_xy, 0.35 * alt_span, 0.5 * span_3d),
            6.0 * span_3d,
        )

    plane = pv.Plane(
        center=(cx, cy, z_vis),
        direction=(0.0, 0.0, 1.0),
        i_size=2.0 * half,
        j_size=2.0 * half,
        i_resolution=1,
        j_resolution=1,
    )
    n_div = 8
    coords = np.linspace(-half, half, n_div + 1)
    grid_segs = []
    for d in coords:
        grid_segs.append(np.array([
            [cx + d, cy - half, z_vis],
            [cx + d, cy + half, z_vis],
        ]))
        grid_segs.append(np.array([
            [cx - half, cy + d, z_vis],
            [cx + half, cy + d, z_vis],
        ]))

    # Orthographic wire shadow projected onto the ground plane + drop lines
    shadow_segs: list[np.ndarray] = []
    drop_segs: list[np.ndarray] = []
    z_sh = z_vis + max(1e-4 * half, 1e-6)
    lo_pt = None
    hi_pt = None
    if wire_segments:
        for ws in wire_segments:
            p1 = np.asarray(ws["p1"], dtype=float)
            p2 = np.asarray(ws["p2"], dtype=float)
            q1 = np.array([p1[0], p1[1], z_sh], dtype=float)
            q2 = np.array([p2[0], p2[1], z_sh], dtype=float)
            if float(np.linalg.norm(q2 - q1)) > 1e-6 * max(half, 1e-4):
                shadow_segs.append(np.vstack([q1, q2]))
            for pt in (p1, p2):
                if lo_pt is None or pt[2] < lo_pt[2]:
                    lo_pt = pt
                if hi_pt is None or pt[2] > hi_pt[2]:
                    hi_pt = pt
        # If every wire is vertical (shadow collapsed to a point), draw a
        # small ground crosshair directly under the antenna footprint!
        if not shadow_segs:
            cr = max(0.08 * half, 1e-4)
            shadow_segs.append(np.array([
                [cx - cr, cy, z_sh], [cx + cr, cy, z_sh],
            ]))
            shadow_segs.append(np.array([
                [cx, cy - cr, z_sh], [cx, cy + cr, z_sh],
            ]))

    # Anchor the height stem directly under the actual lowest antenna point so
    # it always touches the wire (never floats in mid-air on slanted antennas).
    sx = float(lo_pt[0]) if lo_pt is not None else cx
    sy = float(lo_pt[1]) if lo_pt is not None else cy
    if (
        hi_pt is not None
        and (hi_pt[2] - z_vis) > max(0.02 * half, 1e-4)
        and math.hypot(hi_pt[0] - sx, hi_pt[1] - sy) > 0.04 * half
    ):
        drop_segs.append(np.array([
            [hi_pt[0], hi_pt[1], z_vis],
            [hi_pt[0], hi_pt[1], hi_pt[2]],
        ]))

    stem = None
    stem_label = None
    vis_clear = z0 - z_vis
    if h_clear > max(0.02 * span_3d, 1e-4) and vis_clear > 1e-4:
        cap_len = max(0.05 * half, 0.015 * span_3d)
        stem = _dashed_dimension_lines(
            np.array([sx, sy, z_vis], dtype=float),
            np.array([sx, sy, z0], dtype=float),
            cap_vec=np.array([cap_len, 0.0, 0.0], dtype=float),
            n_dashes=11,
        )
        h_num = f"{h_clear:.4g}"
        if wavelength_m and wavelength_m > 0.0:
            h_txt = f"Height: {h_num} m ({h_clear / wavelength_m:.2f} λ)"
        else:
            h_txt = f"Height: {h_num} m"
        if is_broken:
            h_txt = f"{h_txt} [z = 0 ref]"
        stem_label = ((sx, sy, z_vis + 0.5 * vis_clear), h_txt)

    g_tag = (
        f"Ground: {'PEC' if ground_mode == 'perfect' else 'Real'} (z = 0)"
        if not is_broken
        else f"Ground ref ({'PEC' if ground_mode == 'perfect' else 'Real'}, z = 0)"
    )
    ground_labels = [
        ((cx + 0.92 * half, cy, z_sh), "+X"),
        ((cx, cy + 0.92 * half, z_sh), "+Y"),
        ((cx + 0.82 * half, cy - 0.85 * half, z_sh), g_tag),
    ]
    return {
        "surface": plane,
        "grid": _poly_lines(grid_segs),
        "shadow": _poly_lines(shadow_segs) if shadow_segs else None,
        "drop_lines": _poly_lines(drop_segs) if drop_segs else None,
        "stem": stem,
        "stem_label": stem_label,
        "ground_labels": ground_labels,
        "plane_bounds": (
            cx - half, cx + half,
            cy - half, cy + half,
            min(z_vis, z0), max(z_vis, z1),
        ),
        "is_broken": is_broken,
        "ground_mode": ground_mode,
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


def _has_spherical_prominence(
    grid_g: np.ndarray,
    grid_valid: np.ndarray,
    start_i: int,
    start_j: int,
    accepted_cells: set[tuple[int, int]],
    min_prom_db: float,
    *,
    higher_tol_db: float = 0.05,
    blocked_cells: set[tuple[int, int]] | None = None,
) -> tuple[bool, list[tuple[int, int]]]:
    """Return ``(True, component)`` iff no path on the sphere ``S^2`` from
    ``(start_i, start_j)`` stays ``>= g0 - min_prom_db`` while reaching any
    strictly higher cell (``> g0 + higher_tol_db``) or any already-accepted
    peak cell.

    Rejecting components larger than 25% of the sphere avoids mistaking an
    omnidirectional torus or hemisphere plateau for a localized sidelobe and
    keeps runtime sub-millisecond even on 1° grids.
    """
    n_az, n_zen = grid_g.shape
    g0 = float(grid_g[start_i, start_j])
    thresh = g0 - float(min_prom_db)
    hi_cut = g0 + float(higher_tol_db)
    max_cells = max(64, (n_az * n_zen) // 4)
    visited: set[tuple[int, int]] = {(start_i, start_j)}
    comp: list[tuple[int, int]] = [(start_i, start_j)]
    q: deque[tuple[int, int]] = deque([(start_i, start_j)])
    while q:
        i, j = q.popleft()
        if j == 0:
            nbrs = [(ni, 1) for ni in range(n_az)]
        elif j == n_zen - 1:
            nbrs = [(ni, n_zen - 2) for ni in range(n_az)]
        else:
            nbrs = []
            for di in (-1, 0, 1):
                ni = (i + di) % n_az
                for dj in (-1, 0, 1):
                    if di == 0 and dj == 0:
                        continue
                    nj = j + dj
                    if 0 <= nj < n_zen:
                        nbrs.append((ni, nj))
        for ni, nj in nbrs:
            cell = (ni, nj)
            if cell in visited or not grid_valid[ni, nj]:
                continue
            gv = float(grid_g[ni, nj])
            if not math.isfinite(gv) or gv < thresh:
                continue
            if (
                gv > hi_cut
                or cell in accepted_cells
                or (blocked_cells is not None and cell in blocked_cells)
            ):
                return False, comp
            visited.add(cell)
            comp.append(cell)
            if len(comp) > max_cells:
                return False, comp
            q.append(cell)
    return True, comp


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
    peak_ij: tuple[int, int] | None = None,
    gmax: float | None = None,
    max_lobes: int = 3,
    min_sep_deg: float = 28.0,
    min_sep_peak_deg: float = 22.0,
    main_tol_db: float = 0.75,
    min_prom_db: float = 1.0,
) -> list[dict[str, Any]]:
    """Find top genuine secondary sidelobe maxima on the sphere.

    Uses spherical superlevel-set prominence so neighboring nodes on a broad
    or steered main lobe, shallow saddles, omnidirectional ring ripples, and
    co-primary / twin main beams (within ``main_tol_db`` of ``gmax``) are
    never mislabeled as ``SL1`` / ``SL2``.
    """
    n_az, n_zen = grid_g.shape
    if n_az < 3 or n_zen < 3:
        return []
    cos_peak = math.cos(math.radians(min_sep_peak_deg))
    cos_lobe = math.cos(math.radians(min_sep_deg))
    min_gain = gfloor + 2.0
    if gmax is None:
        fin_g = grid_g[grid_valid & np.isfinite(grid_g)]
        if fin_g.size == 0:
            return []
        gmax = float(np.max(fin_g))
    prom_tol = 1e-4

    cands: list[tuple[float, int, int]] = []
    # Vectorized 8-neighbor local-maximum scan over interior zenith indices
    g_cen = grid_g[:, 1:-1]
    v_cen = grid_valid[:, 1:-1] & np.isfinite(g_cen) & (g_cen > min_gain)
    if v_cen.any():
        g_m = np.roll(grid_g, 1, axis=0)
        g_p = np.roll(grid_g, -1, axis=0)
        nbrs = np.stack([
            g_m[:, :-2], g_m[:, 1:-1], g_m[:, 2:],
            grid_g[:, :-2], grid_g[:, 2:],
            g_p[:, :-2], g_p[:, 1:-1], g_p[:, 2:],
        ], axis=0)
        fin = np.isfinite(nbrs)
        has_fin = np.any(fin, axis=0)
        nbr_max = np.max(np.where(fin, nbrs, -np.inf), axis=0)
        nbr_min = np.min(np.where(fin, nbrs, np.inf), axis=0)
        mask = (
            v_cen
            & has_fin
            & (g_cen >= nbr_max - 1e-9)
            & (g_cen > nbr_min + prom_tol)
        )
        is_idx, js_idx = np.nonzero(mask)
        js_idx = js_idx + 1
        for i, j in zip(is_idx, js_idx, strict=True):
            cands.append((float(grid_g[int(i), int(j)]), int(i), int(j)))

    # Also check zenith (j=0) and nadir (j=n_zen-1) poles for true polar backlobes
    for jp, jring in ((0, 1), (n_zen - 1, n_zen - 2)):
        if grid_valid[0, jp] and math.isfinite(float(grid_g[0, jp])):
            gp = float(grid_g[0, jp])
            ring = grid_g[:, jring]
            rfin = grid_valid[:, jring] & np.isfinite(ring)
            if (
                gp > min_gain
                and rfin.any()
                and gp >= float(np.max(ring[rfin])) - 1e-9
                and gp > float(np.min(ring[rfin])) + prom_tol
            ):
                cands.append((gp, 0, jp))

    if not cands:
        return []
    cands.sort(key=lambda x: x[0], reverse=True)

    main_dirs: list[np.ndarray] = [peak_dir]
    lobe_dirs: list[np.ndarray] = []
    accepted_cells: set[tuple[int, int]] = set()
    if peak_ij is not None:
        accepted_cells.add(peak_ij)
        if peak_ij[1] in (0, n_zen - 1):
            for ni in range(n_az):
                accepted_cells.add((ni, peak_ij[1]))
    blocked_plateau: set[tuple[int, int]] = set()

    lobes: list[dict[str, Any]] = []
    for val, i, j in cands:
        cell = (i, j)
        if cell in blocked_plateau:
            continue
        d = grid_dirs[i, j]
        if any(float(np.dot(d, prev)) > cos_peak for prev in main_dirs):
            continue
        if any(float(np.dot(d, prev)) > cos_lobe for prev in lobe_dirs):
            continue

        # Co-primary / twin main beam (e.g., DBF dual-beam, bidirectional
        # dipole, or omni ring): never report as SL1/SL2; if topologically
        # distinct, register it as a main-beam anchor so its shoulders are
        # also excluded.
        if val >= gmax - main_tol_db:
            ok, comp = _has_spherical_prominence(
                grid_g,
                grid_valid,
                i,
                j,
                accepted_cells,
                min_prom_db,
                blocked_cells=blocked_plateau,
            )
            if ok:
                main_dirs.append(d)
                accepted_cells.add(cell)
                if j in (0, n_zen - 1):
                    for ni in range(n_az):
                        accepted_cells.add((ni, j))
            else:
                blocked_plateau.update(comp)
            continue

        # Near-peak lobes (within 2 dB of gmax) require a clearer valley
        # (2.0 dB) so azimuthal ripples on shaped/isoflux rings are ignored.
        req_prom = 2.0 if val >= gmax - 2.0 else min_prom_db
        ok, _ = _has_spherical_prominence(
            grid_g,
            grid_valid,
            i,
            j,
            accepted_cells,
            req_prom,
        )
        if not ok:
            continue

        accepted_cells.add(cell)
        if j in (0, n_zen - 1):
            for ni in range(n_az):
                accepted_cells.add((ni, j))
        lobe_dirs.append(d)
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
    surface_mesh: tuple[np.ndarray, np.ndarray] | None = None,
    pol: str = "total",
) -> dict[str, Any]:
    """Closed gain surface from a far-field FieldDataset grid.

    ``ds`` must come from explicit parallel ``zenith_deg``/``azimuth_deg``
    arrays on a regular (n_zen x n_az) grid with azimuth spanning
    [0, 360) — exactly what the workbench requests; anything else is a
    refusal by name (never a silent resample).
    ``pol`` selects polarization rendering: ``"total"`` (dBi), ``"v"`` (Eθ dBi),
    ``"h"`` (Eφ dBi), ``"rhcp"`` (dBic), ``"lhcp"`` (dBic), or ``"ar"`` (3D
    gain lobe geometry colored by Axial Ratio [dB], 0..20 dB).
    """
    from ..analysis.derived import polarization_gain_db

    db_floor = float(db_floor)
    if not math.isfinite(db_floor) or db_floor <= 0.0:
        raise ValueError(f"pattern_scene needs finite db_floor > 0, got "
                         f"{db_floor!r}")
    pol_mode = str(pol or "total").strip().lower()
    zen = np.asarray(ds.zenith_deg, dtype=float)
    az = np.asarray(ds.azimuth_deg, dtype=float)
    g_base = np.asarray(gain_db, dtype=float)
    if zen.shape != az.shape or zen.shape != g_base.shape:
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

    extras = getattr(ds, "extras", None) or {}
    p_acc = extras.get("p_acc_w")
    ar_mode = pol_mode == "ar"
    scalar_labels = {
        "total": ("Gain [dBi]", "dBi"),
        "v": ("V (Eθ) [dBi]", "dBi"),
        "h": ("H (Eφ) [dBi]", "dBi"),
        "rhcp": ("RHCP [dBic]", "dBic"),
        "lhcp": ("LHCP [dBic]", "dBic"),
        "ar": ("AR [dB]", "dB"),
    }
    scalar_label, scalar_unit = scalar_labels.get(pol_mode, ("Gain [dBi]", "dBi"))

    if pol_mode == "total" or p_acc is None or getattr(ds, "e_theta", None) is None:
        g = g_base
        color_vals = g_base
    elif ar_mode:
        # Keep 3D radiation lobe geometry from Total Gain, color by AR [dB]!
        g = g_base
        ar_raw = polarization_gain_db(ds.e_theta, ds.e_phi, float(p_acc), pol="ar")
        color_vals = np.clip(np.where(np.isfinite(ar_raw), ar_raw, 20.0), 0.0, 20.0)
    else:
        g = polarization_gain_db(ds.e_theta, ds.e_phi, float(p_acc), pol=pol_mode)
        color_vals = g

    valid = np.asarray(ds.valid, dtype=bool) & np.isfinite(g)
    if not valid.any():
        if pol_mode != "total" and np.asarray(ds.valid, dtype=bool).any():
            # Pure cross-pol null (e.g. H component of an ideal vertical): show
            # honest -99 dBi floor sphere instead of crashing!
            g = np.full_like(g_base, -99.0)
            color_vals = g
            valid = np.asarray(ds.valid, dtype=bool)
        else:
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
    grid_col = np.empty((n_az, n_zen), dtype=float)
    grid_valid = np.zeros((n_az, n_zen), dtype=bool)
    grid_r[order_az, order_zen] = r
    grid_pts[order_az, order_zen] = pts
    grid_dirs[order_az, order_zen] = coords
    grid_g[order_az, order_zen] = g
    grid_col[order_az, order_zen] = color_vals
    grid_valid[order_az, order_zen] = valid

    gnd_mode = str(extras.get("ground_mode", "free"))
    gnd_z = float(extras.get("ground_z", 0.0) or 0.0)
    gnd_eps = None
    gnd_sig = None
    lam_m = None
    alt_m = None
    if wires_model is not None:
        gnd_mode = str(getattr(wires_model, "ground_mode", gnd_mode))
        gnd_z = float(getattr(wires_model, "ground_z", gnd_z))
        gnd_eps = getattr(wires_model, "ground_eps_r", None)
        gnd_sig = getattr(wires_model, "ground_sigma_s_per_m", None)
        k_val = float(getattr(wires_model, "k", 0.0) or 0.0)
        if k_val > 0.0:
            lam_m = 2.0 * math.pi / k_val
        if getattr(wires_model, "wires", None):
            zs = np.concatenate([
                np.concatenate([w.los[:, 2], w.his[:, 2]])
                for w in wires_model.wires
            ])
            if zs.size:
                alt_m = (float(np.min(zs)), float(np.max(zs)))
    elif surface_mesh is not None:
        from ..constants import C0

        gnd_eps = extras.get("ground_eps_r")
        gnd_sig = extras.get("ground_sigma_s_per_m")
        f_hz = float(getattr(ds, "freq_hz", 0.0) or 0.0)
        if f_hz > 0.0:
            lam_m = C0 / f_hz
        v_s = np.asarray(surface_mesh[0], dtype=float)
        if v_s.size:
            alt_m = (float(v_s[:, 2].min()), float(v_s[:, 2].max()))

    # wrap azimuth: duplicate the 0-deg column at 360 for a closed mesh
    # and wrap scalars on the SAME (n_az + 1, n_zen) Fortran grid so every
    # vertex scalar matches its exact (az, zen) sample.
    wp = np.empty((n_az + 1, n_zen, 3), dtype=float)
    wp[:n_az] = grid_pts
    wp[n_az] = grid_pts[0]
    wg_grid = np.empty((n_az + 1, n_zen), dtype=float)
    wg_grid[:n_az] = grid_col
    wg_grid[n_az] = grid_col[0]
    wg = wg_grid.ravel(order="F")
    mesh = pv.StructuredGrid(wp[:, :, 0], wp[:, :, 1], wp[:, :, 2])
    mesh["gain_dbi"] = wg

    # When a ground plane is active (perfect / real), radiation exists strictly
    # in the physical upper hemisphere (zenith <= 90°, z >= 0). Restrict the
    # rendered surface/triangulation to upper-hemisphere rows so invalid
    # below-ground samples never render as a fake rmin ball under the ground!
    if gnd_mode in ("perfect", "real"):
        up_mask = u_zen <= 90.0 + 1e-6
        n_zen_up = int(np.count_nonzero(up_mask))
        if n_zen_up >= 2:
            wp_up = wp[:, up_mask, :]
            wg_up = wg_grid[:, up_mask].ravel(order="F")
            render_mesh = pv.StructuredGrid(
                wp_up[:, :, 0], wp_up[:, :, 1], wp_up[:, :, 2]
            )
            render_mesh["gain_dbi"] = wg_up
            surface = render_mesh.extract_surface(algorithm="dataset_surface")
        else:
            surface = mesh.extract_surface(algorithm="dataset_surface")
    else:
        surface = mesh.extract_surface(algorithm="dataset_surface")
    triangulated = surface.triangulate()

    # Peak & quantitative beam metrics (canonical tie-break for symmetric peaks)
    from ..analysis.derived import canonical_peak_index

    _, peak_raw = canonical_peak_index(g, valid, zen, az)
    pi = int(order_az[peak_raw])
    pj = int(order_zen[peak_raw])
    peak_zen = float(u_zen[pj])
    peak_az = float(u_az[pi])
    peak_xyz = grid_pts[pi, pj].tolist()
    peak_dir = grid_dirs[pi, pj]

    hpbw_az = _compute_hpbw_1d(u_az, grid_g[:, pj], pi, periodic=True)
    hpbw_el = _compute_hpbw_1d(u_zen, grid_g[pi, :], pj, periodic=False)
    sidelobes = _find_sidelobes(
        grid_g, grid_valid, grid_pts, grid_dirs, u_az, u_zen,
        peak_dir, gfloor, peak_ij=(pi, pj), gmax=gmax,
    )

    if pol_mode in ("v", "h", "rhcp", "lhcp"):
        from ..analysis.derived import fb_ratio_db

        fb_raw = fb_ratio_db(g, valid, coords, forward_index=peak_raw)
    else:
        fb_raw = extras.get("fb_db")
    fb_db = (float(fb_raw)
             if (fb_raw is not None and math.isfinite(float(fb_raw)))
             else None)
    step_zen = float(u_zen[1] - u_zen[0]) if n_zen > 1 else 0.0
    step_az = float(u_az[1] - u_az[0]) if n_az > 1 else 0.0
    if wires_model is not None:
        ori_state, ori_deg = _model_orientation_summary(wires_model)
        surf_ov = None
        h_ind = height_indicator_scene(
            wires_model, scale=0.45 * rmax, ground_mode=gnd_mode
        )
    elif surface_mesh is not None:
        ori_state, ori_deg = _surface_orientation_summary(
            surface_mesh[0], surface_mesh[1]
        )
        surf_ov = surface_overlay_scene(
            surface_mesh[0], surface_mesh[1],
            scale=0.45 * rmax, ground_mode=gnd_mode, ground_z=gnd_z,
        )
        h_ind = surface_height_indicator_scene(
            surface_mesh[0], scale=0.45 * rmax, ground_mode=gnd_mode,
            ground_z=gnd_z, wavelength_m=lam_m,
        )
    else:
        ori_state, ori_deg = None, None
        surf_ov = None
        h_ind = None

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
        "ground_mode": gnd_mode,
        "ground_z": gnd_z,
        "ground_eps_r": gnd_eps,
        "ground_sigma_s_per_m": gnd_sig,
        "altitude_m": alt_m,
        "wavelength_m": lam_m,
        "orient_state": ori_state,
        "orient_angle_deg": ori_deg,
        "pol_mode": pol_mode,
        "ar_mode": ar_mode,
        "scalar_label": scalar_label,
        "scalar_unit": scalar_unit,
        "clim": [0.0, 20.0] if ar_mode else [gfloor, gmax],
        "peak_ar_db": extras.get("peak_ar_db"),
        "peak_pol_sense": extras.get("peak_pol_sense"),
        "antenna_overlay": wires_overlay_scene(
            wires_model, scale=0.45 * rmax, ground_mode=gnd_mode
        ),
        "surface_overlay": surf_ov,
        "height_indicator": h_ind,
    }


def waterfall_scene(
    result: Any,
    *,
    metric: str = "gain",
    db_floor: float = 30.0,
) -> dict[str, Any]:
    """3D PyVista StructuredGrid scene for Pattern Waterfall ``Gain(Angle, Freq)``.

    Uses normalized box coordinates ``X ∈ [-1, 1]`` (Angle ``0..360°``),
    ``Y ∈ [-1, 1]`` (Frequency ``f_min..f_max`` MHz), and ``Z ∈ [0, 1.05]``
    (clamped dB value between ``z_max - db_floor`` and ``z_max``) so the
    3D viewport frames, lights, meshes, and labels with the exact same visual
    quality as :func:`pattern_scene`.
    """
    db_floor = float(db_floor)
    if not math.isfinite(db_floor) or db_floor <= 0.0:
        db_floor = 30.0
    m_key = "fb" if str(metric).strip().lower() == "fb" else "gain"
    angles = np.asarray(result.angles_deg, dtype=float)
    freqs_mhz = np.asarray(result.freqs_hz, dtype=float) / 1e6
    z_raw = np.asarray(
        result.gain_dbi if m_key == "gain" else result.fb_grid_db, dtype=float
    )
    if z_raw.ndim != 2 or angles.size < 2 or freqs_mhz.size < 2:
        raise ValueError("waterfall_scene requires a 2D (n_freq, n_angle) grid")

    n_freq, n_ang = z_raw.shape
    # Close the periodic 0..360° seam smoothly by appending the wrapped 360° column
    ang_ext = np.concatenate([angles, [360.0]])
    z_ext = np.concatenate([z_raw, z_raw[:, :1]], axis=1)

    finite = z_ext[np.isfinite(z_ext)]
    if finite.size == 0:
        raise ValueError("waterfall_scene has no finite gain/F-B values")
    z_max = float(np.max(finite))
    z_min_raw = float(np.min(finite))
    z_floor = z_max - db_floor
    z_clamped = np.clip(
        np.nan_to_num(z_ext, nan=z_floor, posinf=z_max, neginf=z_floor),
        z_floor,
        z_max,
    )

    # Normalized 3D Cartesian domain: X in [-1, 1], Y in [-1, 1], Z in [0, 1.05]
    x_1d = -1.0 + 2.0 * (ang_ext / 360.0)
    f0, f1 = float(freqs_mhz[0]), float(freqs_mhz[-1])
    f_span = max(f1 - f0, 1e-12)
    y_1d = -1.0 + 2.0 * ((freqs_mhz - f0) / f_span)
    z_span = max(z_max - z_floor, 1e-6)
    z_norm = 1.05 * ((z_clamped - z_floor) / z_span)

    xx, yy = np.meshgrid(x_1d, y_1d, indexing="xy")  # (n_freq, n_ang_ext)
    mesh = pv.StructuredGrid(xx, yy, z_norm)
    scalars_flat = z_clamped.ravel(order="F")
    mesh["gain_dbi"] = scalars_flat

    surface = mesh.extract_surface(algorithm="dataset_surface")
    triangulated = surface.triangulate()

    # Closed 3D solid body filled from the top surface down to the floor (z = 0)
    def _skirt(
        bx: np.ndarray,
        by: np.ndarray,
        bz: np.ndarray,
        bs: np.ndarray,
    ) -> pv.PolyData:
        sg = pv.StructuredGrid(
            np.vstack([bx, bx]),
            np.vstack([by, by]),
            np.vstack([np.zeros_like(bz), bz]),
        )
        sg["gain_dbi"] = np.vstack([np.full_like(bs, z_floor), bs]).ravel(order="F")
        return sg.extract_surface(algorithm="dataset_surface")

    front_s = _skirt(xx[0, :], yy[0, :], z_norm[0, :], z_clamped[0, :])
    back_s = _skirt(xx[-1, ::-1], yy[-1, ::-1], z_norm[-1, ::-1], z_clamped[-1, ::-1])
    left_s = _skirt(xx[::-1, 0], yy[::-1, 0], z_norm[::-1, 0], z_clamped[::-1, 0])
    right_s = _skirt(xx[:, -1], yy[:, -1], z_norm[:, -1], z_clamped[:, -1])
    bot_sg = pv.StructuredGrid(
        np.array([[-1.0, 1.0], [-1.0, 1.0]], dtype=float),
        np.array([[1.0, 1.0], [-1.0, -1.0]], dtype=float),
        np.zeros((2, 2), dtype=float),
    )
    bot_sg["gain_dbi"] = np.full(4, z_floor, dtype=float)
    bottom_s = bot_sg.extract_surface(algorithm="dataset_surface")
    body_surface = pv.merge(
        [surface, front_s, back_s, left_s, right_s, bottom_s],
        merge_points=False,
    )
    body_triangulated = body_surface.triangulate()

    # Peak location (in original un-wrapped grid)
    z_orig_clean = np.where(np.isfinite(z_raw), z_raw, -np.inf)
    pk_flat = int(np.argmax(z_orig_clean))
    pk_fi, pk_ai = divmod(pk_flat, n_ang)
    pk_freq_mhz = float(freqs_mhz[pk_fi])
    pk_ang_deg = float(angles[pk_ai])
    pk_val = float(z_raw[pk_fi, pk_ai])
    pk_xyz = np.array(
        [
            float(x_1d[pk_ai]),
            float(y_1d[pk_fi]),
            float(z_norm[pk_fi, pk_ai]),
        ],
        dtype=float,
    )

    # Cartesian reference floor + back walls grid + ticks
    grid_segs: list[np.ndarray] = []
    # Floor grid (z = 0)
    for xv in np.linspace(-1.0, 1.0, 9):
        grid_segs.append(np.array([[xv, -1.0, 0.0], [xv, 1.0, 0.0]]))
    for yv in np.linspace(-1.0, 1.0, 5):
        grid_segs.append(np.array([[-1.0, yv, 0.0], [1.0, yv, 0.0]]))
    # Back-Y wall (y = +1) & Back-X wall (x = -1) horizontal dB lines
    for zv in np.linspace(0.0, 1.05, 5):
        grid_segs.append(np.array([[-1.0, 1.0, zv], [1.0, 1.0, zv]]))
        grid_segs.append(np.array([[-1.0, -1.0, zv], [-1.0, 1.0, zv]]))
    # Vertical back corner edges
    for cx, cy in ((-1.0, 1.0), (1.0, 1.0), (-1.0, -1.0)):
        grid_segs.append(np.array([[cx, cy, 0.0], [cx, cy, 1.05]]))

    axis_x = _poly_lines([np.array([[-1.0, -1.0, 0.0], [1.05, -1.0, 0.0]])])
    axis_y = _poly_lines([np.array([[1.0, -1.0, 0.0], [1.0, 1.05, 0.0]])])
    axis_z = _poly_lines([np.array([[-1.0, -1.0, 0.0], [-1.0, -1.0, 1.12]])])
    ref_grid = _poly_lines(grid_segs)

    def _fmt_wf_freq(fv_mhz: float) -> str:
        if fv_mhz >= 1000.0:
            ghz = fv_mhz / 1e3
            if f_span < 50.0:
                return f"{ghz:.3f} GHz"
            if f_span < 500.0:
                return f"{ghz:.2f} GHz"
            return f"{ghz:.4g} GHz"
        if f_span < 0.25:
            return f"{fv_mhz:.3f} MHz"
        if f_span < 2.5:
            return f"{fv_mhz:.2f} MHz"
        return f"{fv_mhz:.4g} MHz"

    tick_labels: list[tuple[list[float], str]] = []
    for deg in (0, 90, 180, 270, 360):
        xv = -1.0 + 2.0 * (deg / 360.0)
        tick_labels.append(([xv, -1.14, 0.0], f"{deg}°"))
    tick_labels.append(([0.0, -1.28, 0.0], f"{result.cut} [°]"))
    if n_freq <= 5:
        freq_fracs = [float((f - f0) / f_span) for f in freqs_mhz]
    else:
        freq_fracs = [0.0, 0.25, 0.5, 0.75, 1.0]
    for frac in freq_fracs:
        yv = -1.0 + 2.0 * frac
        fv = f0 + frac * f_span
        tick_labels.append(([1.16, yv, 0.0], _fmt_wf_freq(fv)))
    unit = "dBi" if m_key == "gain" else "dB"
    for frac in (0.0, 0.5, 1.0):
        zv = 1.05 * frac
        dv = z_floor + frac * z_span
        tick_labels.append(([-1.24, -1.04, zv], f"{dv:+.0f} {unit}"))

    scalar_label = "Gain [dBi]" if m_key == "gain" else "F/B [dB]"
    return {
        "kind": "waterfall",
        "mesh": mesh,
        "surface": surface,
        "triangulated": triangulated,
        "body_surface": body_surface,
        "body_triangulated": body_triangulated,
        "metric": m_key,
        "scalar_label": scalar_label,
        "scalar_unit": unit,
        "clim": [z_floor, z_max],
        "gmax_dbi": z_max,
        "gmin_dbi": z_min_raw,
        "gfloor_dbi": z_floor,
        "db_floor": db_floor,
        "peak_xyz": pk_xyz.tolist(),
        "peak_val_db": pk_val,
        "peak_freq_mhz": pk_freq_mhz,
        "peak_angle_deg": pk_ang_deg,
        "cut": str(result.cut),
        "step_deg": float(result.step_deg),
        "n_freq": int(n_freq),
        "n_angle": int(n_ang),
        "f_start_mhz": f0,
        "f_stop_mhz": f1,
        "backend": str(result.backend),
        "ground_mode": "free",
        "ref_grid": ref_grid,
        "axis_x": axis_x,
        "axis_y": axis_y,
        "axis_z": axis_z,
        "tick_labels": tick_labels,
    }
