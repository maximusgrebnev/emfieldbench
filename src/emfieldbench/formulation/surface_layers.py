"""Headless 3D surface edge-tier & structural layer topology analysis.

Pure NumPy/stdlib (zero GUI/VTK imports). Classifies every mesh edge by
dihedral angle / boundary / RWG feed role for variable-thickness CAD line
rendering, and partitions triangles into physically meaningful structural
layers (e.g. Ground/Base Plane, Radiating Layer, Upper/Parasitic Layer,
Feed Probes, Walls/Fins, 3D Shell/Reflector) so the 3D Surface Editor can
tint and toggle individual layers independently.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = [
    "SurfaceLayerInfo",
    "SurfaceVisualTopology",
    "analyze_surface_topology",
]


@dataclass(frozen=True)
class SurfaceLayerInfo:
    """Metadata for one automatically detected structural layer."""

    key: str
    label_en: str
    label_ru: str
    color_dark: str
    color_light: str
    tri_count: int
    z_mean_m: float


@dataclass(frozen=True)
class SurfaceVisualTopology:
    """Precomputed edge-tier and structural-layer topology for a 3D mesh."""

    verts: np.ndarray              # (V, 3) float64
    tris: np.ndarray               # (T, 3) int64
    tri_normals: np.ndarray        # (T, 3) float64 unit normals
    tri_centroids: np.ndarray      # (T, 3) float64
    tri_areas: np.ndarray          # (T,) float64
    tri_layer_ids: np.ndarray      # (T,) int32 index into `layers`
    layers: tuple[SurfaceLayerInfo, ...]
    # Unique edges: shape (E, 2) vertex indices, (E,) tier code, (E, 2) incident tris (-1 if open)
    # Tier codes: 0 = interior coplanar mesh, 1 = crease/fold, 2 = open boundary, 3 = RWG feed edge
    edge_verts: np.ndarray         # (E, 2) int64
    edge_tiers: np.ndarray         # (E,) int8
    edge_tris: np.ndarray          # (E, 2) int64
    # Feed port centers & labels for marker overlay
    feed_points: tuple[tuple[float, float, float], ...]
    feed_edge_verts: np.ndarray    # (F, 2) int64


_LAYER_STYLES: dict[str, tuple[str, str, str, str]] = {
    # key -> (label_en, label_ru, dark_hex, light_hex)
    "radiating": (
        "Radiating Layer",
        "Излучающий слой",
        "#48A6FF",
        "#1C7ED6",
    ),
    "parasitic": (
        "Upper / Parasitic",
        "Верхний / паразитный",
        "#2DD4BF",
        "#0CA678",
    ),
    "ground_plane": (
        "Ground / Base Plane",
        "Экран / Основание",
        "#7E91AB",
        "#64748B",
    ),
    "feed_probes": (
        "Feed Probes",
        "Штыри питания",
        "#FFB020",
        "#D97706",
    ),
    "walls": (
        "Walls / Fins",
        "Стенки / Рёбра",
        "#9B8AFB",
        "#6D5BD0",
    ),
    "cross_fins": (
        "Cross-Pol Fins",
        "Ортог. рёбра",
        "#2DD4BF",
        "#0CA678",
    ),
    "curved_shell": (
        "3D Shell / Reflector",
        "3D-оболочка / Рефлектор",
        "#48A6FF",
        "#1C7ED6",
    ),
    "feed_assembly": (
        "Feed Assembly",
        "Облучатель / Фидер",
        "#FFB020",
        "#D97706",
    ),
    "surface": (
        "3D Surface",
        "3D-поверхность",
        "#48A6FF",
        "#1C7ED6",
    ),
}


def _connected_components(n_tris: int, adj: list[list[int]]) -> list[list[int]]:
    seen = [False] * n_tris
    comps: list[list[int]] = []
    for i in range(n_tris):
        if seen[i]:
            continue
        comp: list[int] = []
        q: deque[int] = deque([i])
        seen[i] = True
        while q:
            u = q.popleft()
            comp.append(u)
            for nb in adj[u]:
                if not seen[nb]:
                    seen[nb] = True
                    q.append(nb)
        comps.append(comp)
    return comps


def _cluster_values_1d(vals: np.ndarray, tol: float) -> list[list[int]]:
    """Cluster indices by sorted 1D values using single-linkage gap `tol`."""
    if vals.size == 0:
        return []
    order = np.argsort(vals)
    clusters: list[list[int]] = [[int(order[0])]]
    prev = float(vals[order[0]])
    for idx in order[1:]:
        v = float(vals[idx])
        if v - prev > tol:
            clusters.append([int(idx)])
        else:
            clusters[-1].append(int(idx))
        prev = v
    return clusters


def analyze_surface_topology(
    verts: np.ndarray,
    tris: np.ndarray,
    edges: list[Any] | None = None,
    feeds: list[tuple[int, complex]] | None = None,
    *,
    crease_angle_deg: float = 26.0,
) -> SurfaceVisualTopology:
    """Classify mesh edges by CAD visual role and triangles by structural layer."""
    v = np.asarray(verts, dtype=np.float64)
    t = np.asarray(tris, dtype=np.int64)
    n_tris = int(len(t))

    if n_tris == 0 or len(v) == 0:
        return SurfaceVisualTopology(
            verts=np.zeros((0, 3), dtype=np.float64),
            tris=np.zeros((0, 3), dtype=np.int64),
            tri_normals=np.zeros((0, 3), dtype=np.float64),
            tri_centroids=np.zeros((0, 3), dtype=np.float64),
            tri_areas=np.zeros((0,), dtype=np.float64),
            tri_layer_ids=np.zeros((0,), dtype=np.int32),
            layers=(),
            edge_verts=np.zeros((0, 2), dtype=np.int64),
            edge_tiers=np.zeros((0,), dtype=np.int8),
            edge_tris=np.zeros((0, 2), dtype=np.int64),
            feed_points=(),
            feed_edge_verts=np.zeros((0, 2), dtype=np.int64),
        )

    # Triangle geometry: normals, areas, centroids
    p0 = v[t[:, 0]]
    p1 = v[t[:, 1]]
    p2 = v[t[:, 2]]
    cross = np.cross(p1 - p0, p2 - p0)
    dbl_area = np.linalg.norm(cross, axis=-1)
    areas = 0.5 * dbl_area
    safe_len = np.where(dbl_area > 1e-18, dbl_area, 1.0)
    normals = cross / safe_len[:, None]
    centroids = (p0 + p1 + p2) / 3.0

    # Feed edge set (vertex-pair keys) + feed marker points
    feed_vk: set[tuple[int, int]] = set()
    feed_pts_list: list[tuple[float, float, float]] = []
    feed_ev_list: list[tuple[int, int]] = []
    if edges and feeds:
        seen_fp: set[tuple[int, int]] = set()
        for e_idx, _val in feeds:
            if 0 <= int(e_idx) < len(edges):
                e = edges[int(e_idx)]
                u_i, v_i = int(e.u), int(e.v)
                key = (min(u_i, v_i), max(u_i, v_i))
                feed_vk.add(key)
                if key not in seen_fp:
                    seen_fp.add(key)
                    mid = 0.5 * (v[u_i] + v[v_i])
                    feed_pts_list.append((float(mid[0]), float(mid[1]), float(mid[2])))
                    feed_ev_list.append((u_i, v_i))

    # Build unique edge -> incident triangles map + triangle adjacency
    edge_map: dict[tuple[int, int], list[int]] = {}
    for ti in range(n_tris):
        a, b, c = int(t[ti, 0]), int(t[ti, 1]), int(t[ti, 2])
        for x, y in ((a, b), (b, c), (c, a)):
            k = (x, y) if x < y else (y, x)
            lst = edge_map.get(k)
            if lst is None:
                edge_map[k] = [ti]
            else:
                lst.append(ti)

    cos_crease = float(np.cos(np.deg2rad(crease_angle_deg)))
    n_edges = len(edge_map)
    edge_verts = np.empty((n_edges, 2), dtype=np.int64)
    edge_tiers = np.empty((n_edges,), dtype=np.int8)
    edge_tris = np.full((n_edges, 2), -1, dtype=np.int64)
    adj: list[list[int]] = [[] for _ in range(n_tris)]
    feed_tris: set[int] = set()

    for ei, ((u_i, v_i), t_inc) in enumerate(edge_map.items()):
        edge_verts[ei, 0] = u_i
        edge_verts[ei, 1] = v_i
        t0 = t_inc[0]
        edge_tris[ei, 0] = t0
        if len(t_inc) >= 2:
            t1 = t_inc[1]
            edge_tris[ei, 1] = t1
            for ia in range(len(t_inc)):
                for ib in range(ia + 1, len(t_inc)):
                    adj[t_inc[ia]].append(t_inc[ib])
                    adj[t_inc[ib]].append(t_inc[ia])

        if (u_i, v_i) in feed_vk:
            edge_tiers[ei] = 3
            feed_tris.update(t_inc)
        elif len(t_inc) == 1:
            edge_tiers[ei] = 2  # open boundary / outer silhouette rim
        elif len(t_inc) > 2:
            edge_tiers[ei] = 1  # non-manifold T-junction (probe/wall join) -> crease!
        else:
            dot_n = abs(float(np.dot(normals[t_inc[0]], normals[t_inc[1]])))
            edge_tiers[ei] = 1 if dot_n < cos_crease else 0

    # --- Structural layer classification ---
    span = v.max(axis=0) - v.min(axis=0)
    z_span = float(span[2])
    max_span = max(float(span.max()), 1e-6)
    abs_nz = np.abs(normals[:, 2])

    horiz_mask = abs_nz >= 0.72
    vert_mask = abs_nz <= 0.32
    curved_mask = ~(horiz_mask | vert_mask)

    raw_keys = ["surface"] * n_tris
    area_tot = float(np.sum(areas)) or 1.0
    curved_frac = float(np.sum(areas[curved_mask])) / area_tot

    if curved_frac >= 0.35:
        # Volumetric curved structure (dish, horn, conical isoflux, etc.)
        comps = _connected_components(n_tris, adj)
        if len(comps) >= 2:
            comp_areas = [float(np.sum(areas[c])) for c in comps]
            largest = int(np.argmax(comp_areas))
            for ci, comp in enumerate(comps):
                c_has_feed = any(ti in feed_tris for ti in comp)
                if ci == largest:
                    lbl = "curved_shell"
                elif c_has_feed or comp_areas[ci] < 0.35 * comp_areas[largest]:
                    lbl = "feed_assembly"
                else:
                    lbl = "walls"
                for ti in comp:
                    raw_keys[ti] = lbl
        else:
            # Single connected volumetric shell (e.g. choke ring, conical horn)
            z_gnd_thr = float(v[:, 2].min()) + 0.12 * max(z_span, 1e-6)
            for ti in range(n_tris):
                if ti in feed_tris and areas[ti] < 0.04 * area_tot:
                    raw_keys[ti] = "feed_probes"
                elif horiz_mask[ti] and centroids[ti, 2] <= z_gnd_thr:
                    raw_keys[ti] = "ground_plane"
                elif vert_mask[ti]:
                    raw_keys[ti] = "walls"
                else:
                    raw_keys[ti] = "curved_shell"
    else:
        # Planar / stacked / finned / array geometry
        horiz_idx = np.flatnonzero(horiz_mask)
        if horiz_idx.size > 0:
            z_tol = max(0.06 * z_span, 0.004 * max_span, 1e-5)
            # Check smooth connected sheets (edge_tiers == 0) inside horiz_idx so
            # curved conformal shells (e.g. cylindrical UAV patch ground plane)
            # are kept intact instead of being sliced horizontally by z-band.
            h_set = {int(i) for i in horiz_idx}
            h_adj: dict[int, list[int]] = {i: [] for i in h_set}
            for ei in range(n_edges):
                if edge_tiers[ei] == 0:
                    a_t, b_t = int(edge_tris[ei, 0]), int(edge_tris[ei, 1])
                    if a_t in h_set and b_t in h_set:
                        h_adj[a_t].append(b_t)
                        h_adj[b_t].append(a_t)
            h_seen: set[int] = set()
            h_comps: list[list[int]] = []
            for s_t in horiz_idx:
                si = int(s_t)
                if si in h_seen:
                    continue
                comp_h: list[int] = []
                q_h: deque[int] = deque([si])
                h_seen.add(si)
                while q_h:
                    u_t = q_h.popleft()
                    comp_h.append(u_t)
                    for nb_t in h_adj[u_t]:
                        if nb_t not in h_seen:
                            h_seen.add(nb_t)
                            q_h.append(nb_t)
                h_comps.append(comp_h)

            comp_z_spans = [
                float(centroids[c, 2].max() - centroids[c, 2].min())
                for c in h_comps
            ]
            curve_thr = max(0.10 * z_span, 0.005 * max_span, 1e-4)
            has_curved_sheet = any(sp > curve_thr for sp in comp_z_spans)

            if has_curved_sheet and len(h_comps) >= 2:
                h_areas = [float(np.sum(areas[c])) for c in h_comps]
                largest_h = int(np.argmax(h_areas))
                tot_h_area = sum(h_areas) or 1.0
                for ci, comp_h in enumerate(h_comps):
                    lbl_h = (
                        "ground_plane"
                        if (
                            ci == largest_h
                            and h_areas[largest_h] >= 0.40 * tot_h_area
                        )
                        else "radiating"
                    )
                    for ti in comp_h:
                        raw_keys[ti] = lbl_h
            elif has_curved_sheet:
                for ti in horiz_idx:
                    raw_keys[int(ti)] = "curved_shell"
            else:
                z_clusters = _cluster_values_1d(centroids[horiz_idx, 2], tol=z_tol)
                if len(z_clusters) == 1:
                    for local_i in z_clusters[0]:
                        raw_keys[int(horiz_idx[local_i])] = "radiating"
                elif len(z_clusters) == 2:
                    # If the lower sheet sits elevated above z_min (e.g., 2.5D dual-PCB stacked
                    # patch whose infinite PEC ground is analytical at z = 0), classify the
                    # lower sheet as radiating (driven PCB) and upper sheet as parasitic PCB.
                    z_min_v = float(v[:, 2].min())
                    z0_mean = float(np.mean(centroids[horiz_idx[z_clusters[0]], 2]))
                    if z0_mean > z_min_v + max(0.05 * z_span, 1e-5):
                        for local_i in z_clusters[0]:
                            raw_keys[int(horiz_idx[local_i])] = "radiating"
                        for local_i in z_clusters[1]:
                            raw_keys[int(horiz_idx[local_i])] = "parasitic"
                    else:
                        # Bottom tier = ground plane, top tier = radiating patches
                        for local_i in z_clusters[0]:
                            raw_keys[int(horiz_idx[local_i])] = "ground_plane"
                        for local_i in z_clusters[1]:
                            raw_keys[int(horiz_idx[local_i])] = "radiating"
                else:
                    # >=3 tiers (e.g. stacked patch: ground + driven + upper parasitic)
                    for local_i in z_clusters[0]:
                        raw_keys[int(horiz_idx[local_i])] = "ground_plane"
                    for cl in z_clusters[1:-1]:
                        for local_i in cl:
                            raw_keys[int(horiz_idx[local_i])] = "radiating"
                    for local_i in z_clusters[-1]:
                        raw_keys[int(horiz_idx[local_i])] = "parasitic"

        # Vertical / sloped triangles: distinguish small feed probes vs walls/fins
        non_horiz = np.flatnonzero(~horiz_mask)
        if non_horiz.size > 0:
            # Connected components restricted to non-horizontal triangles
            nh_set = set(int(i) for i in non_horiz)
            nh_seen: set[int] = set()
            for start in non_horiz:
                s_i = int(start)
                if s_i in nh_seen:
                    continue
                comp_nh: list[int] = []
                q: deque[int] = deque([s_i])
                nh_seen.add(s_i)
                while q:
                    u = q.popleft()
                    comp_nh.append(u)
                    for nb in adj[u]:
                        if nb in nh_set and nb not in nh_seen:
                            nh_seen.add(nb)
                            q.append(nb)
                c_area = float(np.sum(areas[comp_nh]))
                has_f = any(ti in feed_tris for ti in comp_nh)
                # Tiny vertical strips carrying an RWG feed = Feed Probes;
                # larger vertical blades (Vivaldi / corner reflector / skirts) = Walls/Fins
                if has_f and c_area <= 0.12 * area_tot and len(comp_nh) <= 16:
                    lbl = "feed_probes"
                elif horiz_idx.size == 0 and has_f:
                    lbl = "radiating"
                elif horiz_idx.size == 0:
                    lbl = "walls"
                else:
                    lbl = "walls"
                for ti in comp_nh:
                    raw_keys[ti] = lbl

        # Dual-pol orthogonal vertical fin arrays (e.g. Vivaldi eggcrate):
        # if a single horizontal sheet sits at z_min beneath fed vertical walls
        # spanning both X-normal and Y-normal orientations, classify the bottom
        # sheet as ground_plane and split the orthogonal fin families cleanly.
        wall_idx = np.array(
            [ti for ti, rk in enumerate(raw_keys) if rk == "walls"],
            dtype=np.int64,
        )
        if wall_idx.size >= 8 and any(int(ti) in feed_tris for ti in wall_idx):
            w_nx = np.abs(normals[wall_idx, 0]) >= 0.72
            w_ny = np.abs(normals[wall_idx, 1]) >= 0.72
            a_wall = float(np.sum(areas[wall_idx])) or 1.0
            frac_x = float(np.sum(areas[wall_idx[w_nx]])) / a_wall
            frac_y = float(np.sum(areas[wall_idx[w_ny]])) / a_wall
            if frac_x >= 0.18 and frac_y >= 0.18:
                if horiz_idx.size > 0:
                    h_z = float(np.mean(centroids[horiz_idx, 2]))
                    w_z = float(np.mean(centroids[wall_idx, 2]))
                    if w_z > h_z + 0.10 * max(z_span, 1e-6):
                        for ti in horiz_idx:
                            raw_keys[int(ti)] = "ground_plane"
                for ti, is_x, is_y in zip(wall_idx, w_nx, w_ny, strict=True):
                    if is_x:
                        raw_keys[int(ti)] = "radiating"
                    elif is_y:
                        raw_keys[int(ti)] = "cross_fins"

    # Compact layers in canonical engineering order (top-down / intuitive order)
    order_pref = [
        "parasitic",
        "radiating",
        "cross_fins",
        "curved_shell",
        "feed_assembly",
        "feed_probes",
        "walls",
        "ground_plane",
        "surface",
    ]
    present = {k for k in raw_keys}
    ordered_keys = [k for k in order_pref if k in present]
    key_to_id = {k: idx for idx, k in enumerate(ordered_keys)}
    tri_layer_ids = np.array([key_to_id[k] for k in raw_keys], dtype=np.int32)

    layer_infos: list[SurfaceLayerInfo] = []
    for lid, k in enumerate(ordered_keys):
        mask = tri_layer_ids == lid
        en, ru_lbl, col_d, col_l = _LAYER_STYLES.get(k, _LAYER_STYLES["surface"])
        layer_infos.append(
            SurfaceLayerInfo(
                key=k,
                label_en=en,
                label_ru=ru_lbl,
                color_dark=col_d,
                color_light=col_l,
                tri_count=int(np.sum(mask)),
                z_mean_m=float(np.mean(centroids[mask, 2])),
            )
        )

    return SurfaceVisualTopology(
        verts=v,
        tris=t,
        tri_normals=normals,
        tri_centroids=centroids,
        tri_areas=areas,
        tri_layer_ids=tri_layer_ids,
        layers=tuple(layer_infos),
        edge_verts=edge_verts,
        edge_tiers=edge_tiers,
        edge_tris=edge_tris,
        feed_points=tuple(feed_pts_list),
        feed_edge_verts=(
            np.asarray(feed_ev_list, dtype=np.int64)
            if feed_ev_list
            else np.zeros((0, 2), dtype=np.int64)
        ),
    )
