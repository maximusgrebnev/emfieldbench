"""Pure-headless CAD mesh import and RWG-3D validation (AFB-11).

Parses ``.stl`` / ``.obj`` meshes, welds vertices deterministically, and
validates meshes for Rao-Wilton-Glisson (RWG) MoM use.  Stdlib + numpy +
scipy only; no GUI / rendering imports.
"""

from __future__ import annotations

import base64
import binascii
import math
import re
import struct
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from ..constants import C0
from ..formulation.rwg import RwgEdge, build_rwg_basis
from ..model.errors import MeshValidationError

__all__ = [
    "UNIT_TO_METERS",
    "CadMeshData",
    "MeshValidationReport",
    "parse_stl",
    "parse_obj",
    "load_cad_mesh",
    "validate_rwg_mesh",
    "find_feed_edge_nearest_xyz",
    "find_bridge_feed_edges",
    "encode_mesh_arrays_b64",
    "decode_mesh_arrays_b64",
    "export_stl_ascii",
    "export_stl_binary",
    "export_obj",
    "mesh_edge_bounds",
    "parse_filename_freq_hz",
    "suggest_mesh_freq_hz",
    "scale_imported_mesh_surface",
]

UNIT_TO_METERS: dict[str, float] = {"mm": 1e-3, "cm": 1e-2, "m": 1.0, "in": 0.0254}
_FREQ_HINT_RE = re.compile(
    r"(?:^|[_\-\s])(\d+(?:\.\d+)?)\s*(ghz|mhz|khz)(?:$|[_\-\s.])",
    re.I,
)


@dataclass(frozen=True)
class CadMeshData:
    """Imported CAD mesh in SI units with welded vertices."""

    vertices_m: np.ndarray
    triangles: np.ndarray
    source_format: str
    unit_scale_m: float
    groups: dict[str, list[int]] = field(default_factory=dict)
    raw_triangle_count: int = 0
    welded_vertex_count: int = 0


@dataclass(frozen=True)
class MeshValidationReport:
    """Summary produced by :func:`validate_rwg_mesh`."""

    n_vertices: int
    n_triangles: int
    n_rwg_edges: int
    min_area_m2: float
    min_angle_deg: float
    min_edge_m: float
    max_edge_m: float
    bbox_min_m: tuple[float, float, float]
    bbox_max_m: tuple[float, float, float]
    matrix_bytes: int
    matrix_mb: float
    warnings: tuple[str, ...] = ()


def _check_unit(unit: str) -> float:
    if unit not in UNIT_TO_METERS:
        raise MeshValidationError(
            f"unsupported unit {unit!r}; expected one of {sorted(UNIT_TO_METERS)}"
        )
    return UNIT_TO_METERS[unit]


def _check_weld_tol(weld_tol_m: float) -> float:
    if not math.isfinite(float(weld_tol_m)) or float(weld_tol_m) < 0.0:
        raise MeshValidationError(f"weld_tol_m must be finite and >= 0, got {weld_tol_m!r}")
    return float(weld_tol_m)


def _weld_with_groups(
    verts_raw: np.ndarray,
    tris_raw: np.ndarray,
    groups_raw: dict[str, list[int]],
    *,
    source_format: str,
    scale: float,
    weld_tol_m: float,
) -> CadMeshData:
    """Weld vertices deterministically and scale to meters without dropping triangles."""
    verts_m = np.asarray(verts_raw, dtype=np.float64) * scale
    n = len(verts_m)
    if n == 0:
        raise MeshValidationError("mesh has no vertices")
    if not np.isfinite(verts_m).all():
        raise MeshValidationError("mesh contains non-finite vertex coordinates")
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    if weld_tol_m == 0.0:
        seen: dict[tuple[float, float, float], int] = {}
        for i, v in enumerate(verts_m):
            key = (float(v[0]), float(v[1]), float(v[2]))
            if key in seen:
                union(seen[key], i)
            else:
                seen[key] = i
    else:
        tree = cKDTree(verts_m)
        for a, b in sorted(tree.query_pairs(weld_tol_m)):
            union(int(a), int(b))
    roots = sorted({find(i) for i in range(n)})
    root_to_new = {r: j for j, r in enumerate(roots)}
    remap = np.array([root_to_new[find(i)] for i in range(n)], dtype=np.int64)
    welded = verts_m[roots]
    tris_arr = np.asarray(tris_raw, dtype=np.int64)
    if len(tris_arr) == 0:
        raise MeshValidationError("mesh has no triangles")
    new_tris = remap[tris_arr]
    groups = {name: [int(i) for i in idxs] for name, idxs in groups_raw.items()}
    return CadMeshData(
        vertices_m=np.ascontiguousarray(welded, dtype=np.float64),
        triangles=np.ascontiguousarray(new_tris, dtype=np.int64),
        source_format=source_format,
        unit_scale_m=float(scale),
        groups=groups,
        raw_triangle_count=int(len(tris_arr)),
        welded_vertex_count=int(len(welded)),
    )


def parse_stl(data: bytes, *, unit: str = "mm", weld_tol_m: float = 1e-7) -> CadMeshData:
    """Parse ASCII or binary STL bytes into a welded :class:`CadMeshData`."""
    scale = _check_unit(unit)
    tol = _check_weld_tol(weld_tol_m)
    if not data:
        raise MeshValidationError("empty STL data")
    # Binary detection FIRST: header may start with 'solid'.
    if len(data) >= 84:
        (n_tris,) = struct.unpack_from("<I", data, 80)
        if 84 + 50 * n_tris == len(data):
            if n_tris == 0:
                raise MeshValidationError("binary STL contains no triangles")
            dtype = np.dtype(
                {
                    "names": ("normal", "verts", "attr"),
                    "formats": ("(3,)<f4", "(3,3)<f4", "<u2"),
                    "offsets": (0, 12, 48),
                    "itemsize": 50,
                }
            )
            recs = np.frombuffer(data, dtype=dtype, count=n_tris, offset=84)
            verts = np.asarray(recs["verts"], dtype=np.float64).reshape(-1, 3)
            tris = np.arange(3 * n_tris, dtype=np.int64).reshape(n_tris, 3)
            return _weld_with_groups(
                verts,
                tris,
                {},
                source_format="stl",
                scale=scale,
                weld_tol_m=tol,
            )
    # ASCII fallback.
    try:
        text = data.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise MeshValidationError(f"malformed STL: not valid binary or ASCII ({exc})") from exc
    verts = []
    tris = []
    current: list[tuple[float, float, float]] = []
    in_loop = False
    for raw_line in text.splitlines():
        parts = raw_line.split()
        if not parts:
            continue
        low0 = parts[0].lower()
        if len(parts) >= 2 and low0 == "outer" and parts[1].lower() == "loop":
            if in_loop:
                raise MeshValidationError(f"malformed STL: nested outer loop: {raw_line!r}")
            in_loop = True
            current = []
        elif low0 == "vertex":
            if not in_loop:
                raise MeshValidationError(f"STL vertex outside outer loop: {raw_line!r}")
            if len(parts) != 4:
                raise MeshValidationError(f"malformed STL vertex line: {raw_line!r}")
            try:
                current.append((float(parts[1]), float(parts[2]), float(parts[3])))
            except ValueError as exc:
                raise MeshValidationError(f"malformed STL vertex value: {raw_line!r}") from exc
        elif low0 == "endloop":
            if not in_loop:
                raise MeshValidationError(f"STL endloop without outer loop: {raw_line!r}")
            if len(current) != 3:
                raise MeshValidationError(
                    f"malformed STL facet: expected 3 vertices, got {len(current)}"
                )
            base = len(verts)
            verts.extend(current)
            tris.append([base, base + 1, base + 2])
            in_loop = False
        elif low0 in ("solid", "endsolid", "facet", "endfacet", "normal"):
            continue
        else:
            raise MeshValidationError(f"malformed STL line: {raw_line!r}")
    if in_loop:
        raise MeshValidationError("truncated STL: unterminated facet loop")
    if not tris:
        raise MeshValidationError("ASCII STL contains no triangles")
    return _weld_with_groups(
        np.array(verts, dtype=np.float64),
        np.array(tris, dtype=np.int64),
        {},
        source_format="stl",
        scale=scale,
        weld_tol_m=tol,
    )


def parse_obj(text: str, *, unit: str = "mm", weld_tol_m: float = 1e-7) -> CadMeshData:
    """Parse Wavefront OBJ text into a welded :class:`CadMeshData`."""
    scale = _check_unit(unit)
    tol = _check_weld_tol(weld_tol_m)
    if not text or not text.strip():
        raise MeshValidationError("empty OBJ data")
    verts: list[tuple[float, float, float]] = []
    tris: list[list[int]] = []
    groups_raw: dict[str, list[int]] = {}
    current_group = "default"

    def resolve(token: str, line_no: int) -> int:
        head = token.split("/")[0]
        try:
            idx = int(head)
        except ValueError as exc:
            raise MeshValidationError(
                f"malformed OBJ face index {token!r} at line {line_no}"
            ) from exc
        if idx == 0:
            raise MeshValidationError(f"OBJ face index 0 is invalid at line {line_no}")
        resolved = idx - 1 if idx > 0 else len(verts) + idx
        if resolved < 0 or resolved >= len(verts):
            raise MeshValidationError(
                f"OBJ face index {idx} out of range at line {line_no} "
                f"({len(verts)} vertices defined so far)"
            )
        return resolved

    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split()
        if parts[0] == "v":
            if len(parts) not in (4, 5):
                raise MeshValidationError(f"malformed OBJ vertex at line {line_no}: {raw_line!r}")
            try:
                vals = [float(x) for x in parts[1:4]]
                if len(parts) == 5:
                    float(parts[4])  # validate homogeneous w
            except ValueError as exc:
                raise MeshValidationError(
                    f"malformed OBJ vertex value at line {line_no}: {raw_line!r}"
                ) from exc
            verts.append((vals[0], vals[1], vals[2]))
        elif parts[0] in ("g", "o"):
            current_group = "default" if len(parts) < 2 else parts[1]
            groups_raw.setdefault(current_group, [])
        elif parts[0] == "f":
            if len(parts) < 2:
                raise MeshValidationError(f"malformed OBJ face at line {line_no}")
            if len(parts) - 1 != 3:
                raise MeshValidationError(
                    f"OBJ face at line {line_no} has {len(parts) - 1} vertices; "
                    "quad/n-gon faces are rejected -- triangulate on CAD export"
                )
            tri = [resolve(tok, line_no) for tok in parts[1:]]
            groups_raw.setdefault(current_group, []).append(len(tris))
            tris.append(tri)
    if not verts:
        raise MeshValidationError("OBJ contains no vertices")
    if not tris:
        raise MeshValidationError("OBJ contains no triangular faces")
    return _weld_with_groups(
        np.array(verts, dtype=np.float64),
        np.array(tris, dtype=np.int64),
        groups_raw,
        source_format="obj",
        scale=scale,
        weld_tol_m=tol,
    )


def load_cad_mesh(path: str | Path, *, unit: str = "mm", weld_tol_m: float = 1e-7) -> CadMeshData:
    """Load a ``.stl`` or ``.obj`` file, dispatching on extension."""
    _check_unit(unit)
    _check_weld_tol(weld_tol_m)
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix not in (".stl", ".obj"):
        raise MeshValidationError(
            f"unsupported mesh extension {p.suffix!r} for {str(path)!r}; expected .stl or .obj"
        )
    try:
        if suffix == ".stl":
            return parse_stl(p.read_bytes(), unit=unit, weld_tol_m=weld_tol_m)
        return parse_obj(p.read_text(encoding="utf-8"), unit=unit, weld_tol_m=weld_tol_m)
    except MeshValidationError:
        raise
    except OSError as exc:
        raise MeshValidationError(f"cannot read mesh file {str(path)!r}: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise MeshValidationError(f"cannot decode mesh file {str(path)!r}: {exc}") from exc


def _triangle_areas_angles(verts: np.ndarray, tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = verts[tris[:, 0]]
    b = verts[tris[:, 1]]
    c = verts[tris[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    min_angles = np.full(len(tris), 180.0)
    for p, q, r in ((a, b, c), (b, c, a), (c, a, b)):
        u, v = q - p, r - p
        cosang = np.sum(u * v, axis=1) / np.maximum(
            np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1), 1e-300
        )
        min_angles = np.minimum(min_angles, np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0))))
    return areas, min_angles


def validate_rwg_mesh(
    vertices_m: np.ndarray,
    triangles: np.ndarray,
    *,
    freq_hz: float,
    max_matrix_bytes: int = 8 * 1024**3,
) -> tuple[list[RwgEdge], MeshValidationReport]:
    """Validate a mesh through the four RWG gates; return edges + report."""
    if not math.isfinite(float(freq_hz)) or float(freq_hz) <= 0.0:
        raise MeshValidationError(f"freq_hz must be finite and > 0, got {freq_hz!r}")
    if not isinstance(max_matrix_bytes, (int, np.integer)) or int(max_matrix_bytes) <= 0:
        raise MeshValidationError(f"max_matrix_bytes must be > 0, got {max_matrix_bytes!r}")
    verts = np.asarray(vertices_m)
    tris = np.asarray(triangles)
    if verts.ndim != 2 or verts.shape[1] != 3:
        raise MeshValidationError(f"vertices_m must have shape (N, 3), got {verts.shape}")
    if tris.ndim != 2 or tris.shape[1] != 3:
        raise MeshValidationError(f"triangles must have shape (M, 3), got {tris.shape}")
    if len(verts) == 0 or len(tris) == 0:
        raise MeshValidationError("mesh must contain at least one vertex and one triangle")
    if not np.issubdtype(verts.dtype, np.floating) and not np.issubdtype(verts.dtype, np.integer):
        raise MeshValidationError(f"vertices_m must be numeric, got dtype {verts.dtype}")
    verts_f = np.asarray(verts, dtype=np.float64)
    if not np.isfinite(verts_f).all():
        bad = np.argwhere(~np.isfinite(verts_f))[0]
        raise MeshValidationError(
            f"non-finite vertex coordinate at vertex {int(bad[0])} "
            f"component {int(bad[1])}: {verts_f[tuple(bad)]!r}"
        )
    if not np.issubdtype(tris.dtype, np.integer):
        raise MeshValidationError(f"triangles must have integer dtype, got {tris.dtype}")
    tris_i = np.asarray(tris, dtype=np.int64)
    if int(tris_i.min()) < 0 or int(tris_i.max()) >= len(verts_f):
        bad = np.argwhere((tris_i < 0) | (tris_i >= len(verts_f)))[0]
        raise MeshValidationError(
            f"triangle {int(bad[0])} has out-of-range vertex index "
            f"{int(tris_i[tuple(bad)])} (n_vertices={len(verts_f)})"
        )
    # Gate 1: area / angle.
    areas, min_angles = _triangle_areas_angles(verts_f, tris_i)
    for ti, area in enumerate(areas):
        if not math.isfinite(float(area)) or area <= 1e-14:
            raise MeshValidationError(
                f"triangle {ti} is degenerate: area {float(area):.6e} m^2 <= 1e-14 m^2"
            )
    for ti, ang in enumerate(min_angles):
        if float(ang) <= 2.0:
            raise MeshValidationError(
                f"triangle {ti} has minimum interior angle {float(ang):.6f} deg <= 2.0 deg"
            )
    # Edge bookkeeping.
    edge_owners: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
    for ti, (a, b, c) in enumerate(tris_i):
        for u, v, _opp in (
            (int(a), int(b), int(c)),
            (int(b), int(c), int(a)),
            (int(c), int(a), int(b)),
        ):
            key = (u, v) if u < v else (v, u)
            edge_owners.setdefault(key, []).append((ti, u, v))
    # Gate 2: non-manifold.
    for (u, v), owners in sorted(edge_owners.items()):
        if len(owners) >= 3:
            raise MeshValidationError(
                f"non-manifold edge between vertices {u} and {v} at "
                f"{verts_f[u].tolist()} and {verts_f[v].tolist()} shared by "
                f"{len(owners)} triangles {sorted(o[0] for o in owners)}"
            )
    edges = build_rwg_basis(verts_f, tris_i)
    if len(edges) == 0:
        raise MeshValidationError(
            "no interior RWG edges found: mesh appears to be an unwelded "
            "triangle soup; increase weld_tol_m / weld vertices so shared "
            "edges are reconstructed"
        )
    # Gate 3: winding consistency.
    for (u, v), owners in sorted(edge_owners.items()):
        if len(owners) == 2:
            (t1, d1u, d1v), (t2, d2u, d2v) = owners
            if (d1u, d1v) == (d2u, d2v):
                raise MeshValidationError(
                    f"inconsistent winding on interior edge between vertices "
                    f"{u} and {v} at {verts_f[u].tolist()} and {verts_f[v].tolist()}: "
                    f"triangles {t1} and {t2} both traverse it {d1u}->{d1v}; "
                    "expected opposite directed orders"
                )
    # Gate 4: electrical size & memory.
    edge_uv = np.array(list(edge_owners.keys()), dtype=np.int64)
    edge_lengths = np.linalg.norm(verts_f[edge_uv[:, 1]] - verts_f[edge_uv[:, 0]], axis=1)
    min_edge, max_edge = float(edge_lengths.min()), float(edge_lengths.max())
    lam = C0 / float(freq_hz)
    if max_edge > 0.5 * lam:
        raise MeshValidationError(
            f"max edge length {max_edge:.6e} m exceeds lambda/2 = {0.5 * lam:.6e} m "
            f"at {float(freq_hz):.6e} Hz"
        )
    if min_edge < lam / 2000.0:
        raise MeshValidationError(
            f"min edge length {min_edge:.6e} m is below lambda/2000 = "
            f"{lam / 2000.0:.6e} m at {float(freq_hz):.6e} Hz"
        )
    warnings: list[str] = []
    if max_edge > lam / 6.0:
        warnings.append(
            f"max edge length {max_edge:.6e} m exceeds lambda/6 = {lam / 6.0:.6e} m "
            f"at {float(freq_hz):.6e} Hz"
        )
    matrix_bytes = 16 * len(edges) ** 2
    if matrix_bytes > int(max_matrix_bytes):
        raise MeshValidationError(
            f"dense matrix footprint {matrix_bytes} bytes ({matrix_bytes / 1024.0**2:.2f} MB) "
            f"exceeds max_matrix_bytes={int(max_matrix_bytes)}"
        )
    bmin = verts_f.min(axis=0)
    bmax = verts_f.max(axis=0)
    report = MeshValidationReport(
        n_vertices=int(len(verts_f)),
        n_triangles=int(len(tris_i)),
        n_rwg_edges=int(len(edges)),
        min_area_m2=float(areas.min()),
        min_angle_deg=float(min_angles.min()),
        min_edge_m=min_edge,
        max_edge_m=max_edge,
        bbox_min_m=(float(bmin[0]), float(bmin[1]), float(bmin[2])),
        bbox_max_m=(float(bmax[0]), float(bmax[1]), float(bmax[2])),
        matrix_bytes=int(matrix_bytes),
        matrix_mb=matrix_bytes / (1024.0**2),
        warnings=tuple(warnings),
    )
    return edges, report


def find_feed_edge_nearest_xyz(
    vertices_m: np.ndarray,
    edges: list[RwgEdge],
    xyz_m: Sequence[float] | np.ndarray,
    *,
    max_dist_m: float | None = None,
) -> tuple[int, float]:
    """Return ``(edge_index, distance)`` of the RWG edge midpoint nearest ``xyz_m``."""
    if not edges:
        raise MeshValidationError("no RWG edges available for feed assignment")
    if max_dist_m is not None:
        try:
            md = float(max_dist_m)
        except (TypeError, ValueError) as exc:
            raise MeshValidationError(
                f"max_dist_m must be finite and >= 0, got {max_dist_m!r}"
            ) from exc
        if not math.isfinite(md) or md < 0.0:
            raise MeshValidationError(f"max_dist_m must be finite and >= 0, got {max_dist_m!r}")
    try:
        arr = np.asarray(xyz_m, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise MeshValidationError(
            f"feed xyz must be exactly 3 finite floats, got {xyz_m!r}"
        ) from exc
    if arr.shape != (3,):
        raise MeshValidationError(
            f"feed xyz must be exactly 3 finite floats, got shape {arr.shape} from {xyz_m!r}"
        )
    target = arr
    verts = np.asarray(vertices_m, dtype=np.float64)
    if not np.isfinite(target).all():
        raise MeshValidationError(f"feed xyz must be finite, got {xyz_m!r}")
    best_idx, best_dist = -1, math.inf
    for i, e in enumerate(edges):
        mid = 0.5 * (verts[e.u] + verts[e.v])
        dist = float(np.linalg.norm(mid - target))
        if dist < best_dist:
            best_idx, best_dist = i, dist
    limit = float(max_dist_m) if max_dist_m is not None else max(e.length for e in edges)
    if best_dist > limit:
        raise MeshValidationError(
            f"nearest RWG edge midpoint is {best_dist:.6e} m from feed xyz "
            f"{target.tolist()}, exceeding max_dist_m={limit:.6e} m"
        )
    return best_idx, best_dist


def find_bridge_feed_edges(
    triangles: np.ndarray,
    edges: list[RwgEdge],
    groups: Mapping[str, list[int]],
    group_a: str,
    group_b: str,
) -> list[int]:
    """Locate interior RWG edges bridging ``group_a`` and ``group_b``."""
    if group_a == group_b:
        raise MeshValidationError(f"bridge groups must differ, got {group_a!r} twice")
    if group_a not in groups or group_b not in groups:
        raise MeshValidationError(
            f"bridge groups {group_a!r} and {group_b!r} must both be present; "
            f"available groups: {sorted(groups)}"
        )
    if not edges:
        raise MeshValidationError("no RWG edges available for bridge feed detection")
    set_a = set(groups[group_a])
    set_b = set(groups[group_b])
    # Direct interior edges shared between set_a and set_b.
    result: list[int] = []
    for i, e in enumerate(edges):
        if e.t_plus < 0 or e.t_minus < 0:
            continue
        if (e.t_plus in set_a and e.t_minus in set_b) or (e.t_plus in set_b and e.t_minus in set_a):
            result.append(i)
    if result:
        return result
    # Bridge: non-(A/B) component touching both A and B; return its
    # interior edges to A/B and between bridge triangles.
    adjacency: dict[int, set[int]] = {}
    edge_by_pair: dict[tuple[int, int], int] = {}
    for i, e in enumerate(edges):
        if e.t_plus >= 0 and e.t_minus >= 0:
            adjacency.setdefault(e.t_plus, set()).add(e.t_minus)
            adjacency.setdefault(e.t_minus, set()).add(e.t_plus)
            edge_by_pair[(min(e.t_plus, e.t_minus), max(e.t_plus, e.t_minus))] = i
    def _reachable_bridge(seeds: set[int]) -> set[int]:
        visited: set[int] = set()
        stack = list(seeds)
        while stack:
            cur = stack.pop()
            for nb in adjacency.get(cur, set()):
                if nb in set_a or nb in set_b or nb in visited:
                    continue
                visited.add(nb)
                stack.append(nb)
        return visited

    bridge = _reachable_bridge(set_a) & _reachable_bridge(set_b)
    if bridge:
        for (a, b), i in edge_by_pair.items():
            if (
                (a in bridge and b in set_a)
                or (b in bridge and a in set_a)
                or (a in bridge and b in set_b)
                or (b in bridge and a in set_b)
                or (a in bridge and b in bridge)
            ):
                result.append(i)
    if not result:
        raise MeshValidationError(
            f"no shared bridge RWG edge found between groups {group_a!r} and {group_b!r}"
        )
    return sorted(result)


def encode_mesh_arrays_b64(vertices_m: np.ndarray, triangles: np.ndarray) -> tuple[str, str]:
    """Encode vertices (``<f8``) and triangles (``<i4``) as zlib+base64."""
    raw_v = np.asarray(vertices_m)
    if raw_v.ndim != 2 or raw_v.shape[1] != 3:
        raise MeshValidationError(f"vertices_m must have shape (N, 3), got {raw_v.shape}")
    if not np.issubdtype(raw_v.dtype, np.number):
        raise MeshValidationError(f"vertices_m must be numeric, got dtype {raw_v.dtype}")
    verts = np.ascontiguousarray(raw_v.astype("<f8"))
    if not np.isfinite(verts).all():
        raise MeshValidationError("vertices_m contains non-finite values")
    raw_t = np.asarray(triangles)
    if raw_t.ndim != 2 or raw_t.shape[1] != 3:
        raise MeshValidationError(f"triangles must have shape (M, 3), got {raw_t.shape}")
    if not np.issubdtype(raw_t.dtype, np.integer):
        raise MeshValidationError(f"triangles must have integer dtype, got {raw_t.dtype}")
    if raw_t.size and (int(raw_t.min()) < 0 or int(raw_t.max()) > 2**31 - 1):
        raise MeshValidationError("triangles values must be in [0, 2**31 - 1]")
    tris = np.ascontiguousarray(raw_t.astype("<i4"))

    def enc(arr: np.ndarray) -> str:
        return base64.b64encode(zlib.compress(arr.tobytes(order="C"), level=6)).decode("ascii")

    return enc(verts), enc(tris)


def decode_mesh_arrays_b64(vertices_b64: str, triangles_b64: str) -> tuple[np.ndarray, np.ndarray]:
    """Decode arrays produced by :func:`encode_mesh_arrays_b64`."""

    def decode(payload: str, name: str, itemsize: int) -> bytes:
        try:
            raw = base64.b64decode(payload, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise MeshValidationError(f"invalid base64 in {name}: {exc}") from exc
        try:
            data = zlib.decompress(raw)
        except zlib.error as exc:
            raise MeshValidationError(f"invalid zlib payload in {name}: {exc}") from exc
        if len(data) % (3 * itemsize) != 0:
            raise MeshValidationError(
                f"malformed {name} buffer: {len(data)} bytes not divisible by {3 * itemsize}"
            )
        return data

    vdata = decode(vertices_b64, "vertices_b64", 8)
    tdata = decode(triangles_b64, "triangles_b64", 4)
    verts = np.frombuffer(vdata, dtype="<f8").reshape(-1, 3).astype(np.float64)
    tris = np.frombuffer(tdata, dtype="<i4").reshape(-1, 3).astype(np.int64)
    return np.ascontiguousarray(verts), np.ascontiguousarray(tris)


def _facet_normal(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    n = np.cross(b - a, c - a)
    norm = np.linalg.norm(n)
    return n / norm if norm > 0 else np.zeros(3)


def export_stl_ascii(
    vertices_m: np.ndarray, triangles: np.ndarray, *, unit: str = "m", name: str = "emfieldbench"
) -> str:
    """Export an ASCII STL, scaling meters into ``unit``."""
    scale = _check_unit(unit)
    verts_raw = np.asarray(vertices_m)
    if verts_raw.ndim != 2 or verts_raw.shape[1] != 3:
        raise MeshValidationError(f"vertices_m must have shape (N, 3), got {verts_raw.shape}")
    tris_arr = np.asarray(triangles)
    if tris_arr.ndim != 2 or tris_arr.shape[1] != 3:
        raise MeshValidationError(f"triangles must have shape (M, 3), got {tris_arr.shape}")
    verts = verts_raw.astype(np.float64) / scale
    lines = [f"solid {name}"]
    for tri in tris_arr:
        pts = [verts[int(i)] for i in tri]
        n = _facet_normal(*pts)
        lines.append(f"  facet normal {n[0]:.17g} {n[1]:.17g} {n[2]:.17g}")
        lines.append("    outer loop")
        for p in pts:
            lines.append(f"      vertex {p[0]:.17g} {p[1]:.17g} {p[2]:.17g}")
        lines.append("    endloop")
        lines.append("  endfacet")
    lines.append(f"endsolid {name}")
    return "\n".join(lines) + "\n"


def export_stl_binary(vertices_m: np.ndarray, triangles: np.ndarray, *, unit: str = "m") -> bytes:
    """Export a binary STL (80-byte header + 50-byte records)."""
    scale = _check_unit(unit)
    verts_raw = np.asarray(vertices_m)
    if verts_raw.ndim != 2 or verts_raw.shape[1] != 3:
        raise MeshValidationError(f"vertices_m must have shape (N, 3), got {verts_raw.shape}")
    tris = np.asarray(triangles)
    if tris.ndim != 2 or tris.shape[1] != 3:
        raise MeshValidationError(f"triangles must have shape (M, 3), got {tris.shape}")
    verts = verts_raw.astype(np.float64) / scale
    out = bytearray(b"emfieldbench".ljust(80, b"\x00")[:80])
    out += struct.pack("<I", len(tris))
    for tri in tris:
        pts = [verts[int(i)] for i in tri]
        n = _facet_normal(*pts)
        out += struct.pack("<12fH", *(float(x) for x in (*n, *pts[0], *pts[1], *pts[2])), 0)
    return bytes(out)


def export_obj(
    vertices_m: np.ndarray,
    triangles: np.ndarray,
    *,
    unit: str = "m",
    groups: Mapping[str, list[int]] | None = None,
) -> str:
    """Export OBJ with 1-based faces and optional ``g`` blocks."""
    scale = _check_unit(unit)
    verts_raw = np.asarray(vertices_m)
    if verts_raw.ndim != 2 or verts_raw.shape[1] != 3:
        raise MeshValidationError(f"vertices_m must have shape (N, 3), got {verts_raw.shape}")
    tris = np.asarray(triangles)
    if tris.ndim != 2 or tris.shape[1] != 3:
        raise MeshValidationError(f"triangles must have shape (M, 3), got {tris.shape}")
    verts = verts_raw.astype(np.float64) / scale
    lines = [f"v {p[0]:.17g} {p[1]:.17g} {p[2]:.17g}" for p in verts]
    if groups:
        grouped: set[int] = set()
        for name, idxs in groups.items():
            lines.append(f"g {name}")
            for ti in idxs:
                grouped.add(int(ti))
                lines.append("f " + " ".join(str(int(i) + 1) for i in tris[int(ti)]))
        ungrouped = [ti for ti in range(len(tris)) if ti not in grouped]
        if ungrouped:
            lines.append("g default")
            for ti in ungrouped:
                lines.append("f " + " ".join(str(int(i) + 1) for i in tris[ti]))
    else:
        for tri in tris:
            lines.append("f " + " ".join(str(int(i) + 1) for i in tri))
    return "\n".join(lines) + "\n"


def mesh_edge_bounds(
    vertices_m: np.ndarray, triangles: np.ndarray
) -> tuple[float, float, float]:
    """Return ``(min_edge_m, max_edge_m, max_extent_m)`` for a triangle mesh."""
    v = np.asarray(vertices_m, dtype=np.float64)
    t = np.asarray(triangles, dtype=np.int64)
    if v.size == 0 or t.size == 0:
        return 0.0, 0.0, 0.0
    e0 = np.linalg.norm(v[t[:, 1]] - v[t[:, 0]], axis=1)
    e1 = np.linalg.norm(v[t[:, 2]] - v[t[:, 1]], axis=1)
    e2 = np.linalg.norm(v[t[:, 0]] - v[t[:, 2]], axis=1)
    all_e = np.concatenate((e0, e1, e2))
    all_e = all_e[np.isfinite(all_e) & (all_e > 0.0)]
    if all_e.size == 0:
        return 0.0, 0.0, 0.0
    extent = float(np.max(v.max(axis=0) - v.min(axis=0)))
    return float(all_e.min()), float(all_e.max()), max(extent, float(all_e.max()))


def parse_filename_freq_hz(path: str | Path) -> float | None:
    """Extract an optional frequency hint (e.g. ``5800mhz`` / ``2.45ghz``) from a filename."""
    stem = Path(str(path)).stem
    m = _FREQ_HINT_RE.search(stem)
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2).lower()
    mult = {"khz": 1e3, "mhz": 1e6, "ghz": 1e9}[unit]
    f_hz = val * mult
    return f_hz if (1e5 <= f_hz <= 3e11) else None


def suggest_mesh_freq_hz(
    path: str | Path,
    vertices_m: np.ndarray,
    triangles: np.ndarray,
) -> float | None:
    """Estimate a valid RWG solve frequency [Hz] from filename hint or mesh dimensions."""
    min_e, max_e, max_ext = mesh_edge_bounds(vertices_m, triangles)
    if min_e <= 0.0 or max_e <= 0.0:
        return None
    f_lo = C0 / (1900.0 * min_e)
    f_hi = C0 / (2.05 * max_e)
    if f_lo > f_hi:
        return None
    hint = parse_filename_freq_hz(path)
    if hint is not None and f_lo <= hint <= f_hi:
        return hint
    f_pref_hi = min(f_hi, C0 / (6.5 * max_e))
    upper = f_pref_hi if f_pref_hi >= f_lo else f_hi
    f_geom = C0 / (2.0 * max(max_ext, 1e-6))
    chosen = max(f_lo, min(upper, f_geom))
    chosen = max(1e5, min(3e11, chosen))
    return round(chosen / 1e5) * 1e5


def scale_imported_mesh_surface(
    surface_dict: Mapping[str, Any],
    factor: float = 1.0,
    *,
    scale_x: float | None = None,
    scale_y: float | None = None,
    scale_z: float | None = None,
) -> dict[str, Any]:
    """Return a copy of an ``imported_mesh`` surface dict with vertices scaled.

    Supports uniform scaling via ``factor`` as well as per-axis anisotropic scaling
    via ``scale_x``, ``scale_y``, ``scale_z``. Preserves storage format (plain
    ``vertices_m``/``triangles`` or compressed ``vertices_b64``/``triangles_b64``)
    and all feeds/transforms/metadata.
    """
    f = float(factor)
    sx = f if scale_x is None else float(scale_x)
    sy = f if scale_y is None else float(scale_y)
    sz = f if scale_z is None else float(scale_z)
    for label, val in (("factor", f), ("scale_x", sx), ("scale_y", sy), ("scale_z", sz)):
        if not (math.isfinite(val) and val > 0.0):
            raise MeshValidationError(f"{label} must be finite and > 0, got {val!r}")
    scale_vec = np.array([sx, sy, sz], dtype=np.float64)
    out = dict(surface_dict)
    use_b64 = bool(out.get("vertices_b64") is not None and out.get("triangles_b64") is not None)
    if use_b64:
        verts, tris = decode_mesh_arrays_b64(str(out["vertices_b64"]), str(out["triangles_b64"]))
        verts_scaled = np.asarray(verts, dtype=np.float64) * scale_vec[None, :]
        vb64, tb64 = encode_mesh_arrays_b64(verts_scaled, tris)
        out["vertices_b64"] = vb64
        out["triangles_b64"] = tb64
        out.pop("vertices_m", None)
        out.pop("triangles", None)
    elif out.get("vertices_m") is not None:
        verts = np.asarray(out["vertices_m"], dtype=np.float64)
        out["vertices_m"] = (verts * scale_vec[None, :]).tolist()
    else:
        raise MeshValidationError("imported_mesh surface has no vertices_m or vertices_b64")
    return out
