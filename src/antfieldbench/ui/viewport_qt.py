"""M8i embeddable 3D viewport (View tab), M9g 3D endpoint dragging,
and quantitative radiation-pattern scene rendering.

Embeds a pyvistaqt render window when the platform provides OpenGL;
otherwise degrades honestly (visible reason label + the scene data and
quantitative metrics are still held and inspectable — offscreen test
gates validate the scene arrays, options, and edit path without a window).
Qt/VTK stay confined to ui/.

M9g edit doctrine (documented, not incidental): the edit MATH —
handle projection, screen->world drag on the view plane, guarded
commit — is pure data and fully gated headless; the VTK interactor
style, where windowed GL exists, only forwards pointer events into
that same path.
"""
from __future__ import annotations

import contextlib
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import QEvent, QObject, Qt, QTimer
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from .theme import DARK_PALETTE
from .view3d import ground_plane_scene, reference_net_scene

_VTK_FONT_CACHE: dict[bool, str | None] = {}


def _vtk_unicode_font(bold: bool = False) -> str | None:
    """Resolve a bundled TrueType font file with full Greek/Unicode coverage
    (``λ``, ``θ``, ``φ``, ``µ``, ``Ω``, ``°``) for VTK 3D labels & colorbars."""
    if bold in _VTK_FONT_CACHE:
        return _VTK_FONT_CACHE[bold]
    fname = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    found: str | None = None
    with contextlib.suppress(Exception):
        import matplotlib

        cand = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / fname
        if cand.is_file():
            found = str(cand)
    _VTK_FONT_CACHE[bold] = found
    return found


def _apply_vtk_unicode_font(pl) -> None:
    """Apply the Unicode TrueType font file to all active VTK scalar bars so
    symbols like ``µA``, ``Eθ``, ``Eφ``, and ``λ`` render crisply."""
    fpath = _vtk_unicode_font(bold=False)
    if not fpath:
        return
    with contextlib.suppress(Exception):
        for sb in getattr(pl, "scalar_bars", {}).values():
            for tp in (sb.GetTitleTextProperty(), sb.GetLabelTextProperty()):
                tp.SetFontFamily(4)  # VTK_FONT_FILE
                tp.SetFontFile(fpath)

PICK_RADIUS_PX = 12.0
PICK_WIRE_PX = 12.0


def _point_to_seg_dist2(px: float, py: float, x1: float, y1: float,
                        x2: float, y2: float) -> float:
    """Squared 2D distance from point (px, py) to segment (x1, y1)-(x2, y2)."""
    dx, dy = x2 - x1, y2 - y1
    l2 = dx * dx + dy * dy
    if l2 <= 1e-12:
        return (px - x1) ** 2 + (py - y1) ** 2
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / l2))
    qx, qy = x1 + t * dx, y1 + t * dy
    return (px - qx) ** 2 + (py - qy) ** 2

VALID_MESH_STYLES = ("solid", "net", "triangulated", "wireframe")
CMAP_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "v3d_cmap_grp_uniform",
        ("inferno", "plasma", "viridis", "magma", "cividis"),
    ),
    (
        "v3d_cmap_grp_em",
        ("turbo", "jet", "rainbow", "nipy_spectral", "Spectral_r"),
    ),
    (
        "v3d_cmap_grp_div",
        ("RdYlBu_r", "coolwarm", "hot", "gnuplot2", "YlGnBu"),
    ),
)
VALID_CMAPS: tuple[str, ...] = tuple(
    cm for _grp_key, items in CMAP_GROUPS for cm in items
)

DEFAULT_DISPLAY_OPTIONS: dict[str, Any] = {
    "mesh_style": "net",
    "cmap": "inferno",
    "show_axes_net": True,
    "show_peaks": True,
    "show_antenna": True,
    "show_ground": True,
    "show_sources": True,
    "focus_antenna": False,
    "translucent": False,
    "parallel_projection": False,
}


def format_current_scale(max_amp: float, *, lang: str = "en") -> tuple[float, str]:
    """Choose a human-readable engineering unit (A / mA / µA / nA) for ``|I|``."""
    ru = lang == "ru"
    v = abs(float(max_amp)) if math.isfinite(max_amp) else 0.0
    if v >= 1.0:
        return 1.0, ("А" if ru else "A")
    if v >= 1e-3 or v == 0.0:
        return 1e3, ("мА" if ru else "mA")
    if v >= 1e-6:
        return 1e6, ("мкА" if ru else "µA")
    return 1e9, ("нА" if ru else "nA")


def format_current_value(amp: float, *, lang: str = "en") -> str:
    """Format a current magnitude in Amperes into A / mA / µA / nA."""
    scale, unit = format_current_scale(amp, lang=lang)
    return f"{float(amp) * scale:.4g} {unit}"


def format_surface_current_scale(
    max_a_per_m: float, *, lang: str = "en"
) -> tuple[float, str]:
    """Engineering unit for 3D surface current density ``|J_s|`` [A/m]."""
    scale, base = format_current_scale(max_a_per_m, lang=lang)
    return scale, f"{base}/{'м' if lang == 'ru' else 'm'}"


def format_surface_current_value(a_per_m: float, *, lang: str = "en") -> str:
    scale, unit = format_surface_current_scale(a_per_m, lang=lang)
    return f"{float(a_per_m) * scale:.4g} {unit}"


def _pack_wire_blocks(
    blocks: list[Any], *, current_scale: float | None = None
) -> Any | None:
    """Pack multiple wire ``pv.PolyData`` polylines into a single ``PolyData``
    so VTK renders 1 actor instead of N separate OpenGL tube actors."""
    import pyvista as pv

    if not blocks:
        return None
    pts_list: list[np.ndarray] = []
    lines_list: list[np.ndarray] = []
    cur_list: list[np.ndarray] = []
    offset = 0
    for blk in blocks:
        pts = np.asarray(blk.points, dtype=float)
        if pts.shape[0] == 0 or blk.n_cells == 0:
            continue
        raw_lines = np.asarray(blk.lines, dtype=np.int64)
        # Each cell in wires_scene is [2, i, i+1]; shift vertex indices safely
        n_pts = pts.shape[0]
        shifted = raw_lines.copy()
        pos = 0
        while pos < shifted.size:
            cnt = int(shifted[pos])
            shifted[pos + 1:pos + 1 + cnt] += offset
            pos += 1 + cnt
        pts_list.append(pts)
        lines_list.append(shifted)
        if current_scale is not None and "|I|" in blk.cell_data:
            cur_list.append(
                np.asarray(blk.cell_data["|I|"], dtype=float) * current_scale
            )
        offset += n_pts
    if not pts_list:
        return None
    merged = pv.PolyData(
        np.vstack(pts_list), lines=np.concatenate(lines_list)
    )
    if current_scale is not None and cur_list:
        merged.cell_data["|I|"] = np.concatenate(cur_list)
    return merged


def _format_ground_hud_bit(scene: dict[str, Any], ru: bool) -> str | None:
    gmode = str(scene.get("ground_mode", "free"))
    alt = scene.get("altitude_m")
    lam = scene.get("wavelength_m")
    if gmode == "free":
        return None
    g_lbl = "Земля" if ru else "Ground"
    if gmode == "real":
        eps = scene.get("ground_eps_r")
        sig = scene.get("ground_sigma_s_per_m")
        if eps is not None and sig is not None:
            g_str = (f"{g_lbl}: {'реал.' if ru else 'real'} "
                     f"(εr={eps:g}, σ={sig * 1e3:g} mS/m)")
        else:
            g_str = f"{g_lbl}: {'реал.' if ru else 'real'}"
    else:
        g_str = f"{g_lbl}: PEC"
    if alt is not None:
        z0 = float(alt[0]) - float(scene.get("ground_z", 0.0))
        if lam and lam > 0.0:
            g_str += f" · h={z0:.3g} {'м' if ru else 'm'} ({z0 / lam:.2f} λ)"
        else:
            g_str += f" · h={z0:.3g} {'м' if ru else 'm'}"
    return g_str


def _format_orient_hud_bit(scene: dict[str, Any], ru: bool) -> str | None:
    st = scene.get("orient_state")
    ang = scene.get("orient_angle_deg")
    if st is None or ang is None or not math.isfinite(float(ang)):
        return None
    lbl = "Ориент." if ru else "Orient"
    if st == "parallel":
        return f"{lbl}: ∥ {'земле' if ru else 'ground'} ({ang:.0f}°)"
    if st == "perpendicular":
        return f"{lbl}: ⊥ {'земле' if ru else 'ground'} ({ang:.0f}°)"
    return f"{lbl}: ∠ {ang:.0f}°"


def format_scene_summary(scene: dict[str, Any] | None,
                         lang: str = "en") -> str:
    """Return a concise quantitative readout for the 3D HUD bar."""
    ru = lang == "ru"
    if scene is None:
        return ("Нет данных 3D-сцены — нажмите «Расчёт» или выберите пресет"
                if ru else "No 3D scene yet — press Solve or pick a preset")
    kind = scene.get("kind")
    if kind == "pattern":
        gmax = scene.get("gmax_dbi")
        gfloor = scene.get("gfloor_dbi")
        pzen = scene.get("peak_zenith_deg")
        paz = scene.get("peak_azimuth_deg")
        fb = scene.get("fb_db")
        haz = scene.get("hpbw_az_deg")
        hel = scene.get("hpbw_el_deg")
        n_az = scene.get("n_az", 0)
        n_zen = scene.get("n_zen", 0)
        sz = scene.get("step_zen_deg", 0.0)
        pol_mode = str(scene.get("pol_mode", "total"))
        raw_unit = str(scene.get("scalar_unit", "dBi"))
        db_unit = ("дБи" if (ru and raw_unit == "dBi") else raw_unit)
        parts: list[str] = []
        if gmax is not None and math.isfinite(gmax):
            lbl = "Макс" if ru else "Max"
            pol_tag = "" if pol_mode in ("total", "ar") else f" ({pol_mode.upper()})"
            max_unit = ("дБи" if ru else "dBi") if pol_mode == "ar" else db_unit
            parts.append(f"{lbl}{pol_tag}: {gmax:+.2f} {max_unit}")
        p_sense = scene.get("peak_pol_sense")
        p_ar = scene.get("peak_ar_db")
        if p_sense:
            pol_lbl = "Пол." if ru else "Pol"
            if p_ar is not None and math.isfinite(float(p_ar)):
                parts.append(f"{pol_lbl}: {p_sense} (AR {float(p_ar):.1f} dB)")
            else:
                parts.append(f"{pol_lbl}: {p_sense}")
        if pzen is not None and paz is not None:
            el_deg = 90.0 - float(pzen)
            lbl = "Пик" if ru else "Peak"
            parts.append(f"{lbl}: θ={pzen:.0f}° (el {el_deg:+.0f}°) φ={paz:.0f}°")
        if gfloor is not None and math.isfinite(gfloor):
            lbl = "Порог" if ru else "Floor"
            fl_unit = ("дБи" if ru else "dBi") if pol_mode == "ar" else db_unit
            parts.append(f"{lbl}: {gfloor:+.1f} {fl_unit}")
        if fb is not None and math.isfinite(fb):
            parts.append(f"F/B: {fb:.1f} {'дБ' if ru else 'dB'}")
        bw_bits = []
        if haz is not None and math.isfinite(haz):
            bw_bits.append(f"Az {haz:.0f}°")
        if hel is not None and math.isfinite(hel):
            bw_bits.append(f"El {hel:.0f}°")
        if bw_bits:
            parts.append("HPBW: " + " / ".join(bw_bits))
        sl = scene.get("sidelobes") or []
        if sl:
            top_sl = sl[0]["gain_dbi"]
            lbl = "Бок. леп." if ru else "Sidelobe"
            parts.append(f"{lbl}: {top_sl:+.1f} {db_unit}")
        if n_az and n_zen:
            lbl = "Сетка" if ru else "Grid"
            step_s = f"{sz:g}° " if sz else ""
            parts.append(f"{lbl}: {step_s}({n_az}×{n_zen})")
        g_bit = _format_ground_hud_bit(scene, ru)
        if g_bit:
            parts.append(g_bit)
        o_bit = _format_orient_hud_bit(scene, ru)
        if o_bit:
            parts.append(o_bit)
        return "  ·  ".join(parts)

    if kind == "wires":
        nw = scene.get("n_wires", 0)
        ns = scene.get("n_segments", 0)
        imax = scene.get("max_current_a")
        bbox = scene.get("bbox_m")
        parts = [
            f"{'Проводов' if ru else 'Wires'}: {nw}",
            f"{'Сегментов' if ru else 'Segments'}: {ns}",
        ]
        if imax is not None and math.isfinite(imax):
            parts.append(f"max |I|: {format_current_value(imax, lang=lang)}")
        if bbox and any(v > 0 for v in bbox):
            if max(bbox) < 0.5:
                parts.append(
                    f"{'Габариты' if ru else 'Extent'}: "
                    f"{bbox[0] * 1e3:.1f}×{bbox[1] * 1e3:.1f}×"
                    f"{bbox[2] * 1e3:.1f} {'мм' if ru else 'mm'}"
                )
            else:
                parts.append(
                    f"{'Габариты' if ru else 'Extent'}: "
                    f"{bbox[0]:.2f}×{bbox[1]:.2f}×{bbox[2]:.2f} "
                    f"{'м' if ru else 'm'}"
                )
        n_feeds = int(scene.get("n_feeds", 0) or 0)
        n_loads = int(scene.get("n_loads", 0) or 0)
        if n_loads > 0 or n_feeds > 1:
            parts.append(
                f"{'Ист.' if ru else 'Feeds'}: {n_feeds}"
            )
            parts.append(
                f"{'Нагр.' if ru else 'Loads'}: {n_loads}"
            )
        g_bit = _format_ground_hud_bit(scene, ru)
        if g_bit:
            parts.append(g_bit)
        o_bit = _format_orient_hud_bit(scene, ru)
        if o_bit:
            parts.append(o_bit)
        return "  ·  ".join(parts)

    if kind == "surface":
        nt = scene.get("n_triangles", 0)
        ne = scene.get("n_edges", 0)
        jmax = scene.get("max_j_a_per_m")
        bbox = scene.get("bbox_m")
        parts = [
            f"{'Треугольников' if ru else 'Triangles'}: {nt}",
            f"{'Рёбер RWG' if ru else 'RWG edges'}: {ne}",
        ]
        if jmax is not None and math.isfinite(jmax):
            parts.append(
                f"max |J_s|: {format_surface_current_value(jmax, lang=lang)}"
            )
        if bbox and any(v > 0 for v in bbox):
            if max(bbox) < 0.5:
                parts.append(
                    f"{'Габариты' if ru else 'Extent'}: "
                    f"{bbox[0] * 1e3:.1f}×{bbox[1] * 1e3:.1f}×"
                    f"{bbox[2] * 1e3:.1f} {'мм' if ru else 'mm'}"
                )
            else:
                parts.append(
                    f"{'Габариты' if ru else 'Extent'}: "
                    f"{bbox[0]:.2f}×{bbox[1]:.2f}×{bbox[2]:.2f} "
                    f"{'м' if ru else 'm'}"
                )
        g_bit = _format_ground_hud_bit(scene, ru)
        if g_bit:
            parts.append(g_bit)
        o_bit = _format_orient_hud_bit(scene, ru)
        if o_bit:
            parts.append(o_bit)
        return "  ·  ".join(parts)

    return ""


def _ground_colors(
    gmode: str,
    is_dark: bool,
    *,
    eps_r: float | None = None,
    sigma_s_per_m: float | None = None,
) -> tuple[str, str, float]:
    if gmode == "real":
        from ..model.ground_presets import ground_preset_colors

        return ground_preset_colors(eps_r, sigma_s_per_m, is_dark)
    if gmode == "perfect":
        return (
            ("#3A6E8C" if is_dark else "#5B92B5"),
            ("#5FA8D3" if is_dark else "#3D7396"),
            0.23 if is_dark else 0.20,
        )
    return (
        ("#4A5264" if is_dark else "#9AA3B5"),
        ("#636E85" if is_dark else "#7D8799"),
        0.13 if is_dark else 0.14,
    )


def _compute_wires_world_bounds(
    scene: dict[str, Any] | None,
    options: dict[str, Any] | None = None,
) -> tuple[tuple[float, float, float, float, float, float],
           tuple[float, float, float], float] | None:
    """Return ``(bounds_6, center_3, radius)`` for a ``wires`` / ``surface``
    scene, including the visible ground plane when active."""
    if not scene or scene.get("kind") not in ("wires", "surface"):
        return None
    wb = scene.get("wire_bounds")
    if wb is None:
        return None
    x0, x1, y0, y1, z0, z1 = (float(v) for v in wb)
    opts = options or DEFAULT_DISPLAY_OPTIONS
    focus_ant = bool(opts.get("focus_antenna", False))
    gmode = str(scene.get("ground_mode", "free"))
    if focus_ant:
        span_ant = max(x1 - x0, y1 - y0, z1 - z0, 1e-5)
        pad = 0.10 * span_ant
        x0, x1 = x0 - pad, x1 + pad
        y0, y1 = y0 - pad, y1 + pad
        z0, z1 = z0 - pad, z1 + pad
    elif opts.get("show_ground", True) and gmode != "free":
        gz = float(scene.get("ground_z", 0.0))
        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
        span_xy = max(x1 - x0, y1 - y0)
        span_3d = max(span_xy, z1 - z0, 1e-5)
        h_clear = z0 - gz
        if h_clear > 25.0 * span_3d:
            z_vis = z0 - 1.35 * span_3d
            half = 0.95 * span_3d
        else:
            z_vis = gz
            alt_span = max(abs(z0 - gz), abs(z1 - gz))
            half = min(
                max(0.75 * span_xy, 0.35 * alt_span, 0.5 * span_3d),
                6.0 * span_3d,
            )
        x0 = min(x0, cx - half)
        x1 = max(x1, cx + half)
        y0 = min(y0, cy - half)
        y1 = max(y1, cy + half)
        z0 = min(z0, z_vis)
        z1 = max(z1, z_vis)
    c = (0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1))
    rad = 0.5 * math.sqrt(
        (x1 - x0) ** 2 + (y1 - y0) ** 2 + (z1 - z0) ** 2
    )
    return (x0, x1, y0, y1, z0, z1), c, max(rad, 1e-5)


def _compute_pattern_world_bounds(
    scene: dict[str, Any] | None,
    options: dict[str, Any] | None = None,
) -> tuple[tuple[float, float, float, float, float, float],
           tuple[float, float, float], float] | None:
    """Return ``(bounds_6, center_3, radius)`` for a ``pattern`` scene.

    When ground (``perfect`` or ``real``) is active, frames strictly the
    upper hemisphere (``z >= 0``) so the focal point shifts upward into the
    half-sphere lobe center instead of staying pinned at ``z = 0``.
    """
    if not scene or scene.get("kind") != "pattern":
        return None
    rmax = max(float(scene.get("rmax", 1.0)), 0.1)
    gmode = str(scene.get("ground_mode", "free"))
    mesh = scene.get("mesh")
    if mesh is not None and hasattr(mesh, "bounds") and mesh.n_points > 0:
        mx0, mx1, my0, my1, mz0, mz1 = (float(v) for v in mesh.bounds)
    else:
        mx0, mx1, my0, my1 = -rmax, rmax, -rmax, rmax
        mz0, mz1 = (0.0 if gmode != "free" else -rmax), rmax

    if gmode != "free":
        z0 = 0.0
        z1 = max(mz1, 0.50 * rmax)
        x0 = min(mx0, -0.80 * rmax)
        x1 = max(mx1, 0.80 * rmax)
        y0 = min(my0, -0.80 * rmax)
        y1 = max(my1, 0.80 * rmax)
    else:
        x0 = min(mx0, -rmax)
        x1 = max(mx1, rmax)
        y0 = min(my0, -rmax)
        y1 = max(my1, rmax)
        z0 = min(mz0, -rmax)
        z1 = max(mz1, rmax)
    c = (0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1))
    rad = 0.5 * math.sqrt(
        (x1 - x0) ** 2 + (y1 - y0) ** 2 + (z1 - z0) ** 2
    )
    return (x0, x1, y0, y1, z0, z1), c, max(rad, 0.1)


def _compute_scene_world_bounds(
    scene: dict[str, Any] | None,
    options: dict[str, Any] | None = None,
) -> tuple[tuple[float, float, float, float, float, float],
           tuple[float, float, float], float] | None:
    if not scene:
        return None
    if scene.get("kind") in ("wires", "surface"):
        return _compute_wires_world_bounds(scene, options)
    if scene.get("kind") == "pattern":
        return _compute_pattern_world_bounds(scene, options)
    return None


def _compute_peak_camera_pose(
    scene: dict[str, Any] | None,
    options: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Compute a comfortable close-up camera pose centered on the main
    radiation lobe peak (Pattern 3D) or tightly on the antenna (Wires/Currents).
    """
    if not scene:
        return None
    kind = str(scene.get("kind") or "")
    if kind in ("wires", "surface"):
        wb = _compute_wires_world_bounds(
            scene, {**(options or DEFAULT_DISPLAY_OPTIONS), "focus_antenna": True}
        )
        if wb is None:
            return None
        c = np.asarray(wb[1], dtype=float)
        rad = max(float(wb[2]), 1e-5)
        d_vec = np.array([1.0, 0.85, 0.58], dtype=float)
        d_vec /= float(np.linalg.norm(d_vec))
        pos = c + d_vec * (2.8 * rad)
        return {
            "position": tuple(float(v) for v in pos),
            "focal_point": tuple(float(v) for v in c),
            "view_up": (0.0, 0.0, 1.0),
            "view_angle": 30.0,
            "parallel_scale": float(rad * 1.1),
        }
    if kind != "pattern":
        return None
    rmax = max(float(scene.get("rmax", 1.0)), 0.1)
    gmode = str(scene.get("ground_mode", "free"))
    pxyz_raw = scene.get("peak_xyz")
    if pxyz_raw is not None:
        pxyz = np.asarray(pxyz_raw, dtype=float)
    else:
        pxyz = np.array([rmax, 0.0, 0.35 * rmax], dtype=float)
    pnorm = float(np.linalg.norm(pxyz))
    p_dir = (pxyz / pnorm) if pnorm > 1e-9 else np.array([1.0, 0.0, 0.3])

    # Place orbit pivot directly inside the main lobe (above ground if ground active)
    focal = 0.45 * pxyz
    if gmode != "free":
        focal[2] = max(float(focal[2]), 0.28 * rmax)

    # Position camera at an oblique 3/4 inspection angle relative to the peak lobe
    horiz = math.hypot(float(p_dir[0]), float(p_dir[1]))
    if horiz < 0.2:
        # Peak points straight up/down along Z -> comfortable 3/4 oblique angle
        cam_az = math.radians(35.0)
        cam_el = math.radians(24.0 if p_dir[2] >= 0 else -24.0)
    else:
        peak_az = math.atan2(float(p_dir[1]), float(p_dir[0]))
        peak_el = math.asin(float(np.clip(p_dir[2], -1.0, 1.0)))
        cam_az = peak_az + math.radians(34.0)
        cam_el = float(np.clip(
            peak_el + math.radians(14.0),
            math.radians(10.0 if gmode != "free" else -65.0),
            math.radians(65.0),
        ))
    eye_dir = np.array([
        math.cos(cam_el) * math.cos(cam_az),
        math.cos(cam_el) * math.sin(cam_az),
        math.sin(cam_el),
    ], dtype=float)
    dist = 2.05 * rmax
    pos = focal + eye_dir * dist
    return {
        "position": tuple(float(v) for v in pos),
        "focal_point": tuple(float(v) for v in focal),
        "view_up": (0.0, 0.0, 1.0),
        "view_angle": 30.0,
        "parallel_scale": float(0.72 * rmax),
    }


def _apply_pattern_iso_camera(
    pl,
    pb_info: tuple[tuple[float, float, float, float, float, float],
                   tuple[float, float, float], float],
    *,
    upper_hemi: bool,
) -> None:
    """Place the 3D Pattern camera deterministically without PyVista's additive
    elevation drift: low-oblique upper-hemisphere framing over ground (18° el,
    tighter distance, focal point at half-sphere vertical center) or classic
    isometric full-sphere framing in free space (24° el)."""
    _bounds, center, rad = pb_info
    c = np.asarray(center, dtype=float)
    r = max(float(rad), 0.1)
    az = math.radians(38.0)
    el = math.radians(18.0 if upper_hemi else 24.0)
    eye = np.array([
        math.cos(el) * math.cos(az),
        math.cos(el) * math.sin(az),
        math.sin(el),
    ], dtype=float)
    dist = (2.65 if upper_hemi else 2.85) * r
    cam = pl.camera
    cam.focal_point = tuple(float(v) for v in c)
    cam.position = tuple(float(v) for v in (c + eye * dist))
    if hasattr(cam, "up"):
        cam.up = (0.0, 0.0, 1.0)
    else:
        cam.SetViewUp(0.0, 0.0, 1.0)
    cam.view_angle = 30.0
    cam.parallel_scale = float(r * (0.92 if upper_hemi else 1.0))
    pl.reset_camera_clipping_range()


def _apply_pan_delta(
    state: dict[str, Any],
    dx_frac: float,
    dy_frac: float,
    *,
    parallel_projection: bool = False,
) -> dict[str, Any]:
    """Shift both camera ``position`` and ``focal_point`` together in screen
    right/up space so the scene pans freely without pinning to the origin."""
    pos = np.asarray(state["position"], dtype=float)
    fp = np.asarray(state["focal_point"], dtype=float)
    up_v = np.asarray(state["view_up"], dtype=float)
    fwd = fp - pos
    dist = float(np.linalg.norm(fwd))
    if dist < 1e-12:
        return dict(state)
    fwd /= dist
    right = np.cross(fwd, up_v)
    rn = float(np.linalg.norm(right))
    if rn < 1e-9:
        right = np.array([1.0, 0.0, 0.0], dtype=float)
    else:
        right /= rn
    cam_up = np.cross(right, fwd)
    if parallel_projection:
        span = 2.0 * max(float(state.get("parallel_scale", 1.0)), 1e-4)
    else:
        fov = math.radians(float(state.get("view_angle", 30.0)))
        span = 2.0 * dist * math.tan(0.5 * fov)
    shift = (float(dx_frac) * span) * right + (float(dy_frac) * span) * cam_up
    out = dict(state)
    out["position"] = tuple(float(v) for v in (pos + shift))
    out["focal_point"] = tuple(float(v) for v in (fp + shift))
    return out


def _add_rgb_axes_widget(pl, fg_txt: str) -> None:
    """Corner RGB orientation triad matching the modal editor axis colors."""
    try:
        pl.add_axes(
            x_color="#FF5A5F",
            y_color="#30D158",
            z_color="#5E9EFF",
            line_width=2,
            xlabel="X",
            ylabel="Y",
            zlabel="Z",
        )
    except TypeError:
        pl.add_axes(color=fg_txt)


def _add_origin_vector_basis(
    pl,
    wb_bounds: tuple[float, float, float, float, float, float] | None,
    *,
    fg_txt: str = "#ECEFF5",  # noqa: ARG001
    is_dark: bool = True,
) -> None:
    """Render subtle in-scene RGB +X / +Y / +Z vector basis at the world origin."""
    import pyvista as pv

    if wb_bounds is not None:
        span_x = float(wb_bounds[1] - wb_bounds[0])
        span_y = float(wb_bounds[3] - wb_bounds[2])
        span_z = float(wb_bounds[5] - wb_bounds[4])
        raw_span = max(span_x, span_y, span_z)
        max_span = raw_span if raw_span > 1e-9 else 1.0
    else:
        max_span = 1.0
    ax_len = max(0.16 * max_span, 1e-6)
    shaft_len = 0.90 * ax_len
    cone_h = 0.08 * ax_len
    cone_r = 0.022 * ax_len
    if is_dark:
        axes_spec = (
            ((1.0, 0.0, 0.0), "#B86A6E", "+X"),
            ((0.0, 1.0, 0.0), "#5A9E70", "+Y"),
            ((0.0, 0.0, 1.0), "#6B92C9", "+Z"),
        )
        lbl_color = "#7D8596"
    else:
        axes_spec = (
            ((1.0, 0.0, 0.0), "#C46E73", "+X"),
            ((0.0, 1.0, 0.0), "#5A9E72", "+Y"),
            ((0.0, 0.0, 1.0), "#658BC4", "+Z"),
        )
        lbl_color = "#7A8294"
    lbl_pts: list[list[float]] = []
    lbl_txts: list[str] = []
    for vec, col, lbl in axes_spec:
        dv = np.asarray(vec, dtype=float)
        with contextlib.suppress(Exception):
            pl.add_mesh(
                pv.Line((0.0, 0.0, 0.0), tuple(dv * shaft_len)),
                color=col,
                line_width=1.5,
                opacity=0.52,
                reset_camera=False,
            )
            pl.add_mesh(
                pv.Cone(
                    center=tuple(dv * (shaft_len + 0.5 * cone_h)),
                    direction=tuple(dv),
                    height=cone_h,
                    radius=cone_r,
                    resolution=16,
                ),
                color=col,
                opacity=0.52,
                smooth_shading=True,
                reset_camera=False,
            )
        lbl_pts.append((dv * (ax_len * 1.12)).tolist())
        lbl_txts.append(lbl)
    if lbl_pts:
        uf_reg = _vtk_unicode_font(bold=False)
        lbl_kw: dict[str, Any] = {"font_file": uf_reg} if uf_reg else {"bold": False}
        with contextlib.suppress(Exception):
            pl.add_point_labels(
                pv.PolyData(np.asarray(lbl_pts, dtype=float)),
                lbl_txts,
                font_size=8,
                text_color=lbl_color,
                point_size=0,
                shape=None,
                show_points=False,
                always_visible=False,
                **lbl_kw,
            )


def _grid_axis_kwargs(
    bounds: tuple[float, float, float, float, float, float] | None,
    *,
    color: str,
    font_size: int = 9,
) -> dict[str, Any]:
    """Build ``pl.show_grid`` kwargs with adaptive mm/m axis units and tick
    precision so small SHF/UHF antennas never round every tick to ``0.0``."""
    kw: dict[str, Any] = {"color": color, "font_size": font_size}
    if bounds is None:
        return kw
    x0, x1, y0, y1, z0, z1 = (float(v) for v in bounds)
    span = max(x1 - x0, y1 - y0, z1 - z0, 1e-9)
    kw["bounds"] = (x0, x1, y0, y1, z0, z1)
    if span < 0.5:
        # Display millimetres on small antennas (5.8 GHz, 2.45 GHz, 435 MHz)
        # while keeping the 3D scene world coordinates untouched in SI metres.
        kw["axes_ranges"] = (
            x0 * 1e3, x1 * 1e3,
            y0 * 1e3, y1 * 1e3,
            z0 * 1e3, z1 * 1e3,
        )
        kw["xtitle"] = "X [mm]"
        kw["ytitle"] = "Y [mm]"
        kw["ztitle"] = "Z [mm]"
        kw["fmt"] = "%.2f" if span < 0.01 else ("%.1f" if span < 0.1 else "%.0f")
    else:
        kw["xtitle"] = "X [m]"
        kw["ytitle"] = "Y [m]"
        kw["ztitle"] = "Z [m]"
        kw["fmt"] = "%.2f" if span < 5.0 else "%.1f"
    return kw


def _has_camera_pose(state: dict[str, Any] | None) -> bool:
    return bool(
        isinstance(state, dict)
        and state.get("position") is not None
        and state.get("focal_point") is not None
    )


def _adapt_camera_for_bounds(
    saved: dict[str, Any],
    old_bounds: tuple[tuple[float, float, float], float] | None,
    new_bounds: tuple[tuple[float, float, float], float] | None,
    *,
    ground_mode: str = "free",
) -> tuple[dict[str, Any], bool]:
    """Adapt a saved 3D camera pose when a scene shifts or rescales
    (e.g. changing altitude ``h`` or toggling ground).

    Preserves the user's viewing direction (azimuth/elevation/up) while
    re-centering and re-scaling distance cleanly so VTK never strands the
    camera at an old height or upside-down under a ground plane.
    Returns ``(camera_state, was_adapted)``.
    """
    if new_bounds is None or not _has_camera_pose(saved):
        return saved, False
    new_c = np.asarray(new_bounds[0], dtype=float)
    new_r = max(float(new_bounds[1]), 0.05)
    pos = np.asarray(saved["position"], dtype=float)
    fp = np.asarray(saved["focal_point"], dtype=float)
    v = pos - fp
    dist = float(np.linalg.norm(v))
    up_v = np.asarray(saved.get("view_up", (0.0, 0.0, 1.0)), dtype=float)
    is_grounded = str(ground_mode or "free") != "free"
    inverted_over_ground = is_grounded and (
        float(up_v[2]) < 0.15
        or (dist > 1e-9 and float(v[2]) / dist < -0.05)
    )
    if old_bounds is not None:
        old_c = np.asarray(old_bounds[0], dtype=float)
        old_r = max(float(old_bounds[1]), 0.05)
        shift = float(np.linalg.norm(new_c - old_c))
        ratio = new_r / old_r
        bounds_changed = (
            shift > 0.12 * max(old_r, new_r, 0.1)
            or ratio < 0.78
            or ratio > 1.28
        )
    else:
        old_r = new_r
        bounds_changed = False

    cam_stranded = (
        dist < 0.05 * new_r
        or dist > 20.0 * new_r
        or float(np.linalg.norm(fp - new_c)) > 4.0 * new_r
    )
    if not bounds_changed and not cam_stranded and not inverted_over_ground:
        return saved, False

    if dist > 1e-9:
        dir_hat = v / dist
    else:
        dir_hat = np.array([1.0, 1.0, 0.7], dtype=float)
        dir_hat /= float(np.linalg.norm(dir_hat))

    adapted = dict(saved)
    if inverted_over_ground:
        # Keep +Z strictly up and camera above the z = 0 ground plane
        dir_hat = np.array(
            [float(dir_hat[0]), float(dir_hat[1]), max(abs(float(dir_hat[2])), 0.34)],
            dtype=float,
        )
        dn = float(np.linalg.norm(dir_hat))
        if dn > 1e-9:
            dir_hat /= dn
        adapted["view_up"] = (0.0, 0.0, 1.0)

    # Preserve relative zoom when previous camera was reasonable; otherwise
    # use clean default framing distance (~3.6 × bounding radius).
    if not cam_stranded and old_bounds is not None:
        rel_zoom = float(np.clip(dist / max(old_r, 0.05), 1.8, 5.5))
    else:
        rel_zoom = 3.6
    new_pos = new_c + dir_hat * (rel_zoom * new_r)
    adapted["focal_point"] = tuple(float(x) for x in new_c)
    adapted["position"] = tuple(float(x) for x in new_pos)
    adapted["parallel_scale"] = float(new_r * 1.15)
    return adapted, True


def _add_ground_to_plotter(
    pl,
    scene: dict[str, Any],
    *,
    kind: str,
    is_dark: bool,
    fg_txt: str,
) -> None:
    import pyvista as pv

    gmode = str(scene.get("ground_mode", "free"))
    if gmode == "free":
        return
    gp = ground_plane_scene(
        kind=kind,
        ground_mode=gmode,
        rmax=float(scene.get("rmax", 1.0)),
        wire_bounds=scene.get("wire_bounds"),
        wire_segments=scene.get("wire_segments"),
        ground_z=float(scene.get("ground_z", 0.0)),
        wavelength_m=scene.get("wavelength_m"),
    )
    surf_col, grid_col, surf_op = _ground_colors(
        gmode,
        is_dark,
        eps_r=scene.get("ground_eps_r"),
        sigma_s_per_m=scene.get("ground_sigma_s_per_m"),
    )
    pl.add_mesh(
        gp["surface"],
        color=surf_col,
        opacity=surf_op,
        show_edges=False,
        lighting=False,
        reset_camera=False,
    )
    if gp["grid"] is not None and gp["grid"].n_points > 0:
        pl.add_mesh(
            gp["grid"],
            color=grid_col,
            line_width=1.0,
            opacity=0.52,
            reset_camera=False,
        )
    if gp.get("shadow") is not None and gp["shadow"].n_points > 0:
        sh_col = "#FFD60A" if is_dark else "#4A3219"
        pl.add_mesh(
            gp["shadow"],
            color=sh_col,
            line_width=2.6,
            opacity=0.82,
            reset_camera=False,
        )
    if gp.get("drop_lines") is not None and gp["drop_lines"].n_points > 0:
        pl.add_mesh(
            gp["drop_lines"],
            color=grid_col,
            line_width=1.2,
            opacity=0.62,
            reset_camera=False,
        )
    if gp["stem"] is not None:
        h_line_col = "#FFB340" if is_dark else "#D97706"
        h_txt_col = "#FFD166" if is_dark else "#92400E"
        h_bg_col = "#2A2110" if is_dark else "#FFF7E6"
        pl.add_mesh(
            gp["stem"],
            color=h_line_col,
            line_width=2.2,
            opacity=0.95,
            reset_camera=False,
        )
        if gp["stem_label"] is not None:
            lpt, ltxt = gp["stem_label"]
            uf_bold = _vtk_unicode_font(bold=True)
            lbl_kw: dict[str, Any] = {"font_file": uf_bold} if uf_bold else {"bold": True}
            with contextlib.suppress(Exception):
                pl.add_point_labels(
                    pv.PolyData(np.asarray([lpt], dtype=float)),
                    [ltxt],
                    font_size=9,
                    text_color=h_txt_col,
                    fill_shape=True,
                    shape="rounded_rect",
                    shape_color=h_bg_col,
                    shape_opacity=0.92,
                    point_size=0,
                    show_points=False,
                    always_visible=True,
                    **lbl_kw,
                )
    g_labels = gp.get("ground_labels") or []
    if g_labels:
        gl_pts = [pt for pt, _ in g_labels]
        gl_txts = [txt for _, txt in g_labels]
        uf_reg = _vtk_unicode_font(bold=False)
        gl_kw: dict[str, Any] = {"font_file": uf_reg} if uf_reg else {"bold": False}
        with contextlib.suppress(Exception):
            pl.add_point_labels(
                pv.PolyData(np.asarray(gl_pts, dtype=float)),
                gl_txts,
                font_size=8,
                text_color=grid_col,
                fill_shape=False,
                point_size=0,
                show_points=False,
                always_visible=True,
                **gl_kw,
            )


def render_scene_into_plotter(
    pl,
    scene: dict[str, Any],
    *,
    palette: dict[str, Any] | None = None,
    options: dict[str, Any] | None = None,
    handles: list[dict[str, Any]] | None = None,
    selected_wire_id: int | None = None,
    reset_camera: bool = True,
) -> None:
    """Render a ``view3d.*_scene`` dict into any PyVista plotter (live
    ``QtInteractor`` or offscreen ``pv.Plotter``) with quantitative
    colorbar, mesh/net/triangulation styles, coordinate scene, peak/sidelobe
    callouts, and optional scaled antenna wire overlay."""
    import pyvista as pv

    pal = palette or DARK_PALETTE
    is_dark = bool(pal.get("is_dark", True))
    opts = {**DEFAULT_DISPLAY_OPTIONS, **(options or {})}

    bg = pal.get("vp_bg", pal["plot_bg"])
    fg_txt = "#F2F4F8" if is_dark else "#1D1D1F"
    edge_col = "#181A22" if is_dark else "#2B303A"
    ring_col = "#4A5266" if is_dark else "#8E96A8"
    spoke_col = "#363C4D" if is_dark else "#B6BECE"
    mer_col = "#3A4256" if is_dark else "#A7B0C2"
    ant_col = "#4CE0FF" if is_dark else "#0055D4"

    pl.clear()
    with contextlib.suppress(Exception):
        pl.set_background(bg)
    with contextlib.suppress(Exception):
        if opts.get("parallel_projection", False):
            pl.enable_parallel_projection()
        else:
            pl.disable_parallel_projection()

    kind = scene.get("kind")
    if kind == "wires":
        cur_mag = scene.get("current_mag")
        has_cur = cur_mag is not None and len(cur_mag) > 0
        c_max = float(np.max(cur_mag)) if has_cur else 0.0
        cur_scale, cur_unit = (
            format_current_scale(c_max, lang="en") if has_cur else (1.0, "mA")
        )
        wire_ids = scene.get("wire_ids") or []
        sel_col = pal.get("lobe_stroke", "#FF6B5B")
        base_col = pal.get("accent", "#5E9EFF")

        unsel_cur_blks: list[Any] = []
        sel_cur_blks: list[Any] = []
        unsel_geo_blks: list[Any] = []
        sel_geo_blks: list[Any] = []
        for idx, block in enumerate(scene["blocks"]):
            wid = (int(wire_ids[idx]) if idx < len(wire_ids) else None)
            is_sel = (selected_wire_id is not None and wid is not None
                      and int(wid) == int(selected_wire_id))
            if "|I|" in block.cell_data:
                if is_sel:
                    sel_cur_blks.append(block)
                else:
                    unsel_cur_blks.append(block)
            else:
                if is_sel:
                    sel_geo_blks.append(block)
                else:
                    unsel_geo_blks.append(block)

        sbar_args = {
            "title": f"Current [{cur_unit}]\n",
            "vertical": True,
            "position_x": 0.024,
            "position_y": 0.14,
            "height": 0.72,
            "width": 0.06,
            "n_labels": 5,
            "fmt": "%.3g",
            "color": fg_txt,
            "title_font_size": 12,
            "label_font_size": 10,
        }
        cur_cmap = opts.get("cmap", "inferno")
        if cur_cmap not in VALID_CMAPS:
            cur_cmap = "inferno"
        clim_disp = [0.0, max(c_max * cur_scale, 1e-12)]
        first_bar = True
        for blks, lw in ((unsel_cur_blks, 4.0), (sel_cur_blks, 6.0)):
            packed = _pack_wire_blocks(blks, current_scale=cur_scale)
            if packed is not None:
                pl.add_mesh(
                    packed,
                    scalars="|I|",
                    cmap=cur_cmap,
                    clim=clim_disp,
                    show_edges=False,
                    render_lines_as_tubes=True,
                    line_width=lw,
                    show_scalar_bar=first_bar,
                    scalar_bar_args=sbar_args if first_bar else None,
                    reset_camera=False,
                )
                first_bar = False
        _apply_vtk_unicode_font(pl)
        for blks, col, lw in (
            (unsel_geo_blks, base_col, 3.2),
            (sel_geo_blks, sel_col, 5.5),
        ):
            packed = _pack_wire_blocks(blks)
            if packed is not None:
                pl.add_mesh(
                    packed,
                    color=col,
                    show_edges=False,
                    render_lines_as_tubes=True,
                    line_width=lw,
                    reset_camera=False,
                )

        if handles:
            unsel_h = []
            sel_h = []
            for h in handles:
                is_sel_h = (selected_wire_id is not None
                            and int(h["wire_id"]) == int(selected_wire_id))
                if is_sel_h:
                    sel_h.append(h["xyz"])
                else:
                    unsel_h.append(h["xyz"])
            if unsel_h:
                pl.add_points(
                    pv.PolyData(np.asarray(unsel_h, dtype=float)),
                    color="#FF453A",
                    render_points_as_spheres=True,
                    point_size=9,
                    reset_camera=False,
                )
            if sel_h:
                pl.add_points(
                    pv.PolyData(np.asarray(sel_h, dtype=float)),
                    color="#FFD60A",
                    render_points_as_spheres=True,
                    point_size=12,
                    reset_camera=False,
                )
        # Mark every wire with its exact #ID badge at midpoint
        wire_segs = scene.get("wire_segments") or []
        if wire_segs:
            unsel_pts, unsel_lbls = [], []
            sel_pts, sel_lbls = [], []
            for ws in wire_segs:
                wid = int(ws["wire_id"])
                lbl = f"#{wid}"
                if (selected_wire_id is not None
                        and wid == int(selected_wire_id)):
                    sel_pts.append(ws["mid"])
                    sel_lbls.append(lbl)
                else:
                    unsel_pts.append(ws["mid"])
                    unsel_lbls.append(lbl)
            if unsel_pts:
                dense_mesh = len(wire_segs) > 24
                if dense_mesh and len(unsel_pts) > 16:
                    # Keep dense multi-wire assemblies readable and avoid VTK
                    # vtkSelectVisiblePoints GL Z-buffer readbacks on macOS.
                    step_l = max(1, len(unsel_pts) // 16)
                    idxs = list(range(0, len(unsel_pts), step_l))
                    if (len(unsel_pts) - 1) not in idxs:
                        idxs.append(len(unsel_pts) - 1)
                    unsel_pts = [unsel_pts[i] for i in idxs]
                    unsel_lbls = [unsel_lbls[i] for i in idxs]
                with contextlib.suppress(Exception):
                    pl.add_point_labels(
                        pv.PolyData(np.asarray(unsel_pts, dtype=float)),
                        unsel_lbls,
                        font_size=8 if dense_mesh else 10,
                        bold=not dense_mesh,
                        text_color=fg_txt,
                        fill_shape=True,
                        shape="rounded_rect",
                        shape_color="#232630" if is_dark else "#FFFFFF",
                        shape_opacity=0.78 if dense_mesh else 0.86,
                        point_size=0,
                        show_points=False,
                        always_visible=True,
                    )
            if sel_pts:
                with contextlib.suppress(Exception):
                    pl.add_point_labels(
                        pv.PolyData(np.asarray(sel_pts, dtype=float)),
                        sel_lbls,
                        font_size=11,
                        bold=True,
                        text_color="#FFFFFF",
                        fill_shape=True,
                        shape="rounded_rect",
                        shape_color=sel_col,
                        shape_opacity=0.95,
                        point_size=0,
                        show_points=False,
                        always_visible=True,
                    )
        # Connected feed source & lumped load markers (batched, offset cleanly
        # from wire #ID midpoint badges)
        feed_markers = scene.get("feed_markers") or []
        load_markers = scene.get("load_markers") or []
        if opts.get("show_sources", True) and (feed_markers or load_markers):
            wb_raw = scene.get("wire_bounds")
            if wb_raw is not None:
                m_span = max(
                    float(wb_raw[1] - wb_raw[0]),
                    float(wb_raw[3] - wb_raw[2]),
                    float(wb_raw[5] - wb_raw[4]),
                    1e-5,
                )
            else:
                m_span = 1.0
            uf_b = _vtk_unicode_font(bold=True)
            mk_lbl_kw: dict[str, Any] = {"font_file": uf_b} if uf_b else {"bold": True}
            if feed_markers:
                f_pts = np.asarray([m["xyz"] for m in feed_markers], dtype=float)
                f_col = "#FF375F" if is_dark else "#E11D48"
                pl.add_points(
                    pv.PolyData(f_pts),
                    color=f_col,
                    render_points_as_spheres=True,
                    point_size=14,
                    reset_camera=False,
                )
                f_lpts = f_pts.copy()
                f_lpts[:, 2] += 0.045 * m_span
                with contextlib.suppress(Exception):
                    pl.add_point_labels(
                        pv.PolyData(f_lpts),
                        [str(m["label"]) for m in feed_markers],
                        font_size=9,
                        text_color="#FFFFFF",
                        fill_shape=True,
                        shape="rounded_rect",
                        shape_color=f_col,
                        shape_opacity=0.94,
                        point_size=0,
                        show_points=False,
                        always_visible=True,
                        **mk_lbl_kw,
                    )
            if load_markers:
                l_pts = np.asarray([m["xyz"] for m in load_markers], dtype=float)
                l_col = "#30D158" if is_dark else "#059669"
                pl.add_points(
                    pv.PolyData(l_pts),
                    color=l_col,
                    render_points_as_spheres=True,
                    point_size=13,
                    reset_camera=False,
                )
                l_lpts = l_pts.copy()
                l_lpts[:, 2] -= 0.045 * m_span
                with contextlib.suppress(Exception):
                    pl.add_point_labels(
                        pv.PolyData(l_lpts),
                        [str(m["label"]) for m in load_markers],
                        font_size=9,
                        text_color="#FFFFFF",
                        fill_shape=True,
                        shape="rounded_rect",
                        shape_color=l_col,
                        shape_opacity=0.94,
                        point_size=0,
                        show_points=False,
                        always_visible=True,
                        **mk_lbl_kw,
                    )
        focus_ant = bool(opts.get("focus_antenna", False))
        if opts.get("show_ground", True) and not focus_ant:
            _add_ground_to_plotter(
                pl, scene, kind="wires", is_dark=is_dark, fg_txt=fg_txt
            )
        wb_info = _compute_wires_world_bounds(scene, opts)
        if opts.get("show_axes_net", True):
            with contextlib.suppress(Exception):
                pl.show_grid(
                    **_grid_axis_kwargs(
                        wb_info[0] if wb_info is not None else None,
                        color=ring_col,
                        font_size=9,
                    )
                )
            _add_origin_vector_basis(
                pl,
                wb_info[0] if wb_info is not None else None,
                fg_txt=fg_txt,
                is_dark=is_dark,
            )
        _add_rgb_axes_widget(pl, fg_txt)
        if reset_camera:
            with contextlib.suppress(Exception):
                pl.view_isometric()
            if wb_info is not None:
                with contextlib.suppress(Exception):
                    pl.reset_camera(bounds=wb_info[0])
            else:
                pl.reset_camera()
        with contextlib.suppress(Exception):
            pl.reset_camera_clipping_range()
        return

    if kind == "surface":
        mesh = scene.get("mesh")
        if mesh is not None and mesh.n_points > 0:
            j_mag = scene.get("j_mag")
            has_j = j_mag is not None and len(j_mag) > 0 and "|J_s|" in mesh.cell_data
            if has_j:
                j_max = float(np.max(j_mag))
                j_scale, j_unit = format_surface_current_scale(j_max, lang="en")
                disp_mesh = mesh.copy(deep=True)
                disp_mesh.cell_data["|J_s|"] = (
                    np.asarray(j_mag, dtype=float) * j_scale
                )
                cur_cmap = opts.get("cmap", "inferno")
                if cur_cmap not in VALID_CMAPS:
                    cur_cmap = "inferno"
                sbar_args = {
                    "title": f"Js [{j_unit}]\n",
                    "vertical": True,
                    "position_x": 0.024,
                    "position_y": 0.14,
                    "height": 0.72,
                    "width": 0.06,
                    "n_labels": 5,
                    "fmt": "%.3g",
                    "color": fg_txt,
                    "title_font_size": 12,
                    "label_font_size": 10,
                }
                pl.add_mesh(
                    disp_mesh,
                    scalars="|J_s|",
                    cmap=cur_cmap,
                    clim=[0.0, max(j_max * j_scale, 1e-12)],
                    show_edges=True,
                    edge_color=edge_col,
                    line_width=0.7,
                    opacity=0.78 if opts.get("translucent", False) else 1.0,
                    show_scalar_bar=True,
                    scalar_bar_args=sbar_args,
                    reset_camera=False,
                )
                _apply_vtk_unicode_font(pl)
            else:
                metal_col = "#5B95D6" if is_dark else "#4A80C4"
                pl.add_mesh(
                    mesh,
                    color=metal_col,
                    show_edges=True,
                    edge_color=edge_col,
                    line_width=0.8,
                    opacity=0.72 if opts.get("translucent", False) else 0.96,
                    reset_camera=False,
                )
        focus_ant = bool(opts.get("focus_antenna", False))
        if opts.get("show_ground", True) and not focus_ant:
            _add_ground_to_plotter(
                pl, scene, kind="wires", is_dark=is_dark, fg_txt=fg_txt
            )
        wb_info = _compute_wires_world_bounds(scene, opts)
        if opts.get("show_axes_net", True):
            with contextlib.suppress(Exception):
                pl.show_grid(
                    **_grid_axis_kwargs(
                        wb_info[0] if wb_info is not None else None,
                        color=ring_col,
                        font_size=9,
                    )
                )
            _add_origin_vector_basis(
                pl,
                wb_info[0] if wb_info is not None else None,
                fg_txt=fg_txt,
                is_dark=is_dark,
            )
        _add_rgb_axes_widget(pl, fg_txt)
        if reset_camera:
            with contextlib.suppress(Exception):
                pl.view_isometric()
            if wb_info is not None:
                with contextlib.suppress(Exception):
                    pl.reset_camera(bounds=wb_info[0])
            else:
                pl.reset_camera()
        with contextlib.suppress(Exception):
            pl.reset_camera_clipping_range()
        return

    if kind != "pattern":
        return

    style = opts.get("mesh_style", "net")
    if style not in VALID_MESH_STYLES:
        style = "net"
    cmap = opts.get("cmap", "inferno")
    if cmap not in VALID_CMAPS:
        cmap = "inferno"
    translucent = bool(opts.get("translucent", False))
    opacity = 0.72 if translucent else 1.0

    gmax = float(scene["gmax_dbi"])
    db_floor = float(scene.get("db_floor", 20.0))
    gfloor = float(scene.get("gfloor_dbi", gmax - db_floor))
    rmin = float(scene.get("rmin", 0.25))
    rmax = float(scene.get("rmax", 1.0))

    n_az_grid = int(scene.get("n_az", 72))
    ultra_fine = n_az_grid >= 180
    fine_grid = n_az_grid >= 100

    edge_opacity = 1.0
    if style == "triangulated":
        geom = (scene.get("triangulated")
                or scene["mesh"].extract_surface(
                    algorithm="dataset_surface").triangulate())
        show_edges = True
        pv_style = "surface"
        edge_w = 0.45 if ultra_fine else (0.60 if fine_grid else 0.75)
        edge_opacity = 0.48 if ultra_fine else (0.72 if fine_grid else 0.85)
    elif style == "net":
        geom = (scene.get("surface")
                or scene["mesh"].extract_surface(algorithm="dataset_surface"))
        # Render the true surface quad grid natively via VTK polygon-offset
        # edges at every angular step (including 1°) so there is zero
        # z-fighting and adaptive edge_opacity keeps the colormap vivid.
        show_edges = True
        pv_style = "surface"
        edge_w = 0.55 if ultra_fine else (0.65 if fine_grid else 0.80)
        edge_opacity = 0.50 if ultra_fine else (0.72 if fine_grid else 0.88)
    elif style == "wireframe":
        geom = (scene.get("surface")
                or scene["mesh"].extract_surface(algorithm="dataset_surface"))
        show_edges = True
        pv_style = "wireframe"
        edge_w = 0.55 if ultra_fine else 1.15
    else:  # solid
        geom = scene.get("surface") or scene["mesh"]
        show_edges = False
        pv_style = "surface"
        edge_w = 0.0

    ar_mode = bool(scene.get("ar_mode", False))
    scalar_label = str(scene.get("scalar_label", "Gain [dBi]"))
    scalar_unit = str(scene.get("scalar_unit", "dBi"))
    clim = scene.get("clim") or [gfloor, gmax]
    cmap_use = cmap
    if ar_mode:
        # Reverse colormap for AR so 0 dB (pure CP) glows brightest!
        cand = cmap[:-2] if cmap.endswith("_r") else f"{cmap}_r"
        with contextlib.suppress(Exception):
            import matplotlib

            if cand in matplotlib.colormaps:
                cmap_use = cand

    sbar_args = {
        "title": f"{scalar_label}\n",
        "vertical": True,
        "position_x": 0.028,
        "position_y": 0.14,
        "height": 0.72,
        "width": 0.062,
        "n_labels": 6,
        "fmt": "%.1f" if ar_mode else "%+.1f",
        "color": fg_txt,
        "title_font_size": 12,
        "label_font_size": 10,
    }
    mesh_kw: dict[str, Any] = {
        "scalars": "gain_dbi",
        "cmap": cmap_use,
        "clim": clim,
        "style": pv_style,
        "show_edges": show_edges,
        "opacity": opacity,
        "smooth_shading": (style == "solid" or (style == "net" and ultra_fine)),
        "show_scalar_bar": True,
        "scalar_bar_args": sbar_args,
        "reset_camera": False,
    }
    if show_edges:
        mesh_kw["edge_color"] = edge_col
        mesh_kw["line_width"] = edge_w
        if pv_style == "surface":
            mesh_kw["edge_opacity"] = edge_opacity
    pl.add_mesh(geom, **mesh_kw)
    _apply_vtk_unicode_font(pl)

    # ---- Ground plane at z = 0 horizon (perfect PEC / real earth) ----
    if opts.get("show_ground", True):
        _add_ground_to_plotter(
            pl, scene, kind="pattern", is_dark=is_dark, fg_txt=fg_txt
        )

    # ---- Coordinate axes, equatorial dB rings, meridians & degree labels ----
    gmode_pat = str(scene.get("ground_mode", "free"))
    upper_hemi = gmode_pat != "free"
    if opts.get("show_axes_net", True):
        ref = reference_net_scene(
            rmin=rmin, rmax=rmax, db_floor=db_floor, gmax_dbi=gmax,
            unit="dBi" if ar_mode else scalar_unit,
            upper_hemisphere=upper_hemi,
        )
        pl.add_mesh(ref["axis_x"], color="#FF5A5F", line_width=2.0,
                    reset_camera=False)
        pl.add_mesh(ref["axis_y"], color="#30D158", line_width=2.0,
                    reset_camera=False)
        pl.add_mesh(ref["axis_z"], color="#5E9EFF", line_width=2.0,
                    reset_camera=False)
        pl.add_mesh(ref["eq_rings"], color=ring_col, line_width=1.3,
                    opacity=0.85, reset_camera=False)
        pl.add_mesh(ref["eq_spokes"], color=spoke_col, line_width=1.0,
                    opacity=0.65, reset_camera=False)
        pl.add_mesh(ref["meridian_rings"], color=mer_col, line_width=1.0,
                    opacity=0.55, reset_camera=False)

        lbl_pts = [p for p, _ in ref["axis_labels"]]
        lbl_txts = [t for _, t in ref["axis_labels"]]
        for p, t in ref["angle_labels"]:
            lbl_pts.append(p)
            lbl_txts.append(t)
        for p, t in ref["db_labels"]:
            lbl_pts.append(p)
            lbl_txts.append(t)
        uf_reg = _vtk_unicode_font(bold=False)
        ax_kw: dict[str, Any] = {"font_file": uf_reg} if uf_reg else {}
        with contextlib.suppress(Exception):
            pl.add_point_labels(
                pv.PolyData(np.asarray(lbl_pts, dtype=float)),
                lbl_txts,
                font_size=10,
                text_color=fg_txt,
                point_size=0,
                shape=None,
                show_points=False,
                always_visible=False,
                **ax_kw,
            )

    # ---- Peak & top sidelobe markers + quantitative 3D callouts ----
    if opts.get("show_peaks", True) and scene.get("peak_xyz") is not None:
        pxyz = np.asarray(scene["peak_xyz"], dtype=float)
        pzen = float(scene.get("peak_zenith_deg", 0.0))
        pel = 90.0 - pzen
        paz = float(scene.get("peak_azimuth_deg", 0.0))
        pl.add_points(
            pv.PolyData(pxyz[None, :]),
            color="#FFD60A",
            render_points_as_spheres=True,
            point_size=13,
            reset_camera=False,
        )
        # Offset callout slightly upward in Z (or horizontally when peak is
        # near zenith/nadir so the label stays clear of the top frame edge)
        peak_unit = "dBi" if ar_mode else scalar_unit
        if pzen < 18.0:
            pk_off = np.array([0.24 * rmax, 0.14 * rmax, -0.02 * rmax])
        elif pzen > 162.0:
            pk_off = np.array([0.24 * rmax, 0.14 * rmax, 0.04 * rmax])
        else:
            pk_off = np.array([0.0, 0.0, 0.16 * rmax])
        callout_pts = [pxyz * 1.04 + pk_off]
        callout_txts = [
            f"Max: {gmax:+.2f} {peak_unit}\nel={pel:+.0f}° az={paz:.0f}°"
        ]
        sl_pts = []
        for idx, lobe in enumerate((scene.get("sidelobes") or [])[:2], start=1):
            lxyz = np.asarray(lobe["xyz"], dtype=float)
            sl_pts.append(lxyz)
            lel = 90.0 - float(lobe["zenith_deg"])
            z_off = (0.16 if idx == 1 else -0.18) * rmax
            callout_pts.append(lxyz * 1.06 + np.array([0.0, 0.0, z_off]))
            callout_txts.append(
                f"SL{idx}: {lobe['gain_dbi']:+.1f} {peak_unit}\n"
                f"el={lel:+.0f}° az={lobe['azimuth_deg']:.0f}°"
            )
        if sl_pts:
            pl.add_points(
                pv.PolyData(np.asarray(sl_pts, dtype=float)),
                color="#30D158",
                render_points_as_spheres=True,
                point_size=9,
                reset_camera=False,
            )
        uf_bold = _vtk_unicode_font(bold=True)
        pk_kw: dict[str, Any] = {"font_file": uf_bold} if uf_bold else {"bold": True}
        with contextlib.suppress(Exception):
            pl.add_point_labels(
                pv.PolyData(np.asarray(callout_pts, dtype=float)),
                callout_txts,
                font_size=10,
                text_color=fg_txt,
                fill_shape=True,
                shape="rounded_rect",
                shape_color="#1E2028" if is_dark else "#FFFFFF",
                shape_opacity=0.84,
                point_size=0,
                show_points=False,
                always_visible=True,
                **pk_kw,
            )

    # ---- Scaled physical antenna wire or 3D solid surface overlay ----
    if opts.get("show_antenna", True) and scene.get("antenna_overlay") is not None:
        packed_ov = _pack_wire_blocks(list(scene["antenna_overlay"]))
        if packed_ov is not None:
            pl.add_mesh(
                packed_ov,
                color=ant_col,
                render_lines_as_tubes=True,
                line_width=3.5,
                reset_camera=False,
            )
    if opts.get("show_antenna", True) and scene.get("surface_overlay") is not None:
        pl.add_mesh(
            scene["surface_overlay"],
            color=ant_col,
            show_edges=True,
            edge_color=edge_col,
            line_width=0.75,
            opacity=0.92,
            reset_camera=False,
        )
    # ---- Distinct CAD-style Height dimension line + value label (NOT a wire) ----
    h_ind = scene.get("height_indicator")
    if (
        h_ind is not None
        and (opts.get("show_antenna", True) or opts.get("show_ground", True))
    ):
        h_line_col = "#FFB340" if is_dark else "#D97706"
        h_txt_col = "#FFD166" if is_dark else "#92400E"
        h_bg_col = "#2A2110" if is_dark else "#FFF7E6"
        pl.add_mesh(
            h_ind["lines"],
            color=h_line_col,
            line_width=2.4,
            opacity=0.96,
            reset_camera=False,
        )
        pl.add_points(
            pv.PolyData(np.asarray(h_ind["anchor_pts"], dtype=float)),
            color=h_line_col,
            render_points_as_spheres=True,
            point_size=7,
            reset_camera=False,
        )
        uf_bold = _vtk_unicode_font(bold=True)
        hi_kw: dict[str, Any] = {"font_file": uf_bold} if uf_bold else {"bold": True}
        with contextlib.suppress(Exception):
            pl.add_point_labels(
                pv.PolyData(np.asarray([h_ind["label_pos"]], dtype=float)),
                [str(h_ind["label_text"])],
                font_size=9,
                text_color=h_txt_col,
                fill_shape=True,
                shape="rounded_rect",
                shape_color=h_bg_col,
                shape_opacity=0.92,
                point_size=0,
                show_points=False,
                always_visible=True,
                **hi_kw,
            )

    _add_rgb_axes_widget(pl, fg_txt)
    if reset_camera:
        pb_info = _compute_pattern_world_bounds(scene, opts)
        if pb_info is not None:
            with contextlib.suppress(Exception):
                _apply_pattern_iso_camera(pl, pb_info, upper_hemi=upper_hemi)
        else:
            pl.reset_camera()
            with contextlib.suppress(Exception):
                pl.reset_camera_clipping_range()


class Viewport3D(QWidget):
    def __init__(self, parent=None, *,
                 palette: dict[str, Any] | None = None) -> None:
        super().__init__(parent)
        self._pal: dict[str, Any] = palette or DARK_PALETTE
        self._options: dict[str, Any] = dict(DEFAULT_DISPLAY_OPTIONS)
        self.scene: dict[str, Any] | None = None
        self.gl_ok = False
        self.gl_reason = ""
        self._plotter = None
        self._interactor = None
        self._edit_win = None          # workbench: provides doc + guards
        self._selected_wire_id: int | None = None
        self._camera_state_by_kind: dict[str, dict[str, Any]] = {}
        self._bounds_by_kind: dict[str, tuple[tuple[float, float, float], float]] = {}
        self._ground_mode_by_kind: dict[str, str] = {}
        self._last_reset_camera: bool = True
        self._drag: dict | None = None
        self._drag_axis_lock: str = "free"  # "free" | "x" | "y" | "z"
        self._nav_mode: str = "orbit"       # "orbit" | "pan"
        self._on_nav_mode_changed = None
        self._auto_snap_endpoints: bool = True
        self._snap_radius_px: float = 14.0
        self._drag_snapped_to: dict | None = None
        self._zoom_pending_log: float = 0.0
        self._zoom_timer = QTimer(self)
        self._zoom_timer.setInterval(16)
        self._zoom_timer.timeout.connect(self._step_smooth_zoom)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        try:
            from PySide6.QtGui import QGuiApplication

            if QGuiApplication.platformName() == "offscreen":
                # deterministic on every CI/test run: the offscreen
                # Qt platform provides no GL context; attempting VTK
                # there only fabricates half-broken plotters
                raise RuntimeError(
                    "offscreen Qt platform: no GL context")
            from pyvistaqt import QtInteractor

            interactor = QtInteractor(self)
            # pyvistaqt >= 0.9: the interactor IS the plotter
            # (older versions exposed .plotter); gate on the API
            # we actually call, never on a version assumption
            pl = getattr(interactor, "plotter", interactor)
            if not hasattr(pl, "add_mesh"):
                raise RuntimeError("VTK render window unavailable")
            self._plotter = pl
            self._interactor = interactor
            self.gl_ok = True
            self._apply_bg()
            lay.addWidget(interactor)
            self._install_smooth_wheel(interactor)
            self._install_drag_style()
        except Exception as exc:  # noqa: BLE001 — degrade honestly
            self.gl_ok = False
            self.gl_reason = f"{type(exc).__name__}: {exc}"
            lbl = QLabel(
                "3D viewport needs an OpenGL-capable platform "
                f"(offscreen/headless here: {self.gl_reason}).\n"
                "Scene data and quantitative 3D metrics are still computed "
                "and inspectable below.")
            lbl.setAlignment(Qt.AlignCenter)
            lbl.setWordWrap(True)
            lbl.setObjectName("MutedLabel")
            lay.addWidget(lbl)

    @property
    def display_options(self) -> dict[str, Any]:
        return dict(self._options)

    def set_display_options(self, **kwargs: Any) -> None:
        """Update 3D display options and re-render the current scene without
        re-running the solver."""
        changed = False
        for k, v in kwargs.items():
            if k in self._options and self._options[k] != v:
                self._options[k] = v
                changed = True
        if changed and self.scene is not None and self.gl_ok:
            self._render_current(reset_camera=False, prefer_live_camera=True)

    def set_palette(self, palette: dict[str, Any]) -> None:
        self._pal = palette
        self._apply_bg()
        if self.scene is not None and self.gl_ok:
            self._render_current(reset_camera=False, prefer_live_camera=True)

    def _apply_bg(self) -> None:
        if self.gl_ok and self._plotter is not None:
            with contextlib.suppress(Exception):
                self._plotter.set_background(
                    self._pal.get("vp_bg", self._pal["plot_bg"]))

    def capture_camera_state(self) -> dict[str, Any] | None:
        """Read the current 3D camera pose (position, focal_point, up,
        view_angle, parallel_scale) for state retention across re-solves."""
        if not self.gl_ok or self._plotter is None:
            return None
        try:
            cam = self._plotter.camera
            up_vec = getattr(cam, "up", None)
            if up_vec is None:
                up_vec = cam.GetViewUp()
            return {
                "position": tuple(float(v) for v in cam.position),
                "focal_point": tuple(float(v) for v in cam.focal_point),
                "view_up": tuple(float(v) for v in up_vec),
                "view_angle": float(cam.view_angle),
                "parallel_scale": float(cam.parallel_scale),
            }
        except Exception:  # noqa: BLE001
            return None

    def apply_camera_state(self, state: dict[str, Any] | None) -> None:
        """Restore a previously captured 3D camera pose without resetting."""
        if not self.gl_ok or self._plotter is None or not state:
            return
        with contextlib.suppress(Exception):
            cam = self._plotter.camera
            cam.position = state["position"]
            cam.focal_point = state["focal_point"]
            if hasattr(cam, "up"):
                cam.up = state["view_up"]
            else:
                cam.SetViewUp(*state["view_up"])
            cam.view_angle = float(state["view_angle"])
            cam.parallel_scale = float(state["parallel_scale"])
            self._plotter.renderer.ResetCameraClippingRange()

    def clear_saved_cameras(self) -> None:
        """Clear saved per-scene camera poses (used when loading a new project)."""
        self._camera_state_by_kind.clear()
        self._bounds_by_kind.clear()
        self._ground_mode_by_kind.clear()

    @property
    def nav_mode(self) -> str:
        return self._nav_mode

    def set_nav_mode(self, mode: str) -> None:
        """Switch left-drag interaction between ``'orbit'`` (rotate around
        focal point; right-drag pans) and ``'pan'`` (shift scene freely;
        right-drag rotates)."""
        norm = "pan" if str(mode or "").strip().lower() == "pan" else "orbit"
        if norm == self._nav_mode:
            return
        self._nav_mode = norm
        if self._interactor is not None:
            self._interactor.setCursor(
                Qt.CursorShape.OpenHandCursor
                if norm == "pan"
                else Qt.CursorShape.ArrowCursor
            )
        cb = self._on_nav_mode_changed
        if callable(cb):
            with contextlib.suppress(Exception):
                cb(norm)

    def pan_camera(self, dx_frac: float, dy_frac: float) -> bool:
        """Shift the 3D scene freely in screen right/up space (moves both
        camera position and focal point together)."""
        if not self.gl_ok or self._plotter is None:
            return False
        st = self.capture_camera_state()
        if st is None:
            return False
        shifted = _apply_pan_delta(
            st,
            dx_frac,
            dy_frac,
            parallel_projection=bool(
                self._options.get("parallel_projection", False)
            ),
        )
        self.apply_camera_state(shifted)
        with contextlib.suppress(Exception):
            self._plotter.render()
        if self.scene is not None:
            kind = str(self.scene.get("kind") or "")
            if kind:
                self._camera_state_by_kind[kind] = shifted
        return True

    def set_camera_view(self, view: str) -> None:
        """Snap camera to a standard orthographic/isometric projection or
        focus tightly on the main lobe Peak / upper hemisphere."""
        if not self.gl_ok or self._plotter is None:
            return
        pl = self._plotter
        with contextlib.suppress(Exception):
            if view == "peak":
                pose = _compute_peak_camera_pose(self.scene, self._options)
                if pose is not None:
                    self.apply_camera_state(pose)
                    pl.reset_camera_clipping_range()
                    pl.render()
                    if self.scene is not None:
                        kind = str(self.scene.get("kind") or "")
                        if kind:
                            self._camera_state_by_kind[kind] = pose
                    return

            if view == "xy":
                pl.view_xy()
            elif view == "xz":
                pl.view_xz()
            elif view == "yz":
                pl.view_yz()
            else:
                pl.view_isometric()

            sc_bounds = _compute_scene_world_bounds(self.scene, self._options)
            is_upper_pat = (
                self.scene is not None
                and self.scene.get("kind") == "pattern"
                and str(self.scene.get("ground_mode", "free")) != "free"
            )
            if sc_bounds is not None:
                if (self.scene is not None
                        and self.scene.get("kind") == "pattern"
                        and view not in ("xy", "xz", "yz")):
                    _apply_pattern_iso_camera(
                        pl, sc_bounds, upper_hemi=is_upper_pat
                    )
                else:
                    pl.reset_camera(bounds=sc_bounds[0])
                    if is_upper_pat and view in ("xz", "yz"):
                        pl.camera.focal_point = sc_bounds[1]
                        pl.camera.zoom(1.22)
            else:
                pl.reset_camera()
            pl.reset_camera_clipping_range()
            pl.render()
            if self.scene is not None:
                kind = str(self.scene.get("kind"))
                st = self.capture_camera_state()
                if st is not None:
                    self._camera_state_by_kind[kind] = st
                if sc_bounds is not None:
                    self._bounds_by_kind[kind] = (sc_bounds[1], sc_bounds[2])

    def scene_summary_text(self, lang: str = "en") -> str:
        return format_scene_summary(self.scene, lang=lang)

    def set_drag_axis_lock(self, axis: str) -> None:
        a = str(axis or "free").lower()
        self._drag_axis_lock = a if a in ("free", "x", "y", "z") else "free"

    def set_auto_snap_endpoints(self, enabled: bool) -> None:
        self._auto_snap_endpoints = bool(enabled)

    @property
    def selected_wire_id(self) -> int | None:
        return self._selected_wire_id

    def set_selected_wire(self, wire_id: int | None) -> None:
        new_id = int(wire_id) if wire_id is not None else None
        if new_id == self._selected_wire_id:
            return
        self._selected_wire_id = new_id
        if (self.gl_ok and self.scene is not None
                and self.scene.get("kind") == "wires"):
            self._render_current(reset_camera=False, prefer_live_camera=True)

    def _install_smooth_wheel(self, widget: QWidget) -> None:
        """Intercept Qt wheel/trackpad scroll and keyboard camera shortcuts
        for smooth zoom, arrow-key panning, Peak focus, and Orbit/Pan toggle."""
        vp = self

        class _SmoothWheelFilter(QObject):
            def eventFilter(self, obj, event):  # noqa: N802
                et = event.type()
                if et == QEvent.Type.Wheel:
                    px = event.pixelDelta().y()
                    ang = event.angleDelta().y()
                    if px != 0:
                        delta_log = float(px) * 0.0014
                    elif ang != 0:
                        delta_log = float(ang) * 0.00042
                    else:
                        return False
                    delta_log = max(-0.16, min(0.16, delta_log))
                    vp._queue_smooth_zoom(delta_log)
                    event.accept()
                    return True
                if et == QEvent.Type.KeyPress:
                    k = event.key()
                    step = 0.08
                    if k == Qt.Key.Key_Left:
                        vp.pan_camera(-step, 0.0)
                        event.accept()
                        return True
                    if k == Qt.Key.Key_Right:
                        vp.pan_camera(step, 0.0)
                        event.accept()
                        return True
                    if k == Qt.Key.Key_Up:
                        vp.pan_camera(0.0, step)
                        event.accept()
                        return True
                    if k == Qt.Key.Key_Down:
                        vp.pan_camera(0.0, -step)
                        event.accept()
                        return True
                    if k in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
                        vp._queue_smooth_zoom(0.14)
                        event.accept()
                        return True
                    if k == Qt.Key.Key_Minus:
                        vp._queue_smooth_zoom(-0.14)
                        event.accept()
                        return True
                    if k == Qt.Key.Key_R:
                        vp.set_camera_view("iso")
                        event.accept()
                        return True
                    if k == Qt.Key.Key_P:
                        vp.set_camera_view("peak")
                        event.accept()
                        return True
                    if k == Qt.Key.Key_Space:
                        vp.set_nav_mode(
                            "pan" if vp.nav_mode == "orbit" else "orbit"
                        )
                        event.accept()
                        return True
                return False

        self._wheel_filter = _SmoothWheelFilter(widget)
        widget.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        widget.installEventFilter(self._wheel_filter)

    def _queue_smooth_zoom(self, delta_log: float) -> None:
        self._zoom_pending_log = float(
            np.clip(self._zoom_pending_log + delta_log, -1.2, 1.2))
        if not self._zoom_timer.isActive():
            self._zoom_timer.start()

    def _step_smooth_zoom(self) -> None:
        if not self.gl_ok or self._plotter is None:
            self._zoom_pending_log = 0.0
            self._zoom_timer.stop()
            return
        if abs(self._zoom_pending_log) < 1e-4:
            self._zoom_pending_log = 0.0
            self._zoom_timer.stop()
            return
        step = self._zoom_pending_log * 0.34
        self._zoom_pending_log -= step
        with contextlib.suppress(Exception):
            self._plotter.camera.Zoom(math.exp(step))
            self._plotter.render()
            if self.scene is not None:
                kind = str(self.scene.get("kind"))
                st = self.capture_camera_state()
                if st is not None:
                    self._camera_state_by_kind[kind] = st
                wb_info = _compute_scene_world_bounds(self.scene, self._options)
                if wb_info is not None:
                    self._bounds_by_kind[kind] = (wb_info[1], wb_info[2])

    def set_edit_target(self, win) -> None:
        """Edits commit through the workbench's guarded path."""
        self._edit_win = win

    # -- pure edit path (GL-independent; gated headless) ---------------
    def _handles(self) -> list[dict]:
        if self.scene is None or self.scene.get("kind") != "wires":
            return []
        return self.scene.get("endpoints", [])

    def project(self, cam: dict, xyz) -> tuple[float, float]:
        """World point -> screen px (y down), using the camera basis."""
        f = np.asarray(cam["focal"], dtype=float)
        right = np.asarray(cam["right"], dtype=float)
        up = np.asarray(cam["up"], dtype=float)
        d = np.asarray(xyz, dtype=float) - f
        cx, cy = cam["center"]
        sx = cx + float(np.dot(d, right)) / cam["mpp"]
        sy = cy - float(np.dot(d, up)) / cam["mpp"]
        return sx, sy

    def pick_endpoint(self, cam: dict, sx: float, sy: float):
        best, bh = PICK_RADIUS_PX ** 2, None
        for h in self._handles():
            hx, hy = self.project(cam, h["xyz"])
            d2 = (hx - sx) ** 2 + (hy - sy) ** 2
            if d2 <= best:
                best, bh = d2, h
        return bh

    def pick_wire(self, cam: dict, sx: float, sy: float) -> int | None:
        """Pick the closest wire segment in screen coordinates (pure math,
        headless-testable)."""
        if self.scene is None or self.scene.get("kind") != "wires":
            return None
        best, best_wid = PICK_WIRE_PX ** 2, None
        for ws in self.scene.get("wire_segments", []):
            x1, y1 = self.project(cam, ws["p1"])
            x2, y2 = self.project(cam, ws["p2"])
            d2 = _point_to_seg_dist2(sx, sy, x1, y1, x2, y2)
            if d2 <= best:
                best, best_wid = d2, int(ws["wire_id"])
        return best_wid

    def select_wire_at(
        self,
        cam: dict,
        sx: float,
        sy: float,
        *,
        open_editor: bool = False,
    ) -> int | None:
        """Select the wire under screen point (sx, sy), sync its row in the
        workbench Geometry grid, and optionally open the modal wire editor."""
        wid = self.pick_wire(cam, sx, sy)
        if wid is None:
            return None
        self.set_selected_wire(wid)
        win = self._edit_win
        if win is not None:
            if hasattr(win, "select_wire_by_id"):
                win.select_wire_by_id(wid)
            if open_editor and hasattr(win, "edit_wire_by_id"):
                win.edit_wire_by_id(wid)
        return wid

    def begin_drag(self, handle: dict, sx: float, sy: float) -> None:
        self._drag = {"handle": handle, "sx0": sx, "sy0": sy,
                      "anchor": list(handle["xyz"])}
        self._drag_snapped_to = None

    def dragged_world(self, cam: dict, sx: float, sy: float):
        if self._drag is None:
            return None
        right = np.asarray(cam["right"], dtype=float)
        up = np.asarray(cam["up"], dtype=float)
        dx = (sx - self._drag["sx0"]) * cam["mpp"]
        dy = -(sy - self._drag["sy0"]) * cam["mpp"]
        delta = dx * right + dy * up
        lock = self._drag_axis_lock
        if lock == "x":
            delta = np.array([delta[0], 0.0, 0.0], dtype=float)
        elif lock == "y":
            delta = np.array([0.0, delta[1], 0.0], dtype=float)
        elif lock == "z":
            delta = np.array([0.0, 0.0, delta[2]], dtype=float)
        world = np.asarray(self._drag["anchor"], dtype=float) + delta

        # Magnetic auto-snap onto OTHER wires' endpoints -> exact-XYZ junction
        self._drag_snapped_to = None
        if self._auto_snap_endpoints:
            grabbed_wid = self._drag["handle"]["wire_id"]
            best_d2 = self._snap_radius_px ** 2
            best_h = None
            for h in self._handles():
                if h["wire_id"] == grabbed_wid:
                    continue
                hx, hy = self.project(cam, h["xyz"])
                d2 = (hx - sx) ** 2 + (hy - sy) ** 2
                if d2 <= best_d2:
                    best_d2, best_h = d2, h
            if best_h is not None:
                self._drag_snapped_to = best_h
                return [float(c) for c in best_h["xyz"]]
        return world.tolist()

    def commit_drag(self, cam: dict, sx: float, sy: float) -> bool:
        """Guarded commit of the drag through the workbench."""
        win = self._edit_win
        if win is None or win.doc is None or self._drag is None:
            self._drag = None
            return False
        world = self.dragged_world(cam, sx, sy)
        h = self._drag["handle"]
        self._drag = None
        if world is None:
            return False
        dd = win.doc.to_dict()
        key = "p1" if h["idx"] == 0 else "p2"
        hit = False
        for a in dd["antennas"]:
            for w in a["wires"]:
                if w["id"] == h["wire_id"]:
                    w[key]["x"], w[key]["y"], w[key]["z"] = (
                        float(world[0]), float(world[1]), float(world[2]))
                    hit = True
                    break
            if hit:
                break
        if not hit:
            win.log(f"error: 3d drag: wire {h['wire_id']} not in "
                    "document — nothing committed")
            return False
        return win.apply_candidate(
            dd, f"wire {h['wire_id']} endpoint dragged (3D)")

    # -- GL-only interactor wiring (forwards into the pure path) -------
    def _camera_descriptor(self) -> dict | None:
        if not self.gl_ok:
            return None
        try:
            cam = self._plotter.camera
            pos = np.asarray(cam.position, dtype=float)
            focal = np.asarray(cam.focal_point, dtype=float)
            up_raw = getattr(cam, "up", None)
            if up_raw is None:
                up_raw = cam.GetViewUp()
            viewup = np.asarray(up_raw, dtype=float)
            fwd = focal - pos
            dist = float(np.linalg.norm(fwd))
            fwd /= max(dist, 1e-12)
            right = np.cross(fwd, viewup)
            right /= max(float(np.linalg.norm(right)), 1e-12)
            up = np.cross(right, fwd)
            w, h = self._plotter.window_size
            fov = np.radians(float(cam.view_angle))
            mpp = 2.0 * np.tan(fov / 2.0) * dist / max(h, 1)
            return {"right": right, "up": up, "focal": focal,
                    "mpp": mpp, "center": (w / 2.0, h / 2.0)}
        except Exception:  # noqa: BLE001 — GL-state reads can fail
            return None

    def _install_drag_style(self) -> None:
        try:
            import vtk
        except Exception:  # noqa: BLE001
            return
        vp = self

        class _Style(vtk.vtkInteractorStyleTrackballCamera):
            def __init__(self) -> None:
                super().__init__()
                self._press_pos: tuple[float, float] | None = None
                self._last_click_t: float = 0.0
                self._last_click_wid: int | None = None

            def _top_left_pos(self) -> tuple[float, float]:
                pos = self.GetInteractor().GetEventPosition()
                _w, h = vp._plotter.window_size
                return float(pos[0]), float(h - pos[1])

            def OnLeftButtonDown(self, obj=None, ev=None):
                cam = vp._camera_descriptor()
                self._press_pos = None
                if cam is not None and vp.scene is not None \
                        and vp.scene.get("kind") == "wires":
                    sx, sy = self._top_left_pos()
                    self._press_pos = (sx, sy)
                    h = vp.pick_endpoint(cam, sx, sy)
                    if h is not None:
                        vp.set_selected_wire(h["wire_id"])
                        if vp._edit_win is not None and hasattr(
                                vp._edit_win, "select_wire_by_id"):
                            vp._edit_win.select_wire_by_id(h["wire_id"])
                        vp.begin_drag(h, sx, sy)
                        return  # swallow: camera stays still
                if vp._nav_mode == "pan":
                    self.FindPokedRenderer(*self.GetInteractor().GetEventPosition())
                    if self.GetCurrentRenderer() is not None:
                        self.StartPan()
                    return
                super().OnLeftButtonDown(obj, ev)

            def _record_camera(self) -> None:
                if vp.scene is not None:
                    st = vp.capture_camera_state()
                    if st is not None:
                        vp._camera_state_by_kind[
                            str(vp.scene.get("kind"))] = st

            def OnLeftButtonUp(self, obj=None, ev=None):
                if vp._drag is not None:
                    cam = vp._camera_descriptor()
                    sx, sy = self._top_left_pos()
                    if cam is not None:
                        vp.commit_drag(cam, sx, sy)
                        vp._plotter.render()
                    self._press_pos = None
                    return
                if vp._nav_mode == "pan":
                    self.EndPan()
                    self._record_camera()
                    self._press_pos = None
                    return
                super().OnLeftButtonUp(obj, ev)
                self._record_camera()
                if (self._press_pos is not None
                        and vp.scene is not None
                        and vp.scene.get("kind") == "wires"):
                    sx, sy = self._top_left_pos()
                    px, py = self._press_pos
                    self._press_pos = None
                    if math.hypot(sx - px, sy - py) <= 5.0:
                        cam = vp._camera_descriptor()
                        if cam is not None:
                            wid = vp.pick_wire(cam, sx, sy)
                            if wid is not None:
                                now = time.monotonic()
                                is_dbl = (
                                    wid == self._last_click_wid
                                    and (now - self._last_click_t) <= 0.45
                                )
                                self._last_click_t = now
                                self._last_click_wid = wid
                                vp.select_wire_at(
                                    cam, sx, sy, open_editor=is_dbl)

            def OnMiddleButtonUp(self, obj=None, ev=None):
                super().OnMiddleButtonUp(obj, ev)
                self._record_camera()

            def OnRightButtonDown(self, obj=None, ev=None):
                # Right-drag pans freely in Orbit mode (and orbits in Pan mode),
                # replacing VTK's redundant Dolly since scroll already zooms smoothly.
                self.FindPokedRenderer(*self.GetInteractor().GetEventPosition())
                if self.GetCurrentRenderer() is not None:
                    if vp._nav_mode == "pan":
                        self.StartRotate()
                    else:
                        self.StartPan()

            def OnRightButtonUp(self, obj=None, ev=None):
                if vp._nav_mode == "pan":
                    self.EndRotate()
                else:
                    self.EndPan()
                self._record_camera()

            def OnMouseMove(self, obj=None, ev=None):
                if vp._drag is not None:
                    return
                super().OnMouseMove(obj, ev)

            def OnMouseWheelForward(self, obj=None, ev=None):
                vp._queue_smooth_zoom(0.065)

            def OnMouseWheelBackward(self, obj=None, ev=None):
                vp._queue_smooth_zoom(-0.065)

        try:
            style = _Style()
            with contextlib.suppress(Exception):
                style.SetMouseWheelMotionFactor(0.18)
            self._plotter.enable_custom_interactor(style)
        except Exception as exc:  # noqa: BLE001 — honest: view stays usable
            self.drag_style_reason = f"3D drag interactor unavailable: {exc}"

    # -- rendering ------------------------------------------------------
    def _render_current(self, *, reset_camera: bool = True,
                        prefer_live_camera: bool = False) -> None:
        if not self.gl_ok or self._plotter is None or self.scene is None:
            return
        kind = str(self.scene.get("kind") or "")
        saved = None
        if not reset_camera:
            stored = self._camera_state_by_kind.get(kind)
            stored_ok = stored if _has_camera_pose(stored) else None
            saved = (
                self.capture_camera_state() or stored_ok
                if prefer_live_camera
                else stored_ok
            )
            if saved is None:
                reset_camera = True
            elif kind:
                self._camera_state_by_kind[kind] = saved
        wb_info = _compute_scene_world_bounds(self.scene, self._options)
        new_b = (wb_info[1], wb_info[2]) if wb_info is not None else None
        old_b = self._bounds_by_kind.get(kind) if kind else None

        render_scene_into_plotter(
            self._plotter,
            self.scene,
            palette=self._pal,
            options=self._options,
            handles=self._handles(),
            selected_wire_id=self._selected_wire_id,
            reset_camera=reset_camera,
        )
        if not reset_camera and saved is not None:
            cam_use, adapted = _adapt_camera_for_bounds(
                saved,
                old_b,
                new_b,
                ground_mode=str(self.scene.get("ground_mode", "free")),
            )
            self.apply_camera_state(cam_use)
            if adapted and kind:
                self._camera_state_by_kind[kind] = cam_use
        with contextlib.suppress(Exception):
            self._plotter.reset_camera_clipping_range()
            self._plotter.render()
        if new_b is not None and kind:
            self._bounds_by_kind[kind] = new_b
        if reset_camera and kind:
            st = self.capture_camera_state()
            if st is not None:
                self._camera_state_by_kind[kind] = st

    def show_scene(self, scene: dict[str, Any], *,
                   reset_camera: bool | None = None) -> None:
        """Install a scene from ``view3d.*_scene`` (always recorded;
        rendered only when GL exists).

        When ``reset_camera`` is ``None`` (the default), the camera pose
        (zoom, rotation, and pan) is preserved per scene kind across
        re-solves and mode switches, resetting only the first time a scene
        kind is shown for the current project.
        """
        prev_kind = (str(self.scene.get("kind") or "")
                     if self.scene is not None else "")
        if prev_kind:
            st = self.capture_camera_state()
            if st is not None:
                self._camera_state_by_kind[prev_kind] = st
            elif prev_kind not in self._camera_state_by_kind:
                # Track seen scene kinds in headless/offscreen mode too
                self._camera_state_by_kind[prev_kind] = {}

        new_kind = str(scene.get("kind") or "")
        kind_changed = bool(prev_kind and new_kind and prev_kind != new_kind)
        new_gmode = str(scene.get("ground_mode", "free"))
        prev_gmode = self._ground_mode_by_kind.get(new_kind)
        saved_cam = self._camera_state_by_kind.get(new_kind)
        has_saved = (
            _has_camera_pose(saved_cam)
            if self.gl_ok
            else (new_kind in self._camera_state_by_kind)
        )
        if reset_camera is None:
            # Switching between Free Space and PEC/Real ground changes the scene
            # between a full sphere and a grounded upper hemisphere: re-frame
            # cleanly right-side-up (+Z up) so free-space rotations never leave
            # the ground plane upside-down on top!
            gmode_crossed_free = (
                prev_gmode is not None
                and prev_gmode != new_gmode
                and (prev_gmode == "free" or new_gmode == "free")
            )
            saved_upside_down = bool(
                new_gmode != "free"
                and isinstance(saved_cam, dict)
                and saved_cam.get("view_up") is not None
                and (
                    float(saved_cam["view_up"][2]) < 0.15
                    or (
                        new_kind == "pattern"
                        and saved_cam.get("position") is not None
                        and float(saved_cam["position"][2]) < -0.05
                    )
                )
            )
            do_reset = (
                not has_saved
                or gmode_crossed_free
                or saved_upside_down
            )
        else:
            do_reset = bool(reset_camera)
            if not do_reset and kind_changed and not has_saved:
                do_reset = True
        if new_kind:
            self._ground_mode_by_kind[new_kind] = new_gmode
        self._last_reset_camera = do_reset
        self.scene = scene
        if not self.gl_ok and new_kind and new_kind not in self._camera_state_by_kind:
            self._camera_state_by_kind[new_kind] = {}
        if not self.gl_ok:
            return
        self._render_current(
            reset_camera=do_reset,
            prefer_live_camera=(prev_kind == new_kind and not do_reset),
        )
