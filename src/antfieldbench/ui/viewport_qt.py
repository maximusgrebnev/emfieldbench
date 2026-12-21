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
from typing import Any

import numpy as np
from PySide6.QtCore import QEvent, QObject, Qt, QTimer
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from .theme import DARK_PALETTE
from .view3d import reference_net_scene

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
VALID_CMAPS = ("inferno", "plasma", "viridis", "turbo", "coolwarm")

DEFAULT_DISPLAY_OPTIONS: dict[str, Any] = {
    "mesh_style": "net",
    "cmap": "inferno",
    "show_axes_net": True,
    "show_peaks": True,
    "show_antenna": True,
    "translucent": False,
}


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
        db_unit = "дБи" if ru else "dBi"
        parts: list[str] = []
        if gmax is not None and math.isfinite(gmax):
            lbl = "Макс" if ru else "Max"
            parts.append(f"{lbl}: {gmax:+.2f} {db_unit}")
        if pzen is not None and paz is not None:
            el_deg = 90.0 - float(pzen)
            lbl = "Пик" if ru else "Peak"
            parts.append(f"{lbl}: θ={pzen:.0f}° (el {el_deg:+.0f}°) φ={paz:.0f}°")
        if gfloor is not None and math.isfinite(gfloor):
            lbl = "Пол" if ru else "Floor"
            parts.append(f"{lbl}: {gfloor:+.1f} {db_unit}")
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
            parts.append(f"max |I|: {imax:.4g} A")
        if bbox and any(v > 0 for v in bbox):
            parts.append(
                f"{'Габариты' if ru else 'Extent'}: "
                f"{bbox[0]:.2f}×{bbox[1]:.2f}×{bbox[2]:.2f} {'м' if ru else 'm'}"
            )
        return "  ·  ".join(parts)

    return ""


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

    kind = scene.get("kind")
    if kind == "wires":
        cur_mag = scene.get("current_mag")
        has_cur = cur_mag is not None and len(cur_mag) > 0
        c_max = float(np.max(cur_mag)) if has_cur else 1.0
        wire_ids = scene.get("wire_ids") or []
        first_bar = True
        sel_col = pal.get("lobe_stroke", "#FF6B5B")
        base_col = pal.get("accent", "#5E9EFF")
        for idx, block in enumerate(scene["blocks"]):
            wid = (int(wire_ids[idx]) if idx < len(wire_ids) else None)
            is_sel = (selected_wire_id is not None and wid is not None
                      and int(wid) == int(selected_wire_id))
            if "|I|" in block.cell_data:
                sbar_args = {
                    "title": "|I| [A]",
                    "vertical": True,
                    "position_x": 0.02,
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
                    block,
                    scalars="|I|",
                    cmap=opts.get("cmap", "inferno"),
                    clim=[0.0, max(c_max, 1e-12)],
                    show_edges=False,
                    render_lines_as_tubes=True,
                    line_width=6.0 if is_sel else 4.0,
                    show_scalar_bar=first_bar,
                    scalar_bar_args=sbar_args if first_bar else None,
                )
                first_bar = False
            else:
                pl.add_mesh(
                    block,
                    color=sel_col if is_sel else base_col,
                    show_edges=False,
                    render_lines_as_tubes=True,
                    line_width=5.5 if is_sel else 3.2,
                )
        for h in (handles or []):
            is_sel_h = (selected_wire_id is not None
                        and int(h["wire_id"]) == int(selected_wire_id))
            pl.add_points(
                pv.PolyData(np.asarray([h["xyz"]], dtype=float)),
                color="#FFD60A" if is_sel_h else "#FF453A",
                render_points_as_spheres=True,
                point_size=12 if is_sel_h else 9,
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
                with contextlib.suppress(Exception):
                    pl.add_point_labels(
                        pv.PolyData(np.asarray(unsel_pts, dtype=float)),
                        unsel_lbls,
                        font_size=10,
                        bold=True,
                        text_color=fg_txt,
                        fill_shape=True,
                        shape="rounded_rect",
                        shape_color="#232630" if is_dark else "#FFFFFF",
                        shape_opacity=0.86,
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
        if opts.get("show_axes_net", True):
            with contextlib.suppress(Exception):
                pl.show_grid(color=ring_col, font_size=9)
        pl.add_axes(color=fg_txt)
        if reset_camera:
            pl.reset_camera()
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

    if style == "triangulated":
        geom = (scene.get("triangulated")
                or scene["mesh"].extract_surface(
                    algorithm="dataset_surface").triangulate())
        show_edges = True
        pv_style = "surface"
        edge_w = 0.75
    elif style == "net":
        geom = (scene.get("surface")
                or scene["mesh"].extract_surface(algorithm="dataset_surface"))
        show_edges = True
        pv_style = "surface"
        edge_w = 0.8
    elif style == "wireframe":
        geom = (scene.get("surface")
                or scene["mesh"].extract_surface(algorithm="dataset_surface"))
        show_edges = True
        pv_style = "wireframe"
        edge_w = 1.15
    else:  # solid
        geom = scene.get("surface") or scene["mesh"]
        show_edges = False
        pv_style = "surface"
        edge_w = 0.0

    sbar_args = {
        "title": "Gain [dBi]\n",
        "vertical": True,
        "position_x": 0.02,
        "position_y": 0.14,
        "height": 0.72,
        "width": 0.062,
        "n_labels": 6,
        "fmt": "%+.1f",
        "color": fg_txt,
        "title_font_size": 12,
        "label_font_size": 10,
    }
    mesh_kw: dict[str, Any] = {
        "scalars": "gain_dbi",
        "cmap": cmap,
        "clim": [gfloor, gmax],
        "style": pv_style,
        "show_edges": show_edges,
        "opacity": opacity,
        "smooth_shading": (style == "solid"),
        "show_scalar_bar": True,
        "scalar_bar_args": sbar_args,
    }
    if show_edges:
        mesh_kw["edge_color"] = edge_col
        mesh_kw["line_width"] = edge_w
    pl.add_mesh(geom, **mesh_kw)

    # ---- Coordinate axes, equatorial dB rings, meridians & degree labels ----
    if opts.get("show_axes_net", True):
        ref = reference_net_scene(
            rmin=rmin, rmax=rmax, db_floor=db_floor, gmax_dbi=gmax,
        )
        pl.add_mesh(ref["axis_x"], color="#FF5A5F", line_width=2.0)
        pl.add_mesh(ref["axis_y"], color="#30D158", line_width=2.0)
        pl.add_mesh(ref["axis_z"], color="#5E9EFF", line_width=2.0)
        pl.add_mesh(ref["eq_rings"], color=ring_col, line_width=1.3,
                    opacity=0.85)
        pl.add_mesh(ref["eq_spokes"], color=spoke_col, line_width=1.0,
                    opacity=0.65)
        pl.add_mesh(ref["meridian_rings"], color=mer_col, line_width=1.0,
                    opacity=0.55)

        lbl_pts = [p for p, _ in ref["axis_labels"]]
        lbl_txts = [t for _, t in ref["axis_labels"]]
        for p, t in ref["angle_labels"]:
            lbl_pts.append(p)
            lbl_txts.append(t)
        for p, t in ref["db_labels"]:
            lbl_pts.append(p)
            lbl_txts.append(t)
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
        )
        # Offset callout slightly upward in Z so it stays clear of +X/-X labels
        callout_pts = [pxyz * 1.06 + np.array([0.0, 0.0, 0.16 * rmax])]
        callout_txts = [
            f"Max: {gmax:+.2f} dBi\nel={pel:+.0f}° az={paz:.0f}°"
        ]
        sl_pts = []
        for idx, lobe in enumerate((scene.get("sidelobes") or [])[:2], start=1):
            lxyz = np.asarray(lobe["xyz"], dtype=float)
            sl_pts.append(lxyz)
            lel = 90.0 - float(lobe["zenith_deg"])
            z_off = (0.16 if idx == 1 else -0.18) * rmax
            callout_pts.append(lxyz * 1.06 + np.array([0.0, 0.0, z_off]))
            callout_txts.append(
                f"SL{idx}: {lobe['gain_dbi']:+.1f} dBi\n"
                f"el={lel:+.0f}° az={lobe['azimuth_deg']:.0f}°"
            )
        if sl_pts:
            pl.add_points(
                pv.PolyData(np.asarray(sl_pts, dtype=float)),
                color="#30D158",
                render_points_as_spheres=True,
                point_size=9,
            )
        with contextlib.suppress(Exception):
            pl.add_point_labels(
                pv.PolyData(np.asarray(callout_pts, dtype=float)),
                callout_txts,
                font_size=10,
                bold=True,
                text_color=fg_txt,
                fill_shape=True,
                shape="rounded_rect",
                shape_color="#1E2028" if is_dark else "#FFFFFF",
                shape_opacity=0.84,
                point_size=0,
                show_points=False,
                always_visible=True,
            )

    # ---- Scaled physical antenna wire overlay ----
    if opts.get("show_antenna", True) and scene.get("antenna_overlay") is not None:
        for block in scene["antenna_overlay"]:
            pl.add_mesh(
                block,
                color=ant_col,
                render_lines_as_tubes=True,
                line_width=3.5,
            )

    pl.add_axes(color=fg_txt)
    if reset_camera:
        pl.reset_camera()
        with contextlib.suppress(Exception):
            pl.camera.azimuth = 35.0
            pl.camera.elevation = 24.0
            pl.camera.zoom(1.30)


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
        self._drag: dict | None = None
        self._drag_axis_lock: str = "free"  # "free" | "x" | "y" | "z"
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
            self._render_current(reset_camera=False)

    def set_palette(self, palette: dict[str, Any]) -> None:
        self._pal = palette
        self._apply_bg()
        if self.scene is not None and self.gl_ok:
            self._render_current(reset_camera=False)

    def _apply_bg(self) -> None:
        if self.gl_ok and self._plotter is not None:
            with contextlib.suppress(Exception):
                self._plotter.set_background(
                    self._pal.get("vp_bg", self._pal["plot_bg"]))

    def set_camera_view(self, view: str) -> None:
        """Snap camera to a standard orthographic/isometric projection."""
        if not self.gl_ok or self._plotter is None:
            return
        pl = self._plotter
        with contextlib.suppress(Exception):
            if view == "xy":
                pl.view_xy()
            elif view == "xz":
                pl.view_xz()
            elif view == "yz":
                pl.view_yz()
            else:
                pl.view_isometric()
            pl.reset_camera()
            pl.render()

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
            self._render_current(reset_camera=False)

    def _install_smooth_wheel(self, widget: QWidget) -> None:
        """Intercept Qt wheel/trackpad scroll events before VTK converts
        smooth pixel deltas into coarse stepped notches."""
        vp = self

        class _SmoothWheelFilter(QObject):
            def eventFilter(self, obj, event):  # noqa: N802
                if event.type() == QEvent.Type.Wheel:
                    px = event.pixelDelta().y()
                    ang = event.angleDelta().y()
                    if px != 0:
                        delta_log = float(px) * 0.0032
                    elif ang != 0:
                        delta_log = float(ang) * 0.00085
                    else:
                        return False
                    vp._queue_smooth_zoom(delta_log)
                    event.accept()
                    return True
                return False

        self._wheel_filter = _SmoothWheelFilter(widget)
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
            viewup = np.asarray(cam.view_up, dtype=float)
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
                super().OnLeftButtonDown(obj, ev)

            def OnLeftButtonUp(self, obj=None, ev=None):
                if vp._drag is not None:
                    cam = vp._camera_descriptor()
                    sx, sy = self._top_left_pos()
                    if cam is not None:
                        vp.commit_drag(cam, sx, sy)
                        vp._plotter.render()
                    self._press_pos = None
                    return
                super().OnLeftButtonUp(obj, ev)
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
    def _render_current(self, *, reset_camera: bool = True) -> None:
        if not self.gl_ok or self._plotter is None or self.scene is None:
            return
        render_scene_into_plotter(
            self._plotter,
            self.scene,
            palette=self._pal,
            options=self._options,
            handles=self._handles(),
            selected_wire_id=self._selected_wire_id,
            reset_camera=reset_camera,
        )
        with contextlib.suppress(Exception):
            self._plotter.render()

    def show_scene(self, scene: dict[str, Any], *,
                   reset_camera: bool = True) -> None:
        """Install a scene from ``view3d.*_scene`` (always recorded;
        rendered only when GL exists)."""
        self.scene = scene
        if not self.gl_ok:
            return
        self._render_current(reset_camera=reset_camera)
