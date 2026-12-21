"""M8i embeddable 3D viewport (View tab), M9g 3D endpoint dragging.

Embeds a pyvistaqt render window when the platform provides OpenGL;
otherwise degrades honestly (visible reason label + the scene data is
still held and inspectable — the offscreen test gates validate the
scene arrays AND the whole edit path without a window). Qt/VTK stay
confined to ui/.

M9g edit doctrine (documented, not incidental): the edit MATH —
handle projection, screen->world drag on the view plane, guarded
commit — is pure data and fully gated headless; the VTK interactor
style, where windowed GL exists, only forwards pointer events into
that same path. A machine without GL can still exercise every editing
decision the GUI makes. The drag plane is the screen plane through
the grabbed endpoint (v1; snap/axis-lock: follow-on).
"""
from __future__ import annotations

import numpy as np
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

PICK_RADIUS_PX = 12.0


class Viewport3D(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.scene: dict | None = None
        self.gl_ok = False
        self.gl_reason = ""
        self._plotter = None
        self._edit_win = None          # workbench: provides doc + guards
        self._drag: dict | None = None
        lay = QVBoxLayout(self)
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
            self.gl_ok = True
            lay.addWidget(interactor)
            self._install_drag_style()
        except Exception as exc:  # noqa: BLE001 — degrade honestly
            self.gl_ok = False
            self.gl_reason = f"{type(exc).__name__}: {exc}"
            lay.addWidget(QLabel(
                "3D viewport needs an OpenGL-capable platform "
                f"(offscreen/headless here: {self.gl_reason}).\n"
                "Scene data is still computed and inspectable."))

    def set_edit_target(self, win) -> None:
        """Edits commit through the workbench's guarded path."""
        self._edit_win = win

    # -- pure edit path (GL-independent; gated headless) ---------------
    def _handles(self) -> list[dict]:
        if self.scene is None or self.scene.get("kind") != "wires":
            return []
        return self.scene.get("endpoints", [])

    def project(self, cam: dict, xyz) -> tuple[float, float]:
        """World point -> screen px (y down), using the camera basis.

        cam = {right, up, focal (3-vectors), mpp (metres/px),
               center: (cx, cy) viewport centre in px}.
        """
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

    def begin_drag(self, handle: dict, sx: float, sy: float) -> None:
        self._drag = {"handle": handle, "sx0": sx, "sy0": sy,
                      "anchor": list(handle["xyz"])}

    def dragged_world(self, cam: dict, sx: float, sy: float):
        if self._drag is None:
            return None
        right = np.asarray(cam["right"], dtype=float)
        up = np.asarray(cam["up"], dtype=float)
        dx = (sx - self._drag["sx0"]) * cam["mpp"]
        dy = -(sy - self._drag["sy0"]) * cam["mpp"]
        return list(np.asarray(self._drag["anchor"], dtype=float)
                    + dx * right + dy * up)

    def commit_drag(self, cam: dict, sx: float, sy: float) -> bool:
        """Guarded commit of the drag through the workbench
        (apply_candidate -> guards -> history). Refusal: nothing
        changes; the scene re-syncs from the untouched document."""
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
        """Custom interactor style: LEFT drag on an endpoint handle
        moves it; otherwise normal trackball. Best-effort GL wiring —
        the edit semantics live in the gated pure path above."""
        try:
            import vtk
        except Exception:  # noqa: BLE001
            return
        vp = self

        class _Style(vtk.vtkInteractorStyleTrackballCamera):
            def OnLeftButtonDown(self, obj=None, ev=None):
                cam = vp._camera_descriptor()
                if cam is not None and vp.scene is not None \
                        and vp.scene.get("kind") == "wires":
                    pos = self.GetInteractor().GetEventPosition()
                    h = vp.pick_endpoint(cam, *pos)
                    if h is not None:
                        vp.begin_drag(h, *pos)
                        return  # swallow: camera stays still
                super().OnLeftButtonDown(obj, ev)

            def OnLeftButtonUp(self, obj=None, ev=None):
                if vp._drag is not None:
                    cam = vp._camera_descriptor()
                    pos = self.GetInteractor().GetEventPosition()
                    if cam is not None:
                        vp.commit_drag(cam, *pos)
                        vp._plotter.render()
                    return
                super().OnLeftButtonUp(obj, ev)

            def OnMouseMove(self, obj=None, ev=None):
                if vp._drag is not None:
                    return  # no camera motion while dragging an endpoint
                super().OnMouseMove(obj, ev)

        try:
            self._plotter.enable_custom_interactor(_Style())
        except Exception as exc:  # noqa: BLE001 — honest: view stays usable
            self.drag_style_reason = f"3D drag interactor unavailable: {exc}"

    # -- rendering ------------------------------------------------------
    def show_scene(self, scene: dict) -> None:
        """Install a scene from ``view3d.*_scene`` (always recorded;
        rendered only when GL exists)."""
        self.scene = scene
        if not self.gl_ok:
            return
        pl = self._plotter
        pl.clear()
        if scene["kind"] == "wires":
            for block in scene["blocks"]:
                if "|I|" in block.cell_data:
                    pl.add_mesh(block, scalars="|I|", show_edges=False,
                                render_lines_as_tubes=True, line_width=3)
                else:
                    pl.add_mesh(block, color="steelblue", show_edges=False,
                                line_width=2)
            for h in self._handles():  # draggable handles (GL only)
                # pyvista >= 0.49 refuses to wrap bare lists: build
                # an explicit PolyData (the old add_points([x,y,z])
                # raised here — never executed until the on-screen
                # macOS check that motivated this slice)
                import pyvista as pv

                pl.add_points(pv.PolyData([tuple(h["xyz"])]),
                              color="red",
                              render_points_as_spheres=True,
                              point_size=12)
        elif scene["kind"] == "pattern":
            pl.add_mesh(scene["mesh"], scalars="gain_dbi", cmap="viridis",
                        show_edges=False)
            pl.reset_camera()
