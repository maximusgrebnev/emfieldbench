"""M8i embeddable 3D viewport (View tab).

Embeds a pyvistaqt render window when the platform provides OpenGL;
otherwise degrades honestly (visible reason label + the scene data is
still held and inspectable — the offscreen test gate validates the
scene arrays without a window). Qt/VTK stay confined to ui/.
"""
from __future__ import annotations

from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget


class Viewport3D(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.scene: dict | None = None
        self.gl_ok = False
        self.gl_reason = ""
        self._plotter = None
        lay = QVBoxLayout(self)
        try:
            from pyvistaqt import QtInteractor

            interactor = QtInteractor(self)
            if not hasattr(interactor, "plotter"):
                raise RuntimeError("VTK render window unavailable")
            self._plotter = interactor.plotter
            self.gl_ok = True
            lay.addWidget(interactor)
        except Exception as exc:  # noqa: BLE001 — degrade honestly
            self.gl_reason = f"{type(exc).__name__}: {exc}"
            lay.addWidget(QLabel(
                "3D viewport needs an OpenGL-capable platform "
                f"(offscreen/headless here: {self.gl_reason}).\n"
                "Scene data is still computed and inspectable."))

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
        elif scene["kind"] == "pattern":
            pl.add_mesh(scene["mesh"], scalars="gain_dbi", cmap="viridis",
                        show_edges=False)
            pl.reset_camera()
