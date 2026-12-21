"""M9g 3D viewport editing gates — the pure edit path (pick, drag
projection, guarded commit) runs and is pinned WITHOUT any GL window;
the VTK interactor merely forwards events into it where GL exists.

This is the same doctrine as M8i: a headless machine exercises every
editing decision the GUI makes.
"""
from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402

pytest.importorskip("PySide6")
pytest.importorskip("pyvista")
pytest.importorskip("pyvistaqt")

from antfieldbench.io.project import load_project  # noqa: E402
from antfieldbench.model.hashing import document_model_hash  # noqa: E402

DECK = "benchmarks/bakeoffs/decks/free_u41.afb.json"

# synthetic camera: right=+y, up=+z, 1 cm/px, viewport 800x600
CAM = {"right": [0.0, 1.0, 0.0], "up": [0.0, 0.0, 1.0],
       "focal": [0.0, 0.0, 0.0], "mpp": 0.01, "center": (400.0, 300.0)}


@pytest.fixture()
def _win():
    from PySide6.QtWidgets import QApplication

    _app = QApplication.instance() or QApplication([])  # noqa: F841
    from antfieldbench.ui.main_window import build_main_window

    w = build_main_window(DECK)
    yield w
    w.close()


def _wire1(win):
    return win.doc.to_dict()["antennas"][0]["wires"][0]


def test_wires_scene_carries_editable_handles(_win):
    scene = _win.viewport.scene
    assert scene["kind"] == "wires"
    eps = scene["endpoints"]
    assert len(eps) == 2
    assert {e["wire_id"] for e in eps} == {1}
    assert sorted(e["idx"] for e in eps) == [0, 1]
    byidx = {e["idx"]: e["xyz"] for e in eps}
    assert byidx[0] == [0.0, -1.0, 0.0]
    assert byidx[1] == [0.0, 1.0, 0.0]


def test_pick_and_project_roundtrip(_win):
    vp = _win.viewport
    # this machine: NO GL — and the pure path still answers (doctrine)
    assert vp.gl_ok is False
    sx, sy = vp.project(CAM, (0.0, 1.0, 0.0))
    assert (sx, sy) == pytest.approx((500.0, 300.0))
    h = vp.pick_endpoint(CAM, 502.0, 299.0)
    assert h is not None and h["idx"] == 1
    assert vp.pick_endpoint(CAM, 400.0, 100.0) is None  # empty space


def test_drag_commit_moves_endpoint_exactly_and_undoes(_win):
    vp = _win.viewport
    h = vp.pick_endpoint(CAM, 502.0, 299.0)
    assert h["idx"] == 1
    vp.begin_drag(h, 500.0, 300.0)
    ok = vp.commit_drag(CAM, 550.0, 320.0)  # +50px right, +20px down
    assert ok is True
    w1 = _wire1(_win)
    assert w1["p2"]["x"] == pytest.approx(0.0)
    assert w1["p2"]["y"] == pytest.approx(1.5)   # +50px * 0.01 m/px
    assert w1["p2"]["z"] == pytest.approx(-0.2)  # screen y is down
    assert document_model_hash(_win.doc) != document_model_hash(
        load_project(DECK))
    assert _win.undo() is True
    assert _wire1(_win)["p2"] == {"x": 0.0, "y": 1.0, "z": 0.0}


def test_drag_into_zero_length_is_refused_and_changes_nothing(_win):
    from antfieldbench.io.project import load_project

    h0 = document_model_hash(_win.doc)
    vp = _win.viewport
    h = vp.pick_endpoint(CAM, 502.0, 299.0)
    vp.begin_drag(h, 500.0, 300.0)
    # move p2 exactly onto p1: -2 m along right => -200 px
    ok = vp.commit_drag(CAM, 300.0, 300.0)
    assert ok is False
    assert document_model_hash(_win.doc) == h0
    assert document_model_hash(load_project(DECK)) == h0  # deck intact
    assert "NOT modified" in _win.log_view.toPlainText()
    assert _win.undo() is False  # refusal pushed nothing


def test_drag_without_handle_is_harmless(_win):
    vp = _win.viewport
    assert vp.commit_drag(CAM, 10.0, 10.0) is False  # no begin_drag
    assert vp.dragged_world(CAM, 10.0, 10.0) is None
