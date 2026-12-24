"""M9f modal wire editor gates.

Pinned semantics:
- Apply runs the shared guard chain; refusal keeps the dialog open,
  changes nothing, and pushes NO history;
- drags route through the exact view->world transform (test uses
  snap-to-grid so the assertion is on exact grid multiples, not
  pixels);
- connect-to-nearest writes EXACT coordinate equality (the MMANA
  junction rule; asserted with ==, not a tolerance) and is undoable;
- split-into-N shares computed endpoints exactly between sub-wires,
  divides manual seg counts (min 1), and is undoable hash-exact.
"""
from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402

pytest.importorskip("PySide6")

from antfieldbench.model.hashing import document_model_hash  # noqa: E402

DECK = "benchmarks/bakeoffs/decks/free_u41.afb.json"


@pytest.fixture()
def _win():
    from PySide6.QtWidgets import QApplication

    _app = QApplication.instance() or QApplication([])  # noqa: F841
    from antfieldbench.ui.main_window import build_main_window

    w = build_main_window(DECK)
    w.wire_table.setCurrentCell(0, 0)
    yield w
    w.close()


def _open_editor(win, row=0):
    win.wire_table.setCurrentCell(row, 0)
    dlg = win.edit_selected_wire()
    assert dlg is not None
    return dlg


def _wire_dict(win, row):
    dd = win.doc.to_dict()
    return [w for a in dd["antennas"] for w in a["wires"]][row]


def test_editor_opens_with_larger_default_size(_win):
    dlg = _open_editor(_win)
    try:
        assert dlg.width() >= 1440
        assert dlg.height() >= 960
    finally:
        dlg.close()


def test_modal_edit_apply_and_undo(_win):
    h0 = document_model_hash(_win.doc)
    dlg = _open_editor(_win)
    dlg.fields[("p2", "y")].setText("2.0")
    dlg.apply_btn.click()
    assert dlg.isVisible()  # stays open for continued editing
    assert "committed" in dlg.msg_lbl.text()
    assert _wire_dict(_win, 0)["p2"]["y"] == 2.0
    assert document_model_hash(_win.doc) != h0
    assert _win.wire_table.item(0, 5).text() in ("2", "2.0")
    # Continue editing directly in the same open Editor
    dlg.fields[("p2", "y")].setText("2.5")
    dlg.apply_btn.click()
    assert dlg.isVisible()
    assert _wire_dict(_win, 0)["p2"]["y"] == 2.5
    assert _win.undo() is True
    assert _wire_dict(_win, 0)["p2"]["y"] == 2.0
    assert _win.undo() is True
    assert document_model_hash(_win.doc) == h0
    dlg.close()


def test_modal_refusal_keeps_dialog_open_and_changes_nothing(_win):
    h0 = document_model_hash(_win.doc)
    dlg = _open_editor(_win)
    for key in (("p2", "x"), ("p2", "y"), ("p2", "z")):
        dlg.fields[key].setText(dlg.fields[
            ("p1", key[1])].text())  # zero-length wire
    dlg.apply_btn.click()
    assert dlg.isVisible()  # refusal: still open
    assert "refused" in dlg.msg_lbl.text()
    assert document_model_hash(_win.doc) == h0
    assert _win.undo() is False  # refusal pushed no history


def test_drag_with_snap_lands_on_grid(_win):
    dlg = _open_editor(_win)
    dlg.step_spin.setValue(0.5)
    dlg.snap_check.setChecked(True)
    v = dlg.views["xy"]
    v.set_geometry(v.ctx, v.main)  # refit with shown size
    from PySide6.QtCore import QEvent, QPointF, Qt
    from PySide6.QtGui import QMouseEvent

    vx, vy = v.to_view(v.main[1])
    p0 = QPointF(vx, vy)
    p1 = QPointF(vx + 100, vy - 100)
    press = QMouseEvent(QEvent.MouseButtonPress, p0, p0,
                       Qt.LeftButton, Qt.LeftButton, Qt.NoModifier)
    v.mousePressEvent(press)
    move = QMouseEvent(QEvent.MouseMove, p1, p1,
                       Qt.LeftButton, Qt.LeftButton, Qt.NoModifier)
    v.mouseMoveEvent(move)
    v.mouseReleaseEvent(QMouseEvent(
        QEvent.MouseButtonRelease, p1, p1,
        Qt.LeftButton, Qt.NoButton, Qt.NoModifier))
    x2 = float(dlg.fields[("p2", "x")].text())
    y2 = float(dlg.fields[("p2", "y")].text())
    for value in (x2, y2):
        assert abs(value / 0.5 - round(value / 0.5)) < 1e-12, value
    assert (x2, y2) != (0.0, 1.0)  # the drag actually moved the handle
    assert dlg.isVisible()  # still pending until Apply


def test_connect_nearest_exact_junction_and_undo(_win):
    assert _win.add_wire() is True  # wire 2 from (0,1,0) to (0,2,0)
    h_after_add = document_model_hash(_win.doc)
    dlg = _open_editor(_win, row=1)
    dlg.fields[("p1", "x")].setText("0.4")
    dlg.fields[("p1", "y")].setText("1.3")
    dlg.apply_btn.click()
    w2 = _wire_dict(_win, 1)
    assert (w2["p1"]["x"], w2["p1"]["y"]) == (0.4, 1.3)
    dlg.close()

    dlg2 = _open_editor(_win, row=1)
    # "already connected?" must NOT fire: the endpoints are apart now
    dlg2.connect_btn.click()
    w2 = _wire_dict(_win, 1)
    # EXACT equality (the junction rule), not proximity
    assert w2["p1"] == {"x": 0.0, "y": 1.0, "z": 0.0}
    assert "committed" in dlg2.msg_lbl.text()
    assert _win.undo() is True
    w2 = _wire_dict(_win, 1)
    assert (w2["p1"]["x"], w2["p1"]["y"]) == (0.4, 1.3)
    assert _win.undo() is True
    assert document_model_hash(_win.doc) == h_after_add


def test_connect_already_connected_is_noop(_win):
    assert _win.add_wire() is True  # shares an endpoint already
    h0 = document_model_hash(_win.doc)
    n_before = len(_win._undo_stack)
    dlg = _open_editor(_win, row=1)
    dlg.connect_btn.click()
    assert "already connected" in dlg.msg_lbl.text()
    assert document_model_hash(_win.doc) == h0
    assert len(_win._undo_stack) == n_before  # no history pollution


def test_split_shares_endpoints_exact_and_undoes(_win):
    h0 = document_model_hash(_win.doc)
    dlg = _open_editor(_win)
    dlg.split_into(3)
    wires = [w for a in _win.doc.to_dict()["antennas"]
             for w in a["wires"]]
    assert len(wires) == 3
    ids = sorted(w["id"] for w in wires)
    assert ids == [1, 2, 3]  # first sub-wire keeps the source's wire id
    byid = {w["id"]: w for w in wires}
    # sub-wire endpoints are the SAME computed floats (exact sharing)
    assert byid[1]["p2"] == byid[2]["p1"]
    assert byid[2]["p2"] == byid[3]["p1"]
    assert byid[1]["p1"] == {"x": 0.0, "y": -1.0, "z": 0.0}
    assert byid[3]["p2"] == {"x": 0.0, "y": 1.0, "z": 0.0}
    # manual seg 41 divided: round(41/3)=14, but the CENTRE pulse (C0)
    # lives on the id-preserving first sub-wire, whose count must be
    # odd (audit rule) -> 15,14,14
    assert sorted(w["seg"] for w in wires) == [14, 14, 15]
    assert dlg.isVisible()  # stays open for continued editing
    assert "committed" in dlg.msg_lbl.text()
    assert dlg.wire_combo.count() == 3
    assert _win.undo() is True
    assert document_model_hash(_win.doc) == h0
    dlg.close()


def test_editor_ru_title(_win):
    _win.set_lang("ru")
    dlg = _open_editor(_win)
    assert "Провод" in dlg.windowTitle()
    assert dlg._sources_cb.text() == "Питание и нагрузки"
    assert dlg.fields[("p2", "y")].text() == "1"
    dlg.cancel_btn.click()


def test_editor_sources_layer_toggle(_win):
    dlg = _open_editor(_win)
    cb = dlg._sources_cb
    assert cb.text() == "Feed && Loads"
    assert cb.isChecked() is True
    assert dlg._view3d.show_sources is True
    assert all(v.show_sources is True for v in dlg._views.values())

    sample_mk = {
        "element_type": "source",
        "index": 0,
        "wire_id": 1,
        "t_frac": 0.5,
        "xyz": (0.0, 0.0, 0.0),
        "short_label": "V1",
        "label": "V1 · 1V",
        "color": "#FF2D55",
    }
    dlg._view3d.circuit_markers = [sample_mk]
    for v in dlg._views.values():
        v.circuit_markers = [sample_mk]

    # When visible, painting populates _marker_hits
    dlg._view3d.resize(400, 300)
    dlg._view3d.grab()
    assert len(dlg._view3d._marker_hits) == 1
    for v in dlg._views.values():
        v.resize(400, 300)
        v.grab()
        assert len(v._marker_hits) == 1

    # Toggling Feed & Loads off hides markers and clears click hit targets
    cb.setChecked(False)
    assert dlg._view3d.show_sources is False
    assert all(v.show_sources is False for v in dlg._views.values())
    dlg._view3d.grab()
    assert dlg._view3d._marker_hits == []
    for v in dlg._views.values():
        v.grab()
        assert v._marker_hits == []

    # Toggling back on restores markers
    cb.setChecked(True)
    dlg._view3d.grab()
    assert len(dlg._view3d._marker_hits) == 1
    dlg.cancel_btn.click()
