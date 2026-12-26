"""Tests for the FilterBench-style interactive antenna circuit editor,
3D feed/load markers, and modal wire-editor circuit markers/card.
"""
from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

from antfieldbench.discretization.segment import discretize_document  # noqa: E402
from antfieldbench.model.circuit import (  # noqa: E402
    circuit_summary_text,
    compute_circuit_markers,
    format_pulse_human,
    load_symbol_kind,
    pulse_fraction,
)
from antfieldbench.model.document import AntennaDocument  # noqa: E402
from antfieldbench.ui.circuit_widget import AntennaCircuitWidget  # noqa: E402
from antfieldbench.ui.main_window import build_main_window  # noqa: E402
from antfieldbench.ui.theme import DARK_PALETTE, LIGHT_PALETTE  # noqa: E402
from antfieldbench.ui.view3d import wires_scene  # noqa: E402
from antfieldbench.ui.viewport_qt import (  # noqa: E402
    format_scene_summary,
    render_scene_into_plotter,
)


def _dipole_with_coil_and_trap() -> dict:
    return {
        "schema": "antfieldbench.project",
        "schema_version": 1,
        "meta": {"name": "Trapped Dipole", "freq_hz": 14.1e6, "unit_mode": "m"},
        "ground": {"mode": "free"},
        "antennas": [
            {
                "name": "A1",
                "wires": [
                    {
                        "id": 1,
                        "p1": {"x": 0.0, "y": -5.0, "z": 0.0},
                        "p2": {"x": 0.0, "y": 5.0, "z": 0.0},
                        "radius_mm": 1.0,
                        "seg": 21,
                    }
                ],
                "sources": [
                    {"wire": 1, "pulse": "C0", "voltage_v": 1.0, "phase_deg": 0.0}
                ],
                "loads": [
                    {
                        "kind": "rlc",
                        "wire": 1,
                        "pulse": "B3",
                        "params": {"r_ohm": 0.0, "l_h": 4.7e-6, "c_f": 0.0},
                    },
                    {
                        "kind": "trap",
                        "wire": 1,
                        "pulse": "E-3",
                        "params": {"l_uh": 4.7, "c_pf": 27.0, "q": 150.0},
                    },
                ],
            }
        ],
    }


def test_circuit_model_helpers_en_and_ru():
    t_c, seg_c = pulse_fraction("C0", 21)
    assert seg_c == 10 and abs(t_c - 0.5) < 1e-6
    t_b, seg_b = pulse_fraction("B0", 21)
    assert seg_b == 0 and t_b < 0.05
    t_e, seg_e = pulse_fraction("E0", 21)
    assert seg_e == 20 and t_e > 0.95

    assert format_pulse_human("C0", "en") == "Center"
    assert format_pulse_human("B2", "en") == "Start +2"
    assert format_pulse_human("E-3", "ru") == "Конец -3"

    assert load_symbol_kind("rlc", {"r_ohm": 0.0, "l_h": 4.7e-6, "c_f": 0.0}) == "inductor"
    assert load_symbol_kind("rlc", {"r_ohm": 0.0, "l_h": 0.0, "c_f": 100e-12}) == "capacitor"
    assert load_symbol_kind("rlc", {"r_ohm": 10.0, "l_h": 0.0, "c_f": 0.0}) == "resistor"
    assert load_symbol_kind("rlc", {"r_ohm": 10.0, "l_h": 1e-6, "c_f": 0.0}) == "rlc"
    assert load_symbol_kind("trap", {"l_uh": 4.7, "c_pf": 27.0, "q": 150.0}) == "trap"
    assert load_symbol_kind("rjx", {"r_ohm": 50.0, "x_ohm": 0.0}) == "resistor"
    assert load_symbol_kind("rjx", {"r_ohm": 50.0, "x_ohm": -25.0}) == "rjx"
    assert load_symbol_kind("laplace", {"a": [1.0], "b": [1.0]}) == "laplace"

    dd = _dipole_with_coil_and_trap()
    mks = compute_circuit_markers(dd, freq_hz=14.1e6, lang="en")
    assert len(mks) == 3
    refs = [m["refdes"] for m in mks]
    assert refs == ["V1", "L1", "T2"]
    assert mks[0]["xyz"][1] == pytest.approx(0.0, abs=1e-6)
    assert mks[1]["xyz"][1] < -2.0
    assert mks[2]["xyz"][1] > 2.0

    # Live wire override moves markers dynamically
    mks_ov = compute_circuit_markers(
        dd,
        freq_hz=14.1e6,
        lang="en",
        live_wire_override=(
            1,
            {"x": 0.0, "y": -5.0, "z": 10.0},
            {"x": 0.0, "y": 5.0, "z": 10.0},
        ),
    )
    assert all(m["xyz"][2] == pytest.approx(10.0) for m in mks_ov)

    s_en = circuit_summary_text(dd, freq_hz=14.1e6, lang="en")
    assert "1 Feed (1 V)" in s_en and "2 Loads" in s_en and "Coil" in s_en and "Trap" in s_en
    s_ru = circuit_summary_text(dd, freq_hz=14.1e6, lang="ru")
    assert "1 ист." in s_ru and "нагрузки" in s_ru and "катуш." in s_ru and "трап" in s_ru


def test_circuit_widget_paint_and_signals():
    QApplication.instance() or QApplication([])
    dd = _dipole_with_coil_and_trap()
    w = AntennaCircuitWidget(palette=DARK_PALETTE, lang="en")
    w.resize(520, 260)
    w.set_document(dd, freq_hz=14.1e6)
    hits = w.hit_items()
    assert len(hits["components"]) == 3
    assert hits["visible_wires"] == [1]
    assert any(t.pulse == "B0" for t in hits["taps"])
    assert any(t.pulse == "E0" for t in hits["taps"])

    events: list[tuple] = []
    w.source_edit_requested.connect(lambda i: events.append(("src_edit", i)))
    w.load_edit_requested.connect(lambda i: events.append(("ld_edit", i)))
    w.add_element_requested.connect(lambda k, wid, p: events.append(("add", k, wid, p)))

    assert w.click_component("source", 0) is True
    assert w.click_component("load", 1) is True
    assert w.click_tap(1, "B0", "cap") is True
    assert events == [("src_edit", 0), ("ld_edit", 1), ("add", "cap", 1, "B0")]

    # Paint smoke in both dark and light themes + RU
    w.grab()
    w.set_palette(LIGHT_PALETTE)
    w.set_language("ru")
    w.grab()


def test_elements_tab_3d_markers_and_modal_editor():
    app = QApplication.instance() or QApplication([])
    win = build_main_window(auto_compute=False)
    win.resize(1280, 820)
    win.show()
    try:
        win._load_preset_by_key("dipole_20m", force_auto=False)
        dd = win.doc.to_dict()
        dd["antennas"][0]["loads"] = [
            {
                "kind": "rlc",
                "wire": 1,
                "pulse": "B3",
                "params": {"r_ohm": 0.0, "l_h": 4.7e-6, "c_f": 0.0},
            },
            {
                "kind": "trap",
                "wire": 1,
                "pulse": "E-3",
                "params": {"l_uh": 4.7, "c_pf": 27.0, "q": 150.0},
            },
        ]
        assert win.apply_candidate(dd, "add coil and trap")
        app.processEvents()

        # Elements tab summary + circuit widget synchronized
        assert "1 Feed" in win.el_note_lbl.text() and "2 Loads" in win.el_note_lbl.text()
        assert len(win.circuit_widget.hit_items()["components"]) == 3
        assert win.src_table.rowCount() == 1
        assert win.ld_table.rowCount() == 2

        # Deleting a load updates schematic, tables, and summary
        assert win.delete_load_by_index(0) is True
        assert win.ld_table.rowCount() == 1
        assert len(win.circuit_widget.hit_items()["components"]) == 2
        assert "1 Load" in win.el_note_lbl.text()

        # Deleting the last feed source is honestly refused by solver guards
        assert win.delete_source_by_index(0) is False
        assert win.src_table.rowCount() == 1

        # Undo restores both loads
        assert win.undo() is True
        assert win.ld_table.rowCount() == 2

        # 3D wires_scene exposes feed & load markers and batches them cleanly
        doc = AntennaDocument.from_dict(dd)
        model = discretize_document(doc, 14.1e6)
        sc = wires_scene(model)
        assert sc["n_feeds"] == 1 and sc["n_loads"] == 2
        assert len(sc["feed_markers"]) == 1
        assert len(sc["load_markers"]) == 2
        assert "Feeds: 1" in format_scene_summary(sc, "en")
        assert "Loads: 2" in format_scene_summary(sc, "en")

        class _SpyPlotter:
            def __init__(self) -> None:
                self.point_calls = []
                self.label_calls = []

            def clear(self):
                pass

            def set_background(self, *_a, **_kw):
                pass

            def add_mesh(self, *_a, **_kw):
                pass

            def add_points(self, geom, **kw):
                self.point_calls.append((geom, kw))

            def add_point_labels(self, geom, labels, **kw):
                self.label_calls.append((geom, list(labels), kw))

            def show_grid(self, *_a, **_kw):
                pass

            def add_axes(self, *_a, **_kw):
                pass

            def reset_camera(self):
                pass

        spy = _SpyPlotter()
        render_scene_into_plotter(spy, sc, options={"show_ground": False})
        assert len(spy.point_calls) == 2  # 1 batched feeds + 1 batched loads
        flat_labels = [lbl for _, lbls, _ in spy.label_calls for lbl in lbls]
        assert any(s.startswith("V1") for s in flat_labels)
        assert any(s.startswith("RLC1") for s in flat_labels)
        assert any(s.startswith("T2") for s in flat_labels)

        # Modal Wire Editor displays connected feed/load markers & circuit card
        from antfieldbench.ui.wire_editor import build_wire_editor_dialog

        dlg = build_wire_editor_dialog(win, 0)
        try:
            assert dlg.circuit_list.count() == 3
            assert len(dlg.view3d.circuit_markers) == 3
            for v in dlg.views.values():
                assert len(v.circuit_markers) == 3
            assert "1 Feed" in dlg.circuit_summary_lbl.text()
        finally:
            dlg.close()

        # RU switch updates circuit widget and summary cleanly
        win.set_lang("ru")
        app.processEvents()
        assert "ист." in win.el_note_lbl.text()
    finally:
        win.close()


def test_circuit_widget_scroll_drag_and_fit_width():
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QMouseEvent, QWheelEvent

    app = QApplication.instance() or QApplication([])
    wires = [
        {
            "id": i,
            "p1": {"x": 0.0, "y": -0.5, "z": i * 0.2},
            "p2": {"x": 0.0, "y": 0.5, "z": i * 0.2},
            "radius_mm": 1.0,
            "seg": 5,
        }
        for i in range(1, 13)
    ]
    dd = {
        "meta": {"freq_hz": 144.2e6, "unit_mode": "m"},
        "antennas": [
            {
                "name": "multi",
                "wires": wires,
                "sources": [{"wire": 1, "pulse": "C0", "v": 1.0, "phase_deg": 0.0}],
                "loads": [],
            }
        ],
    }

    cw = AntennaCircuitWidget(palette=DARK_PALETTE, lang="en")
    cw.resize(520, 260)
    cw.set_show_all_wires(True)
    cw.set_document(dd, freq_hz=144.2e6)

    # Many wires auto-select fit-by-width & allow vertical scrolling
    st_auto = cw.view_state()
    assert st_auto["fit_mode"] == "width"
    assert st_auto["can_scroll_y"] is True

    # Fit all shrinks schematic to fit vertically without scroll
    cw.fit_all(animate=False)
    st_all = cw.view_state()
    assert st_all["fit_mode"] == "all"
    assert st_all["can_scroll_y"] is False

    # Fit width restores full-width readable scale
    cw.fit_width(animate=False)
    st_w = cw.view_state()
    assert st_w["fit_mode"] == "width"
    assert st_w["can_scroll_y"] is True
    assert st_w["scale"] > st_all["scale"] * 2.0

    # Programmatic scroll clamps cleanly inside [-(content_h - avail_h), 0]
    cw.scroll_by(0.0, -140.0)
    assert cw.view_state()["pan_y"] == pytest.approx(-140.0)
    cw.scroll_by(0.0, 9999.0)
    assert cw.view_state()["pan_y"] == pytest.approx(0.0)
    cw.scroll_by(0.0, -99999.0)
    max_py = st_w["content_h"] - st_w["avail_h"]
    assert cw.view_state()["pan_y"] == pytest.approx(-max_py)
    cw.scroll_by(0.0, 99999.0)

    # Wheel scrolls vertically when scrollable, zooms when Ctrl is held
    ev_scroll = QWheelEvent(
        QPointF(200, 120),
        QPointF(200, 120),
        QPoint(0, -80),
        QPoint(0, -120),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    cw.wheelEvent(ev_scroll)
    assert cw.view_state()["pan_y"] < 0.0
    z_before = cw.view_state()["zoom"]
    ev_zoom = QWheelEvent(
        QPointF(200, 120),
        QPointF(200, 120),
        QPoint(0, 0),
        QPoint(0, 120),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.ControlModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    cw.wheelEvent(ev_zoom)
    assert cw._target_zoom > z_before

    # Mouse drag pans smoothly without crashing
    cw.fit_width(animate=False)
    press = QMouseEvent(
        QMouseEvent.Type.MouseButtonPress,
        QPointF(250, 150),
        QPointF(250, 150),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    move = QMouseEvent(
        QMouseEvent.Type.MouseMove,
        QPointF(250, 70),
        QPointF(250, 70),
        Qt.MouseButton.NoButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    release = QMouseEvent(
        QMouseEvent.Type.MouseButtonRelease,
        QPointF(250, 70),
        QPointF(250, 70),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
    )
    cw.mousePressEvent(press)
    cw.mouseMoveEvent(move)
    cw.mouseReleaseEvent(release)
    assert cw.view_state()["pan_y"] == pytest.approx(-80.0)
    cw.grab()  # smoke paint with overlay scrollbar & clipping

    # MainWindow Fit Width button wired cleanly
    win = build_main_window(auto_compute=False)
    win.resize(1280, 820)
    win.show()
    try:
        win._load_preset_by_key("yagi_10el_70cm", force_auto=False)
        win.tabs.setCurrentIndex(1)
        idx_all = win.el_wire_filter_combo.findData("all")
        win.el_wire_filter_combo.setCurrentIndex(idx_all)
        app.processEvents()
        win.el_fit_btn.click()
        assert win.circuit_widget.view_state()["fit_mode"] == "all"
        win.el_fit_width_btn.click()
        assert win.circuit_widget.view_state()["fit_mode"] == "width"
        assert win.circuit_widget.view_state()["can_scroll_y"] is True
    finally:
        win.close()


def test_lumped_loads_friendly_columns_no_json_and_inline_edits():
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QTableWidgetItem

    app = QApplication.instance() or QApplication([])
    win = build_main_window(auto_compute=False)
    win.resize(1280, 820)
    win.show()
    try:
        win._load_preset_by_key("dipole_20m", force_auto=False)
        dd = win.doc.to_dict()
        dd["antennas"][0]["loads"] = [
            {
                "kind": "rjx",
                "wire": 1,
                "pulse": "C0",
                "params": {"r_ohm": 50.0, "x_ohm": 0.0},
            },
            {
                "kind": "rlc",
                "wire": 1,
                "pulse": "B3",
                "params": {"r_ohm": 0.0, "l_h": 4.7e-6, "c_f": 0.0},
            },
            {
                "kind": "rlc",
                "wire": 1,
                "pulse": "B5",
                "params": {"r_ohm": 0.0, "l_h": 0.0, "c_f": 100e-12},
            },
            {
                "kind": "trap",
                "wire": 1,
                "pulse": "E-3",
                "params": {"l_uh": 4.7, "c_pf": 27.0, "q": 150.0},
            },
            {
                "kind": "laplace",
                "wire": 1,
                "pulse": "E-1",
                "params": {"a": [25.0], "b": [1.0]},
            },
        ]
        assert win.apply_candidate(dd, "all load kinds")
        app.processEvents()

        tbl = win.ld_table
        assert tbl.columnCount() == 9
        headers = [tbl.horizontalHeaderItem(c).text() for c in range(9)]
        assert headers == [
            "Type", "Wire", "Pulse", "R [Ω]", "X [Ω]", "L [µH]", "C [pF]", "Q", "Z(f)"
        ]
        assert tbl.rowCount() == 5

        # Zero raw JSON anywhere in the table!
        for r in range(tbl.rowCount()):
            for c in range(tbl.columnCount()):
                txt = tbl.item(r, c).text()
                assert "{" not in txt and "}" not in txt, (r, c, txt)

        # Friendly labels, muted non-editable dashes, live Z(f)
        assert [tbl.item(r, 0).text() for r in range(5)] == [
            "R+jX", "Coil", "Cap", "Trap", "Laplace"
        ]
        # R+jX row has dashes in L/C/Q and non-editable Z(f)
        for c in (5, 6, 7):
            assert tbl.item(0, c).text() == "—"
            assert not (tbl.item(0, c).flags() & Qt.ItemFlag.ItemIsEditable)
        assert tbl.item(0, 8).text() != "—"
        assert not (tbl.item(0, 8).flags() & Qt.ItemFlag.ItemIsEditable)
        # Coil shows 4.7 µH in L column; Cap shows 100 pF in C column
        assert tbl.item(1, 5).text() == "4.7"
        assert tbl.item(2, 6).text() == "100"
        assert tbl.item(3, 7).text() == "150"

        # Inline numeric edits apply cleanly without touching Laplace coeffs
        tbl.setItem(0, 3, QTableWidgetItem("75"))
        tbl.setItem(0, 4, QTableWidgetItem("-25"))
        tbl.setItem(1, 5, QTableWidgetItem("6.8"))
        tbl.setItem(3, 7, QTableWidgetItem("200"))
        assert win.apply_elements() is True
        lds = win.doc.to_dict()["antennas"][0]["loads"]
        assert lds[0]["params"] == {"r_ohm": 75.0, "x_ohm": -25.0}
        assert lds[1]["params"]["l_h"] == pytest.approx(6.8e-6)
        assert lds[3]["params"]["q"] == pytest.approx(200.0)
        assert lds[4]["params"] == {"a": [25.0], "b": [1.0]}

        # Invalid numeric edit refused by schema guard & reverted
        tbl.setItem(3, 5, QTableWidgetItem("0"))
        assert win.apply_elements() is False
        assert win.ld_table.item(3, 5).text() == "4.7"

        # RU localization updates headers & Type labels cleanly
        win.set_lang("ru")
        app.processEvents()
        ru_hdrs = [tbl.horizontalHeaderItem(c).text() for c in range(9)]
        assert "R [Ом]" in ru_hdrs and "L [мкГн]" in ru_hdrs and "C [пФ]" in ru_hdrs
        assert [tbl.item(r, 0).text() for r in range(5)] == [
            "R+jX", "Катушка", "Конд.", "Трап", "Лаплас"
        ]
    finally:
        win.close()


def test_elements_tab_collapsible_sections():
    from PySide6.QtWidgets import QApplication

    from antfieldbench.ui.main_window import build_main_window

    app = QApplication.instance() or QApplication([])
    win = build_main_window(lang="en", persist_settings=False, auto_compute=False)
    try:
        win._load_preset_by_key("dipole_20m", force_auto=False)
        win.resize(1200, 820)
        win.show()
        win.tabs.setCurrentIndex(1)  # Elements tab
        app.processEvents()

        secs = win._el_sections
        assert set(secs.keys()) == {"schematic", "sources", "loads", "load_cards"}
        assert all(win.is_el_section_expanded(k) for k in ("schematic", "sources", "loads"))
        assert win.circuit_widget.isVisible()
        assert win.src_table.isVisible()
        assert win.ld_table.isVisible()
        assert not win._el_tail_stretch.isVisible()

        # Collapse schematic + loads + load_cards via button click and method call
        secs["schematic"]["toggle_btn"].click()
        app.processEvents()
        win.set_el_section_expanded("loads", False)
        win.set_el_section_expanded("load_cards", False)
        app.processEvents()

        assert not win.is_el_section_expanded("schematic")
        assert win.is_el_section_expanded("sources")
        assert not win.is_el_section_expanded("loads")
        assert not win.circuit_widget.isVisible()
        assert win.src_table.isVisible()
        assert not win.ld_table.isVisible()
        assert secs["schematic"]["container"].height() <= 36
        assert secs["loads"]["container"].height() <= 36
        assert secs["sources"]["container"].height() > 200
        for k in ("schematic", "sources", "loads"):
            tb = secs[k]["toggle_btn"]
            assert not tb.icon().isNull()
            assert tb.iconSize().width() >= 12

        # Collapse the last remaining visible section -> tail stretch appears
        win.set_el_section_expanded("sources", False)
        app.processEvents()
        assert win._el_tail_stretch.isVisible()

        # Language switch updates clean titles and keeps disclosure icons
        win.set_lang("ru")
        app.processEvents()
        assert secs["schematic"]["toggle_btn"].text().startswith("Схема")
        assert secs["sources"]["toggle_btn"].text().startswith("Источники")
        assert secs["loads"]["toggle_btn"].text().startswith("Сосредоточенные")
        assert not secs["schematic"]["toggle_btn"].icon().isNull()

        # Re-expand all
        for k in ("schematic", "sources", "loads"):
            win.set_el_section_expanded(k, True)
        app.processEvents()
        assert not win._el_tail_stretch.isVisible()
        assert win.circuit_widget.isVisible()
        assert win.src_table.isVisible()
        assert win.ld_table.isVisible()
        assert secs["schematic"]["toggle_btn"].text().startswith("Схема")
    finally:
        win.close()


def test_circuit_widget_rounded_corners_have_no_square_fill_artifact():
    from PySide6.QtWidgets import QApplication

    from antfieldbench.ui.theme import LIGHT_PALETTE

    QApplication.instance() or QApplication([])
    cw = AntennaCircuitWidget(palette=LIGHT_PALETTE, lang="en")
    cw.resize(420, 260)
    pm = cw.grab()
    img = pm.toImage()
    # Outside the 8px rounded border at (0, 0), plot_bg must NOT be painted
    # solidly over the corner (alpha == 0 on standalone grab).
    c_corner = img.pixelColor(0, 0)
    c_center = img.pixelColor(210, 130)
    assert c_corner.alpha() < 255 or c_corner != c_center
    cw.close()
