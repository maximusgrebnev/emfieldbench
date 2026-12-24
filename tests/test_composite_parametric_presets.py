"""Tests for composite parametric density controls across all multi-wire
mesh, spider-net, radial, cage, lobe, and array presets."""
from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402

from antfieldbench.discretization.segment import discretize_document  # noqa: E402
from antfieldbench.model.document import AntennaDocument  # noqa: E402
from antfieldbench.model.parametric import (  # noqa: E402
    parametric_controls_state,
    retessellate_parametric,
)
from antfieldbench.presets import find_preset, preset_document  # noqa: E402


@pytest.mark.parametrize(
    "preset_key",
    ["helix_6turn_2450", "gps_l1_helix"],
)
def test_helix_spider_net_density_controls(preset_key: str) -> None:
    doc = preset_document(find_preset(preset_key))
    dd = doc.to_dict()
    st = parametric_controls_state(dd)
    assert st is not None
    assert st["secondary_param"] == "n_radials"
    assert st["tertiary_param"] == "n_ref_rings"
    assert st["sec_val"] == 8
    assert st["tert_val"] == 3
    w0 = len(doc.antennas[0].wires)

    dd2 = retessellate_parametric(
        dd, chord_count=12, seg_per_wire=2, secondary_count=16, tertiary_count=6
    )
    rebuilt = AntennaDocument.from_dict(dd2)
    assert rebuilt.audit()[0] == []
    discretize_document(rebuilt, rebuilt.meta.freq_hz)
    assert len(rebuilt.antennas[0].wires) > w0
    st2 = parametric_controls_state(dd2)
    assert st2 is not None
    assert st2["chord_val"] == 12
    assert st2["sec_val"] == 16
    assert st2["tert_val"] == 6


def test_planar_spiral_hides_reflector_net_controls() -> None:
    doc = preset_document(find_preset("planar_spiral_70cm"))
    st = parametric_controls_state(doc.to_dict())
    assert st is not None
    assert st["secondary_param"] is None
    assert st["tertiary_param"] is None


@pytest.mark.parametrize(
    "preset_key,kw,min_delta",
    [
        ("discone_vhf", {"chord_count": 12, "secondary_count": 4}, 20),
        ("biconical_uhf", {"chord_count": 12, "secondary_count": 3}, 20),
        ("monocone_2m", {"chord_count": 12, "secondary_count": 4}, 10),
        ("biquad_2450", {"chord_count": 11, "secondary_count": 5}, 30),
        ("corner_ref_70cm", {"chord_count": 8, "secondary_count": 4}, 40),
        ("adsb_1090", {"chord_count": 12, "seg_per_wire": 7}, 4),
        ("lora_868", {"chord_count": 8, "seg_per_wire": 7}, 4),
        ("star_5pt_2m", {"chord_count": 5, "seg_per_wire": 9}, 4),
        ("turnstile_2m", {"chord_count": 4, "seg_per_wire": 15}, 2),
        ("cloverleaf_5800", {"chord_count": 8, "secondary_count": 5}, 10),
        ("collinear_5bay_2m", {"chord_count": 7, "seg_per_wire": 11}, 8),
        ("lpda_uhf", {"chord_count": 8, "seg_per_wire": 7}, 6),
    ],
)
def test_all_composite_presets_retessellate_valid(
    preset_key: str, kw: dict[str, int], min_delta: int
) -> None:
    doc = preset_document(find_preset(preset_key))
    assert doc.has_parametric is True, preset_key
    dd = doc.to_dict()
    st = parametric_controls_state(dd)
    assert st is not None, preset_key
    w0 = len(doc.antennas[0].wires)

    dd2 = retessellate_parametric(dd, **kw)
    rebuilt = AntennaDocument.from_dict(dd2)
    assert rebuilt.audit()[0] == [], (preset_key, rebuilt.audit()[0])
    discretize_document(rebuilt, rebuilt.meta.freq_hz)
    w1 = len(rebuilt.antennas[0].wires)
    assert w1 >= w0 + min_delta, (preset_key, w0, w1)


def test_gui_helix_spider_net_row_and_context_labels() -> None:
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from antfieldbench.ui.main_window import build_main_window

    app = QApplication.instance() or QApplication([])
    win = build_main_window(auto_compute=False)
    win.resize(1380, 900)
    win.show()
    try:
        # Helix shows 2nd reflector-net row
        win._load_preset_by_key("helix_6turn_2450", force_auto=False)
        app.processEvents()
        assert win.geom_curve_bar.isHidden() is False
        assert win.curve_net_row.isHidden() is False
        assert win.curve_rings_spin.isHidden() is True
        assert win.curve_chords_lbl.text() == "Steps"
        assert win.curve_net_ribs_lbl.text() == "Ribs"
        assert win.curve_net_rings_lbl.text() == "Rings"
        w0 = win.wire_table.rowCount()
        win.curve_net_ribs_spin.setValue(12)
        win.curve_net_rings_spin.setValue(5)
        app.processEvents()
        assert win.wire_table.rowCount() > w0

        # Planar spiral hides 2nd reflector-net row
        win._load_preset_by_key("planar_spiral_70cm", force_auto=False)
        app.processEvents()
        assert win.geom_curve_bar.isHidden() is False
        assert win.curve_net_row.isHidden() is True

        # BiQuad shows Cross spinbox on row 1
        win._load_preset_by_key("biquad_2450", force_auto=False)
        app.processEvents()
        assert win.geom_curve_bar.isHidden() is False
        assert win.curve_net_row.isHidden() is True
        assert win.curve_rings_spin.isHidden() is False
        assert win.curve_chords_lbl.text() == "Wires"
        assert win.curve_rings_lbl.text() == "Cross"
        wb0 = win.wire_table.rowCount()
        win.curve_rings_spin.setValue(4)
        app.processEvents()
        assert win.wire_table.rowCount() > wb0

        # ADS-B GP shows Radials
        win._load_preset_by_key("adsb_1090", force_auto=False)
        app.processEvents()
        assert win.geom_curve_bar.isHidden() is False
        assert win.curve_chords_lbl.text() == "Radials"

        # RU switch translates context labels cleanly
        win.set_lang("ru")
        win._load_preset_by_key("helix_6turn_2450", force_auto=False)
        app.processEvents()
        assert win.curve_chords_lbl.text() == "Шагов"
        assert win.curve_net_lbl.text() == "Сетка рефл.:"
        assert win.curve_net_ribs_lbl.text() == "Рёбер"
        assert win.curve_net_rings_lbl.text() == "Кольца"
    finally:
        win.close()
