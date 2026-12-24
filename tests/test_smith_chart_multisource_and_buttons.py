"""Regression tests for multi-source Smith chart matching (QFH / Turnstile),
active-backend parity, Ladder dialog sync/defaults, and Smith UX controls."""
from __future__ import annotations

import pytest

from antfieldbench.analysis.matching import (
    MatchError,
    match_series_ladder,
    match_series_reactance,
    pad_match,
    series_to_target,
)
from antfieldbench.presets import find_preset, preset_document
from antfieldbench.solver import get_backend
from antfieldbench.solver.protocol import SolveProblem, SolverOptions


def _port_zins(doc, backend: str = "galerkin_dense") -> list[complex]:
    sol = get_backend(backend).solve(
        SolveProblem(document=doc, freq_hz=doc.meta.freq_hz),
        SolverOptions(backend=backend),
    )
    zps = sol.diagnostics.get("zin_per_source")
    assert zps is not None and len(zps) == len(doc.antennas[0].sources)
    return [complex(z) for z in zps]


def test_multisource_matching_refuse_default_and_symmetric_mode() -> None:
    qfh = preset_document(find_preset("qfh_noaa_137"))
    turn = preset_document(find_preset("turnstile_2m"))

    # Default multi_source='refuse' keeps existing contract intact
    with pytest.raises(MatchError, match="exactly one source"):
        match_series_reactance(qfh, qfh.meta.freq_hz, backend="galerkin_dense")
    with pytest.raises(MatchError, match="exactly one source"):
        series_to_target(qfh, qfh.meta.freq_hz, 50 + 0j, backend="galerkin_dense")
    with pytest.raises(MatchError, match="exactly one source"):
        pad_match(qfh, qfh.meta.freq_hz, backend="galerkin_dense")
    with pytest.raises(MatchError, match="exactly one source"):
        match_series_ladder(
            qfh, qfh.meta.freq_hz, 50 + 0j, [(1, "B1"), (2, "B1")],
            backend="galerkin_dense",
        )

    # Symmetric Resonate on QFH (already resonant) & Turnstile (detuned? checks both ports)
    res_qfh, rep_qfh = match_series_reactance(
        qfh, qfh.meta.freq_hz, backend="galerkin_dense",
        multi_source="symmetric",
    )
    assert rep_qfh["n_sources"] == 2
    assert len(rep_qfh["zin_per_source_after"]) == 2
    assert all(abs(z["x_ohm"]) <= 1.0 for z in rep_qfh["zin_per_source_after"])
    assert res_qfh is not None

    res_turn, rep_turn = match_series_reactance(
        turn, turn.meta.freq_hz, backend="galerkin_dense",
        multi_source="symmetric",
    )
    assert rep_turn["n_sources"] == 2
    z_turn_after = _port_zins(res_turn)
    assert all(abs(z.imag) <= 0.5 for z in z_turn_after)

    # Symmetric Pad -> Zref on QFH lands BOTH ports on 50 + 0j
    pad_qfh, rep_pad = pad_match(
        qfh, qfh.meta.freq_hz, zref_ohm=50.0,
        backend="galerkin_dense", multi_source="symmetric",
    )
    assert rep_pad["n_sources"] == 2
    assert len(pad_qfh.antennas[0].loads) == 2
    z_pad_after = _port_zins(pad_qfh)
    for z in z_pad_after:
        assert abs(z - (50.0 + 0.0j)) < 0.1

    # Re-matching with replace_source_loads=True replaces instead of refusing
    tgt = complex(55.0, 10.0)
    tgt_qfh, rep_tgt = series_to_target(
        pad_qfh, pad_qfh.meta.freq_hz, tgt,
        backend="galerkin_dense", multi_source="symmetric",
        replace_source_loads=True,
    )
    assert rep_tgt["n_sources"] == 2
    assert len(tgt_qfh.antennas[0].loads) == 2
    for z in _port_zins(tgt_qfh):
        assert abs(z - tgt) < 0.2

    # Symmetric Ladder on QFH: verify mirrored positions accepted (non-singular)
    # and reports honestly whether 50+0j is reachable or raises MatchError
    try:
        lad_doc, rep_lad = match_series_ladder(
            qfh, qfh.meta.freq_hz, 50 + 0j, [(1, "B1"), (2, "B1")],
            backend="galerkin_dense", multi_source="symmetric",
        )
        assert rep_lad["n_sources"] == 2
        assert len(lad_doc.antennas[0].loads) == 4
    except MatchError as exc:
        assert "rank-deficient" not in str(exc)
        assert "exactly one source" not in str(exc)


def test_gui_smith_chart_qfh_buttons_ladder_and_surface() -> None:
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication, QLineEdit, QPushButton

    from antfieldbench.ui.main_window import build_main_window
    from antfieldbench.ui.smith_view import smith_gamma

    app = QApplication.instance() or QApplication([])
    win = build_main_window(auto_compute=True)
    win.resize(1280, 800)
    win.show()
    try:
        win._load_preset_by_key("qfh_noaa_137", force_auto=True)
        assert win.wait_for_work()
        win.tabs_out.setCurrentIndex(2)  # Smith tab
        app.processEvents()

        # 1. Resonate (jX) on QFH succeeds cleanly without red banner
        win.smith_resonate_btn.click()
        app.processEvents()
        assert win._banner_state != "error"

        # 2. Pad -> Zref enables Apply Match and draws orange match curve
        win.smith_pad_btn.click()
        app.processEvents()
        assert win._banner_state != "error"
        assert win.smith_apply_btn.isEnabled() is True
        mg, midx = win.smith_plot.match_data()
        assert len(mg) > 0 and midx >= 0

        # 3. Apply Match commits 2 symmetric loads & keeps chart trace visible
        win.smith_apply_btn.click()
        app.processEvents()
        assert len(win.doc.antennas[0].loads) == 2
        assert win.smith_apply_btn.isEnabled() is False
        assert len(win.smith_plot.match_data()[0]) > 0
        assert win.undo() is True
        assert len(win.doc.antennas[0].loads) == 0
        assert win.redo() is True
        assert len(win.doc.antennas[0].loads) == 2

        # 4. Interactive Smith click re-matches cleanly (replace_source_loads=True)
        win._emb_smith_commit(smith_gamma(complex(55.0, 5.0), 50.0))
        app.processEvents()
        assert win.smith_apply_btn.isEnabled() is True

        # 5. Clear resets target, match trace, and pins
        win.smith_plot.toggle_pin_index(0)
        win.smith_clear_btn.click()
        assert win.smith_plot.match_data()[0] == []
        assert win.smith_plot._target is None
        assert len(win.smith_plot.pinned_indices) == 0

        # 6. Ladder dialog defaults to non-singular 1:B1,2:B1 on QFH
        #    and refreshes automatically when switching from dipole -> QFH
        win._load_preset_by_key("dipole_20m", force_auto=False)
        dlg = win.open_ladder_dialog()
        edits = dlg.findChildren(QLineEdit)
        pos_dipole = edits[1].text()
        assert pos_dipole != "1:B1,2:B1"

        win._load_preset_by_key("qfh_noaa_137", force_auto=False)
        dlg = win.open_ladder_dialog()
        edits = dlg.findChildren(QLineEdit)
        assert edits[1].text() == "1:B1,2:B1"
        btns = dlg.findChildren(QPushButton)
        assert len(btns) == 2

        # 7. Switching to a 3D surface disables all Smith action buttons incl. Apply
        win._load_preset_by_key("surface_dish_2450", force_auto=False)
        app.processEvents()
        assert win.smith_resonate_btn.isEnabled() is False
        assert win.smith_pad_btn.isEnabled() is False
        assert win.smith_ladder_btn.isEnabled() is False
        assert win.smith_apply_btn.isEnabled() is False
    finally:
        win.close()
