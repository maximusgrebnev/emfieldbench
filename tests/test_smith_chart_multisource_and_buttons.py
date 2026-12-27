"""Regression tests for multi-source Smith chart matching (QFH / Turnstile),
active-backend parity, Ladder dialog sync/defaults, and Smith UX controls."""
from __future__ import annotations

import pytest

from emfieldbench.analysis.matching import (
    MatchError,
    match_series_ladder,
    match_series_reactance,
    pad_match,
    series_to_target,
)
from emfieldbench.presets import find_preset, preset_document
from emfieldbench.solver import get_backend
from emfieldbench.solver.protocol import SolveProblem, SolverOptions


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

    from emfieldbench.ui.main_window import build_main_window
    from emfieldbench.ui.smith_view import smith_gamma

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


def test_tcda_coupled_array_resonate_and_pad_schur() -> None:
    """Tightly coupled 6-element TCDA array must converge in 2 solves via exact
    Schur-complement port admittance (previously oscillated and failed in 6
    evals) on both galerkin_pws and rwg_surface, reach Pad at Zref=120 Ω, and
    honestly refuse Pad at unreachable Zref=50 Ω."""
    tcda = preset_document(find_preset("tcda_wideband_6el"))
    f = tcda.meta.freq_hz

    for bk in ("galerkin_pws", "rwg_surface"):
        res_doc, rep = match_series_reactance(
            tcda, f, backend=bk, multi_source="symmetric",
            replace_source_loads=True,
        )
        assert len(res_doc.antennas[0].loads) == 6
        assert rep["n_evals"] == 2
        assert max(abs(z["x_ohm"]) for z in rep["zin_per_source_after"]) < 1e-6

    pad_doc, rep_120 = pad_match(
        tcda, f, zref_ohm=120.0, backend="galerkin_pws",
        multi_source="symmetric", replace_source_loads=True,
    )
    assert len(pad_doc.antennas[0].loads) == 6
    assert rep_120["n_evals"] == 2
    assert rep_120["verify_rel_err"] < 1e-9

    with pytest.raises(MatchError, match="passive series r >= 0"):
        pad_match(
            tcda, f, zref_ohm=50.0, backend="galerkin_pws",
            multi_source="symmetric", replace_source_loads=True,
        )


def test_gui_smith_pad_refusal_after_resonate_clears_stale_state_and_keeps_banner() -> None:
    """Pressing Resonate then Pad->Zref when Re(Zin) > Zref (e.g. dipole_20m
    or axial helix) must clear the stale Resonate Apply button and preview
    overlay, show the honest refusal in the Smith HUD, and NOT flip the top
    project sync banner into a red error state."""
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from emfieldbench.ui.main_window import build_main_window

    app = QApplication.instance() or QApplication([])
    win = build_main_window(auto_compute=False)
    try:
        win._load_preset_by_key("dipole_20m", force_auto=False)
        assert win.analyze_all(include_sweep=True, step_3d_deg=15.0) is True
        while win._worker is not None:
            app.processEvents()
        assert win._banner_state == "synced_all"

        # 1. Resonate succeeds -> Apply Match enabled & preview trace shown
        win.smith_resonate_btn.click()
        app.processEvents()
        assert win.smith_apply_btn.isEnabled() is True
        assert win._emb_smith_state["dd"] is not None
        assert len(win.smith_plot.match_data()[0]) > 0

        # 2. Pad -> Zref refuses because Re(Zin) ~ 73 ohm > Zref = 50 ohm
        win.smith_pad_btn.click()
        app.processEvents()
        assert win.smith_apply_btn.isEnabled() is False
        assert win._emb_smith_state["dd"] is None
        assert win.smith_plot.match_data()[0] == []
        assert getattr(win.smith_plot, "_target", None) is None
        assert "SERIES pad" in win.smith_hud_lbl.text()
        # Global project banner stays synced — not hijacked into red error!
        assert win._banner_state == "synced_all"
    finally:
        win.close()
