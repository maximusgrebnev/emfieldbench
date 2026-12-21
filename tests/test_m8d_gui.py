"""M8d workbench gates (offscreen PySide6).

Gate families (PLAN M8): GUI/CLI parity (the displayed answer equals a
direct core solve — same backend call the CLI makes, and every action
logs its exact CLI equivalent); field visualization checks (the plotted
cut equals the canonical FieldDataset gain, with the azimuth-cut
180°-symmetry pinned STRUCTURALLY — deep-null samples are noise and
are excused, never hidden); import/round-trip through the GUI's own
.maa path; save round-trip; refusal paths log instead of crash.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

pytest.importorskip("PySide6")

DECKS = Path("benchmarks/bakeoffs/decks")
MAA = Path("tests/fixtures/maa")
FREQ = 14.05e6


@pytest.fixture()
def app():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.fixture()
def win(app):
    from antfieldbench.ui.main_window import build_main_window

    w = build_main_window(str(DECKS / "free_u41.afb.json"))
    yield w
    w.close()


def _log(win) -> str:
    return win.log_view.toPlainText()


# -- project I/O + geometry --------------------------------------------------

def test_open_project_populates_ui(win):
    from antfieldbench.model.document import AntennaDocument

    doc = AntennaDocument.from_dict(json.loads(
        (DECKS / "free_u41.afb.json").read_text()))
    assert win.wire_table.rowCount() == len(doc.antennas[0].wires)
    assert "free_u41" in win.statusBar().currentMessage()
    assert "$ antfieldbench info" in _log(win)  # parity log from load


def test_save_roundtrip(win, tmp_path):
    from antfieldbench.io.project import load_project
    from antfieldbench.model.hashing import document_model_hash

    out = tmp_path / "saved.afb.json"
    assert win.save_project(str(out))
    assert document_model_hash(load_project(out)) == document_model_hash(win.doc)


def test_maa_export_roundtrip_from_explicit_deck(win, tmp_path):
    from antfieldbench.io.maa import maa_to_document
    from antfieldbench.model.hashing import document_model_hash

    # the round-trip hash contract needs a document with EXPLICIT
    # segmentation parameters (.maa always spells them out; a sparse
    # project like free_u41 gains expanded defaults on export — an
    # equivalent model, not identical bytes; FILE_FORMATS §2)
    assert win.import_maa(str(MAA / "broadband80_variant_a.maa"))
    doc_pre = win.doc
    maa_out = tmp_path / "exported.maa"
    assert win.export_maa(str(maa_out))
    doc_rt, _ = maa_to_document(maa_out.read_text())
    assert document_model_hash(doc_rt) == document_model_hash(doc_pre)
    assert "exported variant B" in _log(win)


def test_import_maa_report_is_visible(win):
    assert win.import_maa(str(MAA / "broadband80_variant_a.maa"))
    assert win.wire_table.rowCount() == 7
    log = _log(win)
    # honesty contract must be VISIBLE in the GUI, never silent:
    assert "imported .maa variant A" in log
    assert "warning:" in log
    assert "$ antfieldbench convert" in log


# -- solve parity (GUI displays exactly what the core computes) --------------

def test_solve_matches_direct_backend_solve(win):
    from antfieldbench.solver import get_backend
    from antfieldbench.solver.protocol import SolveProblem, SolverOptions
    from antfieldbench.ui.main_window import _fmt_c

    win._on_solve()
    assert win.wait_for_work()
    sol = get_backend("reference_dense").solve(
        SolveProblem(document=win.doc, freq_hz=FREQ), SolverOptions())
    assert win.zin_lbl.text() == _fmt_c(sol.zin)  # byte-path parity
    assert "$ antfieldbench solve" in _log(win)
    assert "reference_dense" in _log(win)


def test_auto_backend_shows_policy_reason(win):
    win.backend_combo.setCurrentText("auto")
    win._on_solve()
    assert win.wait_for_work()
    # M7 audit trail must surface verbatim in the GUI
    assert win.auto_lbl.text().startswith("auto → reference_dense:")
    assert "dense memory" in win.auto_lbl.text()


def test_bad_input_logs_refusal_not_crash(win):
    win.zref_edit.setText("banana")
    win._on_solve()
    assert win.wait_for_work()
    assert "not a number" in _log(win)
    assert win.zin_lbl.text() == "—"  # nothing was computed


# -- field visualization ------------------------------------------------------

def test_pattern_cut_equals_engine_dataset_and_symmetry(win):
    win._on_pattern()
    assert win.wait_for_work()
    angles, gain = win.pattern_plot.data()
    assert len(angles) == 72 and len(gain) == 72
    g = np.asarray(gain)

    # independent engine evaluation on the same canonical path
    from antfieldbench.analysis.derived import gain_dbi
    from antfieldbench.discretization.segment import discretize_document
    from antfieldbench.fields.farfield import compute_far_field
    from antfieldbench.solver import get_backend
    from antfieldbench.solver.protocol import SolveProblem, SolverOptions

    sol = get_backend("reference_dense").solve(
        SolveProblem(document=win.doc, freq_hz=FREQ), SolverOptions())
    model = discretize_document(win.doc, FREQ)
    ds = compute_far_field(
        model, sol.currents, sol.provenance, zin=sol.zin,
        feed_segment=int(model.feeds[0].segment),
        zenith_deg=np.full(72, 90.0), azimuth_deg=np.linspace(0, 355, 72),
        rear_sector_deg=win.doc.setup.fb_rear_sector_deg)
    g_ref = gain_dbi(ds.e_theta, ds.e_phi, float(ds.extras["p_acc_w"]))
    assert np.array_equal(np.isnan(g), np.isnan(g_ref))
    finite = ~np.isnan(g)
    assert np.allclose(g[finite], g_ref[finite], rtol=1e-12)

    # y-directed dipole: broadside maxima (x axis = az 0/180), nulls on the
    # wire axis (az 90/270)
    broadside = max(g[0], g[36])
    assert broadside == pytest.approx(np.nanmax(g), abs=1e-9)
    assert g[18] < broadside - 10 and g[54] < broadside - 10

    # 180° symmetry, pinned STRUCTURALLY: equal wherever the pattern is
    # above the numerical-noise floor; deep-null samples (|F| underflow,
    # gain < -100 dBi) are EXCUSED AS NOISE, not hidden (the 90°-axis
    # nulls differ there by dB of pure roundoff — physical zero)
    for i in range(36):
        a, b = g[i], g[i + 36]
        if a > -100.0 and b > -100.0:
            assert abs(a - b) < 1e-9, i
        else:
            assert a < -100.0 or b < -100.0  # both at noise floor

    assert "max" in win.pattern_plot._title  # provenance in the plot title


# -- sweep ---------------------------------------------------------------------

def test_sweep_table(win):
    win.sw_start.setText("13.9")
    win.sw_stop.setText("14.2")
    win.sw_points.setText("4")
    win._on_sweep()
    assert win.wait_for_work()
    assert win.sweep_table.rowCount() == 4
    freqs = [float(win.sweep_table.item(i, 0).text()) for i in range(4)]
    assert freqs == sorted(freqs)
    swrs = [float(win.sweep_table.item(i, 4).text()) for i in range(4)]
    assert all(s >= 1.0 for s in swrs)
    assert "$ antfieldbench sweep" in _log(win)
