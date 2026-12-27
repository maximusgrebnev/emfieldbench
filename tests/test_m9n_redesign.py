"""M9n interactive chart redesign gates: the inverse chart math is
exact (round-trip + hand-computed), series_to_target REFUSES
non-passive targets by name and VERIFIES every accepted one with a
fresh solve (rel err <= 1e-6), and the GUI click flow lands on a
document bit-identical to the core's + undoes exactly."""
from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402

from emfieldbench.analysis.matching import (  # noqa: E402
    MatchError,
    series_to_target,
)
from emfieldbench.model import builders  # noqa: E402
from emfieldbench.model.hashing import document_model_hash  # noqa: E402

FREQ = 14.05e6
LAM = builders.C_M_PER_S / FREQ
DECK = "benchmarks/bakeoffs/decks/free_u41.emfb.json"


def _zin(doc, freq=FREQ):
    from emfieldbench.solver import get_backend
    from emfieldbench.solver.protocol import SolveProblem, SolverOptions

    s = get_backend("reference_dense").solve(
        SolveProblem(document=doc, freq_hz=freq), SolverOptions())
    return complex(s.zin)


def test_inverse_chart_math_exact():
    pytest.importorskip("PySide6")
    from emfieldbench.ui.smith_view import (
        smith_gamma,
        smith_z_from_gamma,
    )

    for z in (50 + 0j, 30 + 40j, 100 - 25j, 1.57 - 0j):
        back = smith_z_from_gamma(smith_gamma(z, 50.0), 50.0)
        assert back == pytest.approx(z, rel=1e-12)
    # hand-computed: G = -0.939 with zref 50 -> z ~ 1.573
    z = smith_z_from_gamma(-0.939 + 0j, 50.0)
    assert z == pytest.approx(50 * 0.061 / 1.939, rel=1e-12)


def test_series_to_target_verified_and_refused():
    doc = builders.build_dipole(FREQ, length_m=0.44 * LAM)
    z0 = _zin(doc)
    target = complex(z0.real + 10.0, 0.0)  # real part UP: passive OK
    new_doc, rep = series_to_target(doc, FREQ, target)
    assert rep["verify_rel_err"] <= 1e-6
    assert abs(rep["element"]["x_ohm"] - (-z0.imag)) < 1e-9
    assert abs(rep["element"]["r_ohm"] - 10.0) < 1e-9
    z1 = _zin(new_doc)
    assert z1 == pytest.approx(target, rel=1e-9)
    loads = new_doc.to_dict()["antennas"][0]["loads"]
    assert len(loads) == 1 and loads[0]["kind"] == "rjx"

    # non-passive target: series R would go NEGATIVE -> refused
    with pytest.raises(MatchError, match="negative"):
        series_to_target(doc, FREQ, complex(z0.real - 10.0, z0.imag))
    assert document_model_hash(doc) == document_model_hash(
        builders.build_dipole(FREQ, length_m=0.44 * LAM))

    dd = doc.to_dict()
    dd["antennas"][0]["loads"] = [{"kind": "rjx", "wire": 1,
                                   "pulse": "B0",
                                   "params": {"r_ohm": 1.0,
                                              "x_ohm": 0.0}}]
    from emfieldbench.model.document import AntennaDocument

    with pytest.raises(MatchError, match="existing loads"):
        series_to_target(AntennaDocument.from_dict(dd), FREQ, target)


def test_widget_gamma_at_roundtrip():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    QApplication.instance() or QApplication([])
    from emfieldbench.ui.smith_view import SmithPlot

    plot = SmithPlot()
    plot.resize(400, 400)
    assert plot.gamma_at(200.0, 200.0) == pytest.approx(0 + 0j)
    cx, cy, rr = plot._geom()
    for g in (0.3 - 0.4j, -0.9 + 0.1j, 1 / 2 ** 0.5 / 2 ** 0.5 * (1 + 1j)):
        pt = plot._to_px(cx, cy, rr, g)
        assert plot.gamma_at(pt.x(), pt.y()) == pytest.approx(g,
                                                              abs=1e-9)


def test_gui_click_flow_lands_on_core_identical_document():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication, QPushButton

    _app = QApplication.instance() or QApplication([])  # noqa: F841
    from emfieldbench.io.project import load_project
    from emfieldbench.ui.main_window import build_main_window
    from emfieldbench.ui.smith_view import SmithPlot, smith_gamma

    win = build_main_window(DECK)
    try:
        win._on_smith()
        plot = win._smith_dlg.findChild(SmithPlot)
        zref = win.doc.setup.zref_ohm
        z0 = _zin(win.doc, win.doc.meta.freq_hz)
        target = complex(z0.real + 5.0, z0.imag + 100.0)
        g_t = smith_gamma(target, zref)
        # the registered click callback (same code path a real
        # mousePressEvent feeds)
        plot._on_target(g_t)
        # compare against the core path fed the SAME inverse-
        # transformed target the widget actually produced (float
        # round-trips are ULP-exact only along identical arithmetic)
        from emfieldbench.ui.smith_view import smith_z_from_gamma

        z_t = smith_z_from_gamma(g_t, zref)
        core_doc, _ = series_to_target(win.doc, win.doc.meta.freq_hz,
                                       z_t)
        btns = win._smith_dlg.findChildren(QPushButton)
        assert len(btns) == 1 and btns[0].isEnabled()
        btns[0].click()
        assert document_model_hash(win.doc) == document_model_hash(
            core_doc)
        assert win.undo() is True
        assert document_model_hash(win.doc) == document_model_hash(
            load_project(DECK))
        # stale candidate: click a new target, mutate the document,
        # then press Apply -> refused, nothing changes
        plot._on_target(smith_gamma(complex(z0.real + 7.0, z0.imag),
                                    zref))
        dd = win.doc.to_dict()
        dd["antennas"][0]["wires"][0]["p2"]["y"] = 1.05
        assert win.apply_candidate(dd, "nudge") is True
        nudge_hash = document_model_hash(win.doc)
        btns[0].click()  # stale -> refused
        assert document_model_hash(win.doc) == nudge_hash
    finally:
        win.close()
