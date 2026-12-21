"""M9l Smith-chart gates: the chart math is exact against hand-
computed reflection coefficients, the plotted points are pinned to
the ENGINE sweep dataset (same seam doctrine as pattern_view), and a
document mutation provably invalidates the stale plot."""
from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402

pytest.importorskip("PySide6")

DECK = "benchmarks/bakeoffs/decks/free_u41.afb.json"


@pytest.fixture()
def _app():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def test_gamma_math_exact(_app):
    from antfieldbench.ui.smith_view import smith_gamma

    assert smith_gamma(50 + 0j, 50.0) == pytest.approx(0 + 0j)
    assert smith_gamma(0 + 0j, 50.0) == pytest.approx(-1 + 0j)
    assert smith_gamma(2 * 50 + 0j, 50.0) == pytest.approx(1 / 3 + 0j)
    # pure reactance sits ON |Gamma| = 1: (j-1)/(j+1) = j exactly
    g = smith_gamma(0 + 50j, 50.0)
    assert g == pytest.approx(0 + 1j)
    assert abs(abs(g) - 1.0) < 1e-12
    # hand-computed: (z-1)/(z+1) for z = 0.5+0.5j is -0.2+0.4j
    assert smith_gamma(0.5 + 0.5j, 1.0) == pytest.approx(-0.2 + 0.4j)


def _win(_app):
    from antfieldbench.ui.main_window import build_main_window

    return build_main_window(DECK)


def test_plotted_points_are_the_engine_dataset(_app):
    import numpy as np

    from antfieldbench.analysis.sweep import sweep_frequencies
    from antfieldbench.ui.main_window import load_project
    from antfieldbench.ui.smith_view import SmithPlot, smith_gamma

    win = _win(_app)
    try:
        doc = load_project(DECK)
        ds = sweep_frequencies(
            doc, np.linspace(13.9e6, 14.2e6, 5))
        win._last_sweep = ds
        win._on_smith()
        plot = win._smith_dlg.findChild(SmithPlot)
        gammas, zref, outside = plot.data()
        assert zref == pytest.approx(doc.setup.zref_ohm)
        assert len(gammas) == len(ds.points)
        expect = [smith_gamma(p.zin_ohm, zref) for p in ds.points]
        for g, e in zip(gammas, expect, strict=True):
            assert g == pytest.approx(e, rel=1e-12, abs=1e-15)
        assert outside == 0  # passive solutions: inside the disc
    finally:
        win.close()


def test_mutation_invalidates_and_ru_chrome(_app):
    import numpy as np

    from antfieldbench.analysis.sweep import sweep_frequencies
    from antfieldbench.ui.main_window import load_project
    from antfieldbench.ui.smith_view import SmithPlot

    win = _win(_app)
    try:
        doc = load_project(DECK)
        win._last_sweep = sweep_frequencies(
            doc, np.linspace(14.0e6, 14.1e6, 3))
        win._on_smith()
        plot = win._smith_dlg.findChild(SmithPlot)
        assert len(plot.data()[0]) == 3

        dd = win.doc.to_dict()
        ant = dd["antennas"][0]["wires"][0]
        ant["p2"]["y"] = 1.05
        assert win.apply_candidate(dd, "nudge") is True
        assert win._last_sweep is None  # stale plot invalidated

        win.set_lang("ru")
        win._on_smith()
        plot = win._smith_dlg.findChild(SmithPlot)
        title, none_text, foot = plot.texts()
        assert "Диаграмма Смита" in win._smith_dlg.windowTitle()
        assert "Диаграмма Смита" in title
        assert "развёртк" in none_text
        assert plot.data()[0] == []
    finally:
        win.close()


def test_paint_smoke_nonblank(_app):
    from PySide6.QtGui import QImage

    from antfieldbench.ui.smith_view import SmithPlot

    plot = SmithPlot()
    plot.resize(400, 400)
    plot.set_points([complex(1.4, -0.3), complex(1.0, 0.0),
                     complex(0.6, 0.3)], 50.0,
                    "t", "none", "foot")
    img = QImage(400, 400, QImage.Format.Format_ARGB32)
    img.fill(0xFFFFFFFF)
    plot.render(img)
    colored = sum(1 for y in range(0, 400, 4)
                  for x in range(0, 400, 4)
                  if (img.pixel(x, y) & 0xFFFFFF) != 0xFFFFFF)
    assert colored > 200  # grid + trace actually drew something
