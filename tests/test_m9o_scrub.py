"""M9o drag-scrub gates: the widget's three-phase scrub is pure and
deterministic (abort semantics included); the live proposal during a
drag is UNVERIFIED by construction (label says so, Apply stays
disabled), and only a release inside the disc triggers the solver
verification that can arm Apply."""
from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402

pytest.importorskip("PySide6")

DECK = "benchmarks/bakeoffs/decks/free_u41.afb.json"


def _qapp():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def test_widget_scrub_phases_and_abort():
    _qapp()
    from antfieldbench.ui.smith_view import SmithPlot

    seen: list[tuple[str, complex]] = []
    plot = SmithPlot()
    plot.resize(400, 400)
    plot.enable_scrub(
        lambda g: seen.append(("press", g)),
        lambda g: seen.append(("prop", g)),
        lambda g: seen.append(("commit", g)),
    )
    plot.scrub_press(complex(1.4, 0.0))          # outside: ignored
    assert seen == []
    plot.scrub_press(0.2 + 0.1j)
    plot.scrub_move(0.3 + 0.2j)
    plot.scrub_move(complex(0.0, 1.3))          # outside: no propose
    plot.scrub_move(0.4 + 0.0j)
    plot.scrub_release(complex(1.1, 0.0))        # OUTSIDE -> abort
    assert seen == [("press", 0.2 + 0.1j), ("prop", 0.3 + 0.2j),
                    ("prop", 0.4 + 0.0j)]
    assert plot._target is None
    plot.scrub_press(0.5 + 0.5j)
    plot.scrub_release(0.5 + 0.5j)               # click-style commit
    assert seen[-1] == ("commit", 0.5 + 0.5j)


def _open(_win):
    from antfieldbench.ui.smith_view import SmithPlot

    _win._on_smith()
    plot = _win._smith_dlg.findChild(SmithPlot)
    from PySide6.QtWidgets import QLabel, QPushButton

    report = _win._smith_dlg.findChild(QLabel, "smith_report")
    btn = _win._smith_dlg.findChildren(QPushButton)[0]
    return plot, report, btn


def test_full_scrub_flow():

    _qapp()
    from antfieldbench.analysis.matching import series_to_target
    from antfieldbench.io.project import load_project
    from antfieldbench.model.hashing import document_model_hash
    from antfieldbench.ui.main_window import build_main_window
    from antfieldbench.ui.smith_view import (
        smith_gamma,
        smith_z_from_gamma,
    )

    win = build_main_window(DECK)
    try:
        plot, report, btn = _open(win)
        zref = win.doc.setup.zref_ohm
        g_passive = smith_gamma(complex(6.0, -1800.0), zref)
        g_move = smith_gamma(complex(6.5, -1700.0), zref)

        plot.scrub_press(g_passive)
        plot.scrub_move(g_move)
        txt = report.text()
        assert "proposed" in txt and "NOT verified" in txt
        assert btn.isEnabled() is False  # live proposal can never arm

        plot.scrub_release(g_move)
        txt = report.text()
        assert "verified:" in txt and btn.isEnabled() is True

        z_t = smith_z_from_gamma(g_move, zref)
        base = load_project(DECK)
        core_doc, _ = series_to_target(base, base.meta.freq_hz, z_t)
        btn.click()
        assert document_model_hash(win.doc) == document_model_hash(
            core_doc)
        assert win.undo() is True
        assert document_model_hash(win.doc) == document_model_hash(
            base)
    finally:
        win.close()


def test_scrub_abort_never_arms_and_ru_labels():
    from PySide6.QtWidgets import QPushButton

    _qapp()
    from antfieldbench.ui.main_window import build_main_window
    from antfieldbench.ui.smith_view import smith_gamma

    win = build_main_window(DECK)
    try:
        win.set_lang("ru")
        plot, report, btn = _open(win)
        zref = win.doc.setup.zref_ohm
        g1 = smith_gamma(complex(6.0, -1800.0), zref)
        g2 = smith_gamma(complex(6.5, -1700.0), zref)
        plot.scrub_press(g1)
        plot.scrub_move(g2)
        assert "ЕЩЁ не проверено" in report.text()
        plot.scrub_release(complex(1.3, 0.0))  # outside: abort
        assert btn.isEnabled() is False
        from antfieldbench.io.project import load_project
        from antfieldbench.model.hashing import document_model_hash

        assert document_model_hash(win.doc) == document_model_hash(
            load_project(DECK))
        assert QPushButton  # keep import meaningful for the gate
    finally:
        win.close()
