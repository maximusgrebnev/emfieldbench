"""M9r lossy-pad gates: the pad lands Zin EXACTLY on zref (fresh
solve proves it), the efficiency is exact algebra (Re(Zin0)/zref)
and is REPORTED, Re > zref is refused with the physics reason (a
series element cannot do a shunt arm's job), and the GUI inherits
every one of these guarantees."""
from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402

from antfieldbench.analysis.matching import (  # noqa: E402
    MatchError,
    pad_match,
)
from antfieldbench.io.project import load_project  # noqa: E402
from antfieldbench.model import builders  # noqa: E402
from antfieldbench.model.document import AntennaDocument  # noqa: E402
from antfieldbench.model.hashing import document_model_hash  # noqa: E402
from antfieldbench.solver import get_backend  # noqa: E402
from antfieldbench.solver.protocol import (  # noqa: E402
    SolveProblem,
    SolverOptions,
)

FREQ = 14.05e6
LAM = builders.C_M_PER_S / FREQ
DECK = "benchmarks/bakeoffs/decks/free_u41.afb.json"


def _zin(doc, freq=FREQ):
    s = get_backend("reference_dense").solve(
        SolveProblem(document=doc, freq_hz=freq), SolverOptions())
    return complex(s.zin)


def _load_count(doc):
    return len(doc.to_dict()["antennas"][0]["loads"])


def test_deck_pads_exact_with_reported_loss():
    deck = load_project(DECK)
    z0 = _zin(deck)
    new_doc, rep = pad_match(deck, FREQ)
    assert rep["verify_rel_err"] <= 1e-9
    assert abs(rep["pad"]["r_ohm"] - (50.0 - z0.real)) < 1e-9
    assert abs(rep["pad"]["x_ohm"] + z0.imag) < 1e-9
    # efficiency: independent expectation = Re0 / zref EXACTLY
    assert rep["efficiency"] == pytest.approx(z0.real / 50.0,
                                              rel=1e-12)
    assert rep["efficiency"] < 0.05  # the honest headline: tiny
    z1 = _zin(new_doc)
    assert z1 == pytest.approx(50 + 0j, rel=1e-9)
    assert _load_count(new_doc) == 1
    assert document_model_hash(deck) == document_model_hash(
        load_project(DECK))


def test_re_above_zref_refused_with_physics_reason():
    doc = builders.build_dipole(FREQ, length_m=0.44 * LAM)
    assert _zin(doc).real > 50.0  # measured precondition
    h0 = document_model_hash(doc)
    with pytest.raises(MatchError, match="only raise"):
        pad_match(doc, FREQ)
    assert document_model_hash(doc) == h0


def test_degenerate_zref_equal_re_is_lossless():
    deck = load_project(DECK)
    r0 = _zin(deck).real
    _nd, rep = pad_match(deck, FREQ, zref_ohm=r0)
    assert rep["pad"]["r_ohm"] == 0.0
    assert rep["efficiency"] == pytest.approx(1.0, rel=1e-12)
    assert rep["verify_rel_err"] <= 1e-9


def test_pad_guard_refusals():
    deck = load_project(DECK)
    h0 = document_model_hash(deck)
    with pytest.raises(MatchError, match="zref must be positive"):
        pad_match(deck, FREQ, zref_ohm=-1.0)
    dd = deck.to_dict()
    dd["antennas"][0]["loads"] = [{"kind": "rjx", "wire": 1,
                                   "pulse": "B0",
                                   "params": {"r_ohm": 1.0,
                                              "x_ohm": 0.0}}]
    with pytest.raises(MatchError, match="existing loads"):
        pad_match(AntennaDocument.from_dict(dd), FREQ)
    assert document_model_hash(deck) == h0


def test_cli_pad_paths(tmp_path):
    from antfieldbench import cli

    rc = cli.main(["match", DECK, "--pad"])
    assert rc == 0  # analysis only
    dip = tmp_path / "d.afb.json"
    assert cli.main(["build", "dipole", str(dip), "--length",
                     f"{0.44 * LAM:.6f}", "--force"]) == 0
    assert cli.main(["match", str(dip), "--pad"]) == 2  # refused
    out = tmp_path / "p.afb.json"
    assert cli.main(["match", DECK, "--pad", "--apply",
                     str(out)]) == 0
    applied = load_project(out)
    assert _load_count(applied) == 1
    assert cli.main(["check", str(out)]) == 0
    # mutually exclusive modes:
    assert cli.main(["match", DECK, "--pad", "--target", "50+0j",
                     "--ladder", "1:B6"]) == 2


def _open(win):
    from PySide6.QtWidgets import QLabel, QLineEdit, QPushButton

    dlg = win.open_pad_dialog()
    return (dlg, dlg.findChild(QLabel, "pad_report"),
            dlg.findChild(QLineEdit), dlg.findChildren(QPushButton))


def test_gui_pad_verified_apply_undo_stale():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    QApplication.instance() or QApplication([])
    from antfieldbench.ui.main_window import build_main_window

    win = build_main_window(DECK)
    try:
        _dlg, report, _zr, btns = _open(win)
        run, apply_btn = btns
        run.click()
        txt = report.text()
        assert "efficiency:" in txt and "verified:" in txt
        assert apply_btn.isEnabled() is True
        core_doc, _ = pad_match(win.doc, win.doc.meta.freq_hz)
        apply_btn.click()
        assert document_model_hash(win.doc) == document_model_hash(
            core_doc)
        assert win.undo() is True
        base = load_project(DECK)
        assert document_model_hash(win.doc) == document_model_hash(
            base)
        # stale: run again, mutate, apply -> refused
        run.click()
        dd = win.doc.to_dict()
        dd["antennas"][0]["wires"][0]["p2"]["y"] *= 1.01
        assert win.apply_candidate(dd, "stretch") is True
        apply_btn.click()
        assert "stale candidate" in report.text()
    finally:
        win.close()


def test_gui_pad_refusal_keeps_apply_disabled():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    QApplication.instance() or QApplication([])
    import tempfile

    from antfieldbench import cli
    from antfieldbench.ui.main_window import build_main_window

    d = tempfile.mkdtemp()
    dip = os.path.join(d, "d.afb.json")
    assert cli.main(["build", "dipole", dip, "--length",
                     f"{0.44 * LAM:.6f}", "--force"]) == 0
    win = build_main_window(dip)
    try:
        _dlg, report, _zr, btns = _open(win)
        btns[0].click()
        assert "refused" in report.text()
        assert btns[1].isEnabled() is False
        assert document_model_hash(win.doc) == document_model_hash(
            load_project(dip))
    finally:
        win.close()


def test_ru_pad_chrome():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    QApplication.instance() or QApplication([])
    from antfieldbench.ui.i18n import CATALOG
    from antfieldbench.ui.main_window import build_main_window

    win = build_main_window(DECK)
    try:
        win.set_lang("ru")
        dlg = win.open_pad_dialog()
        assert dlg.windowTitle() == CATALOG["ru"]["pad_title"]
    finally:
        win.close()
