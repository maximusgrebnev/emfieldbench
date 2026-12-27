from __future__ import annotations

import math
import os

import numpy as np
import pytest

from emfieldbench.analysis.param_scrub import (
    ParametricCache,
    ParamTarget,
    ScrubFrame,
    apply_param_to_doc,
    apply_scrub_frame,
    build_parametric_cache,
    enumerate_doc_targets,
    format_param_target,
    parse_param_target,
)
from emfieldbench.analysis.sweep import sweep_frequencies
from emfieldbench.model.document import (
    AntennaDocument,
    AntennaModel,
    GroundSpec,
    ProjectMeta,
    SolveSetup,
    Source,
    Vec3,
    Wire,
)
from emfieldbench.model.errors import ModelGuardError
from emfieldbench.model.hashing import document_model_hash

C = 299792458.0


def dipole(freq=14.15e6, *, ground="free", z=0.0, half=None, zref=50.0):
    lam = C / freq
    half = 0.24 * lam if half is None else half
    return AntennaDocument(
        meta=ProjectMeta(name="dipole", unit_mode="m", freq_hz=freq),
        ground=GroundSpec(mode=ground, layers=[]),
        setup=SolveSetup(zref_ohm=zref),
        antennas=[
            AntennaModel(
                name="a",
                wires=[
                    Wire(
                        id=1,
                        p1=Vec3(0.0, -float(half), float(z)),
                        p2=Vec3(0.0, float(half), float(z)),
                        radius_mm=1.0,
                        seg=21,
                    )
                ],
                sources=[Source(wire=1, pulse="C0", voltage_v=1.0)],
            )
        ],
    )


def test_parse_format_roundtrip():
    specs = [
        "wire:1:p1:x",
        "wire:1:p2:z",
        "wire:1:length",
        "height",
        "load:0:l_h",
        "source:0:phase_deg",
        "frequency",
    ]
    for s in specs:
        assert format_param_target(parse_param_target(s)) == s
    with pytest.raises(ModelGuardError):
        parse_param_target("bogus")
    with pytest.raises(ModelGuardError):
        parse_param_target("wire:1:p3:x")


def test_length_sweep_best_swr():
    # Half-wave free-space dipole radiation resistance is ~73 ohm (resonant SWR < 1.15)
    doc = dipole(zref=73.0)
    lam = C / doc.meta.freq_hz
    target = parse_param_target("wire:1:length")
    cache = build_parametric_cache(doc, target, 0.44 * lam, 0.52 * lam, n_steps=11)
    assert cache.best_swr_idx is not None
    assert cache.frames[cache.best_swr_idx].swr < 1.3
    assert abs(cache.frames[cache.best_swr_idx].zin_ohm.imag) < 15.0


def test_height_sweep_valid():
    doc = dipole(ground="perfect", z=0.5)
    cache = build_parametric_cache(doc, parse_param_target("height"), 0.3, 0.7, n_steps=5)
    assert any(f.status == "ok" for f in cache.frames)
    assert cache.best_swr_idx is not None


def test_frequency_sweep_matches_sweep_frequencies():
    doc = dipole()
    freqs = np.linspace(13.5e6, 14.8e6, 5)
    cache = build_parametric_cache(
        doc,
        parse_param_target("frequency"),
        float(freqs[0]),
        float(freqs[-1]),
        n_steps=5,
    )
    ds = sweep_frequencies(doc, freqs, backend_name="galerkin_pws")
    for i, p in enumerate(ds.points):
        assert cache.frames[i].status == "ok"
        assert math.isclose(
            cache.frames[i].zin_ohm.real, p.zin_ohm.real, rel_tol=1e-9, abs_tol=1e-9
        )
        assert math.isclose(
            cache.frames[i].zin_ohm.imag, p.zin_ohm.imag, rel_tol=1e-9, abs_tol=1e-9
        )


def test_refusal_height_below_ground():
    doc = dipole(ground="perfect", z=0.2)
    cache = build_parametric_cache(
        doc, parse_param_target("height"), -0.1, 0.4, n_steps=5
    )
    assert any(f.status == "refused" for f in cache.frames)
    assert any(f.status == "ok" for f in cache.frames)
    assert cache.best_swr_idx is not None
    assert all(f.reason for f in cache.frames if f.status == "refused")


def test_even_steps_and_surface_refusal():
    doc = dipole()
    with pytest.raises(ValueError):
        build_parametric_cache(doc, parse_param_target("frequency"), 1e6, 2e6, n_steps=4)

    class FakeDoc:
        has_surface = True
        antennas = []

    with pytest.raises(ModelGuardError):
        ParamTarget(kind="frequency").validate(FakeDoc())  # type: ignore[arg-type]


def test_apply_scrub_frame_hash():
    doc = dipole()
    cache = build_parametric_cache(
        doc, parse_param_target("frequency"), 13.5e6, 14.8e6, n_steps=5
    )
    idx = cache.best_swr_idx
    assert idx is not None
    applied = apply_scrub_frame(cache, idx)
    snap_doc = AntennaDocument.from_dict(cache.frames[idx].doc_snapshot)
    assert document_model_hash(applied) == document_model_hash(snap_doc)
    with pytest.raises(ModelGuardError):
        apply_scrub_frame(cache, 999)


def test_enumerate_and_apply_wire_coord():
    doc = dipole()
    targets = enumerate_doc_targets(doc)
    assert any(t.kind == "height_z" for t in targets)
    cand = apply_param_to_doc(doc, parse_param_target("wire:1:p1:x"), 0.1)
    assert cand.antennas[0].wires[0].p1.x == pytest.approx(0.1)


def test_gui_widget_refused_frame():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
    from PySide6.QtGui import QKeyEvent, QWheelEvent
    from PySide6.QtWidgets import QApplication

    from emfieldbench.ui.param_scrub_bar import ParamScrubBarWidget

    _app = QApplication.instance() or QApplication([])

    frames = [
        ScrubFrame(
            value=1.0, status="ok", zin_ohm=50 + 0j, swr=1.1, max_gain_dbi=2.0, fb_db=10.0
        ),
        ScrubFrame(value=2.0, status="refused", reason="wire penetrates ground"),
        ScrubFrame(
            value=3.0, status="ok", zin_ohm=60 + 0j, swr=1.2, max_gain_dbi=2.1, fb_db=11.0
        ),
    ]
    cache = ParametricCache(
        target=parse_param_target("height"),
        values=np.array([1.0, 2.0, 3.0]),
        frames=frames,
        zin_array=np.array([50 + 0j, complex(np.nan, np.nan), 60 + 0j]),
        swr_array=np.array([1.1, np.nan, 1.2]),
        gain_array=np.array([2.0, np.nan, 2.1]),
        best_swr_idx=0,
    )
    w = ParamScrubBarWidget()
    w.set_cache(cache)
    w.set_frame(1)
    assert "—" in w.metrics_lbl.text()
    assert "wire penetrates ground" in w.refusal_lbl.text()
    assert not w.apply_btn.isEnabled()
    # wheel up from 1 -> 2
    ev = QWheelEvent(
        QPointF(10, 10),
        QPointF(10, 10),
        QPoint(0, 120),
        QPoint(0, 120),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    w.slider.wheelEvent(ev)
    assert w.slider.value() == 2
    assert w.apply_btn.isEnabled()
    # B jumps to best
    ev2 = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_B, Qt.KeyboardModifier.NoModifier)
    w.keyPressEvent(ev2)
    assert w.slider.value() == 0


def test_cli_param_sweep_end_to_end(tmp_path, capsys):
    import json

    from emfieldbench.cli import main as cli_main
    from emfieldbench.io.project import save_project

    doc = dipole(zref=73.0)
    proj = tmp_path / "dip.emfb.json"
    save_project(doc, proj)

    rc = cli_main(
        [
            "param-sweep",
            str(proj),
            "--target",
            "wire:1:length",
            "--min",
            "9.5",
            "--max",
            "10.8",
            "--steps",
            "5",
            "--json",
        ]
    )
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert data["target"] == "wire:1:length"
    assert len(data["values"]) == 5
    assert data["n_ok"] == 5
    assert data["best_swr_idx"] is not None
    assert data["provenance"]["backend"] == "galerkin_pws"

    # Invalid target -> exit 2
    rc_bad = cli_main(
        [
            "param-sweep",
            str(proj),
            "--target",
            "bogus:1",
            "--min",
            "1",
            "--max",
            "2",
            "--steps",
            "3",
        ]
    )
    assert rc_bad == 2
    assert "error:" in capsys.readouterr().err

    # All frames refused (height < 0 above perfect ground) -> exit 2
    doc_gnd = dipole(ground="perfect", z=0.5)
    proj_gnd = tmp_path / "dip_gnd.emfb.json"
    save_project(doc_gnd, proj_gnd)
    rc_all_ref = cli_main(
        [
            "param-sweep",
            str(proj_gnd),
            "--target",
            "height",
            "--min",
            "-2.0",
            "--max",
            "-0.5",
            "--steps",
            "3",
            "--json",
        ]
    )
    assert rc_all_ref == 2
    out_ref = capsys.readouterr()
    assert json.loads(out_ref.out)["n_ok"] == 0
    assert "refused" in out_ref.err


def test_gui_mainwindow_scrub_zero_solves_apply_undo_commit_cancel(monkeypatch):
    import statistics
    import time

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QWheelEvent
    from PySide6.QtWidgets import QApplication

    import emfieldbench.solver as solver_mod
    from emfieldbench.core.revisions import list_revisions
    from emfieldbench.ui.main_window import build_main_window

    _app = QApplication.instance() or QApplication([])
    win = build_main_window(auto_compute=False)
    win.show()
    try:
        doc = dipole(zref=73.0)
        win._adopt(doc, None, None)
        win.commit_revision_ui("initial baseline")
        orig_hash = document_model_hash(win.doc)

        target = parse_param_target("wire:1:length")
        assert win.open_param_scrub_ui(target=target)
        assert win.param_scrub_bar.isVisible()

        ok = win.run_param_scrub_ui(target, 9.6, 10.6, 5, synchronous=True)
        assert ok
        assert win._scrub_cache is not None
        assert win._scrub_cache.best_swr_idx is not None

        # Count solver invocations during scrubbing — must be strictly 0!
        solve_calls = 0
        orig_get_backend = solver_mod.get_backend

        def _counting_get_backend(*args, **kwargs):
            nonlocal solve_calls
            solve_calls += 1
            return orig_get_backend(*args, **kwargs)

        monkeypatch.setattr(solver_mod, "get_backend", _counting_get_backend)

        step_times_ms: list[float] = []
        for idx in [0, 1, 2, 3, 4, 3, 2, 1, 0, 2]:
            t0 = time.perf_counter()
            win.param_scrub_bar.set_frame(idx)
            step_times_ms.append((time.perf_counter() - t0) * 1000.0)

        # Alt+Wheel on Smith chart steps frame with 0 solver calls
        cur_before = win.param_scrub_bar.slider.value()
        alt_ev = QWheelEvent(
            QPointF(100, 100),
            QPointF(100, 100),
            QPoint(0, 120),
            QPoint(0, 120),
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.AltModifier,
            Qt.ScrollPhase.NoScrollPhase,
            False,
        )
        win.smith_plot.wheelEvent(alt_ev)
        assert win.param_scrub_bar.slider.value() == cur_before + 1
        assert solve_calls == 0

        med_ms = statistics.median(step_times_ms)
        print(f"[AFB-04 perf] median step update: {med_ms:.2f} ms")
        if os.environ.get("AFB_PERF_GATE") == "1":
            assert med_ms < 16.0

        # Cancel / close leaves document hash untouched
        win.close_param_scrub_ui()
        assert document_model_hash(win.doc) == orig_hash

        # Re-run and Apply best frame -> changes hash, records revision, Undo restores exact hash
        monkeypatch.setattr(solver_mod, "get_backend", orig_get_backend)
        assert win.open_param_scrub_ui(target=target)
        assert win.run_param_scrub_ui(target, 9.6, 10.6, 5, synchronous=True)
        best_idx = win._scrub_cache.best_swr_idx
        assert best_idx is not None
        expected_hash = document_model_hash(
            AntennaDocument.from_dict(win._scrub_cache.frames[best_idx].doc_snapshot)
        )
        assert win.apply_param_scrub_frame_ui(best_idx)
        assert document_model_hash(win.doc) == expected_hash
        revs = list_revisions(win.doc)
        assert any("Scrub wire:1:length" in r["message"] for r in revs)

        assert win.undo()
        assert document_model_hash(win.doc) == orig_hash
    finally:
        win.close()


def test_param_scrub_user_friendly_units_and_async_worker():
    """Regression: frequency shows MHz/GHz (not 25650000.000000 Hz), lengths show
    m/mm with clean decimals, and the real async ComputeWorker path completes
    without TypeError."""
    pytest.importorskip("PySide6")
    import time

    from PySide6.QtWidgets import QApplication

    from emfieldbench.ui.main_window import build_main_window
    from emfieldbench.ui.param_scrub_bar import (
        ParamScrubBarWidget,
        format_scrub_value,
    )

    app = QApplication.instance() or QApplication([])

    # 1. Engineering unit formatting & SI round-trip in ParamScrubBarWidget
    doc = dipole()
    doc.meta.freq_hz = 28.5e6
    bar = ParamScrubBarWidget()
    bar.set_document(doc)

    freq_t = parse_param_target("frequency")
    assert bar.select_target(freq_t)
    assert bar.param_combo.currentText() == "Frequency [MHz]"
    # Grouped order puts Frequency, Height, and Wire Lengths ahead of Wire Endpoints
    all_texts = [bar.param_combo.itemText(i) for i in range(bar.param_combo.count())]
    assert any("── General ──" in s for s in all_texts)
    assert any("── Element Lengths ──" in s for s in all_texts)
    assert any("Wire #1 — Length" in s for s in all_texts)
    assert all_texts.index("Wire #1 — Length [m]") < all_texts.index("Wire #1 — Start X [m]")
    bar.set_lang("ru")
    assert bar.param_combo.currentText() == "Частота [МГц]"
    bar.set_lang("en")
    assert bar.min_spin.suffix() == " MHz"
    assert bar.min_spin.decimals() == 3
    assert bar.min_spin.value() == pytest.approx(25.65, rel=1e-4)
    assert bar.max_spin.value() == pytest.approx(31.35, rel=1e-4)
    assert format_scrub_value(freq_t, 28.5e6) == "28.5 MHz"
    assert format_scrub_value(freq_t, 11.7e9) == "11.7 GHz"

    emitted: list[tuple] = []
    bar.precompute_requested.connect(lambda *args: emitted.append(args))
    bar.steps_spin.setValue(5)
    bar._on_precompute()
    assert len(emitted) == 1
    assert emitted[0][1] == pytest.approx(25.65e6, rel=1e-4)
    assert emitted[0][2] == pytest.approx(31.35e6, rel=1e-4)

    # Small microwave length (< 0.1 m) switches automatically to mm
    len_t = parse_param_target("wire:1:length")
    assert format_scrub_value(len_t, 0.0114) == "11.4 mm"
    assert format_scrub_value(len_t, 10.0) == "10 m"

    # 2. Real async ComputeWorker path via run_param_scrub_ui(synchronous=False)
    win = build_main_window(auto_compute=False, lang="en")
    try:
        win._adopt(doc, None, None)
        assert win.open_param_scrub_ui(target=freq_t)
        assert win.run_param_scrub_ui(freq_t, 27.5e6, 29.5e6, 3, synchronous=False)
        t0 = time.monotonic()
        while win._worker is not None and time.monotonic() - t0 < 20.0:
            app.processEvents()
            time.sleep(0.015)
        for _ in range(10):
            app.processEvents()
            time.sleep(0.01)
        assert win._worker is None
        assert win._scrub_cache is not None
        assert len(win._scrub_cache.frames) == 3
        assert "MHz" in win.param_scrub_bar.value_lbl.text()
    finally:
        win.close()

