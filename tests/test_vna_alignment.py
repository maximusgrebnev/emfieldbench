"""AFB-09 acceptance tests: NanoVNA .s1p reader + live watch, vector phasing,
trace arithmetic, CLI (`vna-import`, `align`), and GUI integration."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from antfieldbench import cli
from antfieldbench.analysis.alignment import (
    SourcePhase,
    apply_phases_to_document,
    build_alignment_basis,
    phases_from_weights,
    superpose_fields,
)
from antfieldbench.analysis.derived import gain_dbi
from antfieldbench.analysis.trace_math import (
    compute_vna_delta,
    impedance_error,
    interpolate_trace,
    trace_diff,
    trace_sum,
    xpd,
)
from antfieldbench.discretization.segment import discretize_document
from antfieldbench.fields.farfield import compute_far_field
from antfieldbench.io.exports import write_touchstone_s1p
from antfieldbench.io.project import save_project
from antfieldbench.io.touchstone import (
    gamma_to_z,
    parse_s1p_text,
    read_s1p,
    z_to_gamma,
)
from antfieldbench.model.document import ProjectFileError
from antfieldbench.model.errors import ModelGuardError
from antfieldbench.presets import find_preset, preset_document
from antfieldbench.solver import get_backend
from antfieldbench.solver.protocol import SolveProblem, SolverOptions

# ---------------------------------------------------------------------------
# 1. Headless purity gate
# ---------------------------------------------------------------------------


def test_afb09_core_modules_are_headless_pure() -> None:
    """touchstone, trace_math, and alignment must have zero GUI/VTK/mpl imports."""
    import ast

    forbidden = ("PySide6", "pyvista", "vtk", "matplotlib")
    for rel in (
        "src/antfieldbench/io/touchstone.py",
        "src/antfieldbench/analysis/trace_math.py",
        "src/antfieldbench/analysis/alignment.py",
    ):
        tree = ast.parse(Path(rel).read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(forbidden), f"{alias.name} in {rel}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(forbidden), f"{node.module} in {rel}"


# ---------------------------------------------------------------------------
# 2. Touchstone .s1p reader (RI / MA / DB, Z round-trip, renorm, refusals)
# ---------------------------------------------------------------------------


def test_touchstone_s1p_ri_ma_db_equivalence_and_units(tmp_path: Path) -> None:
    """Hand-computed RI, MA, and DB Touchstone 1.0 files produce identical Γ (< 1e-12)."""
    freqs_mhz = np.array([14.0, 14.15, 14.35])
    gammas = np.array([0.25 - 0.15j, -0.08 + 0.04j, 0.30 + 0.40j], dtype=np.complex128)

    lines_ri = ["! NanoVNA RI fixture", "# MHz S RI R 50"]
    lines_ma = ["! NanoVNA MA fixture", "# kHz S MA R 50"]
    lines_db = ["! NanoVNA DB fixture", "# GHz S DB R 50"]
    for f_m, g in zip(freqs_mhz, gammas, strict=True):
        mag = abs(g)
        ang = math.degrees(math.atan2(g.imag, g.real))
        db = 20.0 * math.log10(mag)
        lines_ri.append(f"{f_m:.6f} {g.real:.14e} {g.imag:.14e} ! inline comment")
        lines_ma.append(f"{f_m * 1e3:.3f} {mag:.14e} {ang:.14e}")
        lines_db.append(f"{f_m * 1e-3:.9f} {db:.14e} {ang:.14e}")

    p_ri = tmp_path / "meas_ri.s1p"
    p_ma = tmp_path / "meas_ma.s1p"
    p_db = tmp_path / "meas_db.s1p"
    p_ri.write_text("\n".join(lines_ri) + "\n", encoding="utf-8")
    p_ma.write_text("\n".join(lines_ma) + "\n", encoding="utf-8")
    p_db.write_text("\n".join(lines_db) + "\n", encoding="utf-8")

    ts_ri = read_s1p(p_ri, zref_ohm=50.0)
    ts_ma = read_s1p(p_ma, zref_ohm=50.0)
    ts_db = read_s1p(p_db, zref_ohm=50.0)

    expected_hz = freqs_mhz * 1e6
    for ts in (ts_ri, ts_ma, ts_db):
        assert np.allclose(ts.freqs_hz, expected_hz, rtol=0, atol=1e-3)
        assert np.allclose(ts.gamma, gammas, rtol=0, atol=1e-12)
    assert np.max(np.abs(ts_ri.gamma - ts_ma.gamma)) < 1e-12
    assert np.max(np.abs(ts_ri.gamma - ts_db.gamma)) < 1e-12


def test_touchstone_s1p_z_roundtrip_and_renormalization(tmp_path: Path) -> None:
    """AntFieldBench's own `# Hz Z RI R 1` writer round-trips intact; 75->50 Ω exact."""
    freqs = [14.0e6, 14.15e6, 14.35e6]
    z_vals = [36.5 - 18.2j, 50.0 + 0.0j, 74.0 + 28.5j]
    out_p = tmp_path / "afb_export.s1p"
    write_touchstone_s1p(out_p, freqs, z_vals, 50.0)

    # Writer format must remain untouched (# Hz Z RI R 1)
    raw_txt = out_p.read_text(encoding="utf-8")
    assert "# Hz Z RI R 1" in raw_txt

    ts_rt = read_s1p(out_p, zref_ohm=50.0)
    assert ts_rt.param == "Z"
    assert np.allclose(ts_rt.gamma, z_to_gamma(z_vals, 50.0), atol=1e-10)
    assert np.allclose(ts_rt.z_ohm, np.asarray(z_vals), atol=1e-8)

    # Renormalization Z0_file = 75 Ω -> zref = 50 Ω (including open circuit Γ = +1)
    g75 = np.array([0.2 - 0.1j, 1.0 + 0.0j, -1.0 + 0.0j], dtype=np.complex128)
    s1p_75 = "\n".join(
        [
            "# MHz S RI R 75",
            f"7.0 {g75[0].real:.14e} {g75[0].imag:.14e}",
            "7.1 1.0 0.0",
            "7.2 -1.0 0.0",
        ]
    )
    ts50 = parse_s1p_text(s1p_75, zref_ohm=50.0)
    z0_0 = 75.0 * (1.0 + g75[0]) / (1.0 - g75[0])
    g50_0 = (z0_0 - 50.0) / (z0_0 + 50.0)
    assert abs(ts50.gamma[0] - g50_0) < 1e-12
    assert abs(ts50.gamma[1] - 1.0) < 1e-12   # open remains +1
    assert abs(ts50.gamma[2] - (-1.0)) < 1e-12  # short remains -1
    assert np.allclose(gamma_to_z(ts50.gamma[:1], 50.0), [z0_0], atol=1e-10)


def test_touchstone_s1p_passive_clamp_and_malformed_refusals() -> None:
    """Tiny numerical overshoot (<= 1e-9) clamps to unit circle; invalid files refuse."""
    overshoot = "# MHz S RI R 50\n14.0 1.0000000004 0.0\n14.1 0.0 0.0\n"
    ts_ok = parse_s1p_text(overshoot, zref_ohm=50.0)
    assert abs(ts_ok.gamma[0]) <= 1.0 + 1e-15

    bad_cases = [
        "14.0 0.1 0.0\n14.1 0.2 0.0\n",                              # missing # header
        "# MHz S RI R 50\n14.0 0.1 0.0\n",                           # <= 1 data point
        "# MHz S RI R 50\n14.0 0.1 0.0\n14.0 0.2 0.0\n",             # duplicate freq
        "# MHz S RI R 50\n14.2 0.1 0.0\n14.1 0.2 0.0\n",             # decreasing freq
        "# THz S RI R 50\n14.0 0.1 0.0\n14.1 0.2 0.0\n",             # unknown unit
        "# MHz S XY R 50\n14.0 0.1 0.0\n14.1 0.2 0.0\n",             # unknown format
        "# MHz S RI R 50\n14.0 nan 0.0\n14.1 0.2 0.0\n",             # non-finite
        "# MHz S RI R 50\n14.0 1.05 0.0\n14.1 0.2 0.0\n",            # |Γ| > 1
        "# MHz S MA R 50\n14.0 -0.2 30.0\n14.1 0.2 10.0\n",          # negative MA mag
    ]
    for bad in bad_cases:
        with pytest.raises(ProjectFileError):
            parse_s1p_text(bad, zref_ohm=50.0)


# ---------------------------------------------------------------------------
# 3. Trace arithmetic & VNA-vs-simulation delta
# ---------------------------------------------------------------------------


def test_trace_math_and_vna_delta() -> None:
    a = np.array([10.0, 8.0, 6.0])
    b = np.array([9.0, 8.5, 4.0])
    assert np.allclose(trace_diff(a, b), [1.0, -0.5, 2.0])
    assert np.allclose(xpd(a, b), [1.0, -0.5, 2.0])

    za = np.array([50.0 + 10.0j, 40.0 - 20.0j])
    zb = np.array([53.0 + 14.0j, 40.0 - 20.0j])
    assert np.allclose(trace_sum(za, zb), [103.0 + 24.0j, 80.0 - 40.0j])
    assert np.allclose(impedance_error(za, zb), [5.0, 0.0])

    with pytest.raises(ValueError):
        trace_diff(np.array([1.0, 2.0]), np.array([1.0]))
    with pytest.raises(ValueError):
        xpd(np.array([1.0, np.nan]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError):
        impedance_error(np.array([50.0 + 0j, np.inf + 0j]), np.array([50.0, 50.0]))

    # Interpolate complex trace cleanly
    src_x = np.array([14.0, 14.2])
    src_y = np.array([40.0 - 10.0j, 60.0 + 10.0j])
    assert np.allclose(interpolate_trace(src_x, src_y, np.array([14.1])), [50.0 + 0.0j])

    # compute_vna_delta in-range & out-of-range
    sim_f = np.array([14.0e6, 14.15e6, 14.30e6])
    sim_z = np.array([42.0 - 15.0j, 50.0 + 0.0j, 58.0 + 15.0j])
    meas_f = np.array([14.05e6, 14.20e6, 14.35e6])
    meas_z = np.array([46.0 - 8.0j, 52.0 + 0.0j, 62.0 + 18.0j])
    meas_g = z_to_gamma(meas_z, 50.0)

    d_in = compute_vna_delta(
        sim_f, sim_z, meas_f, meas_g, zref_ohm=50.0, design_freq_hz=14.15e6
    )
    assert d_in.sim_f0_mhz == pytest.approx(14.15)
    assert d_in.meas_f0_mhz == pytest.approx(14.20)
    assert d_in.df0_mhz == pytest.approx(0.05)
    assert d_in.meas_zin_at_f0 is not None
    assert d_in.dzin_ohm is not None

    d_out = compute_vna_delta(
        sim_f, sim_z, meas_f, meas_g, zref_ohm=50.0, design_freq_hz=13.5e6
    )
    assert d_out.meas_zin_at_f0 is None
    assert d_out.dzin_ohm is None


# ---------------------------------------------------------------------------
# 4. Vector Phasing parity & zero-solver-call cached evaluation
# ---------------------------------------------------------------------------


def test_alignment_phasing_parity_zero_solver_calls_and_refusals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Superposed cached per-port fields match a full multi-source solve to
    < 0.05 dB and < 1° with zero solver calls during live phase updates."""
    # Honest refusals on 1-source wire and 3D surface
    doc_1src = preset_document(find_preset("dipole_20m"))
    with pytest.raises(ModelGuardError):
        build_alignment_basis(doc_1src, float(doc_1src.meta.freq_hz), step_deg=15.0)

    doc_surf = preset_document(find_preset("surface_patch_2450"))
    with pytest.raises(ModelGuardError):
        build_alignment_basis(doc_surf, float(doc_surf.meta.freq_hz), step_deg=15.0)

    # Full multi-source parity check on directional 2-source array (qfh_noaa_137)
    doc = preset_document(find_preset("qfh_noaa_137"))
    freq = float(doc.meta.freq_hz)
    basis = build_alignment_basis(doc, freq, backend_name="galerkin_pws", step_deg=10.0)

    phases = [
        SourcePhase(delay_m=0.35, vf=0.66, delay_s=0.4e-9, phase_deg=20.0),
        SourcePhase(phase_deg=-35.0, invert=True),
    ]

    # Assert ZERO solver calls while evaluating arbitrary phase combos
    solve_calls = {"n": 0}
    real_get_backend = get_backend

    def _counting_get_backend(name: str):
        solve_calls["n"] += 1
        return real_get_backend(name)

    monkeypatch.setattr("antfieldbench.solver.get_backend", _counting_get_backend)
    sup = basis.evaluate(phases)
    _ = basis.evaluate([SourcePhase(phase_deg=90.0), SourcePhase()])
    assert solve_calls["n"] == 0

    # Compare against full multi-source EM solve of the applied document
    monkeypatch.undo()
    doc_applied = apply_phases_to_document(doc, phases, freq)
    sol = get_backend("galerkin_pws").solve(
        SolveProblem(doc_applied, freq),
        SolverOptions(backend="galerkin_pws"),
    )
    model = discretize_document(doc_applied, freq)
    ff = compute_far_field(
        model,
        sol.effective_currents(),
        sol.provenance,
        zin=sol.zin,
        feed_segment=int(model.feeds[0].segment),
        zenith_deg=basis.zenith_deg,
        azimuth_deg=basis.azimuth_deg,
    )
    g_direct = gain_dbi(ff.e_theta, ff.e_phi, ff.extras["p_acc_w"])
    finite = np.isfinite(g_direct) & np.isfinite(sup.gain_dbi)
    assert float(np.max(np.abs(sup.gain_dbi[finite] - g_direct[finite]))) < 0.05

    pk_dir = int(np.nanargmax(g_direct))
    assert abs(float(sup.max_gain_dbi) - float(g_direct[pk_dir])) < 0.05
    assert abs(float(sup.max_zenith_deg) - float(basis.zenith_deg[pk_dir])) <= 1.0

    # Pure superpose_fields shape mismatch refusal
    with pytest.raises(ValueError):
        superpose_fields(
            [
                (np.ones(4, complex), np.zeros(4, complex)),
                (np.ones(3, complex), np.zeros(3, complex)),
            ],
            [SourcePhase(), SourcePhase()],
            freq,
        )
    assert len(phases_from_weights([1 + 0j, 1j])) == 2


# ---------------------------------------------------------------------------
# 5. CLI: vna-import and align
# ---------------------------------------------------------------------------


def test_cli_vna_import_and_align(tmp_path: Path, capsys) -> None:
    s1p = tmp_path / "bench.s1p"
    s1p.write_text(
        "# MHz S RI R 50\n14.0 0.2 -0.1\n14.15 0.02 0.01\n14.3 0.15 0.1\n",
        encoding="utf-8",
    )
    rc = cli.main(["vna-import", str(s1p), "--zref", "50", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["n_points"] == 3
    assert payload["z0_file_ohm"] == pytest.approx(50.0)
    assert payload["min_swr_freq_hz"] == pytest.approx(14.15e6)

    bad = tmp_path / "broken.s1p"
    bad.write_text("not a touchstone file\n", encoding="utf-8")
    assert cli.main(["vna-import", str(bad)]) == 2
    capsys.readouterr()

    # align on 2-source wire array
    doc = preset_document(find_preset("turnstile_2m"))
    proj = tmp_path / "turnstile.afb.json"
    save_project(doc, proj)

    rc_al = cli.main(
        ["align", str(proj), "--weights", "1@0deg,1@90deg", "--step", "15", "--json"]
    )
    assert rc_al == 0
    al_out = json.loads(capsys.readouterr().out)
    assert al_out["n_ports"] == 2
    assert al_out["applied_out"] is None
    assert math.isfinite(al_out["max_gain_dbi"])

    out_proj = tmp_path / "turnstile_aligned.afb.json"
    rc_ap = cli.main(
        [
            "align",
            str(proj),
            "--weights",
            "1@0deg,1@45deg",
            "--step",
            "15",
            "--apply",
            str(out_proj),
        ]
    )
    assert rc_ap == 0
    assert out_proj.exists()
    capsys.readouterr()

    # Refuses overwrite without --force; succeeds with --force
    assert (
        cli.main(
            [
                "align",
                str(proj),
                "--weights",
                "1@0deg,1@45deg",
                "--step",
                "15",
                "--apply",
                str(out_proj),
            ]
        )
        == 2
    )
    capsys.readouterr()
    assert (
        cli.main(
            [
                "align",
                str(proj),
                "--weights",
                "1@0deg,1@45deg",
                "--step",
                "15",
                "--apply",
                str(out_proj),
                "--force",
            ]
        )
        == 0
    )
    capsys.readouterr()

    # Refuses 1-source project
    proj_1 = tmp_path / "dipole.afb.json"
    save_project(preset_document(find_preset("dipole_20m")), proj_1)
    assert cli.main(["align", str(proj_1), "--weights", "1@0deg"]) == 2


# ---------------------------------------------------------------------------
# 6. GUI offscreen: Live VNA Watch, Trace Math, AlignmentDialog & MainWindow
# ---------------------------------------------------------------------------


def test_gui_vna_watch_alignment_dialog_and_mainwindow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from antfieldbench.ui.main_window import build_main_window
    from antfieldbench.ui.vna_overlay import VnaOverlayBarWidget

    app = QApplication.instance() or QApplication([])

    # 6a. VnaOverlayBarWidget watch mode + malformed rewrite resilience
    vna_file = tmp_path / "live_nanovna.s1p"
    vna_file.write_text(
        "# MHz S RI R 50\n14.0 0.25 -0.10\n14.15 0.02 0.00\n14.30 0.22 0.12\n",
        encoding="utf-8",
    )
    bar = VnaOverlayBarWidget(lang="en")
    try:
        assert bar.watch_chk.isChecked() is False  # opt-in, off by default!
        assert bar.load_file(str(vna_file), zref_ohm=50.0) is True
        bar.set_watch_enabled(True)
        assert bar.vna_data is not None
        f0_first, _ = bar.vna_data.min_swr_point()
        assert f0_first == pytest.approx(14.15e6)

        # Rewrite file with shifted resonance -> reload refreshes curve
        vna_file.write_text(
            "# MHz S RI R 50\n14.0 0.30 -0.15\n14.22 0.01 0.00\n14.35 0.25 0.14\n",
            encoding="utf-8",
        )
        assert bar.reload_watched() is True
        f0_second, _ = bar.vna_data.min_swr_point()
        assert f0_second == pytest.approx(14.22e6)
        last_good = bar.vna_data

        # Malformed rewrite -> keeps last good curve & surfaces error without crash
        vna_file.write_text("CORRUPTED HALF WRITTEN FILE\n", encoding="utf-8")
        assert bar.reload_watched() is False
        assert bar.last_error != ""
        assert bar.vna_data is last_good
    finally:
        bar.close()

    # 6b. MainWindow integration + AlignmentDialog zero-solver drag + EN/RU
    vna_file.write_text(
        "# MHz S RI R 50\n13.90 0.25 -0.15\n14.15 0.04 0.02\n14.40 0.20 0.14\n",
        encoding="utf-8",
    )
    win = build_main_window(auto_compute=False)
    win.resize(1360, 860)
    win.show()
    app.processEvents()
    try:
        # 1-source wire -> m_alignment disabled, m_vna_import enabled
        win._load_preset_by_key("yagi_5el_20m", force_auto=False)
        win.sw_points.setText("9")
        win.analyze_all()
        assert win.wait_for_work(timeout_ms=30_000)
        app.processEvents()

        assert win._menu_actions["m_vna_import"].isEnabled() is True
        assert win._menu_actions["m_alignment"].isEnabled() is False

        # Import .s1p -> overlays Smith & Sweep + delta + Trace Math
        assert win.import_vna_s1p(str(vna_file)) is True
        app.processEvents()
        assert win.vna_bar.isHidden() is False
        assert len(win.smith_plot._vna_gammas) == 3
        assert win.sweep_plot._vna_ts is not None
        assert "Δf" in win.vna_bar.status_lbl.text()

        # Trace Math: |Z_A - Z_B| and ΔSWR
        win.vna_bar.math_op_combo.setCurrentIndex(
            win.vna_bar.math_op_combo.findData("z_err")
        )
        app.processEvents()
        assert win.sweep_plot._math_trace is not None
        assert win.sweep_plot._math_trace["unit"] == "Ω"

        win.vna_bar.math_op_combo.setCurrentIndex(
            win.vna_bar.math_op_combo.findData("diff")
        )
        app.processEvents()
        assert win.sweep_plot._math_trace is not None

        # 3D surface -> m_alignment disabled, m_vna_import still enabled
        win._load_preset_by_key("surface_patch_2450", force_auto=False)
        app.processEvents()
        assert win._menu_actions["m_alignment"].isEnabled() is False
        assert win._menu_actions["m_vna_import"].isEnabled() is True

        # Multi-source wire array -> m_alignment enabled; dialog drags with 0 solves
        win._load_preset_by_key("turnstile_2m", force_auto=False)
        app.processEvents()
        assert win._menu_actions["m_alignment"].isEnabled() is True

        basis = build_alignment_basis(
            win.doc, float(win.doc.meta.freq_hz), backend_name="galerkin_pws", step_deg=15.0
        )
        solve_calls = {"n": 0}
        real_gb = get_backend

        def _count_gb(name: str):
            solve_calls["n"] += 1
            return real_gb(name)

        monkeypatch.setattr("antfieldbench.solver.get_backend", _count_gb)
        dlg = win.open_alignment_dialog(exec_dialog=False, basis=basis)
        assert dlg is not None
        try:
            assert "design frequency only" in dlg.caveat_lbl.text()
            dlg.source_controls[0]["phase_slider"].setValue(45)
            dlg.source_controls[1]["delay_m_spin"].setValue(0.25)
            dlg.source_controls[1]["invert_chk"].setChecked(True)
            app.processEvents()
            assert solve_calls["n"] == 0
            assert dlg.last_superposed is not None

            applied_docs: list[object] = []
            dlg.apply_requested.connect(lambda d, _s: applied_docs.append(d))
            dlg.apply_btn.click()
            app.processEvents()
            assert len(applied_docs) == 1
        finally:
            dlg.close()

        # RU localization check
        win.set_lang("ru")
        app.processEvents()
        assert "Импорт" in win.vna_bar.import_btn.text()
    finally:
        win.close()
        app.processEvents()
