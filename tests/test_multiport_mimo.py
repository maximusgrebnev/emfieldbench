"""AFB-05 — Multi-Port S-Parameters, Isolation, Active SWR & MIMO ECC tests."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest

from emfieldbench import cli
from emfieldbench.analysis.multiport import (
    _solve_short_circuit_basis,
    check_passivity,
    check_reciprocity,
    compute_mimo_from_doc,
    compute_s_params,
    sweep_s_params,
    write_touchstone_snp,
)
from emfieldbench.fields.farfield import radiation_power_combined
from emfieldbench.io.project import save_project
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
from emfieldbench.presets import find_preset, preset_document
from emfieldbench.solver import get_backend
from emfieldbench.solver.protocol import SolveProblem, SolverOptions


def _parallel_dipoles_doc(n_elements: int = 2, spacing_lam: float = 0.25) -> AntennaDocument:
    """Free-space lossless parallel half-wave dipoles at 14.15 MHz."""
    freq = 14.15e6
    lam = 299792458.0 / freq
    half_l = 0.24 * lam
    spacing = spacing_lam * lam
    wires = []
    sources = []
    for i in range(n_elements):
        x = i * spacing
        wires.append(
            Wire(
                id=i + 1,
                p1=Vec3(x, -half_l, 0.0),
                p2=Vec3(x, half_l, 0.0),
                radius_mm=1.0,
                seg=21,
            )
        )
        sources.append(Source(wire=i + 1, pulse="C0", voltage_v=1.0, phase_deg=0.0))
    return AntennaDocument(
        meta=ProjectMeta(
            name=f"{n_elements}-el parallel dipoles",
            unit_mode="m",
            freq_hz=freq,
        ),
        antennas=[AntennaModel(name="array", wires=wires, sources=sources)],
        ground=GroundSpec(mode="free"),
        setup=SolveSetup(),
    )


def _parse_touchstone_snp(text: str, n_ports: int) -> tuple[str, list[tuple[float, np.ndarray]]]:
    """Test-only Touchstone .sNp parser (column-major RI order)."""
    option_line = ""
    rows: list[tuple[float, np.ndarray]] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("!"):
            continue
        if line.startswith("#"):
            option_line = line
            continue
        toks = [float(x) for x in line.split()]
        f = toks[0]
        vals = toks[1:]
        assert len(vals) == 2 * n_ports * n_ports
        s = np.zeros((n_ports, n_ports), dtype=np.complex128)
        idx = 0
        for j in range(n_ports):
            for i in range(n_ports):
                s[i, j] = complex(vals[idx], vals[idx + 1])
                idx += 2
        rows.append((f, s))
    return option_line, rows


# ---------------------------------------------------------------------------
# 1. Physics oracles: reciprocity, passivity, power balance, MIMO ECC
# ---------------------------------------------------------------------------


def test_reciprocity_passivity_and_tamper_2port_and_3port():
    for n_el in (2, 3):
        doc = _parallel_dipoles_doc(n_elements=n_el, spacing_lam=0.25)
        res = compute_s_params(doc, doc.meta.freq_hz)
        assert res.n_ports == n_el

        ok_rec, dev_rec = check_reciprocity(res.s_params, tol=1e-6)
        assert ok_rec is True and dev_rec < 1e-6

        ok_pas, min_eig, sv = check_passivity(res.s_params)
        assert ok_pas is True and min_eig > 0.0 and sv < 1.0

        # Tamper test: perturbing S[0, 1] by 1% MUST fail reciprocity check!
        tampered = res.s_params.copy()
        tampered[0, 1] *= 1.01
        ok_bad, _ = check_reciprocity(tampered, tol=1e-6)
        assert ok_bad is False

        # Tamper test: scaling S > 1 MUST fail passivity check!
        ok_pas_bad, _, _ = check_passivity(res.s_params * 3.0)
        assert ok_pas_bad is False


def test_lossless_radiation_power_balance_oracle():
    """For free-space lossless 2-port array: P_rad(a) == 1/2 a^H (I - S^H S) a within 1e-3 rel."""
    doc = _parallel_dipoles_doc(n_elements=2, spacing_lam=0.25)
    freq = float(doc.meta.freq_hz)
    z0 = float(doc.setup.zref_ohm)

    y_port, unit_currents, model, _sol = _solve_short_circuit_basis(
        doc, freq, "galerkin_pws", need_currents=True
    )
    assert unit_currents is not None
    res = compute_s_params(doc, freq)
    s = res.s_params

    for a_vec in (
        np.array([1.0 + 0j, 0.0 + 0j]),
        np.array([1.0 + 0j, 0.7 * np.exp(1j * math.radians(55.0))]),
        np.array([0.6 - 0.3j, -0.8 + 0.5j]),
    ):
        # Port power accepted by lossless antenna: P_port = 1/2 * a^H (I - S^H S) a
        h = np.eye(2, dtype=np.complex128) - s.conj().T @ s
        p_port = 0.5 * float(np.real(np.vdot(a_vec, h @ a_vec)))
        # Physical port voltages V_peak = sqrt(Z0) * (a + b) = sqrt(Z0) * (I + S) a
        v_port = math.sqrt(z0) * ((np.eye(2) + s) @ a_vec)
        i_seg = unit_currents @ v_port
        p_rad = radiation_power_combined(model, i_seg)
        assert abs(p_rad - p_port) / p_port < 1e-3


def test_orthogonal_dipoles_mimo_ecc_and_dg():
    """Crossed half-wave dipoles (turnstile_2m): ECC < 0.01 and DG > 9.9 dB (<= 10.0 dB)."""
    doc = preset_document(find_preset("turnstile_2m"))
    s_res, mimo = compute_mimo_from_doc(
        doc, doc.meta.freq_hz, zenith_step_deg=5.0, azimuth_step_deg=5.0
    )
    assert s_res.n_ports == 2
    assert mimo.ecc[0, 1] < 0.01
    assert 9.9 < mimo.diversity_gain_db[0, 1] <= 10.0 + 1e-9
    assert mimo.provenance["ecc_termination"] == "zref_terminated"


def test_single_port_short_circuit_sanity():
    """1 / Y_port[0, 0] matches single-source Zin (passive port wire continuous/shorted)."""
    doc = _parallel_dipoles_doc(n_elements=2, spacing_lam=0.25)
    res = compute_s_params(doc, doc.meta.freq_hz)

    single = copy.deepcopy(doc)
    single.antennas[0].sources = [single.antennas[0].sources[0]]
    sol_single = get_backend("galerkin_pws").solve(
        SolveProblem(single, doc.meta.freq_hz),
        SolverOptions(backend="galerkin_pws"),
    )
    z_sc0 = 1.0 / res.y_port[0, 0]
    assert abs(z_sc0 - sol_single.zin) / abs(sol_single.zin) < 1e-9
    # Open-circuit Z_port[0, 0] differs from short-circuit 1/Y_port[0, 0] due to mutual coupling
    assert abs(res.z_port[0, 0] - z_sc0) > 1.0


def test_touchstone_snp_roundtrip_and_guards(tmp_path: Path):
    doc = _parallel_dipoles_doc(n_elements=2, spacing_lam=0.25)
    freqs = [14.0e6, 14.15e6, 14.3e6]
    results = sweep_s_params(doc, freqs)
    out = tmp_path / "array.s2p"
    write_touchstone_snp(results, out, freq_unit="MHz", data_format="RI")

    text = out.read_text(encoding="utf-8")
    opt, parsed = _parse_touchstone_snp(text, 2)
    assert opt == "# MHz S RI R 50"
    assert len(parsed) == 3
    for r, (f_mhz, s_mat) in zip(results, parsed, strict=True):
        assert f_mhz == pytest.approx(r.freq_hz / 1e6, rel=1e-9)
        assert np.allclose(s_mat, r.s_params, rtol=1e-9, atol=1e-12)

    # Refuse overwrite without --force
    with pytest.raises(FileExistsError):
        write_touchstone_snp(results, out, force=False)

    # Zero-norm weights refused
    with pytest.raises(ValueError, match="non-zero"):
        results[0].active_for_weights([0.0 + 0j, 0.0 + 0j])

    # Single-source wire and single-port 3D surface docs refused honestly
    dip = preset_document(find_preset("dipole_20m"))
    with pytest.raises(ModelGuardError, match="at least two sources"):
        compute_s_params(dip, dip.meta.freq_hz)
    surf = preset_document(find_preset("surface_patch_2450"))
    with pytest.raises(ModelGuardError, match="at least two ports"):
        compute_s_params(surf, surf.meta.freq_hz)


# ---------------------------------------------------------------------------
# 2. CLI s-params + GUI Multi-Port / MIMO tab (zero-solve weight edit)
# ---------------------------------------------------------------------------


def test_cli_and_gui_multiport_mimo(tmp_path: Path, capsys, monkeypatch):
    doc = preset_document(find_preset("turnstile_2m"))
    proj = tmp_path / "turn.emfb.json"
    save_project(doc, proj)
    out_s2p = tmp_path / "turn.s2p"

    rc = cli.main(
        [
            "s-params",
            str(proj),
            "--mimo",
            "--weights",
            "1,1j",
            "--out",
            str(out_s2p),
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["n_ports"] == 2
    assert len(payload["s_params"]) == 2
    assert len(payload["active_z"]) == 2
    assert payload["mimo"]["ecc"][0][1] < 0.01
    assert out_s2p.is_file()

    # Overwrite without --force -> exit 2
    rc_dup = cli.main(["s-params", str(proj), "--out", str(out_s2p)])
    assert rc_dup == 2

    # Single-source CLI -> exit 2
    dip_p = tmp_path / "dip.emfb.json"
    save_project(preset_document(find_preset("dipole_20m")), dip_p)
    assert cli.main(["s-params", str(dip_p)]) == 2

    # GUI offscreen: single-source shows honest refusal; 2-source renders & zero-solve weights
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from emfieldbench.ui.main_window import build_main_window

    app = QApplication.instance() or QApplication([])
    win = build_main_window(auto_compute=False)
    try:
        win._load_preset_by_key("dipole_20m", force_auto=False)
        app.processEvents()
        assert win.multiport_tab.refusal_lbl.isHidden() is False
        assert "two sources" in win.multiport_tab.refusal_lbl.text().lower()

        win._load_preset_by_key("turnstile_2m", force_auto=False)
        app.processEvents()
        assert win.compute_multiport_ui() is True
        while win._worker is not None:
            app.processEvents()

        assert win.multiport_tab.refusal_lbl.isHidden() is True
        assert win.multiport_tab.s_table.rowCount() == 2
        assert win.multiport_tab.mimo_table.rowCount() == 2
        assert win.multiport_tab.active_table.rowCount() == 2
        assert "TARC" in win.multiport_tab.tarc_lbl.text()
        assert win._banner_state != "computing"

        # Default weights are seeded from the document's own sources (not [1, 0, ...])
        init_w = win.multiport_tab.current_weights()
        assert len(init_w) == 2
        assert abs(init_w[0]) == pytest.approx(1.0, abs=1e-3)
        assert abs(init_w[1]) == pytest.approx(1.0, abs=1e-3)
        assert win.multiport_tab.active_table.item(1, 3).text() != "∞"

        # Horizontal sub-tabs switch cleanly between S-matrix / MIMO / Weights / Sweep
        assert win.multiport_tab.active_subview() == "s_matrix"
        for sub_key in ("mimo_matrix", "weights", "sweep", "s_matrix"):
            win.multiport_tab.set_active_subview(sub_key)
            assert win.multiport_tab.active_subview() == sub_key
            assert win.multiport_tab.is_section_expanded(sub_key) is True
        assert win.multiport_tab.tarc_lbl.isHidden() is True
        win.multiport_tab.set_active_subview("weights")
        assert win.multiport_tab.tarc_lbl.isHidden() is False
        assert win.multiport_tab.sweep_clear_pins_btn.isHidden() is True

        # Light theme must style Multi-Port canvas & refusal with light palette tokens
        win.apply_theme("light", persist=False)
        assert "#ffffff" in win.multiport_tab.refusal_lbl.styleSheet().lower()
        assert "#141519" not in win.multiport_tab.sweep_canvas.styleSheet().lower()

        # Editing excitation weight spinboxes and quick presets trigger ZERO solver calls!
        solve_count = {"n": 0}
        orig_solve = get_backend("galerkin_pws").solve

        def _counting_solve(*args, **kwargs):
            solve_count["n"] += 1
            return orig_solve(*args, **kwargs)

        monkeypatch.setattr(get_backend("galerkin_pws"), "solve", _counting_solve)
        win.multiport_tab.apply_port1_weights()
        assert abs(win.multiport_tab.current_weights()[1]) == pytest.approx(0.0, abs=1e-6)
        win.multiport_tab.apply_uniform_weights()
        assert abs(win.multiport_tab.current_weights()[1] - (1.0 + 0j)) < 1e-6
        win.multiport_tab.apply_source_weights()
        assert abs(win.multiport_tab.current_weights()[1]) == pytest.approx(1.0, abs=1e-3)

        amp_spin, phase_spin = win.multiport_tab._weight_spins[1]
        amp_spin.setValue(0.75)
        phase_spin.setValue(45.0)
        app.processEvents()
        assert solve_count["n"] == 0
        assert "45.0°" in win.multiport_tab.active_table.item(1, 1).text()

        # Switching to Sweep sub-tab gives the chart full Results pane height
        win.resize(1200, 820)
        win.multiport_tab.set_sweep_results(
            sweep_s_params(doc, [143.5e6, 144.2e6, 145.0e6])
        )
        win.multiport_tab.set_active_subview("sweep")
        app.processEvents()
        assert win.multiport_tab.mp_stack.currentWidget() is win.multiport_tab.sweep_plot
        assert win.multiport_tab.sweep_clear_pins_btn.isHidden() is False
        assert win.multiport_tab.sweep_plot.height() > 320

        # Interactive S-parameter sweep chart: hover tracker, pin/unpin, no wheel zoom, Fit reset
        plot = win.multiport_tab.sweep_plot
        readout = plot.update_tracker_at(144.2)
        assert readout is not None and "S11:" in readout and "S21:" in readout

        assert win.multiport_tab.sweep_clear_pins_btn.isEnabled() is False
        plot.toggle_pin_index(1)
        assert plot.pinned_indices == [1]
        assert win.multiport_tab.sweep_clear_pins_btn.isEnabled() is True
        win.multiport_tab.sweep_clear_pins_btn.click()
        assert plot.pinned_indices == []
        assert win.multiport_tab.sweep_clear_pins_btn.isEnabled() is False

        orig_x = plot.current_xlim()
        orig_y = plot.current_ylim()
        assert orig_x is not None and orig_y is not None
        # Scroll zoom is intentionally disabled (matches main Sweep chart)
        fake_scroll = type(
            "_Ev",
            (),
            {"inaxes": plot.ax, "step": 2.0, "xdata": 144.2, "ydata": -12.0},
        )()
        plot._on_scroll(fake_scroll)
        assert plot.current_xlim() == pytest.approx(orig_x, rel=1e-6)
        assert plot.current_ylim() == pytest.approx(orig_y, rel=1e-6)
        # Pan + Fit reset still work cleanly
        plot.ax.set_xlim(orig_x[0] + 0.5, orig_x[1] + 0.5)
        plot.reset_view()
        assert plot.current_xlim() == pytest.approx(orig_x, rel=1e-6)
        assert plot.current_ylim() == pytest.approx(orig_y, rel=1e-6)

        # Clear Pins toolbar controls on Pattern, Smith, and Sweep charts
        win.pattern_plot.set_cut([0.0, 90.0, 180.0], [0.0, 2.0, 0.5], "test")
        assert win.pat_clear_pins_btn.isEnabled() is False
        win.pattern_plot.toggle_pin_index(1)
        assert win.pat_clear_pins_btn.isEnabled() is True
        win.pat_clear_pins_btn.click()
        assert win.pattern_plot.pinned_indices == []
        assert win.pat_clear_pins_btn.isEnabled() is False

        win.smith_plot.set_points([0.1 + 0.0j, 0.2 + 0.1j], 50.0, "t", "n", "f")
        assert win.smith_clear_pins_btn.isEnabled() is False
        win.smith_plot.toggle_pin_index(0)
        assert win.smith_clear_pins_btn.isEnabled() is True
        win.smith_clear_pins_btn.click()
        assert win.smith_plot.pinned_indices == []
        assert win.smith_clear_pins_btn.isEnabled() is False

        from emfieldbench.analysis.sweep import SweepDataset, SweepPoint

        def _sp(f_hz: float, zin: complex, swr: float) -> SweepPoint:
            return SweepPoint(
                freq_hz=f_hz,
                zin_ohm=zin,
                swr=swr,
                zref_ohm=50.0,
                n_segments=21,
                solve_seconds=0.01,
                backend="galerkin_pws",
                precision="fp64",
                model_hash="test",
                formulation="test",
                emfieldbench_version="0.1.1",
            )

        win.sweep_plot.set_sweep(
            SweepDataset(
                points=(
                    _sp(143.5e6, 45.0 - 10.0j, 1.25),
                    _sp(144.2e6, 50.0 + 0.0j, 1.0),
                    _sp(145.0e6, 55.0 + 12.0j, 1.3),
                ),
                zref_ohm=50.0,
                far_field=False,
                design_freq_hz=144.2e6,
                backend="galerkin_pws",
                precision="fp64",
                formulation="test",
                emfieldbench_version="0.1.1",
            )
        )
        assert win.sweep_clear_pins_btn.isEnabled() is False
        win.sweep_plot.toggle_pin_index(1)
        assert win.sweep_clear_pins_btn.isEnabled() is True
        win.sweep_clear_pins_btn.click()
        assert win.sweep_plot.pinned_indices == []
        assert win.sweep_clear_pins_btn.isEnabled() is False
    finally:
        win.close()


def test_multiport_responsive_columns_and_horizontal_split():
    """Large multi-port arrays arrange weights into >= 3 responsive columns and
    place Excitation Weights side-by-side with Active Z/SWR on wide viewports."""
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    from emfieldbench.analysis.multiport import SParamsResult
    from emfieldbench.ui.multiport_tab import MultiPortTabWidget, _fmt_freq_mhz

    assert _fmt_freq_mhz(10200.0) == "10.2 GHz"
    assert _fmt_freq_mhz(14.15) == "14.15 MHz"

    app = QApplication.instance() or QApplication([])
    n = 16
    s = np.eye(n, dtype=complex) * (-0.4 + 0.1j)
    z = 50.0 * np.linalg.solve(np.eye(n) - s, np.eye(n) + s)
    y = np.linalg.inv(z)
    sr = SParamsResult(
        freq_hz=10.0e9,
        zref_ohm=50.0,
        z_port=z,
        y_port=y,
        s_params=s,
        active_z=np.full(n, 50.0 + 0j),
        active_swr=np.ones(n),
        weights=[1.0 + 0j] * n,
        provenance={"backend": "rwg_surface"},
    )
    mp = MultiPortTabWidget(lang="en")
    try:
        mp.resize(1440, 860)
        mp.show()
        app.processEvents()
        mp.set_results(sr, None, None)
        mp.set_active_subview("weights")
        app.processEvents()
        assert mp.weights_splitter.orientation() == Qt.Orientation.Horizontal
        assert mp._weight_cols >= 3
        assert "10 GHz" in mp.summary_lbl.text()

        # Narrow pane switches cleanly back to vertical stacking
        mp.resize(640, 860)
        app.processEvents()
        assert mp.weights_splitter.orientation() == Qt.Orientation.Vertical
    finally:
        mp.close()

