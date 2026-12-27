import json
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from emfieldbench.analysis.tdr import (
    VALID_TDR_WINDOWS,
    compute_tdr_profile,
    detect_tdr_peaks,
    write_tdr_csv,
)
from emfieldbench.constants import C0


def step_gamma(freqs, x=10.0, vf=1.0, z1=50.0, z2=75.0):
    g0 = (z2 - z1) / (z2 + z1)
    tau = 2 * x / (C0 * vf)
    return g0 * np.exp(-1j * 2 * np.pi * freqs * tau)


def test_step_localisation():
    freqs = np.linspace(10e6, 200e6, 96)
    prof = compute_tdr_profile(freqs, step_gamma(freqs), vf=1.0)
    assert prof.peaks
    assert abs(prof.peaks[0]["distance_m"] - 10.0) <= prof.resolution_m
    mask = (prof.distance_m >= 11.5) & (prof.distance_m <= 14.0)
    assert np.median(prof.z_ohm[mask]) == pytest.approx(75.0, rel=0.05)


def test_open_stub():
    length = 5.0
    vf = 0.66
    freqs = np.linspace(5e6, 200e6, 80)
    gamma = np.exp(-1j * 4 * np.pi * freqs * length / (C0 * vf))
    prof = compute_tdr_profile(freqs, gamma, vf=vf)
    assert prof.peaks
    assert abs(prof.peaks[0]["distance_m"] - length) <= prof.resolution_m
    assert np.max(prof.rho) > 0.8


def test_resolution_honesty():
    freqs = np.linspace(100e6, 110e6, 21)
    prof = compute_tdr_profile(
        freqs, np.full(freqs.shape, 0.2 + 0j, dtype=np.complex128)
    )
    assert prof.resolution_m == pytest.approx(15.0, rel=0.02)
    assert any("sub-metre" in warning for warning in prof.warnings)


def test_window_effect():
    freqs = np.linspace(10e6, 200e6, 96)
    gamma = step_gamma(freqs)

    def sidelobe(prof):
        amplitudes = np.abs(prof.impulse)
        peak = int(np.argmax(amplitudes))
        mask = np.abs(prof.distance_m - prof.distance_m[peak]) > 2 * prof.resolution_m
        return float(np.max(amplitudes[mask]) / amplitudes[peak]) if np.any(mask) else 0.0

    hann = compute_tdr_profile(freqs, gamma, window="hann")
    rectangular = compute_tdr_profile(freqs, gamma, window="rectangular")
    assert sidelobe(hann) < sidelobe(rectangular)


def test_reproducibility_json():
    freqs = np.linspace(10e6, 200e6, 96)
    gamma = step_gamma(freqs)
    first = compute_tdr_profile(freqs, gamma)
    second = compute_tdr_profile(freqs, gamma)
    assert np.array_equal(first.z_ohm, second.z_ohm)
    assert np.array_equal(first.rho, second.rho)
    json.dumps(first.to_dict(), allow_nan=False)
    freqs2 = np.linspace(5e6, 200e6, 80)
    gamma2 = np.exp(-1j * 4 * np.pi * freqs2 * 5.0 / (C0 * 0.66))
    prof = compute_tdr_profile(freqs2, gamma2, vf=0.66)
    dumped = json.dumps(prof.to_dict(), allow_nan=False)
    assert "Infinity" not in dumped
    assert "NaN" not in dumped


def test_guards():
    freqs = np.linspace(10e6, 200e6, 96)
    with pytest.raises(ValueError):
        compute_tdr_profile(np.array([1.0, 2.0, 3.0]), np.zeros(3))
    with pytest.raises(ValueError):
        compute_tdr_profile(
            freqs, np.full(freqs.shape, 1.05 + 0j, dtype=np.complex128)
        )
    with pytest.raises(ValueError):
        compute_tdr_profile(freqs, step_gamma(freqs), vf=0.0)
    bad = freqs.copy()
    bad[5] += 1e5
    with pytest.raises(ValueError, match="non-uniform"):
        compute_tdr_profile(bad, step_gamma(freqs))


def test_csv(tmp_path):
    freqs = np.linspace(10e6, 200e6, 96)
    prof = compute_tdr_profile(freqs, step_gamma(freqs))
    path = write_tdr_csv(prof, tmp_path / "t.csv")
    assert path.exists()
    with pytest.raises(FileExistsError):
        write_tdr_csv(prof, path)
    write_tdr_csv(prof, path, force=True)


def test_gui_widget():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from emfieldbench.ui.tdr_view import TdrPlotWidget
    from emfieldbench.ui.theme import THEMES

    QApplication.instance() or QApplication([])
    widget = TdrPlotWidget()
    freqs = np.linspace(10e6, 200e6, 96)
    widget.set_sweep_data(freqs, step_gamma(freqs))
    assert widget.profile is not None
    resolution = widget.profile.resolution_m
    widget.vf_combo.setCurrentIndex(2)  # 0.66
    assert widget.profile.resolution_m == pytest.approx(resolution * 0.66, rel=1e-6)
    widget.log_z_check.setChecked(True)
    widget.log_z_check.setChecked(False)
    widget.toggle_pin_index(10)
    assert len(widget.pinned_indices) == 1
    widget.clear_pins()
    assert widget.pinned_indices == []
    for name in THEMES:
        widget.set_palette(THEMES[name])
    widget.set_lang("ru")
    widget.set_lang("en")
    assert widget.update_tracker_at(widget._ax_z, 10.0) is not None
    widget.clear()
    assert widget.profile is None


def test_exports():
    assert VALID_TDR_WINDOWS == ("hann", "rectangular", "kaiser")
    assert callable(detect_tdr_peaks)


def test_cli_tdr_end_to_end(tmp_path, capsys):
    from emfieldbench.cli import main as cli_main
    from emfieldbench.io.project import save_project
    from emfieldbench.model.builders import build_dipole

    doc = build_dipole(14.15e6)
    proj = tmp_path / "dipole.emfb.json"
    csv_out = tmp_path / "tdr.csv"
    save_project(doc, proj)

    rc = cli_main(
        [
            "tdr",
            str(proj),
            "--range",
            "10e6",
            "200e6",
            "16",
            "--vf",
            "1.0",
            "--window",
            "hann",
            "--out",
            str(csv_out),
            "--json",
        ]
    )
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert len(data["distance_m"]) == len(data["rho"]) > 0
    assert data["resolution_m"] < 1.0
    assert not any("sub-metre" in w for w in data["warnings"])
    assert data["provenance"]["backend"] == "galerkin_pws"
    assert len(data["provenance"]["model_hash"]) >= 16
    assert csv_out.exists()

    # Guard error: too few points (< 8) -> exit 2
    rc_bad = cli_main(["tdr", str(proj), "--range", "10e6", "200e6", "4"])
    assert rc_bad == 2
    assert "error:" in capsys.readouterr().err


def test_gui_mainwindow_sweep_tdr_subview(monkeypatch):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    import emfieldbench.solver as solver_mod
    from emfieldbench.analysis.sweep import sweep_frequencies
    from emfieldbench.model.builders import build_dipole
    from emfieldbench.ui.main_window import build_main_window

    _app = QApplication.instance() or QApplication([])
    win = build_main_window(auto_compute=False)
    try:
        doc = build_dipole(14.15e6)
        win._adopt(doc, None, None)
        freqs = np.linspace(10e6, 200e6, 12).tolist()
        ds = sweep_frequencies(doc, freqs, backend_name="galerkin_pws")
        win._last_sweep = ds
        win._refresh_feedline_views()

        calls = 0
        orig_get_backend = solver_mod.get_backend

        def _counting_backend(*args, **kwargs):
            nonlocal calls
            calls += 1
            return orig_get_backend(*args, **kwargs)

        monkeypatch.setattr(solver_mod, "get_backend", _counting_backend)
        win.set_sweep_subview("tdr")
        assert win.sweep_view_stack.currentIndex() == 1
        assert win.tdr_plot.profile is not None
        win.tdr_plot.vf_combo.setCurrentIndex(1)  # 0.85 coax
        win.set_sweep_subview("impedance")
        assert win.sweep_view_stack.currentIndex() == 0
        assert calls == 0
    finally:
        win.close()
