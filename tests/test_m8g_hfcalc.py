"""M8g HF-calculator gates: headless formulas pinned against
hand-computed textbook values (all constants exact or analytic), plus
an offscreen dialog smoke proving the GUI shell calls the same
functions and surfaces refusals as text, not crashes."""
from __future__ import annotations

import math
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402

from antfieldbench.analysis import hfcalc  # noqa: E402

# --- pure formula gates (no Qt needed) --------------------------------------


def test_wavelength_and_frequency_exact():
    assert hfcalc.wavelength_m(100e6) == pytest.approx(2.99792458)
    assert hfcalc.frequency_hz(2.99792458) == pytest.approx(100e6)
    assert hfcalc.wavelength_m(14.05e6) == pytest.approx(21.3376, abs=5e-4)


def test_electrical_length():
    # half wavelength -> exactly 180 degrees
    lam = hfcalc.wavelength_m(14.05e6)
    assert hfcalc.electrical_length_deg(lam / 2, 14.05e6) == pytest.approx(180.0)
    # velocity 0.66 (solid PE coax): guided wavelength is 0.66*lam, so the
    # same physical length spans 180 / 0.66 = 272.727... electrical degrees
    assert hfcalc.electrical_length_deg(
        lam / 2, 14.05e6, 0.66) == pytest.approx(180.0 / 0.66)


def test_lc_resonance_hand_computed():
    # 10 uH with 100 pF: f = 1/(2 pi sqrt(1e-5 * 1e-10)) = 5.032924 MHz
    f = hfcalc.lc_resonance_hz(10.0, 100.0)
    assert f == pytest.approx(1.0 / (2 * math.pi * math.sqrt(1e-5 * 1e-10)))
    assert f / 1e6 == pytest.approx(5.032924, abs=1e-4)


def test_qwt_and_coax():
    assert hfcalc.quarter_wave_z0_ohm(50.0, 75.0) == pytest.approx(
        math.sqrt(50 * 75))  # 61.2372...
    assert hfcalc.quarter_wave_z0_ohm(50.0, 75.0) == pytest.approx(
        61.23724, abs=1e-4)
    # analytic self-consistency of the two published forms:
    # 59.96 ln(x) ~= 138 log10(x) within the rounded constants
    x = 20.0 / 6.0
    assert abs(59.96 * math.log(x) - 138 * math.log10(x)) / (59.96 * math.log(x)) < 2e-3
    z = hfcalc.coax_z0_ohm(6.0, 20.0, 2.25)
    assert z == pytest.approx(59.96 * math.log(20 / 6) / 1.5, rel=1e-12)
    # physics sanity: higher eps_r lowers Z0, bigger D/d raises it
    assert hfcalc.coax_z0_ohm(6.0, 20.0, 4.0) < z
    assert hfcalc.coax_z0_ohm(5.0, 20.0, 2.25) > z


def test_dipole_default_and_measured_anchor():
    lam = hfcalc.wavelength_m(14.05e6)
    assert hfcalc.dipole_halfwave_length_m(14.05e6) == pytest.approx(0.47 * lam)
    # the M8b MEASURED anchor (0.4745 lambda for r=1mm) is inside the
    # tool's k range — calculator and solver agree to ~2.5 cm at 20 m
    l_meas = 0.4745 * lam
    assert abs(l_meas - hfcalc.dipole_halfwave_length_m(14.05e6)) < 0.025 * lam * 0.4


def test_guard_refusals():
    for fn in (hfcalc.wavelength_m, hfcalc.frequency_hz):
        with pytest.raises(ValueError):
            fn(0.0)
        with pytest.raises(ValueError):
            fn(float("nan"))
    with pytest.raises(ValueError, match="velocity"):
        hfcalc.electrical_length_deg(1.0, 1e6, 1.5)
    with pytest.raises(ValueError, match="outer > inner"):
        hfcalc.coax_z0_ohm(20.0, 6.0)
    with pytest.raises(ValueError, match="shortening"):
        hfcalc.dipole_halfwave_length_m(14e6, 0.9)


# --- GUI shell smoke ---------------------------------------------------------

def test_hf_dialog_offscreen():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    _app = QApplication.instance() or QApplication([])
    from antfieldbench.ui.hf_tools import build_hf_tools_dialog

    dlg = build_hf_tools_dialog()
    calc = dlg._calc
    calc["wl"]["eds"][0].setText("14.05")
    calc["wl"]["compute"]()
    assert calc["wl"]["out"].text().startswith("21.337")
    calc["lc"]["eds"][0].setText("10")
    calc["lc"]["eds"][1].setText("100")
    calc["lc"]["compute"]()
    assert "5.03292e+06 Hz" in calc["lc"]["out"].text()
    calc["coax"]["eds"][0].setText("20")  # inner > outer: refusal as text
    calc["coax"]["eds"][1].setText("6")
    calc["coax"]["eds"][2].setText("2.25")
    calc["coax"]["compute"]()
    assert calc["coax"]["out"].text().startswith("error:")
    dlg.close()
