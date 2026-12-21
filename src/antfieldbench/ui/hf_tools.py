"""HF calculator dialog (Tools menu, M8g) — thin Qt shell over the
headless ``analysis/hfcalc`` formulas (which carry the guard rules and
the pinned hand-computed gates)."""
from __future__ import annotations

from ..analysis import hfcalc


def build_hf_tools_dialog(parent=None):
    from PySide6.QtWidgets import (
        QDialog,
        QFormLayout,
        QLabel,
        QLineEdit,
        QPushButton,
        QTabWidget,
        QVBoxLayout,
        QWidget,
    )

    dlg = QDialog(parent)
    dlg.setWindowTitle("HF calculators (closed-form, public formulas)")
    dlg.resize(420, 300)
    lay = QVBoxLayout(dlg)
    tabs = QTabWidget()
    lay.addWidget(tabs)

    def _row(form: QFormLayout, label: str) -> QLineEdit:
        e = QLineEdit()
        form.addRow(label, e)
        return e

    def _mk(title: str, labels, fn, unit: str) -> dict:
        w = QWidget()
        form = QFormLayout(w)
        eds = [_row(form, lbl) for lbl in labels]
        out = QLabel("—")
        btn = QPushButton("Compute")

        def compute() -> None:
            try:
                out.setText(f"{fn(*[float(e.text()) for e in eds]):.6g} {unit}")
            except (ValueError, TypeError) as exc:
                out.setText(f"error: {exc}")

        btn.clicked.connect(compute)
        form.addRow("", btn)
        form.addRow("result", out)
        tabs.addTab(w, title)
        return {"eds": eds, "out": out, "compute": compute}

    d_wl = _mk("λ ↔ f", ["f [MHz]"],
               lambda f: hfcalc.wavelength_m(f * 1e6), "m")
    d_el = _mk("electrical length", ["len [m]", "f [MHz]", "velocity"],
               lambda ln, f, v: hfcalc.electrical_length_deg(ln, f * 1e6, v),
               "deg")
    d_dp = _mk("λ/2 dipole", ["f [MHz]", "k (0.3–0.5)"],
               lambda f, k: hfcalc.dipole_halfwave_length_m(f * 1e6, k), "m")
    d_lc = _mk("LC resonance", ["L [µH]", "C [pF]"],
               hfcalc.lc_resonance_hz, "Hz")
    d_qwt = _mk("λ/4 transformer", ["Z_in [Ω]", "Z_load [Ω]"],
                hfcalc.quarter_wave_z0_ohm, "Ω")
    d_coax = _mk("coax Z0", ["d inner [mm]", "D outer [mm]", "eps_r"],
                 hfcalc.coax_z0_ohm, "Ω")
    dlg._calc = {"wl": d_wl, "el": d_el, "dp": d_dp, "lc": d_lc,
                 "qwt": d_qwt, "coax": d_coax}
    return dlg
