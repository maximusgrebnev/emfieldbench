"""HF calculator dialog (Tools menu, M8g) — thin Qt shell over the
headless ``analysis/hfcalc`` formulas (which carry the guard rules and
the pinned hand-computed gates)."""
from __future__ import annotations

from ..analysis import hfcalc


def build_hf_tools_dialog(parent=None, title: str = "", lang: str = "en"):
    """Qt shell over hfcalc. Field/tab chrome follows ``lang`` (M9c);
    computation ERROR text comes from the headless core (English by
    design — same message the CLI prints)."""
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

    from .i18n import CATALOG
    from .theme import build_qss

    tr = CATALOG[lang if lang in CATALOG else "en"]
    dlg = QDialog(parent)
    dlg.setWindowTitle(title or tr["hf_title"])
    dlg.resize(450, 320)
    if getattr(parent, "_pal", None) is not None:
        dlg.setStyleSheet(build_qss(parent._pal))
    lay = QVBoxLayout(dlg)
    lay.setContentsMargins(14, 14, 14, 14)
    lay.setSpacing(10)
    tabs = QTabWidget()
    lay.addWidget(tabs)

    _PH = {
        "lbl_freq": "14.05",
        "hf_len": "5.0",
        "hf_velocity": "0.95",
        "hf_k": "0.4745",
        "hf_l_uh": "10",
        "hf_c_pf": "100",
        "hf_zin_ohm": "50",
        "hf_zload": "100",
        "hf_d_in": "1.0",
        "hf_D_out": "4.6",
        "hf_eps_r": "2.25",
    }

    def _row(form: QFormLayout, key: str) -> QLineEdit:
        e = QLineEdit()
        if key in _PH:
            e.setPlaceholderText(_PH[key])
        form.addRow(tr[key], e)
        return e

    def _mk(key: str, label_keys, fn, unit: str) -> dict:
        w = QWidget()
        w.setObjectName("TabPage")
        form = QFormLayout(w)
        form.setContentsMargins(12, 12, 12, 12)
        form.setSpacing(8)
        eds = [_row(form, k) for k in label_keys]
        out = QLabel("—")
        out.setObjectName("KpiValue")
        btn = QPushButton(tr["hf_compute"])
        btn.setObjectName("PrimaryButton")

        def compute() -> None:
            try:
                out.setText(f"{fn(*[float(e.text()) for e in eds]):.6g} {unit}")
            except (ValueError, TypeError) as exc:
                out.setText(f"error: {exc}")

        btn.clicked.connect(compute)
        for e in eds:
            e.returnPressed.connect(compute)
        form.addRow("", btn)
        form.addRow(tr["hf_result"], out)
        tabs.addTab(w, tr[key])
        return {"eds": eds, "out": out, "compute": compute}

    d_wl = _mk("hf_wl", ["lbl_freq"],
               lambda f: hfcalc.wavelength_m(f * 1e6), "m")
    # Field order is [freq MHz, length m, velocity factor] -> map (f, ln, v)
    d_el = _mk("hf_el", ["lbl_freq", "hf_len", "hf_velocity"],
               lambda f, ln, v: hfcalc.electrical_length_deg(ln, f * 1e6, v),
               "deg")
    d_dp = _mk("hf_dp", ["lbl_freq", "hf_k"],
               lambda f, k: hfcalc.dipole_halfwave_length_m(f * 1e6, k), "m")
    d_lc = _mk("hf_lc", ["hf_l_uh", "hf_c_pf"],
               hfcalc.lc_resonance_hz, "Hz")
    d_qwt = _mk("hf_qwt", ["hf_zin_ohm", "hf_zload"],
                hfcalc.quarter_wave_z0_ohm, "Ω")
    d_coax = _mk("hf_coax", ["hf_d_in", "hf_D_out", "hf_eps_r"],
                 hfcalc.coax_z0_ohm, "Ω")
    dlg._calc = {"wl": d_wl, "el": d_el, "dp": d_dp, "lc": d_lc,
                 "qwt": d_qwt, "coax": d_coax}
    return dlg
