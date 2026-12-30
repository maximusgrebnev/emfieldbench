"""AFB-02 tests: pass/fail specification limit masks (core, schema, CLI & GUI)."""
from __future__ import annotations

import json
import math
import os
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from emfieldbench import cli
from emfieldbench.analysis.limits import (
    LimitReport,
    LimitRule,
    evaluate_limits,
    parse_limits,
)
from emfieldbench.io.project import load_project, save_project
from emfieldbench.model.document import ProjectFileError, SolveSetup
from emfieldbench.model.hashing import document_model_hash
from emfieldbench.presets import find_preset, preset_document


def _dipole():
    return preset_document(find_preset("dipole_20m"))


def test_swr_limit_pass_and_fail_intervals() -> None:
    rule = LimitRule(id="swr_15", metric="swr", op="<=", threshold=1.5)
    pts_pass = [
        {"freq_hz": 14.0e6 + i * 0.1e6, "swr": v}
        for i, v in enumerate([1.20, 1.15, 1.10, 1.25, 1.18])
    ]
    rep = evaluate_limits([rule], pts_pass)
    assert isinstance(rep, LimitReport)
    assert rep.passed is True
    assert rep.rules[0].worst_margin == pytest.approx(0.25)
    assert rep.rules[0].worst_freq_hz == pytest.approx(14.3e6)
    assert rep.rules[0].fail_intervals == []

    # Two distinct failing contiguous intervals: [14.0, 14.1] and [14.3, 14.3]
    pts_fail = [
        {"freq_hz": 14.0e6 + i * 0.1e6, "swr": v}
        for i, v in enumerate([1.80, 1.90, 1.20, 1.70, 1.30])
    ]
    rep_f = evaluate_limits([rule], pts_fail)
    assert rep_f.passed is False
    rr = rep_f.rules[0]
    assert rr.passed is False
    assert rr.worst_margin == pytest.approx(-0.40)
    assert rr.worst_freq_hz == pytest.approx(14.1e6)
    assert rr.fail_intervals == [(14.0e6, 14.1e6), (14.3e6, 14.3e6)]


def test_multiband_gain_and_rx_rules() -> None:
    rules = [
        LimitRule(
            id="gain_band",
            metric="gain_dbi",
            op=">=",
            threshold=7.0,
            f_min_hz=14.1e6,
            f_max_hz=14.3e6,
        ),
        LimitRule(id="r_min", metric="r_ohm", op=">=", threshold=40.0),
        LimitRule(id="x_max", metric="x_ohm", op="<=", threshold=25.0),
    ]
    # Duck-typed SweepPoint-like objects (out-of-band gain dips to 3.0 dBi — ignored)
    pts = [
        SimpleNamespace(freq_hz=14.0e6, zin_ohm=45 + 10j, swr=1.3, max_gain_dbi=3.0, fb_db=10.0),
        SimpleNamespace(freq_hz=14.1e6, zin_ohm=50 + 5j, swr=1.1, max_gain_dbi=7.2, fb_db=15.0),
        SimpleNamespace(freq_hz=14.2e6, zin_ohm=52 - 2j, swr=1.05, max_gain_dbi=7.8, fb_db=16.0),
        SimpleNamespace(freq_hz=14.3e6, zin_ohm=48 + 20j, swr=1.5, max_gain_dbi=7.4, fb_db=14.0),
        SimpleNamespace(freq_hz=14.4e6, zin_ohm=42 + 12j, swr=1.4, max_gain_dbi=2.5, fb_db=9.0),
    ]
    rep = evaluate_limits(rules, pts)
    assert rep.passed is True
    assert rep.rules[0].checked_count == 3
    assert rep.rules[0].worst_margin == pytest.approx(0.2)
    assert rep.rules[1].worst_margin == pytest.approx(2.0)
    assert rep.rules[2].worst_margin == pytest.approx(5.0)


def test_boundary_sample_at_threshold_passes() -> None:
    pts = [{"freq_hz": 14.05e6, "swr": 1.5, "gain_dbi": 7.0}]
    rep = evaluate_limits(
        [
            LimitRule(id="swr_eq", metric="swr", op="<=", threshold=1.5),
            LimitRule(id="gain_eq", metric="gain_dbi", op=">=", threshold=7.0),
        ],
        pts,
    )
    assert rep.passed is True
    assert rep.rules[0].worst_margin == pytest.approx(0.0)
    assert rep.rules[1].worst_margin == pytest.approx(0.0)


def test_setup_limits_roundtrip_omit_when_empty_and_hash_excluded(tmp_path) -> None:
    doc = _dipole()
    h0 = document_model_hash(doc)
    path = tmp_path / "lim.emfb.json"
    save_project(doc, path)
    raw_empty = json.loads(path.read_text(encoding="utf-8"))
    assert "limits" not in raw_empty["setup"]

    doc.setup.limits = [
        {
            "id": "swr_20m",
            "metric": "swr",
            "op": "<=",
            "threshold": 2.0,
            "f_min_hz": 14.0e6,
            "f_max_hz": 14.35e6,
        }
    ]
    # FROZEN HASH CONVENTION: visual pass/fail masks never alter physics hash
    assert document_model_hash(doc) == h0

    save_project(doc, path)
    reloaded = load_project(path)
    assert reloaded.setup.limits == doc.setup.limits
    assert document_model_hash(reloaded) == h0


def test_tamper_and_negative_cases() -> None:
    # Band with zero samples -> raises ValueError (never silent pass)
    rule_oob = LimitRule(
        id="oob", metric="swr", op="<=", threshold=2.0, f_min_hz=28.0e6, f_max_hz=29.0e6
    )
    with pytest.raises(ValueError, match="no samples"):
        evaluate_limits([rule_oob], [{"freq_hz": 14.05e6, "swr": 1.2}])

    # Missing far-field metric -> unevaluable & overall FAIL, JSON safe (no NaN)
    rule_ff = LimitRule(id="g", metric="gain_dbi", op=">=", threshold=5.0)
    rep = evaluate_limits([rule_ff], [{"freq_hz": 14.05e6, "swr": 1.2, "gain_dbi": None}])
    assert rep.passed is False
    assert rep.rules[0].passed is False
    assert rep.rules[0].evaluable is False
    assert math.isnan(rep.rules[0].worst_margin)
    d = rep.to_dict()
    assert d["rules"][0]["worst_margin"] is None
    json.dumps(d, allow_nan=False)

    # Validation refusals in parse_limits & SolveSetup.from_dict
    bad_cases = [
        [{"id": "a", "metric": "swr", "op": "<=", "threshold": 2.0},
         {"id": "a", "metric": "swr", "op": "<=", "threshold": 3.0}],  # duplicate id
        [{"id": "  ", "metric": "swr", "op": "<=", "threshold": 2.0}],  # empty id
        [{"id": "a", "metric": "swr", "op": "<=", "threshold": 2.0,
          "f_min_hz": 15e6, "f_max_hz": 14e6}],  # f_min > f_max
        [{"id": "a", "metric": "swr", "op": "<=", "threshold": float("nan")}],
        [{"id": "a", "metric": "swr", "op": "<=", "threshold": float("inf")}],
        [{"id": "a", "metric": "swr", "op": "<=", "threshold": True}],
        [{"id": "a", "metric": "bogus", "op": "<=", "threshold": 2.0}],
        [{"id": "a", "metric": "swr", "op": "==", "threshold": 2.0}],
        [{"id": "a", "metric": "swr", "op": "<=", "threshold": 2.0, "extra": 1}],
    ]
    for bad in bad_cases:
        with pytest.raises(ProjectFileError):
            parse_limits(bad)
        with pytest.raises(ProjectFileError):
            SolveSetup.from_dict("setup", {"limits": bad})


def test_cli_check_limits_pass_fail_range_and_surface(tmp_path, capsys) -> None:
    doc = _dipole()
    doc.setup.limits = [{"id": "swr_ok", "metric": "swr", "op": "<=", "threshold": 5.0}]
    p = tmp_path / "dip_lim.emfb.json"
    save_project(doc, p)

    assert cli.main(["check-limits", str(p), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is True
    assert payload["n_rules"] == 1
    assert payload["n_failed"] == 0

    # Tighten to impossible SWR -> exit 2
    doc.setup.limits = [{"id": "swr_tight", "metric": "swr", "op": "<=", "threshold": 1.01}]
    save_project(doc, p)
    assert cli.main(["check-limits", str(p), "--json"]) == 2
    payload_f = json.loads(capsys.readouterr().out)
    assert payload_f["passed"] is False
    assert payload_f["n_failed"] == 1

    # Multi-point --range pass & out-of-band exit 2
    doc.setup.limits = [{"id": "swr_ok", "metric": "swr", "op": "<=", "threshold": 5.0}]
    save_project(doc, p)
    assert cli.main(["check-limits", str(p), "--range", "14e6", "14.2e6", "3", "--json"]) == 0
    capsys.readouterr()

    doc.setup.limits = [
        {"id": "oob", "metric": "swr", "op": "<=", "threshold": 5.0,
         "f_min_hz": 28e6, "f_max_hz": 29e6}
    ]
    save_project(doc, p)
    assert cli.main(["check-limits", str(p), "--range", "14e6", "14.2e6", "3"]) == 2
    capsys.readouterr()

    # 3D solid surface routes cleanly through rwg_surface
    surf = preset_document(find_preset("surface_patch_2450"))
    surf.setup.limits = [{"id": "s_swr", "metric": "swr", "op": "<=", "threshold": 20.0}]
    sp = tmp_path / "patch_lim.emfb.json"
    save_project(surf, sp)
    assert cli.main(["check-limits", str(sp), "--json"]) == 0
    sp_data = json.loads(capsys.readouterr().out)
    assert sp_data["passed"] is True


def test_gui_limits_dialog_and_main_window_pill() -> None:
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication, QTableWidgetItem

    from emfieldbench.ui.limits_dialog import LimitsDialog
    from emfieldbench.ui.main_window import build_main_window

    app = QApplication.instance() or QApplication([])

    # 1. LimitsDialog add, MHz->Hz conversion, invalid refusal, valid accept
    dlg = LimitsDialog(
        [{"id": "r1", "metric": "swr", "op": "<=", "threshold": 2.0,
          "f_min_hz": 14.0e6, "f_max_hz": 14.35e6}],
        lang="en",
    )
    try:
        dlg.add_rule_row()
        assert dlg.table.rowCount() == 2
        dlg.table.setItem(1, 3, QTableWidgetItem("not-a-number"))
        dlg._on_apply()
        assert not dlg.err_lbl.isHidden()

        dlg.table.setItem(1, 3, QTableWidgetItem("1.8"))
        dlg.table.setItem(1, 4, QTableWidgetItem("14.0"))
        dlg.table.setItem(1, 5, QTableWidgetItem("14.2"))
        dlg._on_apply()
        res = dlg.rules()
        assert len(res) == 2
        assert res[1]["f_min_hz"] == pytest.approx(14.0e6)
        assert res[1]["f_max_hz"] == pytest.approx(14.2e6)
    finally:
        dlg.close()

    # 2. MainWindow live status pill + SweepPlotCanvas overlay
    win = build_main_window(auto_compute=False)
    try:
        win._load_preset_by_key("dipole_20m", force_auto=False)
        win.doc.setup.limits = [{"id": "swr_ok", "metric": "swr", "op": "<=", "threshold": 5.0}]
        win.analyze_all()
        assert win.wait_for_work()
        app.processEvents()
        assert win.limit_pill_lbl.isHidden() is False
        assert "PASS" in win.limit_pill_lbl.text()

        # Tighten to FAIL
        win.doc.setup.limits = [{"id": "swr_tight", "metric": "swr", "op": "<=", "threshold": 1.01}]
        win._refresh_limits_ui()
        app.processEvents()
        assert "FAIL" in win.limit_pill_lbl.text()

        # Out-of-band limit rule on narrow sweep shows compact neutral pill, not raw ValueError
        win.doc.setup.limits = [
            {
                "id": "swr_far_band",
                "metric": "swr",
                "op": "<=",
                "threshold": 5.0,
                "f_min_hz": 12.0e6,
                "f_max_hz": 12.5e6,
            }
        ]
        win._refresh_limits_ui()
        app.processEvents()
        assert "expand sweep (1)" in win.limit_pill_lbl.text()
        assert "band contains no samples" not in win.limit_pill_lbl.text()
        assert "12–12.5 MHz" in win.limit_pill_lbl.toolTip()

        # Default sweep span auto-expands to cover encoded wideband limit rules
        lo_mhz, hi_mhz, n_pts = win._default_sweep_span_for_doc(win.doc)
        assert lo_mhz <= 12.0 + 1e-6
        assert hi_mhz >= win.doc.meta.freq_hz / 1e6 * 1.02 - 1e-6
        assert n_pts >= 15

        # Clear limits -> pill hidden
        win.doc.setup.limits = []
        win._refresh_limits_ui()
        assert win.limit_pill_lbl.isHidden() is True
    finally:
        win.close()
