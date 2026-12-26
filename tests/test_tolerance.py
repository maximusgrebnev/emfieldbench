"""AFB-06 verification suite: Tolerance Sensitivity (Tornado) & Monte Carlo Yield.

Covers every §6–§7 gate in ``docs/plans/v0.2.0/specs/AFB-06_Tolerance_MonteCarlo.md``:
1. Headless purity & zero re-implementation of limit evaluation (delegates to AFB-02).
2. Tolerance spec parser / formatter round-trip and malformed spec refusals.
3. Bit-identical seeded Monte Carlo determinism & full provenance contract.
4. Physics ranking oracles: dipole length ±1% dominates radius ±10%; series RLC
   capacitor ±5% dominates resistor ±5%.
5. Distribution shapes: uniform strictly within ±tol; normal 3σ = tol.
6. Honest refusals (below-ground wires) counted in total yield denominator and
   excluded from tornado ranking.
7. Honest 3D surface refusal (wire-only in v0.2.0).
8. Backend auto-selection vs strict explicit ``gpu_dense`` refusal without CUDA.
9. ``setup.limits`` integration & multi-frequency SWR percentile envelope mode.
10. Cooperative ``ComputeCancelled`` cancellation.
11. CLI ``antfieldbench tolerance`` text/JSON output and refusal exit code 2.
12. Offscreen GUI ``ToleranceDialog`` (run 10 trials, draggable table headers,
    read-only doc preservation, EN/RU + 4 themes, and Tools-menu surface gating).
"""
from __future__ import annotations

import copy
import inspect
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from antfieldbench import cli
from antfieldbench import presets as P
from antfieldbench.analysis import tolerance as T
from antfieldbench.io.project import save_project
from antfieldbench.model.document import AntennaDocument
from antfieldbench.model.errors import ComputeCancelled, ModelGuardError
from antfieldbench.model.hashing import document_model_hash


def _dipole_doc() -> AntennaDocument:
    entry = P.find_preset("dipole_20m")
    assert entry is not None
    return P.preset_document(entry)


def test_headless_core_purity_and_uses_evaluate_limits() -> None:
    code = (
        "import sys, antfieldbench.analysis.tolerance as T; "
        "bad = [m for m in sys.modules if any(k in m.lower() "
        "for k in ('pyside6', 'pyqt', 'pyvista', 'vtk', 'matplotlib'))]; "
        "assert not bad, f'GUI leak: {bad}'; "
        "assert 'antfieldbench.ui' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr

    src = inspect.getsource(T)
    assert "evaluate_limits(" in src
    assert "from .limits import" in src


def test_parse_and_format_tolerance_specs() -> None:
    specs = [
        ("wire_length:1:0.01:pct", "wire_length", True, "normal"),
        ("wire_coord:1:p2:y:0.05:uniform", "wire_coord", False, "uniform"),
        ("radius:1:0.1:normal", "radius_mm", False, "normal"),
        ("radius_mm:1:0.05:pct:uniform", "radius_mm", True, "uniform"),
        ("height:0.2:uniform", "height_z", False, "uniform"),
        ("height_z:0.02:pct", "height_z", True, "normal"),
        ("load:0:c_f:0.05:pct", "load_value", True, "normal"),
        ("load_value:0:r_ohm:1.5:uniform", "load_value", False, "uniform"),
    ]
    for raw, exp_target, exp_pct, exp_dist in specs:
        p = T.parse_tolerance_spec(raw)
        assert p.target == exp_target
        assert p.percent is exp_pct
        assert p.distribution == exp_dist
        rt = T.parse_tolerance_spec(T.format_tolerance_spec(p))
        assert rt == p
        if exp_pct:
            assert f"±{p.tol * 100.0:g}%" in p.display_label()

    for bad in (
        "",
        "unknown:1:0.1",
        "wire_length:1:0",
        "wire_length:1:-0.01",
        "wire_length:1:nan",
        "wire_coord:1:p3:x:0.1",
        "wire_coord:1:p1:w:0.1",
        "load:-1:c_f:0.05:pct",
        "load:0:bogus:0.05",
        "height:0.1:gaussian",
    ):
        with pytest.raises(ModelGuardError):
            T.parse_tolerance_spec(bad)


def test_determinism_same_seed_bit_identical_json() -> None:
    doc = _dipole_doc()
    params = [
        T.parse_tolerance_spec("wire_length:1:0.01:pct"),
        T.parse_tolerance_spec("radius:1:0.10:pct"),
    ]
    r1 = T.run_monte_carlo(doc, params, n_trials=12, seed=42, backend_name="galerkin_pws")
    r2 = T.run_monte_carlo(doc, params, n_trials=12, seed=42, backend_name="galerkin_pws")
    j1 = json.dumps(r1.to_dict(), sort_keys=True, allow_nan=False)
    j2 = json.dumps(r2.to_dict(), sort_keys=True, allow_nan=False)
    assert j1 == j2
    assert r1.n_trials == 12 and r1.n_ok == 12 and r1.n_refused == 0
    assert r1.provenance["seed"] == 42
    assert r1.provenance["n_trials"] == 12
    assert r1.provenance["backend"] == "galerkin_pws"
    assert "model_hash" in r1.provenance
    assert "yield_definition" in r1.provenance


def test_ranking_oracle_dipole_length_dominates_radius() -> None:
    doc = _dipole_doc()
    p_len = T.parse_tolerance_spec("wire_length:1:0.01:pct")
    p_rad = T.parse_tolerance_spec("radius:1:0.10:pct")
    rows = T.run_sensitivity(doc, [p_rad, p_len], backend_name="galerkin_pws")
    assert len(rows) == 2
    assert all(r.status == "ok" for r in rows)
    # Length ±1% dominates radius ±10% by >= 2x in SWR span and shifts f0
    assert rows[0].param.target == "wire_length"
    assert rows[1].param.target == "radius_mm"
    assert rows[0].span_swr >= 2.0 * rows[1].span_swr
    assert rows[0].span_f0_hz > 50_000.0


def test_ranking_oracle_load_c_dominates_r() -> None:
    # Half-wave dipole with series capacitor + small resistor at center feed wire
    doc = _dipole_doc()
    dd = copy.deepcopy(doc.to_dict())
    # Slightly lengthen dipole so inductive reactance is cancelled by series C
    dd["antennas"][0]["wires"][0]["p1"]["y"] = -5.45
    dd["antennas"][0]["wires"][0]["p2"]["y"] = +5.45
    dd["antennas"][0]["loads"] = [
        {
            "wire": 1,
            "pulse": "C0",
            "kind": "rlc",
            "params": {"r_ohm": 4.0, "l_h": 0.0, "c_f": 1.4e-10},
        }
    ]
    loaded_doc = AntennaDocument.from_dict(dd)
    p_r = T.parse_tolerance_spec("load:0:r_ohm:0.05:pct")
    p_c = T.parse_tolerance_spec("load:0:c_f:0.05:pct")
    rows = T.run_sensitivity(loaded_doc, [p_r, p_c], backend_name="galerkin_pws")
    assert all(r.status == "ok" for r in rows)
    assert rows[0].param.param == "c_f"
    assert rows[1].param.param == "r_ohm"
    assert rows[0].span_swr >= 2.0 * max(rows[1].span_swr, 1e-6)


def test_distribution_shapes_uniform_and_normal() -> None:
    doc = _dipole_doc()
    p_uni = T.parse_tolerance_spec("wire_length:1:0.02:pct:uniform")
    p_nor = T.parse_tolerance_spec("radius:1:0.15:pct:normal")
    captured: dict[str, object] = {}

    def _hook(draws: np.ndarray, abs_tols: list[float]) -> None:
        captured["draws"] = draws.copy()
        captured["abs_tols"] = list(abs_tols)
        raise ComputeCancelled("stop after inspecting pre-generated draws")

    with pytest.raises(ComputeCancelled):
        T.run_monte_carlo(
            doc,
            [p_uni, p_nor],
            n_trials=600,
            seed=123,
            backend_name="galerkin_pws",
            _draw_hook=_hook,
        )

    draws = captured["draws"]
    abs_tols = captured["abs_tols"]
    assert isinstance(draws, np.ndarray) and draws.shape == (600, 2)
    assert isinstance(abs_tols, list) and len(abs_tols) == 2

    # Uniform strictly inside [-abs_tol, +abs_tol] and spans most of the range
    u_draws = draws[:, 0]
    u_tol = abs_tols[0]
    assert float(np.max(np.abs(u_draws))) <= u_tol + 1e-15
    assert float(np.max(u_draws)) > 0.85 * u_tol
    assert float(np.min(u_draws)) < -0.85 * u_tol

    # Normal has sigma = abs_tol / 3 (3*sigma = tol)
    n_draws = draws[:, 1]
    n_tol = abs_tols[1]
    emp_std = float(np.std(n_draws))
    assert 0.25 * n_tol < emp_std < 0.42 * n_tol
    assert abs(float(np.mean(n_draws))) < 0.08 * n_tol


def test_honest_refusal_below_ground_and_yield_denominator() -> None:
    # Horizontal dipole just 0.15 m above perfect ground; ±0.50 m uniform height
    # drives roughly ~35% of trials below z=0 -> refused & counted in denominator!
    doc = _dipole_doc()
    dd = copy.deepcopy(doc.to_dict())
    dd["ground"] = {"mode": "perfect"}
    dd["antennas"][0]["wires"][0]["p1"]["z"] = 0.15
    dd["antennas"][0]["wires"][0]["p2"]["z"] = 0.15
    low_doc = AntennaDocument.from_dict(dd)

    p_h = T.parse_tolerance_spec("height:0.50:uniform")
    p_r = T.parse_tolerance_spec("radius:1:0.05:pct")

    # Sensitivity: height ±0.50 m hits z=-0.35 m -> refused & excluded from top rank
    s_rows = T.run_sensitivity(low_doc, [p_h, p_r], backend_name="galerkin_pws")
    assert s_rows[0].param.target == "radius_mm" and s_rows[0].status == "ok"
    assert s_rows[1].param.target == "height_z" and s_rows[1].status == "refused"
    assert s_rows[1].reason

    # Monte Carlo: yield computed over ALL trials (refused count as fail)
    rep = T.run_monte_carlo(
        low_doc,
        [p_h],
        n_trials=20,
        seed=7,
        backend_name="galerkin_pws",
        target_swr=100.0,
    )
    assert rep.n_refused > 0
    assert rep.n_ok + rep.n_refused == rep.n_trials
    assert len(rep.refusals) == min(rep.n_refused, T.MAX_REFUSAL_REASONS)
    assert rep.yield_percent == pytest.approx(100.0 * rep.n_pass / rep.n_trials)
    assert rep.yield_percent < 100.0


def test_surface_document_honest_refusal() -> None:
    entry = P.find_preset("uav_conformal_cyl_patch_5800")
    assert entry is not None
    surf_doc = P.preset_document(entry)
    p = T.parse_tolerance_spec("height:0.01")

    for fn in (
        lambda: T.default_tolerance_params(surf_doc),
        lambda: T.run_sensitivity(surf_doc, [p]),
        lambda: T.run_monte_carlo(surf_doc, [p], n_trials=4),
    ):
        with pytest.raises(
            ModelGuardError, match="wire tolerance/Monte Carlo requires a wire model"
        ):
            fn()


def test_backend_auto_vs_explicit_cuda_override(monkeypatch) -> None:
    monkeypatch.setattr(T, "is_cuda_available", lambda: False)
    doc = _dipole_doc()
    params = [T.parse_tolerance_spec("wire_length:1:0.01:pct")]

    # Auto selection falls back honestly to galerkin_pws and logs fallback in provenance
    rep = T.run_monte_carlo(doc, params, n_trials=4, seed=42, backend_name=None)
    assert rep.backend == "galerkin_pws"
    assert rep.provenance["fallback_used"] is True
    assert rep.provenance["backend"] == "galerkin_pws"

    # Explicit gpu_dense override without CUDA refuses strictly (no silent fallback!)
    with pytest.raises(ModelGuardError, match="CUDA"):
        T.run_monte_carlo(doc, params, n_trials=4, seed=42, backend_name="gpu_dense")


def test_limit_rules_integration_and_multi_freq_envelope() -> None:
    doc = _dipole_doc()
    dd = copy.deepcopy(doc.to_dict())
    dd["setup"]["limits"] = [
        {"id": "swr_band", "metric": "swr", "op": "<=", "threshold": 2.5},
        {"id": "gain_floor", "metric": "gain_dbi", "op": ">=", "threshold": 1.5},
    ]
    lim_doc = AntennaDocument.from_dict(dd)
    f0 = float(lim_doc.meta.freq_hz)
    freqs = [0.99 * f0, f0, 1.01 * f0]
    params = [T.parse_tolerance_spec("wire_length:1:0.01:pct")]

    rep = T.run_monte_carlo(
        lim_doc, params, n_trials=6, seed=99, freqs_hz=freqs, backend_name="galerkin_pws"
    )
    assert rep.freqs_hz == freqs
    assert len(rep.provenance["limit_rules"]) == 2
    assert rep.trial_swr_curves is not None and len(rep.trial_swr_curves) == rep.n_ok
    p05 = rep.swr_percentiles["p05"]
    p50 = rep.swr_percentiles["p50"]
    p95 = rep.swr_percentiles["p95"]
    assert len(p05) == len(p50) == len(p95) == 3
    for a, b, c in zip(p05, p50, p95, strict=True):
        assert a <= b <= c


def test_cooperative_cancel_raises_compute_cancelled() -> None:
    doc = _dipole_doc()
    params = [T.parse_tolerance_spec("wire_length:1:0.01:pct")]
    with pytest.raises(ComputeCancelled):
        T.run_monte_carlo(
            doc,
            params,
            n_trials=10,
            seed=42,
            backend_name="galerkin_pws",
            cancel_check=lambda: True,
        )


def test_cli_tolerance_text_json_and_refusals(tmp_path: Path, capsys) -> None:
    proj = tmp_path / "dip.afb.json"
    save_project(_dipole_doc(), proj)

    # JSON output
    rc = cli.main(
        [
            "tolerance",
            str(proj),
            "--spec",
            "wire_length:1:0.01:pct",
            "--spec",
            "radius:1:0.10:pct",
            "--trials",
            "6",
            "--seed",
            "42",
            "--backend",
            "galerkin_pws",
            "--json",
        ]
    )
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert data["n_trials"] == 6
    assert data["seed"] == 42
    assert "yield_percent" in data
    assert len(data["sensitivity"]) == 2
    assert data["sensitivity"][0]["param"]["target"] == "wire_length"

    # Human text output
    rc = cli.main(
        [
            "tolerance",
            str(proj),
            "--spec",
            "wire_length:1:0.01:pct",
            "--trials",
            "4",
            "--seed",
            "42",
            "--backend",
            "galerkin_pws",
        ]
    )
    assert rc == 0
    txt = capsys.readouterr().out
    assert "Production Yield:" in txt

    # Invalid spec & trials > max-trials return exit code 2
    assert cli.main(["tolerance", str(proj), "--spec", "bad_spec"]) == 2
    capsys.readouterr()
    assert (
        cli.main(
            [
                "tolerance",
                str(proj),
                "--spec",
                "wire_length:1:0.01:pct",
                "--trials",
                "20",
                "--max-trials",
                "10",
            ]
        )
        == 2
    )
    capsys.readouterr()


def test_gui_tolerance_dialog_and_tools_menu_gating() -> None:
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication, QHeaderView

    from antfieldbench.ui.main_window import build_main_window

    app = QApplication.instance() or QApplication([])
    win = build_main_window(auto_compute=False)
    try:
        win._load_preset_by_key("dipole_20m", force_auto=False)
        app.processEvents()
        orig_hash = document_model_hash(win.doc)

        # Enabled on wire documents
        act = win._menu_actions["m_tolerance"]
        assert act.isEnabled() is True

        dlg = win.open_tolerance_dialog(exec_dialog=False)
        assert dlg is not None
        dlg.show()
        app.processEvents()
        try:
            # All table columns have Interactive draggable dividers
            hdr = dlg.table.horizontalHeader()
            assert hdr.stretchLastSection()
            for col in range(dlg.table.columnCount()):
                assert hdr.sectionResizeMode(col) == QHeaderView.ResizeMode.Interactive

            # + Add works without error
            n_before = dlg.table.rowCount()
            dlg.btn_add.click()
            assert dlg.table.rowCount() == n_before + 1

            # Run 10 trials off-thread via ComputeWorker
            dlg.trials_spin.setValue(10)
            sens, rep = dlg.run_sync_for_test(timeout_s=60.0)
            assert sens is not None and len(sens) >= 1
            assert rep is not None and rep.n_trials == 10
            assert "Production Yield:" in dlg.lbl_yield_badge.text()

            # Modal dialog never modifies the document
            assert document_model_hash(win.doc) == orig_hash

            # EN/RU localization + all 4 themes
            dlg.set_lang("ru")
            assert "Выход годных:" in dlg.lbl_yield_badge.text()
            for pal_name in ("dark", "dark_gray", "light", "light_gray"):
                win.apply_theme(pal_name, persist=False)
                dlg.set_palette(win._pal)
                app.processEvents()
        finally:
            dlg.close()

        # Disabled (greyed out) on 3D surface presets
        win._load_preset_by_key("uav_conformal_cyl_patch_5800", force_auto=False)
        app.processEvents()
        assert win._menu_actions["m_tolerance"].isEnabled() is False
    finally:
        win.close()
