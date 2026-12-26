"""Tests for 3D RWG integral feed port inspection and 3D Multi-Port S-Params / MIMO."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from antfieldbench import cli
from antfieldbench.analysis.multiport import (
    check_passivity,
    check_reciprocity,
    compute_mimo_from_doc,
    compute_s_params,
    count_document_ports,
    sweep_s_params,
)
from antfieldbench.formulation.rwg import (
    extract_surface_ports,
    surface_port_basis_matrix,
)
from antfieldbench.formulation.rwg_meshes import build_surface_mesh_from_spec
from antfieldbench.io.project import save_project
from antfieldbench.model.errors import ModelGuardError
from antfieldbench.presets import all_presets, find_preset, preset_document
from antfieldbench.solver import get_backend
from antfieldbench.solver.gpu_dense.device import get_cupy
from antfieldbench.solver.gpu_metal.device import is_metal_available
from antfieldbench.solver.protocol import SolveProblem, SolverOptions


def _gpu_available(backend_name: str) -> bool:
    if backend_name == "gpu_metal":
        return is_metal_available()
    if backend_name == "gpu_dense":
        return get_cupy() is not None
    return False

# ---------------------------------------------------------------------------
# 1. Headless RWG port extraction & exact basis identity across all 18 presets
# ---------------------------------------------------------------------------


def test_all_surface_presets_port_basis_exact_rhs_identity() -> None:
    """Every 3D surface preset must decompose cleanly into real port basis B
    and complex nominal excitation w_nom such that B @ w_nom == rhs_total."""
    surface_presets = [p for p in all_presets() if preset_document(p).has_surface]
    assert len(surface_presets) >= 18

    multi_port_keys: list[str] = []
    single_port_keys: list[str] = []

    for preset in surface_presets:
        pkey = str(preset["key"])
        doc = preset_document(preset)
        spec = doc.primary_surface
        assert spec is not None
        verts, tris, edges, feeds, meta = build_surface_mesh_from_spec(
            spec, float(doc.meta.freq_hz)
        )
        ports = extract_surface_ports(verts, tris, edges, feeds, meta=meta)
        assert len(ports) >= 1, pkey
        assert count_document_ports(doc) == len(ports)

        b_mat, w_nom = surface_port_basis_matrix(len(edges), ports)
        assert b_mat.dtype == np.float64
        assert b_mat.shape == (len(edges), len(ports))
        assert w_nom.shape == (len(ports),)

        rhs_ref = np.zeros(len(edges), dtype=np.complex128)
        for e_idx, v_eff in feeds:
            rhs_ref[e_idx] += edges[e_idx].length * complex(v_eff)
        err = float(np.max(np.abs(b_mat @ w_nom - rhs_ref)))
        assert err < 1e-13, f"{pkey}: basis reconstruction error {err}"

        # Every port has valid axis label and finite 3D position
        for idx, pt in enumerate(ports, start=1):
            assert pt.port_index == idx
            assert pt.axis_label in ("+X", "-X", "+Y", "-Y", "+Z", "-Z")
            assert all(math.isfinite(c) for c in pt.center_m)
            assert pt.voltage_v > 0.0

        if len(ports) >= 2:
            multi_port_keys.append(pkey)
        else:
            single_port_keys.append(pkey)

    assert "leo_ku_hex_aesa_19el" in multi_port_keys
    assert "vivaldi_tsa_4el_uwb" in multi_port_keys
    assert "patch_seq_rot_2x2_5800" in multi_port_keys
    assert "spacecraft_gnss_choke_ring" in multi_port_keys
    assert "surface_patch_2450" in single_port_keys


# ---------------------------------------------------------------------------
# 2. Multi-port S-parameters, MIMO ECC & active-Z oracle on 3D surfaces
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("preset_key", "expected_ports"),
    [
        ("spacecraft_gnss_choke_ring", 2),
        ("vivaldi_tsa_4el_uwb", 4),
        ("patch_seq_rot_2x2_5800", 4),
    ],
)
def test_3d_surface_multiport_reciprocity_passivity_and_active_z_oracle(
    preset_key: str,
    expected_ports: int,
) -> None:
    """Verify reciprocity, strict passivity, MIMO ECC bounds, and exact match
    between Y_port active impedance and single-solve zin_per_source."""
    doc = preset_document(find_preset(preset_key))
    freq = float(doc.meta.freq_hz)

    s_res, mimo = compute_mimo_from_doc(
        doc,
        freq,
        backend_name="rwg_surface",
        zenith_step_deg=10.0,
        azimuth_step_deg=10.0,
    )
    assert s_res.n_ports == expected_ports
    assert s_res.s_params.shape == (expected_ports, expected_ports)

    ok_rec, dev_rec = check_reciprocity(s_res.s_params, tol=1e-6)
    assert ok_rec is True and dev_rec < 1e-6
    ok_pas, min_eig, max_sv = check_passivity(s_res.s_params)
    assert ok_pas is True and min_eig > 0.0 and max_sv < 1.0

    # MIMO ECC & diversity gain bounds
    assert mimo.ecc.shape == (expected_ports, expected_ports)
    assert np.allclose(np.diag(mimo.ecc), 1.0, atol=1e-6)
    assert float(np.min(mimo.ecc)) >= -1e-9
    assert float(np.max(mimo.ecc)) <= 1.0 + 1e-9
    assert float(np.min(mimo.diversity_gain_db)) >= -1e-6
    assert float(np.max(mimo.diversity_gain_db)) <= 10.0 + 1e-6
    assert mimo.provenance["ecc_termination"] == "zref_terminated"

    # Active-Z oracle: S-matrix active impedance at nominal weights w_nom
    # MUST match single-solve per-port zin_per_source!
    sol = get_backend("rwg_surface").solve(
        SolveProblem(doc, freq),
        SolverOptions(backend="rwg_surface", precision="fp64"),
    )
    zin_solve = [complex(z) for z in sol.diagnostics["zin_per_source"]]
    assert len(zin_solve) == expected_ports
    # Physical port voltages V = w_nom -> I = Y_port @ V -> Z_active_i = V_i / I_i
    spec = doc.primary_surface
    assert spec is not None
    verts, tris, edges, feeds, meta = build_surface_mesh_from_spec(spec, freq)
    ports = extract_surface_ports(verts, tris, edges, feeds, meta=meta)
    _, w_nom = surface_port_basis_matrix(len(edges), ports)
    i_nom = s_res.y_port @ w_nom
    for idx in range(expected_ports):
        z_from_y = w_nom[idx] / i_nom[idx]
        assert abs(z_from_y - zin_solve[idx]) / max(abs(zin_solve[idx]), 1e-12) < 1e-9


def test_3d_surface_multiport_gpu_backends_match_cpu() -> None:
    """When Apple Metal (`gpu_metal`) or NVIDIA CUDA (`gpu_dense`) is available,
    multi-port 3D surface S-parameters must agree with CPU `rwg_surface`."""
    doc = preset_document(find_preset("vivaldi_tsa_4el_uwb"))
    freq = float(doc.meta.freq_hz)
    cpu_res = compute_s_params(doc, freq, backend_name="rwg_surface")

    tested_gpu = False
    for bname, tol in (("gpu_metal", 2e-2), ("gpu_dense", 1e-8)):
        if not _gpu_available(bname):
            continue
        tested_gpu = True
        gpu_res = compute_s_params(doc, freq, backend_name=bname)
        assert gpu_res.n_ports == 4
        ok_rec, dev_rec = check_reciprocity(gpu_res.s_params, tol=1e-5)
        assert ok_rec is True, f"{bname} reciprocity dev={dev_rec}"
        ok_pas, min_eig, _ = check_passivity(gpu_res.s_params)
        assert ok_pas is True and min_eig > 0.0
        max_diff = float(np.max(np.abs(gpu_res.s_params - cpu_res.s_params)))
        assert max_diff < tol, f"{bname} vs rwg_surface max |ΔS|={max_diff:.3e}"

    if not tested_gpu:
        pytest.skip("No GPU backend (Metal or CUDA) available on this host")


def test_leo_ku_hex_aesa_38port_mimo_and_sweep() -> None:
    """38-port LEO Ku-Band Hexagonal Patch AESA solves full 38×38 S-matrix + MIMO."""
    doc = preset_document(find_preset("leo_ku_hex_aesa_19el"))
    freq = float(doc.meta.freq_hz)
    bname = (
        "gpu_metal"
        if _gpu_available("gpu_metal")
        else ("gpu_dense" if _gpu_available("gpu_dense") else "rwg_surface")
    )
    s_res, mimo = compute_mimo_from_doc(
        doc,
        freq,
        backend_name=bname,
        zenith_step_deg=15.0,
        azimuth_step_deg=15.0,
    )
    assert s_res.n_ports == 38
    assert mimo.ecc.shape == (38, 38)
    ok_rec, _ = check_reciprocity(s_res.s_params, tol=1e-5)
    assert ok_rec is True
    ok_pas, min_eig, max_sv = check_passivity(s_res.s_params)
    assert ok_pas is True and min_eig > 0.0 and max_sv < 1.0
    # Adjacent orthogonal quadrature feeds on element #1 have strong isolation & tiny ECC
    assert s_res.isolation_db(0, 1) > 15.0
    assert float(mimo.ecc[0, 1]) < 0.05

    # Small 2-point sweep works on 3D surface too
    doc_small = preset_document(find_preset("spacecraft_gnss_choke_ring"))
    f0 = float(doc_small.meta.freq_hz)
    sw = sweep_s_params(doc_small, [f0 * 0.99, f0 * 1.01], backend_name="rwg_surface")
    assert len(sw) == 2
    assert all(r.n_ports == 2 for r in sw)


# ---------------------------------------------------------------------------
# 3. CLI s-params on multi-port & single-port 3D surfaces
# ---------------------------------------------------------------------------


def test_cli_s_params_3d_surface_multiport_and_single_port_refusal(
    tmp_path: Path, capsys
) -> None:
    doc4 = preset_document(find_preset("vivaldi_tsa_4el_uwb"))
    p4 = tmp_path / "vivaldi4.afb.json"
    save_project(doc4, p4)
    out_s4p = tmp_path / "vivaldi4.s4p"

    rc = cli.main(
        [
            "s-params",
            str(p4),
            "--backend",
            "rwg_surface",
            "--mimo",
            "--out",
            str(out_s4p),
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["n_ports"] == 4
    assert len(payload["s_params"]) == 4
    assert len(payload["mimo"]["ecc"]) == 4
    assert out_s4p.is_file()
    assert f"# MHz S RI R {doc4.setup.zref_ohm:g}" in out_s4p.read_text(encoding="utf-8")

    # Single-port 3D surface refused honestly via CLI (exit 2)
    doc1 = preset_document(find_preset("surface_patch_2450"))
    p1 = tmp_path / "patch1.afb.json"
    save_project(doc1, p1)
    assert cli.main(["s-params", str(p1)]) == 2

    with pytest.raises(ModelGuardError, match="at least two ports"):
        compute_s_params(doc1, doc1.meta.freq_hz)


# ---------------------------------------------------------------------------
# 4. Offscreen GUI: Elements 3D RWG Ports table + Multi-Port / MIMO on 3D AESA
# ---------------------------------------------------------------------------


def test_gui_3d_surface_ports_table_and_multiport_mimo(monkeypatch) -> None:
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from antfieldbench.ui.main_window import build_main_window

    app = QApplication.instance() or QApplication([])
    win = build_main_window(auto_compute=False)
    try:
        # Load 38-port LEO Ku-Band Hex AESA
        win._load_preset_by_key("leo_ku_hex_aesa_19el", force_auto=False)
        app.processEvents()

        # Elements tab shows 38 integral RWG ports (Active Zin is "—" pre-solve)
        assert win._el_surf_ports_box.isHidden() is False
        assert win.surf_ports_table.rowCount() == 38
        assert win.surf_ports_table.item(0, 0).text() == "#1"
        assert win.surf_ports_table.item(0, 5).text() == "—"
        assert win.surf_ports_table.item(0, 6).text() == "—"

        # Run single-frequency solve -> populates live Active Zin & SWR for all 38 rows!
        if _gpu_available("gpu_metal"):
            win.backend_combo.set_backend("gpu_metal")
        elif _gpu_available("gpu_dense"):
            win.backend_combo.set_backend("gpu_dense")
        else:
            win.backend_combo.set_backend("rwg_surface")
        win._on_solve()
        while win._worker is not None:
            app.processEvents()

        for row in range(38):
            z_txt = win.surf_ports_table.item(row, 5).text()
            swr_txt = win.surf_ports_table.item(row, 6).text()
            assert z_txt != "—" and "j" in z_txt
            assert swr_txt != "—"

        # Run Multi-Port / MIMO on the 38-port 3D surface
        assert win.compute_multiport_ui() is True
        while win._worker is not None:
            app.processEvents()

        assert win.multiport_tab.refusal_lbl.isHidden() is True
        assert win.multiport_tab.s_table.rowCount() == 38
        assert win.multiport_tab.s_table.columnCount() == 38
        assert win.multiport_tab.mimo_table.rowCount() == 38
        assert win.multiport_tab.active_table.rowCount() == 38
        assert "TARC" in win.multiport_tab.tarc_lbl.text()

        # Nominal weights seeded from 3D RWG feeds (pair 0/1 in quadrature ~90° apart)
        w0 = win.multiport_tab.current_weights()
        assert len(w0) == 38
        ang0 = math.degrees(math.atan2(w0[0].imag, w0[0].real))
        ang1 = math.degrees(math.atan2(w0[1].imag, w0[1].real))
        delta = abs(((ang1 - ang0 + 180.0) % 360.0) - 180.0)
        assert delta == pytest.approx(90.0, abs=1.5)

        # Editing weights triggers ZERO solver calls
        calls = {"n": 0}
        b_active = win.backend_combo.current_backend()
        be = get_backend(b_active)
        orig_solve = be.solve

        def _counting(*a, **kw):
            calls["n"] += 1
            return orig_solve(*a, **kw)

        monkeypatch.setattr(be, "solve", _counting)
        win.multiport_tab.apply_uniform_weights()
        win.multiport_tab.apply_source_weights()
        app.processEvents()
        assert calls["n"] == 0

        # Switching EN <-> RU retranslates 3D ports header & columns cleanly
        win.set_lang("ru")
        app.processEvents()
        assert "RWG" in win._el_surf_ports_lbl.text()
        assert "Порт" in win.surf_ports_table.horizontalHeaderItem(0).text()
        assert "38" in win.el_note_lbl.text()
        win.set_lang("en")
        app.processEvents()
        assert "Port" in win.surf_ports_table.horizontalHeaderItem(0).text()
    finally:
        win.close()
