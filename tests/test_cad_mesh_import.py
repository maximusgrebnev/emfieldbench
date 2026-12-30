"""Verification tests for AFB-11 Module A: CAD mesh import (AFB-11)."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest

from emfieldbench.cli import main as cli_main
from emfieldbench.constants import C0
from emfieldbench.formulation.rwg_meshes import build_surface_mesh_from_spec
from emfieldbench.io.cad_mesh import (
    UNIT_TO_METERS,
    CadMeshData,
    decode_mesh_arrays_b64,
    encode_mesh_arrays_b64,
    export_obj,
    export_stl_ascii,
    export_stl_binary,
    find_bridge_feed_edges,
    find_feed_edge_nearest_xyz,
    load_cad_mesh,
    parse_obj,
    parse_stl,
    validate_rwg_mesh,
)
from emfieldbench.io.project import load_project, save_project
from emfieldbench.model.builders import (
    build_imported_mesh_document,
    build_surface,
)
from emfieldbench.model.errors import MeshValidationError
from emfieldbench.model.hashing import document_model_hash
from emfieldbench.solver import get_backend
from emfieldbench.solver.protocol import SolveProblem, SolverOptions

FREQ = 2.45e9
LAM = C0 / FREQ


def _grid_mesh(nx: int, ny: int, dx: float, dy: float):
    """Planar grid mesh (z=0) with consistent diagonal winding."""
    verts = []
    for j in range(ny + 1):
        for i in range(nx + 1):
            verts.append((i * dx, j * dy, 0.0))
    tris = []
    for j in range(ny):
        for i in range(nx):
            a = j * (nx + 1) + i
            b = a + 1
            c = a + nx + 2
            d = a + nx + 1
            tris.append((a, b, c))
            tris.append((a, c, d))
    return np.array(verts, dtype=np.float64), np.array(tris, dtype=np.int64)


def _solve_zin(doc):
    sol = get_backend("rwg_surface").solve(
        SolveProblem(document=doc, freq_hz=float(doc.meta.freq_hz)),
        SolverOptions(),
    )
    return sol.zin


def _import_and_solve(mesh_data, freq: float = FREQ):
    edges, _report = validate_rwg_mesh(
        mesh_data.vertices_m, mesh_data.triangles, freq_hz=freq
    )
    return edges


def _solve_imported(mesh_data, feed_xyzs, freq: float = FREQ):
    edges = _import_and_solve(mesh_data, freq)
    feed_specs = []
    for xyz, volt in feed_xyzs:
        edge_idx, _dist = find_feed_edge_nearest_xyz(
            mesh_data.vertices_m, edges, xyz
        )
        feed_specs.append(
            {
                "edge_idx": int(edge_idx),
                "voltage_v": float(abs(volt)),
                "phase_deg": float(np.degrees(np.angle(volt))),
            }
        )
    doc = build_imported_mesh_document(
        mesh_data, freq_hz=freq, feeds=feed_specs
    )
    return _solve_zin(doc)


def _surface_arrays(doc):
    surf = doc.primary_surface
    if surf.vertices_b64 is not None:
        return decode_mesh_arrays_b64(surf.vertices_b64, surf.triangles_b64)
    return (
        np.asarray(surf.vertices_m, dtype=np.float64),
        np.asarray(surf.triangles, dtype=np.int64),
    )


def _bridge_obj_text() -> str:
    lines = [
        "v 0.0 0.0 0.0",
        "v 0.01 0.0 0.0",
        "v 0.01 0.01 0.0",
        "v 0.0 0.01 0.0",
        "v 0.02 0.0 0.0",
        "v 0.02 0.01 0.0",
        "g arm_a",
        "f 1 2 3",
        "f 1 3 4",
        "g arm_b",
        "f 2 5 6",
        "f 2 6 3",
    ]
    return "\n".join(lines) + "\n"


def test_tamper_refusals_mesh_validation_error():
    # Degenerate zero-area (collinear) triangle.
    with pytest.raises(MeshValidationError):
        validate_rwg_mesh(
            np.array([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.02, 0.0, 0.0]]),
            np.array([[0, 1, 2]]),
            freq_hz=FREQ,
        )
    # Sliver triangle: interior angle ~1.15 deg < 2 deg.
    with pytest.raises(MeshValidationError):
        validate_rwg_mesh(
            np.array([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.005, 0.0001, 0.0]]),
            np.array([[0, 1, 2]]),
            freq_hz=FREQ,
        )
    # Unwelded disconnected triangle soup: shared edge duplicated.
    soup_v = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.01, 0.0, 0.0],
            [0.01, 0.01, 0.0],
            [0.0, 0.01, 0.0],
            [0.01, 0.0, 0.0],
            [0.01, 0.01, 0.0],
            [0.02, 0.0, 0.0],
        ]
    )
    with pytest.raises(MeshValidationError):
        validate_rwg_mesh(soup_v, np.array([[0, 1, 2], [4, 6, 5]]), freq_hz=FREQ)
    # Non-manifold edge shared by 3 triangles.
    nm_v = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.01, 0.0, 0.0],
            [0.005, 0.01, 0.0],
            [0.005, -0.01, 0.0],
            [0.005, 0.0, 0.01],
        ]
    )
    with pytest.raises(MeshValidationError):
        validate_rwg_mesh(
            nm_v, np.array([[0, 1, 2], [1, 0, 3], [0, 1, 4]]), freq_hz=FREQ
        )
    # Quad face in .obj.
    with pytest.raises(MeshValidationError):
        parse_obj(
            "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1 2 3 4\n", unit="m"
        )
    # NaN / Inf vertex coordinates.
    with pytest.raises(MeshValidationError):
        parse_obj("v nan 0 0\nv 1 0 0\nv 1 1 0\nf 1 2 3\n", unit="m")
    with pytest.raises(MeshValidationError):
        parse_obj("v inf 0 0\nv 1 0 0\nv 1 1 0\nf 1 2 3\n", unit="m")
    with pytest.raises(MeshValidationError):
        validate_rwg_mesh(
            np.array([[np.nan, 0.0, 0.0], [0.01, 0.0, 0.0], [0.01, 0.01, 0.0]]),
            np.array([[0, 1, 2]]),
            freq_hz=FREQ,
        )
    # Micro-edge < lambda/2000.
    v, t = _grid_mesh(2, 2, 1e-5, 0.01)
    with pytest.raises(MeshValidationError):
        validate_rwg_mesh(v, t, freq_hz=FREQ)
    # Coarse edge > lambda/2.
    v, t = _grid_mesh(2, 2, 0.07, 0.01)
    with pytest.raises(MeshValidationError):
        validate_rwg_mesh(v, t, freq_hz=FREQ)
    # Coarse-mesh warning (not error): lam/6 < max_edge < lam/2.
    v, t = _grid_mesh(2, 2, 0.03, 0.01)
    _edges, report = validate_rwg_mesh(v, t, freq_hz=FREQ)
    assert LAM / 6.0 < report.max_edge_m < LAM / 2.0
    assert report.warnings
    # Unsupported unit.
    with pytest.raises(MeshValidationError):
        parse_stl(b"solid x\nendsolid x\n", unit="ft")
    with pytest.raises(MeshValidationError):
        parse_obj("v 0 0 0\nv 1 0 0\nv 1 1 0\nf 1 2 3\n", unit="ft")
    # Feed point far away (> max edge length).
    v, t = _grid_mesh(2, 2, 0.01, 0.01)
    edges, _rep = validate_rwg_mesh(v, t, freq_hz=FREQ)
    with pytest.raises(MeshValidationError):
        find_feed_edge_nearest_xyz(v, edges, (10.0, 10.0, 10.0))


def test_roundtrip_stl_obj_fp64_solver_parity():
    doc_ref = build_surface(
        FREQ,
        kind="strip_dipole",
        params={"length_m": 0.056, "width_m": 0.008, "n_along": 6, "n_across": 2},
    )
    verts, tris, edges, feeds, _meta = build_surface_mesh_from_spec(
        doc_ref.primary_surface, doc_ref.meta.freq_hz
    )
    feed_xyzs = [
        (0.5 * (verts[edges[ei].u] + verts[edges[ei].v]), volt)
        for ei, volt in feeds
    ]
    z_ref = _solve_zin(doc_ref)

    def _check(mesh_data, tol):
        z_imp = _solve_imported(mesh_data, feed_xyzs)
        assert abs(z_imp - z_ref) / abs(z_ref) < tol

    # ASCII STL, m and mm.
    _check(
        parse_stl(export_stl_ascii(verts, tris, unit="m").encode(), unit="m"),
        1e-12,
    )
    _check(
        parse_stl(export_stl_ascii(verts, tris, unit="mm").encode(), unit="mm"),
        1e-12,
    )
    # Binary STL (float32 vertices), m and mm.
    _check(parse_stl(export_stl_binary(verts, tris, unit="m"), unit="m"), 1e-4)
    _check(parse_stl(export_stl_binary(verts, tris, unit="mm"), unit="mm"), 1e-4)
    # OBJ, m and mm.
    _check(parse_obj(export_obj(verts, tris, unit="m"), unit="m"), 1e-12)
    _check(parse_obj(export_obj(verts, tris, unit="mm"), unit="mm"), 1e-12)
    # load_cad_mesh dispatch on a written file.
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "dipole.stl"
        p.write_text(export_stl_ascii(verts, tris, unit="m"), encoding="utf-8")
        _check(load_cad_mesh(p, unit="m"), 1e-12)


def test_obj_two_group_bridge_feed_detection():
    mesh = parse_obj(_bridge_obj_text(), unit="m")
    edges, _rep = validate_rwg_mesh(mesh.vertices_m, mesh.triangles, freq_hz=FREQ)
    expected = [
        i
        for i, e in enumerate(edges)
        if {e.t_plus, e.t_minus} == {0, 3}
    ]
    assert expected, "bridge edge between tri 0 and tri 3 not found"
    assert find_bridge_feed_edges(
        mesh.triangles, edges, mesh.groups, "arm_a", "arm_b"
    ) == expected
    with pytest.raises(MeshValidationError):
        find_bridge_feed_edges(mesh.triangles, edges, mesh.groups, "arm_a", "nope")
    # Disconnected groups: two disjoint quads.
    text = (
        "v 0 0 0\nv 0.01 0 0\nv 0.01 0.01 0\nv 0 0.01 0\n"
        "v 0.1 0 0\nv 0.11 0 0\nv 0.11 0.01 0\nv 0.1 0.01 0\n"
        "g arm_a\nf 1 2 3\nf 1 3 4\n"
        "g arm_b\nf 5 6 7\nf 5 7 8\n"
    )
    disc = parse_obj(text, unit="m")
    d_edges, _ = validate_rwg_mesh(disc.vertices_m, disc.triangles, freq_hz=FREQ)
    with pytest.raises(MeshValidationError):
        find_bridge_feed_edges(disc.triangles, d_edges, disc.groups, "arm_a", "arm_b")


def test_b64_compression_and_hash_determinism(tmp_path):
    verts, tris = _grid_mesh(4, 4, 0.01, 0.01)
    vb64, tb64 = encode_mesh_arrays_b64(verts, tris)
    dv, dt = decode_mesh_arrays_b64(vb64, tb64)
    assert np.array_equal(dv, verts)
    assert np.array_equal(dt, tris)

    edges, _rep = validate_rwg_mesh(verts, tris, freq_hz=FREQ)
    mesh = CadMeshData(
        vertices_m=verts,
        triangles=tris,
        source_format="stl",
        unit_scale_m=1.0,
    )
    feeds = [{"edge_idx": 0}]  # first RWG edge
    doc_plain = build_imported_mesh_document(
        mesh, freq_hz=FREQ, feeds=feeds, compress_threshold_tris=100000
    )
    doc_b64 = build_imported_mesh_document(
        mesh, freq_hz=FREQ, feeds=feeds, compress_threshold_tris=1
    )
    assert doc_plain.primary_surface.vertices_m is not None
    assert doc_b64.primary_surface.vertices_b64 is not None

    p_plain = tmp_path / "plain.emfb.json"
    p_b64 = tmp_path / "b64.emfb.json"
    save_project(doc_plain, p_plain)
    save_project(doc_b64, p_b64)
    loaded_plain = load_project(p_plain)
    loaded_b64 = load_project(p_b64)
    pv, pt = _surface_arrays(loaded_plain)
    bv, bt = _surface_arrays(loaded_b64)
    assert np.array_equal(pv, bv)
    assert np.array_equal(pt, bt)
    # Hash determinism: save/load round-trip preserves each doc's hash.
    assert document_model_hash(loaded_plain) == document_model_hash(doc_plain)
    assert document_model_hash(loaded_b64) == document_model_hash(doc_b64)
    assert document_model_hash(loaded_plain) == document_model_hash(load_project(p_plain))


def test_cli_import_mesh_and_build_aesa_custom(tmp_path, capsys):
    doc_ref = build_surface(
        FREQ,
        kind="strip_dipole",
        params={"length_m": 0.056, "width_m": 0.008, "n_along": 6, "n_across": 2},
    )
    verts, tris, edges, feeds, _meta = build_surface_mesh_from_spec(
        doc_ref.primary_surface, doc_ref.meta.freq_hz
    )
    feed_edge = edges[feeds[0][0]]
    mid = 0.5 * (verts[feed_edge.u] + verts[feed_edge.v])

    stl_path = tmp_path / "dipole.stl"
    stl_path.write_text(
        export_stl_ascii(verts, tris, unit="mm"), encoding="utf-8"
    )
    out_json = tmp_path / "imported.emfb.json"
    rc = cli_main(
        [
            "import-mesh",
            str(stl_path),
            str(out_json),
            "--unit",
            "mm",
            "--freq",
            "2.45e9",
            "--feed-xyz",
            *[f"{c:.17g}" for c in mid],
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["n_triangles"] == len(tris)
    assert load_project(out_json).primary_surface.template == "imported_mesh"

    obj_path = tmp_path / "bridge.obj"
    obj_path.write_text(_bridge_obj_text(), encoding="utf-8")
    out2 = tmp_path / "bridge.emfb.json"
    rc = cli_main(
        [
            "import-mesh",
            str(obj_path),
            str(out2),
            "--unit",
            "m",
            "--freq",
            "2.45e9",
            "--bridge-groups",
            "arm_a",
            "arm_b",
        ]
    )
    assert rc == 0
    assert load_project(out2).primary_surface.template == "imported_mesh"

    out3 = tmp_path / "nofeed.emfb.json"
    rc = cli_main(
        ["import-mesh", str(stl_path), str(out3), "--freq", "2.45e9"]
    )
    assert rc == 2

    aesa_out = tmp_path / "aesa.emfb.json"
    rc = cli_main(
        [
            "build",
            "aesa-custom",
            str(aesa_out),
            "--freq",
            "14.25e9",
            "--lattice",
            "hex",
            "--rings",
            "2",
            "--pitch-mm",
            "12.5",
            "--taper",
            "taylor",
            "--sll",
            "-28",
            "--nbar",
            "4",
            "--scan-theta",
            "20",
            "--scan-phi",
            "45",
            "--pol",
            "rhcp",
            "--subdiv",
            "1",
        ]
    )
    assert rc == 0
    assert load_project(aesa_out) is not None

    aesa_mp = tmp_path / "aesa_mp.emfb.json"
    rc = cli_main(
        [
            "build",
            "aesa-custom",
            str(aesa_mp),
            "--freq",
            "14.25e9",
            "--lattice",
            "rect",
            "--rings",
            "1",
            "--port-mode",
            "multiport_per_element",
            "--subdiv",
            "1",
        ]
    )
    assert rc == 0
    assert load_project(aesa_mp) is not None


def test_cad_mesh_headless_purity():
    path = Path(__file__).resolve().parents[1] / "src" / "emfieldbench" / "io" / "cad_mesh.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    banned = {"PySide6", "pyvista", "vtk", "matplotlib", "emfieldbench.ui"}
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
            imported.add(node.module)
    assert not (imported & banned), imported & banned
    assert "emfieldbench.ui" not in imported
    assert UNIT_TO_METERS["mm"] == 1e-3


def test_gui_cad_import_dialog_and_mainwindow_adoption(tmp_path):
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from emfieldbench.formulation.rwg_meshes import build_surface_mesh_from_spec
    from emfieldbench.model.builders import build_surface
    from emfieldbench.ui.cad_import_dialog import CadMeshImportDialog
    from emfieldbench.ui.main_window import build_main_window
    from emfieldbench.ui.theme import get_palette

    app = QApplication.instance() or QApplication([])
    doc_ref = build_surface(
        FREQ,
        kind="strip_dipole",
        params={"length_m": 0.056, "width_m": 0.008, "n_along": 6, "n_across": 2},
    )
    verts, tris, _edges, _feeds, _meta = build_surface_mesh_from_spec(
        doc_ref.primary_surface, doc_ref.meta.freq_hz
    )
    stl_path = tmp_path / "dipole_mm.stl"
    stl_path.write_text(export_stl_ascii(verts, tris, unit="mm"), encoding="utf-8")
    bridge_path = tmp_path / "bridge.obj"
    bridge_path.write_text(_bridge_obj_text(), encoding="utf-8")

    dlg = CadMeshImportDialog(
        default_freq_hz=2.45e9, initial_path=stl_path, lang="en"
    )
    dlg2 = None
    win = None
    try:
        assert dlg.report is not None
        assert dlg.resolved_feeds
        assert dlg.btn_import.isEnabled() is True
        dlg.set_lang("ru")
        dlg.set_palette(get_palette("sodium_amber"))
        dlg.show()
        app.processEvents()
        from emfieldbench.ui.surface_viewport import SurfaceEditorViewport

        assert isinstance(dlg.preview, SurfaceEditorViewport)
        assert dlg.preview.topology is not None
        assert dlg.preview.view_mode == "3d"
        for mode in ("hybrid", "xy", "all3", "3d"):
            dlg.preview.set_view_mode(mode)
            app.processEvents()
        assert dlg.preview.grab().width() > 0
        # Verify right-pane controls fit inside dialog with zero horizontal clipping
        assert dlg.btn_browse.mapTo(dlg, dlg.btn_browse.rect().bottomRight()).x() <= dlg.width()
        assert (
            dlg.btn_center_xyz.mapTo(dlg, dlg.btn_center_xyz.rect().bottomRight()).x()
            <= dlg.width()
        )
        assert dlg.lbl_feed_status.width() >= 100
        doc = dlg.build_document()
        assert doc.primary_surface.template == "imported_mesh"
        assert "import-mesh" in " ".join(dlg.result_cli_args)

        dlg2 = CadMeshImportDialog(
            default_freq_hz=2.45e9, initial_path=bridge_path, lang="en"
        )
        dlg2.cb_unit.setCurrentIndex(dlg2.cb_unit.findData("m"))
        dlg2.cb_feed_mode.setCurrentIndex(1)
        app.processEvents()
        assert dlg2.resolved_feeds
        assert dlg2.btn_import.isEnabled() is True

        win = build_main_window(auto_compute=False)
        win.import_cad_mesh_document(doc, cli_args=dlg.result_cli_args)
        app.processEvents()
        assert win._is_surface_doc() is True
        assert win.doc.primary_surface.template == "imported_mesh"
        assert win.surface_defaults_btn.isVisible() is False
        assert win.reset_surface_defaults() is False
        assert win._imp_value_labels["_imp_fmt"].text() == "STL"
        assert "m_import_cad_mesh" in win._menu_actions
    finally:
        if win is not None:
            win.close()
        if dlg2 is not None:
            dlg2.close()
        dlg.close()


def test_gui_custom_aesa_inspector_and_multiport_export(tmp_path):
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from emfieldbench.model.builders import build_custom_aesa
    from emfieldbench.ui.main_window import build_main_window

    app = QApplication.instance() or QApplication([])
    win = build_main_window(auto_compute=False)
    try:
        doc = build_custom_aesa(
            14.25e9,
            lattice="hex",
            rings=4,
            pitch_m=0.0125,
            taper_type="taylor",
            taylor_sll_db=-28.0,
            scan_theta_deg=35.0,
            mesh_subdiv=1,
        )
        win._adopt(doc, None, cli=None, reset_backend=True)
        app.processEvents()
        assert win._surface_param_spins["n_rings"].maximum() == 12.0
        assert win._surface_param_spins["n_rings"].value() == 4.0
        for key in ("lattice_mode", "element_mode", "taper_mode", "port_mode"):
            assert key in win._surface_param_combos
        assert not win.aesa_bar.isHidden()
        assert "61" in win.aesa_footprint_lbl.text()
        assert win.set_surface_param("pitch_m", 0.025) is True
        app.processEvents()
        assert "⚠" in win.aesa_footprint_lbl.text()
        assert win.export_aesa_to_multiport() is True
        assert int(round(win.doc.primary_surface.params["port_mode"])) == 1
        assert win.tabs_out.currentWidget() is win.multiport_tab
        win.set_lang("ru")
        app.processEvents()
        assert win.aesa_footprint_lbl.text()
    finally:
        win.close()


def test_ai_mcp_imported_mesh_workflow_and_surface_editor(tmp_path):
    import json
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from emfieldbench.ai.permissions import classify_tool_permissions
    from emfieldbench.ai.tools import dispatch_tool

    repo_root = Path(__file__).resolve().parents[1]
    stl_sample = repo_root / "examples" / "cad_meshes" / "bowtie_2450mhz_mm.stl"
    obj_sample = repo_root / "examples" / "cad_meshes" / "biconical_3d_3000mhz_mm.obj"
    assert stl_sample.is_file() and obj_sample.is_file()

    # 1. Permission classification for em_import_cad_mesh checks external mesh_path + out_path
    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    out_stl_proj = ws_dir / "bowtie.emfb.json"
    checks = classify_tool_permissions(
        "em_import_cad_mesh",
        {"mesh_path": str(stl_sample), "out_path": str(out_stl_proj)},
        artifacts_dir=str(ws_dir),
    )
    assert any(c["scope"] == "external_files" and c["action"] == "read" for c in checks)
    assert any(c["scope"] == "workspace_write" and c["action"] == "write" for c in checks)

    # 2. Import STL via em_import_cad_mesh with auto-frequency + auto-centroid feed
    imp_stl = dispatch_tool(
        "em_import_cad_mesh",
        {"mesh_path": str(stl_sample), "out_path": str(out_stl_proj), "unit": "mm"},
    )
    assert imp_stl["ok"] is True, imp_stl
    assert abs(imp_stl["freq_hz"] - 2.45e9) < 1e3
    assert imp_stl["n_triangles"] == 58
    assert imp_stl["n_rwg_edges"] == 71
    assert len(imp_stl["feeds"]) == 1

    # 3. Import two-group OBJ with auto Two-Group Bridge detection
    out_obj_proj = ws_dir / "biconical.emfb.json"
    imp_obj = dispatch_tool(
        "em_import_cad_mesh",
        {"mesh_path": str(obj_sample), "out_path": str(out_obj_proj), "unit": "mm"},
    )
    assert imp_obj["ok"] is True, imp_obj
    assert abs(imp_obj["freq_hz"] - 3.0e9) < 1e3
    assert len(imp_obj["feeds"]) == 12
    assert imp_obj["feed_method"].startswith("auto_bridge(")

    # 4. em_inspect_project must omit raw vertex/triangle blobs and return compact mesh_summary
    insp = dispatch_tool("em_inspect_project", {"project_path": str(out_obj_proj)})
    assert insp["ok"] is True
    surf_d = insp["document"]["antennas"][0]["surface"]
    for raw_k in ("vertices_m", "triangles", "vertices_b64", "triangles_b64"):
        assert raw_k not in surf_d
    assert surf_d["mesh_summary"]["raw_mesh_omitted"] is True
    assert surf_d["mesh_summary"]["n_triangles"] == 240
    assert surf_d["mesh_summary"]["n_rwg_edges"] == 348
    assert len(json.dumps(insp)) < 4000

    # 5. em_update_geometry preserves raw arrays even when redacted surface fields are echoed back
    upd = dispatch_tool(
        "em_update_geometry",
        {
            "project_path": str(out_stl_proj),
            "surface": {
                "template": "imported_mesh",
                "offset_m": [0.0, 0.0, 0.02],
                "mesh_summary": {"raw_mesh_omitted": True},
            },
        },
    )
    assert upd["ok"] is True, upd
    doc_after_upd = load_project(out_stl_proj)
    assert doc_after_upd.primary_surface.offset_m == (0.0, 0.0, 0.02)
    v_before, _t_before = _surface_arrays(doc_after_upd)

    # 6. em_edit_antenna('scale') physically scales imported_mesh vertices (factor & target_freq_hz)
    scaled_proj = ws_dir / "bowtie_scaled.emfb.json"
    sc = dispatch_tool(
        "em_edit_antenna",
        {
            "project_path": str(out_stl_proj),
            "action": "scale",
            "params": {"target_freq_hz": 1.225e9},
            "out_path": str(scaled_proj),
        },
    )
    assert sc["ok"] is True, sc
    doc_scaled = load_project(scaled_proj)
    v_after, _t_after = _surface_arrays(doc_scaled)
    assert np.allclose(v_after, v_before * 2.0, rtol=1e-12, atol=1e-12)
    assert abs(doc_scaled.meta.freq_hz - 1.225e9) < 1e-3

    # 6b. Anisotropic 3-axis scaling (sx/sy/sz and scale_x/scale_y/scale_z) on imported_mesh
    aniso_proj = ws_dir / "bowtie_aniso.emfb.json"
    sc_aniso = dispatch_tool(
        "em_edit_antenna",
        {
            "project_path": str(out_stl_proj),
            "action": "scale",
            "params": {"sx": 1.1, "sy": 0.643, "sz": 1.0},
            "out_path": str(aniso_proj),
        },
    )
    assert sc_aniso["ok"] is True, sc_aniso
    v_aniso, _t_aniso = _surface_arrays(load_project(aniso_proj))
    assert np.allclose(
        v_aniso, v_before * np.array([[1.1, 0.643, 1.0]]), rtol=1e-12, atol=1e-12
    )

    # 6c. Dual wire/surface template name disambiguation: corner_reflector
    cr_surf_proj = ws_dir / "cr_surface.emfb.json"
    cr_surf = dispatch_tool(
        "em_build_template",
        {
            "template": "corner_reflector",
            "out_path": str(cr_surf_proj),
            "freq_hz": 2.45e9,
            "options": {
                "dipole_len_m": 0.0612,
                "spacing_m": 0.03,
                "wall_len_m": 0.08,
                "wall_h_m": 0.08,
                "angle_deg": 90.0,
                "n_wall_r": 6,
                "n_wall_z": 6,
            },
        },
    )
    assert cr_surf["ok"] is True, cr_surf
    assert load_project(cr_surf_proj).primary_surface is not None
    cr_wire_proj = ws_dir / "cr_wire.emfb.json"
    cr_wire = dispatch_tool(
        "em_build_template",
        {
            "template": "corner_reflector",
            "out_path": str(cr_wire_proj),
            "freq_hz": 435e6,
            "options": {"wing_angle_deg": 90.0, "n_wires_per_wing": 5},
        },
    )
    assert cr_wire["ok"] is True, cr_wire
    assert load_project(cr_wire_proj).primary_surface is None

    # 6d. set_ground('pec' -> 'perfect') + em_solve(include_farfield=True) over PEC ground
    g_cat = dispatch_tool("em_list_catalog", {"kind": "grounds"})
    assert g_cat["ok"] is True and "perfect" in g_cat["valid_ground_modes"]
    pec_proj = ws_dir / "bowtie_pec_gnd.emfb.json"
    pec_ed = dispatch_tool(
        "em_edit_antenna",
        {
            "project_path": str(aniso_proj),
            "action": "set_ground",
            "params": {"mode": "pec", "altitude_m": 0.0306},
            "out_path": str(pec_proj),
        },
    )
    assert pec_ed["ok"] is True, pec_ed
    pec_sol = dispatch_tool(
        "em_solve", {"project_path": str(pec_proj), "include_farfield": True}
    )
    assert pec_sol["ok"] is True, pec_sol
    assert pec_sol["max_gain_dbi"] is not None and pec_sol["max_gain_dbi"] > 5.0
    assert pec_sol["fb_db"] is None  # honestly undefined over infinite PEC ground
    assert pec_sol["power_balance_rel"] < 0.02
    bad_g = dispatch_tool(
        "em_edit_antenna",
        {
            "project_path": str(aniso_proj),
            "action": "set_ground",
            "params": {"mode": "finite", "ground_l_m": 0.12},
        },
    )
    assert bad_g["ok"] is False and "perfect" in bad_g["error"]

    # 6e. em_check_limits must evaluate full rule frequency bands (not just 1 center point!)
    band_proj = ws_dir / "bowtie_band_limit.emfb.json"
    dispatch_tool(
        "em_edit_antenna",
        {
            "project_path": str(out_stl_proj),
            "action": "scale",
            "params": {"scale_x": 0.85, "scale_y": 0.60, "scale_z": 1.0},
            "out_path": str(band_proj),
        },
    )
    dispatch_tool(
        "em_set_limits",
        {
            "project_path": str(band_proj),
            "rules": [
                {
                    "id": "gain_band",
                    "metric": "gain_dbi",
                    "op": ">=",
                    "threshold": 1.0,
                    "f_min_hz": 2.40e9,
                    "f_max_hz": 2.50e9,
                },
                {
                    "id": "x_band",
                    "metric": "x_ohm",
                    "op": "<=",
                    "threshold": 10.0,
                    "f_min_hz": 2.40e9,
                    "f_max_hz": 2.50e9,
                },
            ],
        },
    )
    cl_band = dispatch_tool("em_check_limits", {"project_path": str(band_proj), "freq_hz": 2.45e9})
    assert cl_band["ok"] is True
    assert cl_band["n_freq_points"] >= 5
    by_id = {r["id"]: r for r in cl_band["rules"]}
    assert by_id["gain_band"]["passed"] is True
    assert by_id["gain_band"]["margin"] is not None and by_id["gain_band"]["margin"] > 0.5
    # Passes at 2.45 GHz (+4.1 Ω) but violates at 2.50 GHz (+10.3 Ω) — must FAIL honestly!
    assert cl_band["passed"] is False
    assert by_id["x_band"]["passed"] is False
    assert by_id["x_band"]["worst_freq_hz"] >= 2.49e9

    # 7. em_edit_antenna('update_surface_params') refuses bogus parametric keys cleanly
    bad_up = dispatch_tool(
        "em_edit_antenna",
        {
            "project_path": str(out_stl_proj),
            "action": "update_surface_params",
            "params": {"patch_l_m": 0.04},
        },
    )
    assert bad_up["ok"] is False
    assert "fixed external CAD" in bad_up["error"]

    # 8. em_solve works directly on the imported CAD project
    sol = dispatch_tool("em_solve", {"project_path": str(out_stl_proj), "include_farfield": True})
    assert sol["ok"] is True, sol
    assert sol["mesh"]["surface_template"] == "imported_mesh"
    assert sol["swr"] > 1.0 and sol["max_gain_dbi"] is not None

    # 9. GUI: Copilot context summary, attachment formatting, and Surface Editor on imported_mesh
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from emfieldbench.ui.copilot_panel import _format_attachments_for_prompt
    from emfieldbench.ui.main_window import build_main_window

    att_txt = _format_attachments_for_prompt(
        [
            {"kind": "file", "path": str(stl_sample), "label": stl_sample.name},
            {"kind": "file", "path": str(out_stl_proj), "label": out_stl_proj.name},
        ]
    )
    assert "em_import_cad_mesh" in att_txt
    assert "em_inspect_project" in att_txt
    assert "vertices_m" not in att_txt

    app = QApplication.instance() or QApplication([])
    win = build_main_window(auto_compute=False)
    dlg = None
    try:
        win.import_cad_mesh_document(load_project(out_stl_proj))
        app.processEvents()
        ctx = win._build_copilot_context_summary()
        assert "3D CAD STL" in ctx and "58 tri" in ctx
        dlg = win.edit_selected_wire()
        assert dlg is not None
        assert dlg.tpl_combo.isEnabled() is False
        assert dlg.defaults_btn.isVisible() is False
        dlg.scale_val_spin.setValue(120.0)
        assert dlg.apply_scale() is True
        assert dlg.apply_surface() is True
        v_ed, _t_ed = _surface_arrays(win.doc)
        assert np.allclose(v_ed, v_before * 1.2, rtol=1e-9, atol=1e-9)
        assert dlg.editor_undo() is True
        assert dlg.apply_surface() is True
        v_un, _t_un = _surface_arrays(win.doc)
        assert np.allclose(v_un, v_before, rtol=1e-9, atol=1e-9)
    finally:
        if dlg is not None:
            dlg.close()
        win.close()


def test_advanced_cad_mesh_examples_and_design_for_yield(tmp_path):
    """Every advanced CAD OBJ example must validate cleanly with 0 warnings,
    auto-detect exact multi-port Two-Group Bridge feeds, and solve via RWG MoM;
    the real-ground Design-for-Yield project must solve and run em_tolerance."""
    from emfieldbench.ai.tools import dispatch_tool

    repo_root = Path(__file__).resolve().parents[1]
    cad_dir = repo_root / "examples" / "cad_meshes"

    expected_examples = [
        ("sotm_phased_array_2x2_10000mhz_mm.obj", 10.0e9, 8),
        ("hex_patch_aesa_7el_10000mhz_mm.obj", 10.0e9, 14),
        ("vivaldi_eggcrate_2x2_5800mhz_mm.obj", 5.8e9, 12),
        ("patch_seq_rot_array_2x2_5800mhz_mm.obj", 5.8e9, 4),
        ("stacked_patch_array_2x2_5800mhz_mm.obj", 5.8e9, 4),
        ("gnss_choke_patch_1575mhz_mm.obj", 1575.42e6, 1),
        ("patch_truncated_cp_2450mhz_mm.obj", 2450.0e6, 1),
    ]

    for fname, freq_hz, expected_ports in expected_examples:
        mesh_path = cad_dir / fname
        assert mesh_path.is_file(), f"Missing CAD example: {mesh_path}"
        mesh = load_cad_mesh(mesh_path, unit="mm")
        edges, report = validate_rwg_mesh(
            mesh.vertices_m, mesh.triangles, freq_hz=freq_hz
        )
        assert not report.warnings, f"{fname} had warnings: {report.warnings}"
        groups = sorted((mesh.groups or {}).keys())
        assert len(groups) == 2, f"{fname} expected 2 OBJ groups, got {groups}"
        bridge_edges = find_bridge_feed_edges(
            mesh.triangles, edges, mesh.groups, groups[0], groups[1]
        )
        assert len(bridge_edges) == expected_ports, (
            f"{fname}: expected {expected_ports} bridge ports, got {len(bridge_edges)}"
        )

    # Full import + solve + em_align + em_s_params smoke on representative arrays
    sotm_proj = tmp_path / "sotm.emfb.json"
    imp_sotm = dispatch_tool(
        "em_import_cad_mesh",
        {
            "mesh_path": str(cad_dir / "sotm_phased_array_2x2_10000mhz_mm.obj"),
            "out_path": str(sotm_proj),
            "freq_hz": 10.0e9,
            "unit": "mm",
        },
    )
    assert imp_sotm["ok"] is True and len(imp_sotm["feeds"]) == 8
    sp = dispatch_tool("em_s_params", {"project_path": str(sotm_proj), "freq_hz": 10.0e9})
    assert sp["ok"] is True and sp["n_ports"] == 8

    # Single-port RHCP truncated patch must show AR < 1 dB out of the box
    cp_proj = tmp_path / "cp_patch.emfb.json"
    imp_cp = dispatch_tool(
        "em_import_cad_mesh",
        {
            "mesh_path": str(cad_dir / "patch_truncated_cp_2450mhz_mm.obj"),
            "out_path": str(cp_proj),
            "freq_hz": 2450.0e6,
            "unit": "mm",
        },
    )
    assert imp_cp["ok"] is True and len(imp_cp["feeds"]) == 1
    sol_cp = dispatch_tool("em_solve", {"project_path": str(cp_proj), "include_farfield": True})
    assert sol_cp["ok"] is True
    assert sol_cp["polarization"]["sense"] == "RHCP"
    assert sol_cp["polarization"]["ar_db"] < 1.0

    # Design-for-Yield real-ground project solves and runs Monte Carlo em_tolerance
    yield_proj = (
        repo_root
        / "examples"
        / "design_for_yield"
        / "yagi_3el_435mhz_realgnd_yield.emfb.json"
    )
    assert yield_proj.is_file()
    sol_y = dispatch_tool("em_solve", {"project_path": str(yield_proj), "include_farfield": True})
    assert sol_y["ok"] is True and sol_y["max_gain_dbi"] > 10.0
    tol_y = dispatch_tool(
        "em_tolerance",
        {
            "project_path": str(yield_proj),
            "specs": [
                "wire_length:1:0.004:normal",
                "wire_length:2:0.004:normal",
                "wire_length:3:0.004:normal",
            ],
            "trials": 10,
            "seed": 42,
        },
    )
    assert tol_y["ok"] is True and tol_y["n_ok"] == 10

