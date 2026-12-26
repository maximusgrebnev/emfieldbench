"""FP64 parity, determinism, and fallback tests for AFB-12 Rust native kernels."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from antfieldbench.constants import EPS0
from antfieldbench.core.native_rust import (
    is_native_rust_available,
    is_native_rust_enabled,
    native_rust_status,
    rust_sommerfeld_assemble_q,
    set_native_rust_enabled,
)
from antfieldbench.core.parallel import get_cpu_threads, set_cpu_threads
from antfieldbench.discretization.segment import discretize_document
from antfieldbench.fields.farfield import compute_far_field, compute_surface_far_field
from antfieldbench.formulation.ground import eps_tilde
from antfieldbench.formulation.radiation import (
    radiation_power,
    radiation_power_real_ground,
)
from antfieldbench.formulation.rwg import assemble_rwg_impedance, build_rwg_basis
from antfieldbench.formulation.rwg_meshes import build_surface_mesh_from_spec
from antfieldbench.formulation.sommerfeld import (
    SommerfeldGrid,
    assemble_sommerfeld_remainder,
    assemble_sommerfeld_remainder_galerkin,
    assemble_sommerfeld_remainder_pws,
)
from antfieldbench.model.document import GroundSpec
from antfieldbench.presets import find_preset, preset_document
from antfieldbench.solver import get_backend
from antfieldbench.solver.hmat import RwgHierarchicalOperator
from antfieldbench.solver.protocol import SolveProblem, SolverOptions

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _restore_native_rust_and_threads():
    prev_th = get_cpu_threads()
    try:
        yield
    finally:
        set_native_rust_enabled(None)
        set_cpu_threads(prev_th)


def test_native_rust_status_and_toggle() -> None:
    """Status dict reports clean fields and runtime toggle works cleanly."""
    set_native_rust_enabled(False)
    assert is_native_rust_enabled() is False
    st_off = native_rust_status()
    assert st_off["enabled"] is False
    assert st_off["available"] is False

    set_native_rust_enabled(None)
    st_on = native_rust_status()
    assert isinstance(st_on["enabled"], bool)
    assert isinstance(st_on["available"], bool)
    if st_on["available"]:
        assert st_on["abi_version"] == 2
        assert st_on["library_path"] is not None
        assert st_on["error"] is None


@pytest.mark.parametrize(
    "preset_key",
    [
        "dipole_20m",
        "yagi_5el_20m",
        "four_square_20m",
        "reflectarray_5x5",
    ],
)
def test_native_rust_pws_wire_fp64_parity(preset_key: str) -> None:
    """Rust PWS wire assembly matches pure-Python NumPy to < 1e-12 across wire topologies."""
    if not is_native_rust_available():
        pytest.skip("antfieldbench_native shared library not built")

    doc = preset_document(find_preset(preset_key))
    be = get_backend("galerkin_pws")
    prob = SolveProblem(document=doc, freq_hz=doc.meta.freq_hz)

    set_native_rust_enabled(False)
    s_py = be.solve(prob, SolverOptions())

    set_native_rust_enabled(True)
    s_rs = be.solve(prob, SolverOptions())

    rel_z = abs(s_rs.zin - s_py.zin) / max(abs(s_py.zin), 1e-12)
    rel_i = float(
        np.linalg.norm(s_rs.currents - s_py.currents)
        / max(np.linalg.norm(s_py.currents), 1e-12)
    )
    assert rel_z < 1e-12, f"{preset_key}: rel_z={rel_z}"
    assert rel_i < 1e-12, f"{preset_key}: rel_i={rel_i}"


@pytest.mark.parametrize(
    ("preset_key", "ground_mode", "sigma"),
    [
        ("surface_patch_2450", None, None),
        ("surface_patch_2450", "perfect", None),
        ("surface_patch_2450", None, 5.8e7),
        ("leo_ku_hex_aesa_19el", None, None),
    ],
)
def test_native_rust_rwg_surface_fp64_parity(
    preset_key: str, ground_mode: str | None, sigma: float | None
) -> None:
    """Rust 3D RWG assembly matches pure-Python to < 1e-12 (free, PEC image, sheet loss)."""
    if not is_native_rust_available():
        pytest.skip("antfieldbench_native shared library not built")

    doc = preset_document(find_preset(preset_key))
    if ground_mode is not None:
        ant = doc.antennas[0]
        assert ant.surface is not None
        elevated = replace(ant.surface, offset_m=(0.0, 0.0, 0.05))
        doc = replace(
            doc,
            ground=GroundSpec(mode=ground_mode),
            antennas=[replace(ant, surface=elevated)],
        )
    if sigma is not None:
        doc = replace(
            doc,
            setup=replace(doc.setup, wire_conductivity_s_per_m=sigma),
        )

    be = get_backend("rwg_surface")
    prob = SolveProblem(document=doc, freq_hz=doc.meta.freq_hz)

    set_native_rust_enabled(False)
    s_py = be.solve(prob, SolverOptions())

    set_native_rust_enabled(True)
    s_rs = be.solve(prob, SolverOptions())

    rel_z = abs(s_rs.zin - s_py.zin) / max(abs(s_py.zin), 1e-12)
    rel_i = float(
        np.linalg.norm(s_rs.currents - s_py.currents)
        / max(np.linalg.norm(s_py.currents), 1e-12)
    )
    assert rel_z < 1e-12, f"{preset_key} ({ground_mode}, {sigma}): rel_z={rel_z}"
    assert rel_i < 1e-12, f"{preset_key} ({ground_mode}, {sigma}): rel_i={rel_i}"


def test_native_rust_thread_determinism_and_farfield_parity() -> None:
    """1-thread vs multi-thread Rust is deterministic, and 3D far-field matches Python."""
    if not is_native_rust_available():
        pytest.skip("antfieldbench_native shared library not built")

    # 1. RWG 1T vs Auto threads determinism
    doc_s = preset_document(find_preset("surface_patch_2450"))
    be_s = get_backend("rwg_surface")
    prob_s = SolveProblem(document=doc_s, freq_hz=doc_s.meta.freq_hz)

    set_native_rust_enabled(True)
    set_cpu_threads(1)
    s_1t = be_s.solve(prob_s, SolverOptions())
    set_cpu_threads(0)
    s_nt = be_s.solve(prob_s, SolverOptions())
    assert abs(s_1t.zin - s_nt.zin) / max(abs(s_1t.zin), 1e-12) < 1e-14
    assert np.allclose(s_1t.currents, s_nt.currents, rtol=1e-14, atol=1e-15)

    # 2. Surface 3D far-field Rust vs Python parity
    p_acc = float(s_nt.diagnostics["p_acc_w"])
    set_native_rust_enabled(False)
    ff_py = compute_surface_far_field(
        doc_s,
        s_nt.currents,
        s_nt.provenance,
        freq_hz=doc_s.meta.freq_hz,
        p_acc_w=p_acc,
        zenith_step_deg=5.0,
        azimuth_step_deg=5.0,
    )
    set_native_rust_enabled(True)
    ff_rs = compute_surface_far_field(
        doc_s,
        s_nt.currents,
        s_nt.provenance,
        freq_hz=doc_s.meta.freq_hz,
        p_acc_w=p_acc,
        zenith_step_deg=5.0,
        azimuth_step_deg=5.0,
    )
    assert abs(ff_rs.extras["max_gain_dbi"] - ff_py.extras["max_gain_dbi"]) < 1e-11
    assert np.allclose(ff_rs.e_theta, ff_py.e_theta, rtol=1e-12, atol=1e-14)
    assert np.allclose(ff_rs.e_phi, ff_py.e_phi, rtol=1e-12, atol=1e-14)

    # 3. Wire 3D far-field Rust vs Python parity (large enough to hit Rust path >= 16384)
    doc_w = preset_document(find_preset("reflectarray_5x5"))
    m_w = discretize_document(doc_w, doc_w.meta.freq_hz)
    sol_w = get_backend("galerkin_pws").solve(
        SolveProblem(document=doc_w, freq_hz=doc_w.meta.freq_hz), SolverOptions()
    )
    feed_seg = int(sol_w.diagnostics["feed_segments"][0])
    set_native_rust_enabled(False)
    ffw_py = compute_far_field(
        m_w,
        sol_w.currents,
        sol_w.provenance,
        zin=sol_w.zin,
        feed_segment=feed_seg,
        zenith_step_deg=5.0,
        azimuth_step_deg=5.0,
    )
    set_native_rust_enabled(True)
    ffw_rs = compute_far_field(
        m_w,
        sol_w.currents,
        sol_w.provenance,
        zin=sol_w.zin,
        feed_segment=feed_seg,
        zenith_step_deg=5.0,
        azimuth_step_deg=5.0,
    )
    assert abs(ffw_rs.extras["max_gain_dbi"] - ffw_py.extras["max_gain_dbi"]) < 1e-11
    assert np.allclose(ffw_rs.e_theta, ffw_py.e_theta, rtol=1e-12, atol=1e-14)
    assert np.allclose(ffw_rs.e_phi, ffw_py.e_phi, rtol=1e-12, atol=1e-14)


def test_native_rust_radiation_power_and_real_ground_parity() -> None:
    """Rust fused radiation_power & real-ground pattern integral match Python to < 1e-12."""
    if not is_native_rust_available():
        pytest.skip("antfieldbench_native shared library not built")

    doc = preset_document(find_preset("yagi_5el_20m"))
    model = discretize_document(doc, doc.meta.freq_hz)
    sol = get_backend("galerkin_pws").solve(
        SolveProblem(document=doc, freq_hz=doc.meta.freq_hz), SolverOptions()
    )

    # Full-sphere radiation_power
    set_native_rust_enabled(False)
    p_py = radiation_power(model.los, model.his, sol.currents, model.k)

    prog: list[float] = []
    set_native_rust_enabled(True)
    p_rs = radiation_power(
        model.los, model.his, sol.currents, model.k, progress_cb=prog.append
    )
    assert abs(p_rs - p_py) / max(abs(p_py), 1e-12) < 1e-12
    assert prog and prog[-1] == 1.0

    # Upper-hemisphere real-ground D-weighted radiation_power_real_ground
    ant_y = doc.antennas[0]
    elev_wires = [
        replace(
            w,
            p1=replace(w.p1, z=w.p1.z + 5.0),
            p2=replace(w.p2, z=w.p2.z + 5.0),
        )
        for w in ant_y.wires
    ]
    gnd_doc = replace(
        doc,
        ground=GroundSpec(mode="real", layers=[{"eps": 13.0, "sigma_ms_per_m": 5.0}]),
        antennas=[replace(ant_y, wires=elev_wires)],
    )
    m_g = discretize_document(gnd_doc, gnd_doc.meta.freq_hz)
    eps_t = eps_tilde(13.0, 0.005, m_g.omega, EPS0)
    img_a = m_g.los * np.array([1.0, 1.0, -1.0])
    img_b = m_g.his * np.array([1.0, 1.0, -1.0])
    img_i = -sol.currents

    set_native_rust_enabled(False)
    pr_py = radiation_power_real_ground(
        m_g.k, eps_t, m_g.los, m_g.his, sol.currents, img_a, img_b, img_i
    )
    set_native_rust_enabled(True)
    pr_rs = radiation_power_real_ground(
        m_g.k, eps_t, m_g.los, m_g.his, sol.currents, img_a, img_b, img_i
    )
    assert abs(pr_rs - pr_py) / max(abs(pr_py), 1e-12) < 1e-12


def test_native_rust_sommerfeld_fp64_parity_and_far_fallback() -> None:
    """Rust Sommerfeld Q assembly matches Python to < 1e-12 with r1 > r1_max fallback."""
    if not is_native_rust_available():
        pytest.skip("antfieldbench_native shared library not built")

    doc = preset_document(find_preset("dipole_20m"))
    gnd_doc = replace(
        doc,
        ground=GroundSpec(mode="real", layers=[{"eps": 13.0, "sigma_ms_per_m": 5.0}]),
    )
    # Elevate slightly so dipole sits cleanly above z = 0
    ant = gnd_doc.antennas[0]
    shifted_wires = [
        replace(
            w,
            p1=replace(w.p1, z=w.p1.z + 5.0),
            p2=replace(w.p2, z=w.p2.z + 5.0),
        )
        for w in ant.wires
    ]
    gnd_doc = replace(gnd_doc, antennas=[replace(ant, wires=shifted_wires)])
    model = discretize_document(gnd_doc, gnd_doc.meta.freq_hz)
    eps_t = eps_tilde(13.0, 0.005, model.omega, EPS0)
    r1_max = float(
        np.max(
            np.linalg.norm(
                model.los[:, None, :] - (model.his * np.array([1.0, 1.0, -1.0]))[None, :, :],
                axis=-1,
            )
        )
    ) + 0.5
    grid = SommerfeldGrid(eps_t, model.k, r1_max, rtol=1e-5, omega=model.omega)

    for fn in (
        assemble_sommerfeld_remainder,
        assemble_sommerfeld_remainder_galerkin,
        assemble_sommerfeld_remainder_pws,
    ):
        set_native_rust_enabled(False)
        q_py = fn(
            model.los, model.his, model.tangents, 0.0, eps_t, model.k,
            omega=model.omega, q=6, grid=grid,
        )
        set_native_rust_enabled(True)
        q_rs = fn(
            model.los, model.his, model.tangents, 0.0, eps_t, model.k,
            omega=model.omega, q=6, grid=grid,
        )
        rel = float(
            np.linalg.norm(q_rs - q_py) / max(np.linalg.norm(q_py), 1e-15)
        )
        assert rel < 1e-12, f"{fn.__name__}: rel={rel}"

    # Verify r1 > r1_max triggers clean rc=1 -> None fallback to Python continuation
    small_grid = SommerfeldGrid(
        eps_t, model.k, 0.35 * (2.0 * np.pi / model.k), rtol=1e-4, omega=model.omega
    )
    nodes = 0.5 * (model.los + model.his)[:, None, :]
    w_one = np.ones((model.los.shape[0], 1, 1), dtype=np.float64)
    set_native_rust_enabled(True)
    res_small = rust_sommerfeld_assemble_q(
        nodes, model.tangents, w_one, 0.0, model.k, small_grid
    )
    assert res_small is None
    # And the high-level assembler still succeeds identically via fallback
    q_fb_rs = assemble_sommerfeld_remainder_pws(
        model.los, model.his, model.tangents, 0.0, eps_t, model.k,
        omega=model.omega, q=4, grid=small_grid,
    )
    set_native_rust_enabled(False)
    q_fb_py = assemble_sommerfeld_remainder_pws(
        model.los, model.his, model.tangents, 0.0, eps_t, model.k,
        omega=model.omega, q=4, grid=small_grid,
    )
    assert np.allclose(q_fb_rs, q_fb_py, rtol=1e-13, atol=1e-15)


@pytest.mark.parametrize("backend_name", ["hmat", "matrix_free"])
def test_native_rust_pws_hmat_and_matrix_free_parity(backend_name: str) -> None:
    """Rust rectangular PWS kernel & parallel H-Matrix build match Python to < 1e-10."""
    if not is_native_rust_available():
        pytest.skip("antfieldbench_native shared library not built")

    doc = preset_document(find_preset("reflectarray_5x5"))
    be = get_backend(backend_name)
    prob = SolveProblem(document=doc, freq_hz=doc.meta.freq_hz)

    set_native_rust_enabled(False)
    s_py = be.solve(prob, SolverOptions())

    set_native_rust_enabled(True)
    s_rs = be.solve(prob, SolverOptions())

    rel_z = abs(s_rs.zin - s_py.zin) / max(abs(s_py.zin), 1e-12)
    rel_i = float(
        np.linalg.norm(s_rs.currents - s_py.currents)
        / max(np.linalg.norm(s_py.currents), 1e-12)
    )
    assert rel_z < 1e-10, f"{backend_name}: rel_z={rel_z}"
    assert rel_i < 1e-10, f"{backend_name}: rel_i={rel_i}"


@pytest.mark.parametrize(
    ("ground_mode", "sigma"),
    [
        ("free", None),
        ("perfect", None),
        ("free", 5.8e7),
    ],
)
def test_native_rust_rwg_eval_block_and_hmat_operator(
    ground_mode: str, sigma: float | None
) -> None:
    """RwgHierarchicalOperator eval_block matches dense Z to < 1e-12 with ACA."""
    if not is_native_rust_available():
        pytest.skip("antfieldbench_native shared library not built")

    doc = preset_document(find_preset("surface_patch_2450"))
    ant = doc.antennas[0]
    assert ant.surface is not None
    spec = ant.surface
    if ground_mode == "perfect":
        spec = replace(spec, offset_m=(0.0, 0.0, 0.05))
    freq = doc.meta.freq_hz
    verts, tris, _, _, _ = build_surface_mesh_from_spec(spec, freq)
    edges = build_rwg_basis(verts, tris, grounded_z0=(ground_mode == "perfect"))

    set_native_rust_enabled(True)
    z_dense, _ = assemble_rwg_impedance(
        verts,
        tris,
        edges,
        freq,
        ground_mode=ground_mode,
        sigma_s_per_m=sigma,
    )
    op = RwgHierarchicalOperator(
        verts,
        tris,
        edges,
        freq,
        ground_mode=ground_mode,
        sigma_s_per_m=sigma,
        block_size=16,
        eta=2.0,
        tol=1e-5,
        max_rank=16,
    )

    # Exact sub-block parity: Rust eval_block vs dense Z AND vs Python fallback
    rows = np.arange(0, min(24, len(edges)), 2, dtype=np.int64)
    cols = np.arange(1, min(30, len(edges)), 3, dtype=np.int64)
    blk_rs = op.eval_block(rows, cols)
    blk_dense = z_dense[np.ix_(rows, cols)]
    rel_blk = float(
        np.linalg.norm(blk_rs - blk_dense) / max(np.linalg.norm(blk_dense), 1e-15)
    )
    assert rel_blk < 1e-12, f"eval_block vs dense ({ground_mode}, {sigma}): {rel_blk}"

    set_native_rust_enabled(False)
    blk_py = op.eval_block(rows, cols)
    rel_py = float(
        np.linalg.norm(blk_rs - blk_py) / max(np.linalg.norm(blk_py), 1e-15)
    )
    assert rel_py < 1e-12, f"eval_block Rust vs Python ({ground_mode}, {sigma}): {rel_py}"

    # Verify ACA far blocks are active and matvec matches dense Z @ v accurately
    stats = op.stats()
    assert stats["n_blocks"] >= 4
    assert stats["n_far"] > 0

    rng = np.random.default_rng(42)
    v = rng.standard_normal(len(edges)) + 1j * rng.standard_normal(len(edges))
    y_hmat = op.matvec(v)
    y_dense = z_dense @ v
    rel_mv = float(np.linalg.norm(y_hmat - y_dense) / max(np.linalg.norm(y_dense), 1e-15))
    assert rel_mv < 5e-4, f"RwgHierarchicalOperator matvec error={rel_mv}"


def test_native_rust_rwg_hmat_compression_on_aesa() -> None:
    """RwgHierarchicalOperator compresses 19-el AESA memory & preserves matvec accuracy."""
    if not is_native_rust_available():
        pytest.skip("antfieldbench_native shared library not built")

    doc = preset_document(find_preset("leo_ku_hex_aesa_19el"))
    ant = doc.antennas[0]
    assert ant.surface is not None
    freq = doc.meta.freq_hz
    verts, tris, edges, _, _ = build_surface_mesh_from_spec(ant.surface, freq)

    set_native_rust_enabled(True)
    z_dense, _ = assemble_rwg_impedance(verts, tris, edges, freq, ground_mode="free")
    op = RwgHierarchicalOperator(
        verts,
        tris,
        edges,
        freq,
        ground_mode="free",
        block_size=64,
        eta=1.5,
        tol=1e-3,
        max_rank=32,
    )
    stats = op.stats()
    assert stats["n_far"] > 0
    assert stats["compression_ratio"] > 1.15, f"compression={stats}"

    rng = np.random.default_rng(123)
    v = rng.standard_normal(len(edges)) + 1j * rng.standard_normal(len(edges))
    y_hmat = op.matvec(v)
    y_dense = z_dense @ v
    rel_mv = float(np.linalg.norm(y_hmat - y_dense) / max(np.linalg.norm(y_dense), 1e-15))
    assert rel_mv < 1e-2, f"19-el AESA RwgHierarchicalOperator matvec error={rel_mv}"


def test_packaging_specs_include_optional_native_rust_binaries() -> None:
    """All three PyInstaller platform specs bundle optional antfieldbench/_native binaries."""
    for spec_name in (
        "antfieldbench_macos.spec",
        "antfieldbench_win_portable.spec",
        "antfieldbench_linux.spec",
    ):
        text = (ROOT / "packaging" / spec_name).read_text(encoding="utf-8")
        assert 'SRC / "antfieldbench" / "_native"' in text, spec_name
        assert 'binaries.append((str(_lib), "antfieldbench/_native"))' in text, spec_name
        assert "binaries=binaries" in text, spec_name
