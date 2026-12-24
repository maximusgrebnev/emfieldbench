"""Comprehensive PWS Exact-Kernel (``AFB-EFIE-PWS-3.0``) tests for
``matrix_free`` and ``hmat`` backends and operators.
"""
from __future__ import annotations

import numpy as np
import pytest

from antfieldbench.discretization.segment import discretize_document
from antfieldbench.formulation.pws import (
    FORMULATION_PWS_ID,
    assemble_pws_impedance,
    assemble_pws_segment_blocks,
    assemble_pws_segment_subblock,
    build_pws_basis_and_caps,
)
from antfieldbench.model.document import AntennaDocument
from antfieldbench.presets import BUILTIN_PRESETS, preset_document
from antfieldbench.solver import get_backend
from antfieldbench.solver.hmat import PwsHierarchicalOperator
from antfieldbench.solver.matrix_free import PwsImpedanceOperator
from antfieldbench.solver.protocol import SolveProblem, SolverOptions

_PRESETS = {e["key"]: e for e in BUILTIN_PRESETS}


def _preset_doc(key: str) -> AntennaDocument:
    return preset_document(_PRESETS[key])


def _copper_dipole_doc() -> AntennaDocument:
    return AntennaDocument.from_dict(
        {
            "schema": "antfieldbench/project@0.1",
            "meta": {"name": "cu_dip", "unit_mode": "m", "freq_hz": 14.05e6},
            "ground": {"mode": "free", "layers": []},
            "setup": {
                "zref_ohm": 50.0,
                "wire_conductivity_s_per_m": 5.8e7,
            },
            "antennas": [
                {
                    "name": "A1",
                    "wires": [
                        {
                            "id": 1,
                            "p1": {"x": 0.0, "y": -5.0, "z": 0.0},
                            "p2": {"x": 0.0, "y": 5.0, "z": 0.0},
                            "radius_mm": 1.0,
                            "seg": 21,
                        }
                    ],
                    "sources": [
                        {"wire": 1, "pulse": "C0", "voltage_v": 1.0, "phase_deg": 0.0}
                    ],
                    "loads": [
                        {
                            "kind": "rjx",
                            "wire": 1,
                            "pulse": "C3",
                            "params": {"r_ohm": 12.0, "x_ohm": -4.0},
                        }
                    ],
                }
            ],
        }
    )


def _sommerfeld_doc() -> AntennaDocument:
    return AntennaDocument.from_dict(
        {
            "schema": "antfieldbench/project@0.1",
            "meta": {"name": "somm", "unit_mode": "m", "freq_hz": 14.05e6},
            "ground": {
                "mode": "real",
                "layers": [{"eps": 13.0, "sigma_ms_per_m": 5.0}],
            },
            "setup": {"zref_ohm": 50.0, "ground_impedance_mode": "sommerfeld"},
            "antennas": [
                {
                    "name": "A1",
                    "wires": [
                        {
                            "id": 1,
                            "p1": {"x": 0.0, "y": -5.0, "z": 10.0},
                            "p2": {"x": 0.0, "y": 5.0, "z": 10.0},
                            "radius_mm": 1.0,
                            "seg": 21,
                        }
                    ],
                    "sources": [
                        {"wire": 1, "pulse": "C0", "voltage_v": 1.0, "phase_deg": 0.0}
                    ],
                    "loads": [],
                }
            ],
        }
    )


@pytest.mark.parametrize(
    "doc_fn",
    [
        lambda: _preset_doc("dipole_20m"),
        lambda: _preset_doc("vertical_20m"),
        lambda: _preset_doc("dipole_40m"),
        _copper_dipole_doc,
    ],
    ids=["free", "pec_vertical", "real_pec_dipole", "copper_loaded"],
)
def test_pws_subblock_matches_full_segment_blocks(doc_fn):
    doc = doc_fn()
    m = discretize_document(doc, doc.meta.freq_hz)
    z2_full = assemble_pws_segment_blocks(
        m.los, m.his, m.mids, m.tangents, m.lengths, m.radii, m.k, m.omega
    )
    if m.ground_mode == "perfect" or (
        m.ground_mode == "real" and m.ground_impedance_mode == "pec"
    ):
        from antfieldbench.formulation.galerkin import (
            _IMAGE_FLIP,
            _IMAGE_TANGENT_FLIP,
        )

        z2_full = z2_full + assemble_pws_segment_blocks(
            m.los,
            m.his,
            m.mids,
            m.tangents,
            m.lengths,
            m.radii,
            m.k,
            m.omega,
            los_s=m.los * _IMAGE_FLIP,
            his_s=m.his * _IMAGE_FLIP,
            mids_s=m.mids * _IMAGE_FLIP,
            cur_tans_s=m.tangents * _IMAGE_TANGENT_FLIP,
            scalar_sign=-1.0,
            exact_cylinder=False,
        )

    rng = np.random.default_rng(17)
    n = m.n_segments
    obs = rng.choice(n, size=min(9, n), replace=False)
    src = rng.choice(n, size=min(11, n), replace=False)
    sub = assemble_pws_segment_subblock(m, obs, src, include_skin=False)

    r_idx = np.empty(2 * obs.size, dtype=np.intp)
    r_idx[0::2] = 2 * obs
    r_idx[1::2] = 2 * obs + 1
    c_idx = np.empty(2 * src.size, dtype=np.intp)
    c_idx[0::2] = 2 * src
    c_idx[1::2] = 2 * src + 1
    ref = z2_full[np.ix_(r_idx, c_idx)]
    rel = float(np.max(np.abs(sub - ref)) / max(np.max(np.abs(ref)), 1.0))
    assert rel < 1e-13, rel


def test_pws_subblock_and_operators_refuse_sommerfeld():
    doc = _sommerfeld_doc()
    m = discretize_document(doc, doc.meta.freq_hz)
    with pytest.raises(NotImplementedError, match="Sommerfeld"):
        assemble_pws_segment_subblock(m, np.arange(3), np.arange(3))
    with pytest.raises(NotImplementedError, match="Sommerfeld"):
        build_pws_basis_and_caps(m)
    with pytest.raises(NotImplementedError, match="Sommerfeld"):
        PwsImpedanceOperator(m)
    with pytest.raises(NotImplementedError, match="Sommerfeld"):
        PwsHierarchicalOperator(m)


@pytest.mark.parametrize(
    "doc_fn",
    [
        lambda: _preset_doc("dipole_20m"),
        lambda: _preset_doc("vertical_20m"),
        lambda: _preset_doc("qfh_noaa_137"),
        _copper_dipole_doc,
    ],
    ids=["free_dipole", "pec_vertical", "qfh_junctions", "copper_loaded"],
)
def test_pws_operator_matvec_matches_dense_pws(doc_fn):
    doc = doc_fn()
    m = discretize_document(doc, doc.meta.freq_hz)
    z_dof, _b, seg_avg_a, z_sym = assemble_pws_impedance(m)
    for ld in m.loads:
        w = seg_avg_a[ld.segment]
        z_dof = z_dof + ld.impedance * np.outer(w, w)

    op = PwsImpedanceOperator(m, tile_rows=16)
    rng = np.random.default_rng(42)
    v = rng.standard_normal(z_dof.shape[0]) + 1j * rng.standard_normal(z_dof.shape[0])
    y_op = op.matvec(v)
    y_ref = z_dof @ v
    # Raw operator agrees with symmetrized assemble_pws_impedance within z_sym
    rel_raw = float(np.max(np.abs(y_op - y_ref)) / np.max(np.abs(y_ref)))
    assert rel_raw <= max(2.0 * z_sym, 1e-12), (rel_raw, z_sym)

    # Full column check: symmetrizing the raw operator matches assemble_pws_impedance
    # to machine precision (< 1e-13), confirming exact basis/end-cap/skin/image parity
    m_dof = z_dof.shape[0]
    eye = np.eye(m_dof, dtype=np.complex128)
    z_op = np.column_stack([op.matvec(eye[:, j]) for j in range(m_dof)])
    z_op_sym = 0.5 * (z_op + z_op.T)
    rel_sym = float(np.max(np.abs(z_op_sym - z_dof)) / np.max(np.abs(z_dof)))
    assert rel_sym < 1e-13, rel_sym

    # Workspace contract on larger decks
    if m.n_segments >= 100:
        assert op.peak_workspace_bytes() < 16 * (2 * m.n_segments) ** 2
    assert not any(
        isinstance(a, np.ndarray) and a.ndim == 2 and min(a.shape) > 100
        for a in vars(op).values()
    )


def test_pws_hmat_operator_matvec_accuracy():
    doc = _preset_doc("yagi_10el_70cm")
    m = discretize_document(doc, doc.meta.freq_hz)
    z_dof, _b, seg_avg_a, _sym = assemble_pws_impedance(m)
    for ld in m.loads:
        w = seg_avg_a[ld.segment]
        z_dof = z_dof + ld.impedance * np.outer(w, w)

    op = PwsHierarchicalOperator(m, block_size=32, eta=2.0, tol=1e-6, max_rank=64)
    st = op.stats()
    assert st["n_far"] > 0
    assert st["stop_by_max_rank"] == 0

    rng = np.random.default_rng(9)
    v = rng.standard_normal(z_dof.shape[0]) + 1j * rng.standard_normal(z_dof.shape[0])
    err = float(np.max(np.abs(op.matvec(v) - z_dof @ v)) / np.max(np.abs(z_dof @ v)))
    assert err < 1e-6, err


@pytest.mark.parametrize(
    "doc_fn",
    [
        lambda: _preset_doc("dipole_20m"),
        lambda: _preset_doc("yagi_10el_70cm"),
        lambda: _preset_doc("vertical_20m"),
        lambda: _preset_doc("qfh_noaa_137"),
        lambda: _preset_doc("circle_loop_2m"),
        _copper_dipole_doc,
    ],
    ids=[
        "dipole_20m",
        "yagi_10el_70cm",
        "vertical_20m",
        "qfh_noaa_137",
        "circle_loop_2m",
        "copper_loaded_dipole",
    ],
)
@pytest.mark.parametrize("backend", ["matrix_free", "hmat"])
def test_pws_backends_match_galerkin_pws_parity(doc_fn, backend):
    doc = doc_fn()
    prob = SolveProblem(document=doc, freq_hz=doc.meta.freq_hz)
    ref = get_backend("galerkin_pws").solve(
        prob, SolverOptions(backend="galerkin_pws")
    )
    sol = get_backend(backend).solve(prob, SolverOptions(backend=backend))

    assert sol.provenance.formulation == FORMULATION_PWS_ID
    assert sol.diagnostics["formulation"] == FORMULATION_PWS_ID
    assert sol.diagnostics["solve_residual_rel"] <= 1e-6

    dz = abs(sol.zin - ref.zin) / abs(ref.zin)
    dc = float(
        np.max(np.abs(sol.currents - ref.currents))
        / max(np.max(np.abs(ref.currents)), 1e-30)
    )
    assert dz < 1e-6, (backend, dz, sol.zin, ref.zin)
    assert dc < 1e-5, (backend, dc)

    if backend == "hmat":
        extra = sol.diagnostics["solver_extra"]
        assert extra["per_rhs"][0]["approx_iterations"] >= 1
        assert extra["approx_stats"]["rank_saturated"] is False


def test_pws_hmat_rank_saturation_polish_stays_exact():
    doc = _preset_doc("yagi_10el_70cm")
    prob = SolveProblem(document=doc, freq_hz=doc.meta.freq_hz)
    ref = get_backend("galerkin_pws").solve(
        prob, SolverOptions(backend="galerkin_pws")
    )
    sol = get_backend("hmat").solve(
        prob,
        SolverOptions(
            backend="hmat", extra={"block_size": 32, "eta": 2.0, "max_rank": 1}
        ),
    )
    assert sol.provenance.formulation == FORMULATION_PWS_ID
    assert any("rank saturated" in w for w in sol.diagnostics["warnings"])
    dz = abs(sol.zin - ref.zin) / abs(ref.zin)
    assert dz < 1e-7, dz
