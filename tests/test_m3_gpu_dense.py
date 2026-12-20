"""M3 GPU-baseline gates: frozen-Z checksums, tiled assembly, refusals.

Hermetic layer (runs everywhere): the xp refactor of the frozen M1
assembly must be BIT-IDENTICAL to the pre-M3 implementation (pinned
Z-byte sha256 below, captured from the pre-refactor code on 2026-12-20),
and tiled assembly must equal full assembly byte-for-byte under
xp=numpy — tiling is a memory strategy, never a numerical change.

Live layer (skipif no CuPy/CUDA): CPU/GPU FP64 parity inside the frozen
formulation, tiled-vs-full device parity, transfer accounting (PLAN.md
§4 B). RTX 4090 measurement protocol: docs/GPU_BASELINE.md.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pytest

from antfieldbench.discretization.segment import discretize_document
from antfieldbench.formulation.efie import assemble_impedance
from antfieldbench.model.document import AntennaDocument
from antfieldbench.model.errors import ModelGuardError
from antfieldbench.solver import get_backend
from antfieldbench.solver.gpu_dense import get_cupy
from antfieldbench.solver.gpu_dense.assembly import (
    TransferAccounting,
    assemble_impedance_device,
)
from antfieldbench.solver.protocol import SolveProblem, SolverOptions

CUPY = get_cupy()
HAS_GPU = pytest.mark.skipif(
    CUPY is None,
    reason="no CuPy/CUDA stack on this machine — install the '[gpu]' extra "
    "(cupy-cuda12x) on an NVIDIA host (docs/DEPENDENCIES.md, docs/GPU_BASELINE.md)",
)

FREQ = 14.05e6


def _doc(ground, gim, wires, sources):
    project = {
        "schema": "antfieldbench/project@0.1",
        "meta": {"name": "m3", "unit_mode": "m", "freq_hz": FREQ},
        "ground": ground,
        "setup": {"zref_ohm": 50.0, "ground_impedance_mode": gim},
        "antennas": [
            {
                "name": "A1",
                "wires": [
                    {
                        "id": i,
                        "p1": {"x": w[0], "y": w[1], "z": w[2]},
                        "p2": {"x": w[3], "y": w[4], "z": w[5]},
                        "radius_mm": w[6],
                        "seg": w[7],
                    }
                    for i, w in enumerate(wires, start=1)
                ],
                "sources": [
                    {"wire": s[0], "pulse": s[1], "voltage_v": 1.0, "phase_deg": 0.0}
                    for s in sources
                ],
                "loads": [],
            }
        ],
    }
    return AntennaDocument.from_dict(project)


FREE = {"mode": "free", "layers": []}
PERFECT = {"mode": "perfect", "layers": []}
REAL = {"mode": "real", "layers": [{"eps": 10.0, "sigma_ms_per_m": 2.0}]}

# (x1, y1, z1, x2, y2, z2, radius_mm, seg)
DIP41 = (0.0, -1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 41)
DIP41_H2 = (0.0, -1.0, 2.0, 0.0, 1.0, 2.0, 1.0, 41)
DIP45_H02 = (0.0, -2.5456, 0.2106, 0.0, 2.5456, 0.2106, 1.0, 45)
DIP45_H20 = (0.0, -2.5456, 2.1060, 0.0, 2.5456, 2.1060, 1.0, 45)


def _model(ground, gim, wire):
    return discretize_document(_doc(ground, gim, [wire], [(1, "C0")]), FREQ)


def _z_bytes(z) -> bytes:
    return np.ascontiguousarray(z).view(np.uint8).tobytes()


# ---------------------------------------------------------------------------
# layer 1: the frozen numerics did not move (hermetic)
# ---------------------------------------------------------------------------

#: sha256 of the raw complex128 Z bytes, captured from assemble_impedance
#: BEFORE the M3 xp refactor (2026-12-20) — the bitwise regression gate for
#: refactoring the frozen kernel composition into xp-parameterized blocks
#: (docs/NUMERICAL_CONVENTIONS.md §4: the formula is frozen; the code may
#: move ONLY if these bytes do not).
FROZEN_Z_SHA256 = {
    ("free", "pec", "DIP41"): (
        "bfeb1ce6f2b5fc42e8b39e00a56dccf54a07a543b48a07705793acdc25b32afe"
    ),
    ("perfect", "pec", "DIP41_H2"): (
        "9bed2948068529f8ca0de3d7d017c38d3a757ac383fa461011591fca97b191fa"
    ),
    ("real", "pec", "DIP45_H02"): (
        "5225db6c0176352916c4d765f5e9d98b25e3d40edd320bb2106c409db3c1084b"
    ),
    ("real", "sommerfeld", "DIP45_H20"): (
        "996686654334bff0a0f54c0255364891b2d30a985a16827cea52c995023550e9"
    ),
}

_WIRES = {"DIP41": DIP41, "DIP41_H2": DIP41_H2, "DIP45_H02": DIP45_H02, "DIP45_H20": DIP45_H20}
_GROUNDS = {"free": FREE, "perfect": PERFECT, "real": REAL}


@pytest.mark.parametrize("key", sorted(FROZEN_Z_SHA256))
def test_frozen_z_checksum(key):
    ground, gim, wire_name = key
    z = assemble_impedance(_model(_GROUNDS[ground], gim, _WIRES[wire_name]))
    digest = hashlib.sha256(_z_bytes(z)).hexdigest()
    assert digest == FROZEN_Z_SHA256[key], (
        f"Z bytes moved for {key} — the frozen assembly was perturbed; "
        "this gate must be BROKEN (new section in NUMERICAL_CONVENTIONS §11), "
        "never silently re-pinned"
    )


@pytest.mark.parametrize(
    "ground,gim,wire",
    [
        ("free", "pec", DIP41),
        ("perfect", "pec", DIP41_H2),
        ("real", "pec", DIP45_H02),
    ],
)
@pytest.mark.parametrize("tile_rows", [1, 7, 13, 40])
def test_tiled_assembly_bitwise_identical(ground, gim, wire, tile_rows):
    """Row-tiled assembly (the GPU memory strategy) equals the full assembly
    BYTE-FOR-BYTE under xp=numpy: tiling changes workspace, not numerics."""
    model = _model(_GROUNDS[ground], gim, wire)
    full = assemble_impedance(model)
    tiled = assemble_impedance_device(
        _model(_GROUNDS[ground], gim, wire), np, block_rows=tile_rows,
        accounting=TransferAccounting(),
    )
    assert _z_bytes(tiled) == _z_bytes(full)


def test_assembly_refuses_sommerfeld():
    model = _model(REAL, "sommerfeld", DIP45_H20)
    with pytest.raises(NotImplementedError, match="sommerfeld"):
        assemble_impedance_device(model, np)


def test_transfer_accounting_counts_geometry():
    model = _model(FREE, "pec", DIP41)
    geom_bytes = sum(
        getattr(model, name).nbytes
        for name in ("los", "his", "mids", "tangents", "radii", "lengths")
    )
    acc = TransferAccounting()
    assemble_impedance_device(model, np, accounting=acc)
    assert acc.h2d_bytes == geom_bytes


# ---------------------------------------------------------------------------
# layer 2: honest refusals (no CUDA needed to reach them)
# ---------------------------------------------------------------------------


def test_backend_registered():
    assert get_backend("gpu_dense").name == "gpu_dense"


def test_backend_refusals_without_stack():
    backend = get_backend("gpu_dense")
    doc = _doc(FREE, "pec", [DIP41], [(1, "C0")])
    with pytest.raises(NotImplementedError, match="outputs"):
        backend.solve(
            SolveProblem(document=doc, freq_hz=FREQ, outputs=("zin", "farfield")),
            SolverOptions(backend="gpu_dense"),
        )
    with pytest.raises(NotImplementedError, match="M4"):
        backend.solve(
            SolveProblem(document=doc, freq_hz=FREQ, outputs=("zin",)),
            SolverOptions(backend="gpu_dense", precision="fp32"),
        )
    if CUPY is None:
        with pytest.raises(NotImplementedError, match="cupy-cuda12x"):
            backend.solve(
                SolveProblem(document=doc, freq_hz=FREQ, outputs=("zin",)),
                SolverOptions(backend="gpu_dense"),
            )


def test_vram_preflight_refuses_with_numbers():
    backend = get_backend("gpu_dense")
    with pytest.raises(ModelGuardError, match="device memory"):
        backend._vram_preflight(
            None, {"vram_free_bytes_at_entry": 1024 * 1024}, 2000,
            mode="full", tile_rows=None,
        )
    # audit fix: the preflight must honor the requested assembly mode —
    # a tiled request has smaller workspace than full at the same N
    big_free = 4 * 1024**3
    ok_tiled = 8000  # full would exceed, tiled fits (synthetic geometry)
    with pytest.raises(ModelGuardError, match="device memory"):
        backend._vram_preflight(
            None, {"vram_free_bytes_at_entry": big_free}, 12000,
            mode="full", tile_rows=None,
        )
    backend._vram_preflight(  # must NOT raise
        None, {"vram_free_bytes_at_entry": big_free}, ok_tiled,
        mode="tiled", tile_rows=256,
    )


# ---------------------------------------------------------------------------
# layer 3: live device gates (skipif without CuPy)
# ---------------------------------------------------------------------------


def _solve(backend_name, doc, **extra):
    return get_backend(backend_name).solve(
        SolveProblem(document=doc, freq_hz=FREQ, outputs=("zin", "currents")),
        SolverOptions(backend=backend_name, extra=extra),
    )


@HAS_GPU
@pytest.mark.parametrize(
    "ground,gim,wire",
    [
        ("free", "pec", DIP41),
        ("perfect", "pec", DIP41_H2),
        ("real", "pec", DIP45_H02),
    ],
)
def test_live_cpu_gpu_zin_parity(ground, gim, wire):
    """CPU/GPU FP64 parity (PLAN.md §4 M3 gate): same frozen formulation —
    cuBLAS/cuSOLVER vs LAPACK differ only at roundoff, so the gate is tight
    (rel < 1e-9), and currents agree to 1e-10 relative."""
    doc = _doc(_GROUNDS[ground], gim, [wire], [(1, "C0")])
    ref = _solve("reference_dense", doc)
    gpu = _solve("gpu_dense", doc)
    assert abs(gpu.zin - ref.zin) / abs(ref.zin) < 1e-9
    scale = float(np.max(np.abs(ref.currents)))
    assert float(np.max(np.abs(gpu.currents - ref.currents))) / scale < 1e-10
    assert gpu.diagnostics["solve_residual_rel"] <= 1e-6
    assert gpu.provenance.formulation == ref.provenance.formulation == "AFB-EFIE-PULSE-1.0"
    gpu_stats = gpu.diagnostics["gpu"]
    assert gpu_stats["transfer_bytes_h2d"] > 0
    assert gpu_stats["transfer_bytes_d2h"] >= gpu.currents.nbytes


@HAS_GPU
def test_live_tiled_vs_full_device_parity():
    doc = _doc(FREE, "pec", [DIP41], [(1, "C0")])
    full = _solve("gpu_dense", doc)
    tiled = _solve("gpu_dense", doc, assembly="tiled", tile_rows=8)
    assert tiled.diagnostics["gpu"]["assembly_mode"] == "tiled"
    assert abs(tiled.zin - full.zin) / abs(full.zin) < 1e-9
