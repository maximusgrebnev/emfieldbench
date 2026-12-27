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

from emfieldbench.discretization.segment import discretize_document
from emfieldbench.formulation.efie import assemble_impedance
from emfieldbench.formulation.pws import FORMULATION_PWS_ID, assemble_pws_impedance
from emfieldbench.formulation.rwg import FORMULATION_RWG_ID, assemble_rwg_impedance
from emfieldbench.formulation.rwg_meshes import build_surface_mesh_from_spec
from emfieldbench.model.document import AntennaDocument
from emfieldbench.model.errors import ModelGuardError
from emfieldbench.solver import get_backend
from emfieldbench.solver.gpu_dense import get_cupy
from emfieldbench.solver.gpu_dense.assembly import (
    TransferAccounting,
    assemble_impedance_device,
    assemble_pws_far_z2_device,
    assemble_rwg_far_s0_device,
)
from emfieldbench.solver.protocol import SolveProblem, SolverOptions

CUPY = get_cupy()
HAS_GPU = pytest.mark.skipif(
    CUPY is None,
    reason="no CuPy/CUDA stack on this machine — install the '[gpu]' extra "
    "(cupy-cuda12x) on an NVIDIA host (docs/DEPENDENCIES.md, docs/GPU_BASELINE.md)",
)

FREQ = 14.05e6


def _doc(ground, gim, wires, sources):
    project = {
        "schema": "emfieldbench/project@0.1",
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

#: Cross-platform FP64 invariants (Zin, Frobenius norm, trace) paired with
#: FROZEN_Z_SHA256: bitwise SHA-256 is strict on darwin/arm64 (where the bytes
#: were captured with Apple libm), while Linux glibc / Windows ucrt libm differ
#: by 1 ULP (~1e-16) in exp/sin/cos/log and are gated to < 1e-13 / 1e-10 rel.
FROZEN_Z_INVARIANTS = {
    ("free", "pec", "DIP41"): (
        1.7030902727453558 - 2218.8062695945664j,
        2.157340758892586e05,
        0.16907476715949366 - 1159299.569799481j,
    ),
    ("perfect", "pec", "DIP41_H2"): (
        0.4391939233397365 - 2217.481021380936j,
        2.157340753358975e05,
        0.04354390967239688 - 1159299.4239716618j,
    ),
    ("real", "pec", "DIP45_H02"): (
        0.03889456862001503 - 710.0420697473601j,
        1.221803725682645e05,
        0.0030686850410988568 - 683813.0501445106j,
    ),
    ("real", "sommerfeld", "DIP45_H20"): (
        11.11396176782259 - 820.9008256677973j,
        1.222091765605023e05,
        0.9552613803491652 - 684551.0558234866j,
    ),
}

_WIRES = {"DIP41": DIP41, "DIP41_H2": DIP41_H2, "DIP45_H02": DIP45_H02, "DIP45_H20": DIP45_H20}
_GROUNDS = {"free": FREE, "perfect": PERFECT, "real": REAL}


@pytest.mark.parametrize("key", sorted(FROZEN_Z_SHA256))
def test_frozen_z_checksum(key):
    import os
    import platform
    import sys

    from emfieldbench.core.native_rust import (
        is_native_rust_available,
        set_native_rust_enabled,
    )

    ground, gim, wire_name = key
    model = _model(_GROUNDS[ground], gim, _WIRES[wire_name])
    try:
        set_native_rust_enabled(False)
        z_ref = assemble_impedance(model)
        # Bitwise SHA-256 gate on local darwin/arm64 (exact capture libm/SciPy);
        # cross-platform & hosted CI runners (whose OS libm/SciPy wheels vary by
        # 1 ULP in Sommerfeld special functions) enforce tight FP64 invariants
        # (norm, trace, symmetry, solved Zin) everywhere.
        if (
            sys.platform == "darwin"
            and platform.machine() == "arm64"
            and not os.environ.get("CI")
        ):
            digest = hashlib.sha256(_z_bytes(z_ref)).hexdigest()
            assert digest == FROZEN_Z_SHA256[key], (
                f"Z bytes moved for {key} — the frozen assembly was perturbed; "
                "this gate must be BROKEN (new section in NUMERICAL_CONVENTIONS §11), "
                "never silently re-pinned"
            )
        exp_zin, exp_frob, exp_tr = FROZEN_Z_INVARIANTS[key]
        assert np.all(np.isfinite(z_ref))
        assert float(np.linalg.norm(z_ref)) == pytest.approx(exp_frob, rel=1e-13)
        assert complex(np.trace(z_ref)) == pytest.approx(exp_tr, rel=1e-13)
        assert float(np.max(np.abs(z_ref - z_ref.T))) <= 1e-12 * exp_frob
        fs = model.n_segments // 2
        rhs = np.zeros(z_ref.shape[0], dtype=np.complex128)
        rhs[fs] = 1.0
        zin_got = 1.0 / np.linalg.solve(z_ref, rhs)[fs]
        assert zin_got == pytest.approx(exp_zin, rel=1e-10)
        # When native Rust kernels are built, verify FP64 parity (< 1e-14 rel).
        set_native_rust_enabled(True)
        if is_native_rust_available():
            z_rs = assemble_impedance(model)
            rel = float(
                np.max(np.abs(z_rs - z_ref)) / max(float(np.max(np.abs(z_ref))), 1e-15)
            )
            assert rel < 1e-14, f"Rust vs NumPy Z parity drifted for {key}: rel={rel:.3e}"
    finally:
        set_native_rust_enabled(None)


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


@pytest.mark.parametrize(
    "ground,gim,wire",
    [
        ("free", "pec", DIP41),
        ("perfect", "pec", DIP41_H2),
        ("real", "pec", DIP45_H02),
    ],
)
@pytest.mark.parametrize("tile_rows", [None, 11])
def test_pws_far_z2_device_matches_cpu_fp64(ground, gim, wire, tile_rows):
    """Hermetic FP64 check (xp=numpy): GPU PWS-3.0 far-field assembly matches
    CPU ``assemble_pws_impedance`` to machine precision (full & row-tiled)."""
    model = _model(_GROUNDS[ground], gim, wire)
    z_cpu, _, _, _ = assemble_pws_impedance(model)
    acc = TransferAccounting()

    def _far_fn(*args):
        return assemble_pws_far_z2_device(
            *args, xp=np, block_rows=tile_rows, accounting=acc
        )

    z_dev, _, _, _ = assemble_pws_impedance(model, far_z2_fn=_far_fn)
    rel = float(np.linalg.norm(z_dev - z_cpu) / np.linalg.norm(z_cpu))
    assert rel < 1e-13
    assert acc.h2d_bytes > 0
    assert acc.d2h_bytes > 0


@pytest.mark.parametrize("tile_rows", [None, 17])
def test_rwg_far_s0_device_matches_cpu_fp64(tile_rows):
    """Hermetic FP64 check (xp=numpy): GPU RWG-3D far-field assembly matches
    CPU ``assemble_rwg_impedance`` to machine precision (full & row-tiled)."""
    from emfieldbench.presets import find_preset, preset_document

    doc = preset_document(find_preset("surface_strip_2m"))
    verts, tris, edges, _feeds, _meta = build_surface_mesh_from_spec(
        doc.primary_surface, doc.meta.freq_hz
    )
    z_cpu, _ = assemble_rwg_impedance(verts, tris, edges, doc.meta.freq_hz)
    acc = TransferAccounting()

    def _far_s0(*args):
        return assemble_rwg_far_s0_device(
            *args, xp=np, block_rows=tile_rows, accounting=acc
        )

    z_dev, _ = assemble_rwg_impedance(
        verts, tris, edges, doc.meta.freq_hz, far_s0_fn=_far_s0
    )
    rel = float(np.linalg.norm(z_dev - z_cpu) / np.linalg.norm(z_cpu))
    assert rel < 1e-13
    assert acc.h2d_bytes > 0
    assert acc.d2h_bytes > 0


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
    """CPU/GPU FP64 parity for AFB-EFIE-PWS-3.0: cuBLAS/cuSOLVER vs LAPACK
    differ only at FP64 roundoff, so Zin agrees to < 1e-9 and currents to < 1e-10."""
    doc = _doc(_GROUNDS[ground], gim, [wire], [(1, "C0")])
    ref = _solve("galerkin_pws", doc)
    gpu = _solve("gpu_dense", doc)
    assert abs(gpu.zin - ref.zin) / abs(ref.zin) < 1e-9
    scale = float(np.max(np.abs(ref.currents)))
    assert float(np.max(np.abs(gpu.currents - ref.currents))) / scale < 1e-10
    assert gpu.diagnostics["solve_residual_rel"] <= 1e-6
    assert gpu.provenance.formulation == ref.provenance.formulation == FORMULATION_PWS_ID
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


@HAS_GPU
def test_live_yagi_5el_and_surface_fp64_parity():
    """Live CUDA FP64 parity on 5-el DX Yagi (PWS-3.0) and 2 m Strip Dipole (RWG-3D)."""
    from emfieldbench.presets import find_preset, preset_document

    yagi = preset_document(find_preset("yagi_5el_20m"))
    p_yagi = SolveProblem(document=yagi, freq_hz=yagi.meta.freq_hz, outputs=("zin", "currents"))
    ref_y = get_backend("galerkin_pws").solve(p_yagi, SolverOptions(backend="galerkin_pws"))
    gpu_y = get_backend("gpu_dense").solve(p_yagi, SolverOptions(backend="gpu_dense"))
    assert abs(gpu_y.zin - ref_y.zin) / abs(ref_y.zin) < 1e-9
    assert gpu_y.provenance.formulation == FORMULATION_PWS_ID

    strip = preset_document(find_preset("surface_strip_2m"))
    p_strip = SolveProblem(document=strip, freq_hz=strip.meta.freq_hz, outputs=("zin", "currents"))
    ref_s = get_backend("rwg_surface").solve(p_strip, SolverOptions(backend="rwg_surface"))
    gpu_s = get_backend("gpu_dense").solve(p_strip, SolverOptions(backend="gpu_dense"))
    assert abs(gpu_s.zin - ref_s.zin) / abs(ref_s.zin) < 1e-9
    assert gpu_s.provenance.formulation == FORMULATION_RWG_ID


# ---------------------------------------------------------------------------
# layer 4: CuPy 13+ device discovery & status caching (no GPU needed)
# ---------------------------------------------------------------------------


def _make_fake_cupy(
    *,
    name: bytes | str = b"NVIDIA GeForce RTX 4090",
    compute_capability: str | None = "89",
    attrs: dict | None = None,
    runtime_ver: int = 12060,
    driver_ver: int = 12080,
):
    from types import SimpleNamespace

    class _Dev:
        id = 0
        mem_info = (22 * 1024**3, 24 * 1024**3)
        attributes = attrs if attrs is not None else {}

    if compute_capability is not None:
        _Dev.compute_capability = compute_capability

    runtime = SimpleNamespace(
        getDeviceProperties=lambda _id: {"name": name},
        runtimeGetVersion=lambda: runtime_ver,
        driverGetVersion=lambda: driver_ver,
    )
    return SimpleNamespace(
        __version__="13.4.0",
        cuda=SimpleNamespace(Device=_Dev, runtime=runtime),
    )


def test_device_report_parses_cupy13_metadata():
    from emfieldbench.solver.gpu_dense.device import device_report

    xp = _make_fake_cupy()
    rep = device_report(xp)
    assert rep["name"] == "NVIDIA GeForce RTX 4090"
    assert rep["capability"] == "8.9"
    assert rep["cuda_runtime_version"] == "12.6"
    assert rep["cuda_driver_version"] == "12.8"
    assert rep["cupy_version"] == "13.4.0"
    assert rep["vram_total_bytes"] == 24 * 1024**3
    assert rep["vram_free_bytes_at_entry"] == 22 * 1024**3


def test_device_report_fallback_to_unspaced_attributes():
    from emfieldbench.solver.gpu_dense.device import device_report

    xp = _make_fake_cupy(
        name="",
        compute_capability=None,
        attrs={"ComputeCapabilityMajor": 12, "ComputeCapabilityMinor": 0},
    )
    rep = device_report(xp)
    assert rep["name"] == "CUDA GPU"
    assert rep["capability"] == "12.0"


def test_cuda_status_caches_and_resets(monkeypatch):
    import sys

    from emfieldbench.solver.gpu_dense import device as gpu_dev

    calls = 0

    def _fake_get_cupy():
        nonlocal calls
        calls += 1
        return _make_fake_cupy(name=b"NVIDIA GeForce RTX 4090")

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(gpu_dev, "get_cupy", _fake_get_cupy)
    gpu_dev._reset_cuda_status_cache()

    st1 = gpu_dev.cuda_status()
    st2 = gpu_dev.cuda_status()
    assert st1["available"] is True
    assert st1["device"] == "NVIDIA GeForce RTX 4090"
    assert st2 == st1
    assert calls == 1

    gpu_dev._reset_cuda_status_cache()
    st3 = gpu_dev.cuda_status()
    assert st3["available"] is True
    assert calls == 2

    # Monkeypatching get_cupy to a new callable invalidates the cache key.
    monkeypatch.setattr(gpu_dev, "get_cupy", lambda: None)
    assert gpu_dev.cuda_status()["available"] is False
    gpu_dev._reset_cuda_status_cache()


def test_cuda_setup_diagnosis_and_dialog(tmp_path, monkeypatch):
    """Verify host-CUDA diagnosis, winget/browser install triggers,
    CudaSetupDialog UI (EN + RU), and suppress_cuda_prompt persistence."""
    import sys

    from emfieldbench.settings import AppSettings, load_settings, save_settings
    from emfieldbench.solver.gpu_dense import device as gpu_dev

    # 1. Settings persistence for suppress_cuda_prompt
    cfg = tmp_path / "settings.json"
    save_settings(AppSettings(suppress_cuda_prompt=True), cfg)
    assert load_settings(cfg).suppress_cuda_prompt is True

    # 2. Diagnosis on macOS never prompts
    monkeypatch.setattr(sys, "platform", "darwin")
    d_mac = gpu_dev.cuda_setup_diagnosis()
    assert d_mac["should_prompt_startup"] is False

    # 3. Diagnosis on Windows with NVIDIA GPU + CuPy bundled but missing CUDA 12
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(gpu_dev, "get_cupy", lambda: None)
    gpu_dev._reset_cuda_status_cache()
    monkeypatch.setattr(
        gpu_dev,
        "detect_nvidia_gpu",
        lambda: {"has_nvidia_gpu": True, "gpu_name": "NVIDIA GeForce RTX 4090"},
    )
    monkeypatch.setattr(gpu_dev, "find_host_cuda_12", lambda: None)
    monkeypatch.setattr(gpu_dev, "find_other_host_cuda", lambda: None)
    monkeypatch.setattr(
        gpu_dev.importlib.util, "find_spec", lambda name: object() if name == "cupy" else None
    )
    monkeypatch.setattr(
        gpu_dev.shutil, "which", lambda name: "C:\\winget.exe" if name == "winget" else None
    )
    d_win = gpu_dev.cuda_setup_diagnosis()
    assert d_win["should_prompt_startup"] is True
    assert d_win["needs_cuda_toolkit"] is True
    assert d_win["cupy_installed"] is True
    assert d_win["winget_available"] is True
    assert d_win["other_cuda_path"] is None
    assert d_win["gpu_name"] == "NVIDIA GeForce RTX 4090"

    # 3b. trigger_cuda_install pins CUDA 12.9 (--version 12.9 --exact) and adds
    # --force when another CUDA major version (e.g. 13.x) is already present.
    launched_cmds: list[list[str]] = []
    monkeypatch.setattr(
        gpu_dev.subprocess,
        "Popen",
        lambda args, **_kw: launched_cmds.append(list(args)),
    )
    act_w, cmd_w = gpu_dev.trigger_cuda_install(launch_winget=True)
    assert act_w == "winget"
    assert f"--version {gpu_dev.WINGET_CUDA_VERSION} --exact" in cmd_w
    assert "--force" not in cmd_w
    assert len(launched_cmds) == 1

    monkeypatch.setattr(
        gpu_dev,
        "find_other_host_cuda",
        lambda: r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1",
    )
    d_win_c13 = gpu_dev.cuda_setup_diagnosis()
    assert d_win_c13["other_cuda_path"].endswith("v13.1")
    act_w2, cmd_w2 = gpu_dev.trigger_cuda_install(launch_winget=True)
    assert act_w2 == "winget"
    assert f"--version {gpu_dev.WINGET_CUDA_VERSION} --exact --force" in cmd_w2

    # 4. trigger_cuda_install falls back cleanly to browser when launch_winget=False
    opened_urls: list[str] = []
    monkeypatch.setattr(gpu_dev.webbrowser, "open", lambda url: opened_urls.append(url) or True)
    act, detail = gpu_dev.trigger_cuda_install(launch_winget=False)
    assert act == "browser"
    assert detail == gpu_dev.CUDA_DOWNLOAD_URL
    assert opened_urls == [gpu_dev.CUDA_DOWNLOAD_URL]

    # 5. CudaSetupDialog renders cleanly in EN and RU with both install actions
    monkeypatch.undo()
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from emfieldbench.ui.cuda_setup_dialog import CudaSetupDialog

    app = QApplication.instance() or QApplication([])
    for lang in ("en", "ru"):
        dlg = CudaSetupDialog(d_win, lang=lang)
        try:
            dlg.show()
            app.processEvents()
            assert "RTX 4090" in dlg.lbl_headline.text()
            assert dlg.btn_install_winget.isVisible() is True
            assert dlg.btn_download.isVisible() is True
            assert dlg.dont_show_again is False
            dlg.chk_dont_ask.setChecked(True)
            assert dlg.dont_show_again is True
        finally:
            dlg.close()

        # When CUDA 13.x is installed on a CPU-only build, name the path clearly
        # and do NOT show a misleading winget button that cannot enable CuPy.
        d_cpu_c13 = {**d_win_c13, "cupy_installed": False}
        dlg_cpu = CudaSetupDialog(d_cpu_c13, lang=lang)
        try:
            dlg_cpu.show()
            app.processEvents()
            assert "v13.1" in dlg_cpu.lbl_body.text()
            assert "-BundleCuda" in dlg_cpu.lbl_body.text()
            assert dlg_cpu.btn_install_winget.isVisible() is False
        finally:
            dlg_cpu.close()
    gpu_dev._reset_cuda_status_cache()


def test_gpu_dense_multisource_fortran_order_matches_galerkin_pws(monkeypatch):
    """Regression: cuSOLVER returns Fortran-ordered 2D arrays for multi-feed
    models (e.g. tcda_wideband_6el with 6 feeds); calling .view(float64) on a
    Fortran-contiguous complex128 matrix raised ValueError."""
    from emfieldbench.presets import find_preset, preset_document
    from emfieldbench.solver import get_backend
    from emfieldbench.solver.gpu_dense import backend as gpu_backend
    from emfieldbench.solver.protocol import SolveProblem, SolverOptions

    doc = preset_document(find_preset("tcda_wideband_6el"))
    assert len(doc.antennas[0].sources) > 1
    freq_hz = doc.meta.freq_hz

    cpu_sol = get_backend("galerkin_pws").solve(
        SolveProblem(document=doc, freq_hz=freq_hz),
        SolverOptions(backend="galerkin_pws"),
    )

    class _FortranCuSolverLinalg:
        LinAlgError = np.linalg.LinAlgError

        @staticmethod
        def solve(a, b):
            # Mimic cuSOLVER getrf/getrs column-major return on 2D multi-RHS
            return np.asfortranarray(np.linalg.solve(a, b))

    class _FakeXp:
        float64 = np.float64
        complex128 = np.complex128
        linalg = _FortranCuSolverLinalg()
        cuda = _make_fake_cupy().cuda

        def __getattr__(self, name):
            return getattr(np, name)

        @staticmethod
        def asnumpy(arr):
            return np.asarray(arr)

    fake_xp = _FakeXp()
    monkeypatch.setattr(gpu_backend, "get_cupy", lambda: fake_xp)
    monkeypatch.setattr(
        gpu_backend,
        "device_report",
        lambda _xp: {
            "name": "Fake RTX 4090",
            "capability": "8.9",
            "vram_total_bytes": 24 * 1024**3,
            "vram_free_bytes_at_entry": 22 * 1024**3,
            "cuda_runtime_version": "12.9",
            "cuda_driver_version": "12.9",
            "cupy_version": "13.4.0",
        },
    )

    gpu_sol = get_backend("gpu_dense").solve(
        SolveProblem(document=doc, freq_hz=freq_hz),
        SolverOptions(backend="gpu_dense"),
    )
    assert abs(gpu_sol.zin - cpu_sol.zin) / abs(cpu_sol.zin) < 1e-12
    assert gpu_sol.currents_total is not None
    assert cpu_sol.currents_total is not None
    assert np.allclose(gpu_sol.currents_total, cpu_sol.currents_total, rtol=1e-12, atol=1e-14)
