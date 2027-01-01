# EMFieldBench — Dependency & License Inventory

Policy (PLAN.md §11): the license and provenance of **every** dependency is
verified before integration or redistribution; third-party and GPU library
redistribution obligations are tracked here (software bill of materials
input). Project license: **Apache-2.0** (LICENSE + NOTICE).

## Core (always installed)

| Package | Floor | License | Role |
|---|---|---|---|
| numpy | ≥1.26 | BSD-3-Clause | Array core — headless solver dependency |
| scipy | ≥1.11 | BSD-3-Clause | Sparse/LAPACK solves, special functions |
| matplotlib | ≥3.8 | Matplotlib license (PSF-based) | 2D plots, PDF figures — **pinned M8e** (`io/report.py`, `report` command) |

## `[gui]` extra (M0 skeleton → M8 workbench)

| Package | Floor | License | Role / notes |
|---|---|---|---|
| PySide6 | ≥6.6 | LGPL-3.0 | Qt for Python. Compliance: dynamic linking only, no modification of the library; frozen builds must allow library replacement (documented in packaging notes at M8) |
| PyVista | ≥0.44 (pinned M8i; dev: 0.49.3) | MIT | 3D visualization API — `[gui]` extra, `ui/view3d.py` + `ui/viewport_qt.py` |
| pyvistaqt | ≥0.11 (pinned M8i; dev: 0.14.2) | MIT | Qt embedding. Naming note: the successor package `pyvista-qt` is **not published on PyPI**; `pyvistaqt` (the wrapper PLAN §9 meant) is what ships |
| VTK | (via PyVista; dev: 9.7.3) | Apache-2.0 | Rendering engine; keep VTK objects out of solver/model (PLAN.md §9) — now gated: core imports must never pull `vtk`/`pyvista` (test_gui.py) |

## `[gpu]` extra (optional, CPU-only stays supported)

| Package | Floor | License | Role / notes |
|---|---|---|---|
| cupy-cuda12x | ≥13.0 | MIT | cuBLAS/cuSOLVER access. NVIDIA CUDA Toolkit/driver are separate — redistribution obligations tracked when bundling. Consumed by `solver/gpu_dense` via lazy import only; absent → honest refusal (docs/GPU_BASELINE.md) |

## `[ai]` extra (optional local/HTTP MCP server)

| Package | Floor | License | Role / notes |
|---|---|---|---|
| mcp | ≥1.2.0 | MIT | Official Model Context Protocol Python SDK powering `emfieldbench mcp` (`stdio` / `streamable-http` / `sse`, 26 EM tools, 5 guides, 9 prompts). Optional — absent → clean rc-2 install hint (docs/AI_MCP.md). Built-in sidebar AI Copilot uses pure stdlib `urllib` and needs no extra. |

## Native Rust CPU Kernels (`native/emfieldbench_native/`, `AFB-12`)

| Component | License | Role / notes |
|---|---|---|
| `emfieldbench_native` (`Cargo.toml`) | Apache-2.0 | **Zero third-party crates** — pure Rust `std` `cdylib` (`libemfieldbench_native.dylib` / `.so` / `emfieldbench_native.dll`) loaded via zero-copy `ctypes` (`core/native_rust.py`, automatic pure-Python NumPy fallback via `EMFB_NATIVE_RUST=0`). |

## Windows portable `-HostCuda` & `-BundleCuda`

- **`-HostCuda` (small portable CUDA build):** bundles `cupy-cuda12x` (MIT) and
  CUDA Python support libraries (`cuda-bindings`, `cuda-core`, `cuda-pathfinder`,
  `nvmath-python`, Apache-2.0) without NVIDIA CUDA Toolkit DLLs (~+45 MB). Uses
  the host's installed NVIDIA CUDA 12 Toolkit via `packaging/cuda_runtime_hook.py`.
- **`-BundleCuda` (offline self-contained CUDA build):** additionally installs
  the following into the ignored `.build/cuda12/` target and redistributes the
  resulting runtime files; it does not change the `[gpu]` extra policy:

| Component | License | Redistribution notes |
|---|---|---|
| `cuda-toolkit==12.9.2.0` and its NVIDIA `cu12` cublas, cudart, cufft, curand, cusolver, cusparse, nvrtc, and nvjitlink wheels | NVIDIA CUDA Toolkit End User License Agreement | DLLs and headers are bundled; the target NVIDIA driver is not bundled |
| `cuda-bindings`, `cuda-core`, `cuda-pathfinder`, and `nvmath-python` | Apache-2.0 | Frozen Python/runtime support files; license and notice texts are included |
| `cupy-cuda12x` | MIT | Frozen CuPy runtime; license texts are included |

CUDA-enabled artifacts carry the applicable texts under
`third_party_licenses/` and identify the optional components in `NOTICE`.
The normal CPU-only bundle does not redistribute these CUDA components.

## Dev / build (not shipped)

| Package | License | Role |
|---|---|---|
| pytest (≥8.0) | MIT | Test runner |
| ruff (≥0.4) | MIT | Lint/format |
| hatchling (≥1.26) | Apache-2.0 | Build backend |
| PyInstaller | Active (`v0.3.0`) | GPL-3.0 **with bootloader exception** — permitted for frozen macOS / Windows / Linux desktop bundles |

## Ported code (attribution preserved in NOTICE)

| Source | License | Ported module | Role / obligations |
|---|---|---|---|
| momwire v0.108.0 (stevenmburns/momwire, © 2026 Steven Burns) | MIT | `src/emfieldbench/formulation/sommerfeld.py` ← `_sommerfeld.py` math core | M2d-B Sommerfeld surface-integral engine (NEC-2 theory manual NOSC TD-316 eqs 123, 136–172); ported with attribution per the repo precedent (fields/farfield.py, formulation/ground.py). momwire is an oracle + port source only: no runtime linkage, never redistributed. No GPL Sommerfeld code consulted. |

## Algorithm & format references (not dependencies — studied, not linked)

| Reference | Status | Use |
|---|---|---|
| MININEC (PDS) | Public domain | Algorithm family reference for the thin-wire MoM kernel |
| NRL NEC2 | U.S. public domain | Kernel/ground/card semantics; NEC `.in` export dialect |
| External NEC-family engines (Strategy H) | **Per-engine license verification required before integration** (PLAN.md §4 H, §11) | Independent comparison + optional backend — verified for nec2c below |
| FMM/MLFMA/H-matrix literature | Various — verify per library | Strategy E/F implementations (clean-room or licensed) |

## External engines (not dependencies — subprocess adapters, never bundled)

| Engine | License | Integration | Notes |
|---|---|---|---|
| nec2c 1.3.1 (QSL.net / 5B4AZ translation of NRL NEC-2) + KJ7LNW maintained fork | author declares public domain ("same as the original FORTRAN source"); some distros package GPL-3 | `src/emfieldbench/solver/nec2c/` — user-installed binary discovered via `EMFIELDBENCH_NEC2C` or `PATH`, driven as a subprocess with plain card/punch files | M2e Strategy H spike. Never linked, never bundled, never redistributed — a GPL-tagged build cannot reach AFB's artifacts by construction. Verified 2026-12-20 on macOS arm64: 18/18 reproduction of momwire's nec2c gn-2 golden matrix (docs/M1_VALIDATION.md §12). |

## Provenance rules

1. **Clean-room format interoperability:** All legacy geometry/file-format parsers (including `.maa` and Touchstone `.s1p`/`.sNp`) are clean-room implementations of publicly documented text formats. No proprietary third-party code, binaries, help text, screenshots, or antenna-library assets are used or distributed (PLAN.md §11).
2. Every ported third-party module carries its license header and is recorded in `NOTICE` in the same change (AGENTS.md §1.5).
3. SBOM generation (`uv export`) runs on every release via `scripts/release.sh` alongside this inventory of record.