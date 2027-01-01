# Release Process (`v0.3.0`)

## Versioning

- Single source of truth: `pyproject.toml → version` (`0.3.0`, AGENTS §4.5);
  `emfieldbench.__version__` reads it; CI reads it dynamically.
- 0.x policy: minor bumps per delivered milestone line (`v0.2.0` design-iteration
  workbench, `v0.3.0` native Rust/H-Matrix/Trust/Dielectric MoM).
- A **formulation** id (`AFB-EFIE-PWS-3.0`, `AFB-EFIE-RWG-3D-1.0`,
  `AFB-MPIE-25D-SUBSTRATE-1.0`, `AFB-PMCHWT-RWG-3D-1.0`) is independent of the
  package version and only changes with a new frozen formulation + new
  benchmark-card generation.

## Release gates (all mandatory, in order)

`scripts/release.sh` runs them in this order and fails fast:

1. ruff clean (src, tests)
2. hermetic suite green (gated skips only, each names its flag)
3. v2 benchmark cards 9/9 (`bench benchmarks/cards/*-v2.json`)
4. live NEC cross-validation with `EMFIELDBENCH_NEC2C` set
5. packaging smoke `EMFIELDBENCH_PACKAGING=1`
6. artifacts: `uv build` (sdist + wheel), `uv export` SBOM
   (`dist/sbom-requirements.txt`), `SHA256SUMS` over every artifact

Docs sync is a pre-commit rule, not a release step — the release
rehearsal verifies what was already true.

## Artifact Policy (`v0.3.0`)

- Published Python artifacts: **sdist + wheel + SBOM + SHA256SUMS**. The base
  wheel stays 100% headless (`numpy`, `scipy`, `matplotlib` only); GUI
  (`PySide6`, `pyvista`, `pyvistaqt`), CUDA (`cupy-cuda12x`), and AI/MCP
  (`mcp>=1.2.0`) live in optional extras (`[gui]`, `[gpu]`, `[ai]`).
  `[project.gui-scripts]` declares `emfieldbench-gui`, and `[project.scripts]`
  declares `emfieldbench` and `emfieldbench-mcp`. Desktop release builds also
  compile and bundle the zero-dependency Rust shared library
  (`native/emfieldbench_native/`).
- **Desktop installers & portable bundles (shipped & CI-verified on `v0.3.0`):**
  PyInstaller specs, portable runtime (`src/emfieldbench/runtime.py`), icon
  generator (`packaging/generate_icons.py`), platform build scripts, and
  tag-triggered GitHub Actions workflows live under `packaging/` and
  `.github/workflows/build-*.yml`:
  - Windows portable `.exe` & `.zip`: `packaging/build_windows_portable.ps1`
    (`.github/workflows/build-windows-portable.yml`) — uses
    `EMFieldBench_Data/` next to the executable for portable settings/cache.
    Supports three modes: default lean CPU-only, `-HostCuda` (bundles CuPy ~45 MB
    and dynamically loads the host's NVIDIA CUDA 12 Toolkit, with a guided
    startup `CudaSetupDialog` if an NVIDIA GPU is detected without CUDA 12),
    and `-BundleCuda` (bundles CUDA 12.9 toolkit DLLs — driver only on target).
  - macOS `.app` & `.dmg` (`arm64` & `x86_64`) + Homebrew Cask
    (`brew install --cask --no-quarantine maximusgrebnev/tap/emfieldbench`):
    `packaging/build_macos_dmg.sh` (`.github/workflows/build-macos.yml`).
  - Linux `.tar.gz` & `.AppImage` + Freedesktop `.desktop`/MIME files:
    `packaging/build_linux.sh` (`.github/workflows/build-linux.yml`).
  - Security & provenance: see [SECURITY.md](../SECURITY.md) and
    [CODE_SIGNING_POLICY.md](../CODE_SIGNING_POLICY.md).
  - Status: all 4 GitHub Actions workflows (`CI`, macOS `arm64`+`x86_64`,
    Windows portable, Linux `.AppImage`/`.tar.gz`) run green on `v0.3.0` with
    bundled Rust kernels, MCP stdio smoke tests, and published SHA-256 digests.
- Benchmark cards, docs, `ROADMAP.md`, `PLAN.md`, and `packaging/` ship inside
  the sdist (scientific artifacts; immutability rule preserved — retired
  generations stay retired).
- No proprietary third-party assets, no nec2c binary, no momwire code redistributed —
  NOTICE + DEPENDENCIES carry the attribution obligations.

## Provenance & reproducibility

- Every release is tagged `v<version>` on a commit whose rehearsal
  passed; the tag's tree hash goes into the release notes.
- Numerical behavior is pinned by formulation id + card generations +
  the SBOM; a wheel rebuilt from the tagged source with the same SBOM
  must pass the card gates again (cards are the stability contract).

## Gates Before `1.0`

- ~~Hosted CI run (repo push)~~ — **closed (`v0.3.0` green across Linux, macOS, Windows)**.
- ~~RTX 4090 & Apple M5 benchmarks~~ — **closed (`docs/GPU_BASELINE.md` §1.5 & §5)**.
- ~~Native desktop installers~~ — **closed (`.dmg`/Homebrew, Windows portable, `.AppImage`)**.
- Remaining `v0.4.0`–`v1.0` tracks: external volumetric FEM/FDTD adapters (`Palace` / `openEMS`, M11) and first-party native Rust/GPU FEM & FDTD engines (M12).

## Manual steps (never automated)

1. Bump `version` in `pyproject.toml` (+ README artifact examples).
2. `scripts/release.sh` — copy its output tail (SHA256SUMS) into notes.
3. `git tag v<version> && git push --tags` to trigger `.github/workflows/build-*.yml` desktop installers and attach release binaries.
4. Update `Casks/emfieldbench.rb` in `maximusgrebnev/homebrew-tap` with the new version and final macOS `arm64` / `x86_64` `.dmg` SHA-256 digests (`brew install --cask --no-quarantine maximusgrebnev/tap/emfieldbench`).
5. Upload `dist/` with checksums to the package index — human act.
