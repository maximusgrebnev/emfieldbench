# Release process (M9b)

## Versioning

- Single source of truth: `pyproject.toml → version` (AGENTS §4.5);
  `emfieldbench.__version__` reads it; CI reads it dynamically.
- 0.x policy: minor bumps per delivered milestone line, rc suffixes
  allowed (`0.1.0-rc1`) while the M9 gaps below remain open.
- A **formulation** id (`AFB-EFIE-PULSE-1.0`) is independent of the
  package version and only changes with a new frozen formulation +
  new benchmark-card generation (AGENTS §"benchmark discipline").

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

## Artifact policy (v0.1 scope)

- Published Python artifacts: **sdist + wheel + SBOM + SHA256SUMS**. The base
  wheel stays 100% headless (`numpy`, `scipy`, `matplotlib` only); GUI
  (`PySide6`, `pyvista`, `pyvistaqt`) and CUDA (`cupy-cuda12x`) live in
  optional extras. `[project.gui-scripts]` declares `emfieldbench-gui`.
- **Desktop packaging scaffold (scaffolded, CI/hardware runs pending):**
  PyInstaller specs, portable runtime (`src/emfieldbench/runtime.py`), icon
  generator (`packaging/generate_icons.py`), platform build scripts, and
  manual/tag-triggered GitHub Actions workflows live under `packaging/` and
  `.github/workflows/build-*.yml`:
  - Windows portable `.exe` & `.zip`: `packaging/build_windows_portable.ps1`
    (`.github/workflows/build-windows-portable.yml`) — uses
    `EMFieldBench_Data/` next to the executable for portable settings/cache.
    Supports three modes: default lean CPU-only, `-HostCuda` (bundles CuPy ~45 MB
    and dynamically loads the host's NVIDIA CUDA 12 Toolkit, with a guided
    startup `CudaSetupDialog` if an NVIDIA GPU is detected without CUDA 12),
    and `-BundleCuda` (installs CUDA 12.9 toolkit wheels into ignored
    `.build/cuda12/`, bundles their DLLs, headers, and license texts — driver
    only on target).
  - macOS `.app` & `.dmg` (arm64 / x86_64): `packaging/build_macos_dmg.sh`
    (`.github/workflows/build-macos.yml`) — verified locally on macOS arm64.
  - Linux `.tar.gz` & `.AppImage` + Freedesktop `.desktop`/MIME files:
    `packaging/build_linux.sh` (`.github/workflows/build-linux.yml`).
  - Security & provenance: see [SECURITY.md](../SECURITY.md) and
    [CODE_SIGNING_POLICY.md](../CODE_SIGNING_POLICY.md).
  - Status: the isolated Windows CUDA and CPU-only portable builds have local
    smoke evidence (see `docs/GPU_BASELINE.md`), but hosted CI and the full
    Windows acceptance run remain pending. Treat the other desktop bundles as
    ready-to-run build scripts until their workflows finish green.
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

## Open gates before calling anything "1.0-rc"

(From `docs/VERIFICATION.md` — these stay open and named until done.)

- Hosted CI run (repo push) → first real cross-platform evidence.
- 4090 runbooks (docs/GPU_BASELINE.md §3, SOLVER_SELECTION §4) →
  GPU claims and policy updates.
- Native installers.

## Manual steps (never automated)

1. Bump `version` in `pyproject.toml` (+ README artifact examples).
2. `scripts/release.sh` — copy its output tail (SHA256SUMS) into notes.
3. `git tag v<version> && git push --tags` to trigger `.github/workflows/build-*.yml` desktop installers and attach release binaries.
4. Update `Casks/emfieldbench.rb` in `maximusgrebnev/homebrew-tap` with the new version and final macOS `arm64` / `x86_64` `.dmg` SHA-256 digests (`brew install --cask --no-quarantine maximusgrebnev/tap/emfieldbench`).
5. Upload `dist/` with checksums to the package index — human act.
