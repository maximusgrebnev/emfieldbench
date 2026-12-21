# Release process (M9b)

## Versioning

- Single source of truth: `pyproject.toml → version` (AGENTS §4.5);
  `antfieldbench.__version__` reads it; CI reads it dynamically.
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
4. live NEC cross-validation with `ANTFIELDBENCH_NEC2C` set
5. packaging smoke `ANTFIELDBENCH_PACKAGING=1`
6. artifacts: `uv build` (sdist + wheel), `uv export` SBOM
   (`dist/sbom-requirements.txt`), `SHA256SUMS` over every artifact

Docs sync is a pre-commit rule, not a release step — the release
rehearsal verifies what was already true.

## Artifact policy (v0.1 scope)

- Published artifacts: **sdist + wheel + SBOM + SHA256SUMS**. Nothing
  else is claimed. PyInstaller bundles (exe/dmg/AppImage per
  ARCHITECTURE §10) are NOT built yet — saying so in release notes is
  mandatory until the CI build jobs exist and ran green.
- Benchmark cards and docs ship inside the sdist (scientific
  artifacts; immutability rule preserved — retired generations stay
  retired).
- No MMANA assets, no nec2c binary, no momwire code redistributed —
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
- GUI i18n (EN/RU) + the leak-scan layer.
- 4090 runbooks (docs/GPU_BASELINE.md §3, SOLVER_SELECTION §4) →
  GPU claims and policy updates.
- Native installers.

## Manual steps (never automated)

1. Bump `version` in `pyproject.toml` (+ README artifact examples).
2. `scripts/release.sh` — copy its output tail (SHA256SUMS) into notes.
3. `git tag v<version> && git push --tags` (to the future host).
4. Upload `dist/` with checksums to the package index — human act.
