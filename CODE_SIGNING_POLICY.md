# Code Signing & Privacy Policy

## Scope & Licensing

- **Project:** AntFieldBench — open-source cross-platform antenna modeling and Method of Moments (MoM) electromagnetic workbench
- **Repository:** `https://github.com/maximusgrebnev/AntFieldBench`
- **License:** [Apache License, Version 2.0](LICENSE) (OSI-approved, no proprietary components, no dual-licensing restrictions; third-party notices in [NOTICE](NOTICE) and [docs/DEPENDENCIES.md](docs/DEPENDENCIES.md))
- **Artifacts Covered:** Official AntFieldBench desktop and CLI packages built from this repository (macOS `.app`/`.dmg`, Windows portable `.exe`/`.zip`, Linux `.AppImage`/`.tar.gz`, and Python sdist/wheel). No third-party external solvers (`nec2c`) are bundled or signed.

## Team Roles & Access Controls

All maintainers, committers, reviewers, and release approvers secure their GitHub and signing accounts with multi-factor authentication (MFA / 2FA).

- **Committers & Maintainers:** [@maximusgrebnev](https://github.com/maximusgrebnev)
- **Reviewers & Release Approvers:** [@maximusgrebnev](https://github.com/maximusgrebnev)

## Build Integrity & Provenance

- Official release artifacts are built in reproducible CI workflows (`.github/workflows/build-*.yml`) triggered from tagged release commits (`v*`) or verified release rehearsals (`scripts/release.sh`), accompanied by `SHA256SUMS` checksums and SBOM metadata.
- Every release passes AntFieldBench's automated verification suite (analytical oracles, benchmark cards, offscreen GUI/i18n checks, and frozen-executable smoke tests) before publication.
- Optional Windows CUDA-enabled portable bundles (`-HostCuda` / `-BundleCuda`) carry full third-party license texts under `third_party_licenses/` and `NOTICE`.

## Privacy Policy

AntFieldBench runs **100% locally and offline**:

- It does **not** collect, transmit, or store telemetry, usage analytics, crash reports, or personal user data.
- It makes **zero** background outbound network connections during modeling, solving, sweeping, plotting, or export.
- Explicit user-triggered actions only: optional one-click `nec2c` source installation in Settings or opening the NVIDIA CUDA Toolkit download page / `winget` installer from the CUDA Setup dialog.
- All user settings, custom presets, and `.afb.json` project files remain strictly on the user's local storage (`AntFieldBench_Data/`, OS user config directory, or user-chosen folders).

## Security Reporting

To report a suspected security issue, compromised artifact, or signing policy concern, see [SECURITY.md](SECURITY.md).
