# Security Policy

## Supported Versions

Security fixes and integrity updates are provided for the latest release line:

| Version | Supported |
|---|---|
| `0.1.x` | Yes |

## Reporting a Vulnerability

Please report suspected security vulnerabilities, malicious behavior, or build/packaging integrity concerns privately via GitHub Security Advisories:

- https://github.com/maximusgrebnev/AntFieldBench/security/advisories/new

Please include steps to reproduce, affected version/platform, and any relevant sample input files (`.afb.json`, `.maa`, `.s1p`, `.csv`/`.xlsx`). You will receive an initial acknowledgment within 72 hours.

## External Solver & Input Safety

- External engines (`nec2c`) are invoked strictly via explicit subprocess argument lists (never shell interpolation) and are never bundled into official artifacts.
- Native `.afb.json` project files are strictly schema-validated (unknown keys and non-finite numbers are rejected via `ProjectFileError`).
- Clean-room `.maa` and wire-table imports parse plain text/tabular data without executing embedded scripts or macros.

## Verifying Official Downloads

Official binaries and Python distributions are published exclusively on GitHub Releases:

- https://github.com/maximusgrebnev/AntFieldBench/releases

Verify downloaded files against the `SHA256SUMS` files attached to each release:

- **Windows (PowerShell):** `Get-FileHash .\AntFieldBench-Portable-v0.1.1-win64.exe -Algorithm SHA256`
- **macOS / Linux:** `shasum -a 256 AntFieldBench-*`

## Code Signing & Privacy

See [CODE_SIGNING_POLICY.md](CODE_SIGNING_POLICY.md) for AntFieldBench's code signing provenance, offline privacy policy, and release approval policy.
