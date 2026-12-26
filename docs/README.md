# AntFieldBench — Complete Documentation Bundle

Welcome to the **AntFieldBench** engineering documentation package. Every document in this bundle is grounded in the shipped source code, cross-checked against analytical oracles and benchmark cards, and maintained under the engineering rules in [AGENTS.md](../AGENTS.md).

---

## Documentation Index

| Document | Scope & Contents | Best For |
|---|---|---|
| **[ARCHITECTURE.md](ARCHITECTURE.md)** | Layered architecture, headless core vs PySide6/PyVista GUI boundary, solver protocol, field engine, and packaging runtime. | Understanding how AntFieldBench fits together |
| **[MODULES_REFERENCE.md](MODULES_REFERENCE.md)** | Complete catalog of all modules across `model/`, `discretization/`, `formulation/`, `solver/`, `fields/`, `io/`, `analysis/`, `ui/`, and `packaging/`. | Navigating the codebase and Python API |
| **[NUMERICAL_CONVENTIONS.md](NUMERICAL_CONVENTIONS.md)** | Exact physics conventions: time-harmonic sign, EFIE/PWS/RWG formulations, cylindrical kernel & singularity extraction, ground/Sommerfeld semantics, coordinate & polarization definitions. | Auditing EM equations & solver conventions |
| **[CLI_REFERENCE.md](CLI_REFERENCE.md)** | Complete CLI specification for all 30 subcommands (`new`, `build`, `presets`, `import-mesh`, `solve`, `farfield`, `sweep`, `nearfield`, `match`, `optimize`, `convert`, `report`, `export`, `nec-export`, `bench`, `bakeoff`, `check`, `info`, `rev`, `check-limits`, `feedline`, `s-params`, `tdr`, `param-sweep`, `tolerance`, `pattern-waterfall`, `vna-import`, `align`, `mcp`, `gui`), exit codes, `AFB_CPU_THREADS`, and verified recipes. | Automating antenna runs from terminals & scripts |
| **[AI_MCP.md](AI_MCP.md)** | Built-in OpenCode-style AI Copilot (16 `/` commands, context meter & auto-compaction, permissions, per-thread folders) and local stdio MCP server (`antfieldbench mcp`, 19 tools, 3 live RF guide resources, 7 workflow prompts). | Designing & tuning antennas with AI agents |
| **[BATCH_AND_PRODUCTION.md](BATCH_AND_PRODUCTION.md)** | Headless server tuning (`MPLBACKEND=Agg`, `OMP_NUM_THREADS=1`), parallel CLI & Python `ProcessPoolExecutor` sweeps, NVIDIA CUDA batch acceleration, `.afb.json` CI gates, and GitHub Actions templates. | Running large parameter sweeps & CI pipelines |
| **[FILE_FORMATS.md](FILE_FORMATS.md)** | Native `.afb.json` schema (`antfieldbench/project@0.1`), clean-room `.maa` interop, Excel/CSV wire tables, Touchstone `.s1p`, NEC `.in`, and PDF report formats. | Parsing, authoring, or interoperating with project files |
| **[VERIFICATION.md](VERIFICATION.md)** | 6-layer verification pyramid audit, benchmark cards, tamper/negative gates, and open acceptance items. | Proving numerical & UI correctness |
| **[VALIDATED_MODELS.md](VALIDATED_MODELS.md)** | Validated antenna model classes, operating envelopes, and explicit non-claims. | Checking what AntFieldBench guarantees today |
| **[M1_VALIDATION.md](M1_VALIDATION.md)** | M1–M2 validation evidence: analytical references, convergence ladders, power/reciprocity gates, and NEC-2 cross-checks. | Reviewing historical physics validation |
| **[SOLVER_SELECTION.md](SOLVER_SELECTION.md)** | Algorithm bake-off decision table, complexity/memory trade-offs, and `--backend auto` policy. | Choosing the right solver by geometry & `N` |
| **[GPU_BASELINE.md](GPU_BASELINE.md)** | Full-GPU Apple Silicon Metal (`gpu_metal`) & NVIDIA CUDA FP64 (`gpu_dense`) PWS-3.0 / RWG-3D kernels, live M5 & RTX 4090 measured benchmarks, and portable CUDA bundle notes. | Running or benchmarking Metal / CUDA GPU solves |
| **[MIXED_PRECISION.md](MIXED_PRECISION.md)** | `mixed_dense` FP32/FP16/BF16 + FP64 iterative refinement design and conditioning limits. | Understanding mixed-precision behavior |
| **[MATRIX_FREE.md](MATRIX_FREE.md)** | `matrix_free` GMRES + RCM banded preconditioner operator design (`O(N)` memory). | Solving memory-bound large wire models |
| **[HIERARCHICAL.md](HIERARCHICAL.md)** | `hmat` single-level H-matrix + ACA far-block compression + exact GMRES polish. | Scaling to large sparse-in-space wire arrays |
| **[NEC_ADAPTER.md](NEC_ADAPTER.md)** | External user-installed `nec2c` subprocess adapter, card generation, and punch parsing. | Cross-verifying wire models with NEC-2 |
| **[FEATURE_PARITY.md](FEATURE_PARITY.md)** | Feature-by-feature mapping of MMANA-GAL / GAL-ANA capabilities to AntFieldBench milestones. | Tracking feature coverage |
| **[DEPENDENCIES.md](DEPENDENCIES.md)** | Complete dependency & license inventory (Apache-2.0, MIT, BSD, LGPL-3.0, NVIDIA CUDA EULA) and attribution rules. | Auditing licenses & redistribution obligations |
| **[RELEASE.md](RELEASE.md)** | Versioning, `scripts/release.sh` gates, macOS `.dmg` / Windows portable (`-HostCuda`/`-BundleCuda`) / Linux `.AppImage` builds, SBOM, and checksums. | Cutting verified releases |
| **[ROADMAP.md](../ROADMAP.md)** & **[PLAN.md](../PLAN.md)** | Living milestone roadmap (`M0–M9+` shipped, `v0.2.0` Active Track `AFB-01`…`AFB-10`, `M10–M11` next) and master engineering plan. | Planning upcoming features & releases |
| **[v0.2.0 Agent Implementation Plan](plans/v0.2.0/README.md)** | Audited master plan and 10 agent-ready specs (`AFB-01`…`AFB-10`) with fixed physics oracles, schema rules, and test matrices. | Implementing `v0.2.0` features |
| **[PROGRESS_DASHBOARD.html](PROGRESS_DASHBOARD.html)** | Interactive 4-tab HTML engineering progress dashboard (Overview, Metrics, Stages & Tasks, CI & Checks) tracking `M0–M9+`, `AFB-01`…`AFB-10`, and `M10–M11`. | Tracking live milestone progress in browser |
| **[AGENTS.md](../AGENTS.md)** | Mandatory contributor & AI agent engineering rules: headless boundary, honest refusals, EN/RU parity, and doc sync. | Modifying or extending AntFieldBench |
| **[SECURITY.md](../SECURITY.md)** & **[CODE_SIGNING_POLICY.md](../CODE_SIGNING_POLICY.md)** | Vulnerability reporting, download SHA-256 verification, offline privacy policy, and build provenance. | Security & compliance review |

---

## Recommended Reading Order by Role

- **Antenna / RF Engineer:** [README.md](../README.md) → [VALIDATED_MODELS.md](VALIDATED_MODELS.md) → [NUMERICAL_CONVENTIONS.md](NUMERICAL_CONVENTIONS.md) → [CLI_REFERENCE.md](CLI_REFERENCE.md) → in-app **Docs (`F1`)**.
- **Production / DevOps / CI Engineer:** [CLI_REFERENCE.md](CLI_REFERENCE.md) → [BATCH_AND_PRODUCTION.md](BATCH_AND_PRODUCTION.md) → [RELEASE.md](RELEASE.md) → [VERIFICATION.md](VERIFICATION.md).
- **Contributor / Coding Agent:** [AGENTS.md](../AGENTS.md) → [ARCHITECTURE.md](ARCHITECTURE.md) → [MODULES_REFERENCE.md](MODULES_REFERENCE.md) → [v0.2.0 Agent Plan](plans/v0.2.0/README.md).
