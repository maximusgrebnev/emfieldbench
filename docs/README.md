# EMFieldBench — Complete Documentation Bundle

Welcome to the **EMFieldBench** (`v0.3.0`) engineering documentation package. Every document in this bundle is grounded in the shipped source code, cross-checked against analytical oracles and benchmark cards, and maintained under the engineering rules in [AGENTS.md](../AGENTS.md).

---

## Documentation Index

| Document | Scope & Contents | Best For |
|---|---|---|
| **[USER_GUIDE.md](USER_GUIDE.md)** | Step-by-step practical guide: first 60-second solve, 113 presets, wires & Hybrid CAD editor, 3D surfaces & `.stl`/`.obj` import, 2.5D multilayer PCB stackups, 3-step Trust verification, sweeps/TDR/MIMO/VNA, and AI Copilot / MCP setup. | Learning how to use EMFieldBench day-to-day |
| **[ARCHITECTURE.md](ARCHITECTURE.md)** | Shipped `v0.3.0` layered architecture, headless core vs PySide6/PyVista GUI boundary, 13-backend solver protocol, Rust native kernels, field engine, and packaging runtime. | Understanding how EMFieldBench fits together |
| **[MODULES_REFERENCE.md](MODULES_REFERENCE.md)** | Complete catalog of all modules across `core/`, `model/`, `discretization/`, `formulation/`, `solver/`, `fields/`, `analysis/`, `ai/`, `benchmarks/`, `io/`, `ui/`, `native/emfieldbench_native/`, and `packaging/`. | Navigating the codebase and Python API |
| **[NUMERICAL_CONVENTIONS.md](NUMERICAL_CONVENTIONS.md)** | Exact physics conventions: time-harmonic sign, EFIE/PWS/RWG/PMCHWT/2.5D-MPIE formulations, cylindrical kernel & singularity extraction, ground/Sommerfeld semantics, coordinate & polarization definitions. | Auditing EM equations & solver conventions |
| **[CLI_REFERENCE.md](CLI_REFERENCE.md)** | Complete CLI specification for all **35** subcommands (`new`, `build`, `presets`, `import-mesh`, `solve`, `farfield`, `sweep`, `nearfield`, `match`, `optimize`, `convert`, `report`, `export`, `nec-export`, `bench`, `bakeoff`, `check`, `info`, `rev`, `check-limits`, `feedline`, `s-params`, `tdr`, `param-sweep`, `tolerance`, `pattern-waterfall`, `vna-import`, `align`, `verify-mesh`, `trust-audit`, `hw-bench`, `materials`, `mie-rcs`, `mcp`, `gui`), exit codes, `EMFB_CPU_THREADS`, `EMFB_NATIVE_RUST`, and verified recipes. | Automating antenna runs from terminals & scripts |
| **[AI_MCP.md](AI_MCP.md)** | Built-in OpenAI-compatible AI Copilot (**18** `/` commands, **6** interactive tools, context meter & auto-compaction, permissions, per-thread folders) and MCP server (`emfieldbench mcp`: `stdio`/`streamable-http`/`sse`, **26** tools, **5** live RF guide resources, **9** workflow prompts, and **1-click installer for 8 clients**). | Designing & tuning antennas with AI agents |
| **[BATCH_AND_PRODUCTION.md](BATCH_AND_PRODUCTION.md)** | Headless server tuning (`MPLBACKEND=Agg`, `OMP_NUM_THREADS=1`, `EMFB_CPU_THREADS`), parallel CLI & Python `ProcessPoolExecutor` sweeps, Metal/CUDA/H-Matrix batch runs, `.emfb.json` CI gates, and GitHub Actions templates. | Running large parameter sweeps & CI pipelines |
| **[FILE_FORMATS.md](FILE_FORMATS.md)** | Native `.emfb.json` schema (`emfieldbench/project@0.1`, incl. `v0.3.0` 3D surface/CAD/multilayer substrate fields), clean-room `.maa` interop, Excel/CSV wire tables, Touchstone `.s1p`/`.sNp`, NEC `.in`, and PDF report formats. | Parsing, authoring, or interoperating with project files |
| **[HARDWARE_BENCHMARKS.md](HARDWARE_BENCHMARKS.md)** | **9 SHA-256 measured-hardware benchmark cards** (`hw-001`…`hw-009`: 8 PASS against IEEE/NBS measurements with `nec2c` & Mie cross-checks + 1 honest volumetric refusal `hw-009`). | Reviewing measured-hardware validation evidence |
| **[VERIFICATION.md](VERIFICATION.md)** | 6-layer verification pyramid audit (`1,062` tests, 9/9 v2 cards, 9 hardware cards), tamper/negative gates, and CI/packaging status. | Proving numerical & UI correctness |
| **[VALIDATED_MODELS.md](VALIDATED_MODELS.md)** | Validated antenna & dielectric model classes, operating envelopes, and explicit non-claims. | Checking what EMFieldBench guarantees today |
| **[M1_VALIDATION.md](M1_VALIDATION.md)** | M1–M2 historical validation ledger: analytical references, convergence ladders, power/reciprocity gates, and NEC-2 cross-checks. | Reviewing foundational physics validation |
| **[SOLVER_SELECTION.md](SOLVER_SELECTION.md)** | Algorithm bake-off decision table, complexity/memory trade-offs, and `--backend auto` routing policy across wires, 3D surfaces, dielectrics, and `hmat`. | Choosing the right solver by geometry & `N` |
| **[GPU_BASELINE.md](GPU_BASELINE.md)** | Full-GPU Apple Silicon Metal (`gpu_metal`), NVIDIA CUDA FP64/Mixed-IR (`gpu_dense`), and Rust native (`AFB-12`) benchmarks on M5 & RTX 4090, plus portable CUDA bundle notes. | Running or benchmarking Rust / Metal / CUDA solves |
| **[MIXED_PRECISION.md](MIXED_PRECISION.md)** | `mixed_dense` CPU FP32/FP16/BF16 + FP64 iterative refinement and `gpu_dense` CUDA `complex64` + `FP64` IR design & conditioning limits. | Understanding mixed-precision behavior |
| **[MATRIX_FREE.md](MATRIX_FREE.md)** | `matrix_free` GMRES + RCM banded preconditioner operator design (`O(N)` memory, Rust-accelerated `19×–23×`). | Solving memory-bound large wire models |
| **[HIERARCHICAL.md](HIERARCHICAL.md)** | `hmat` H-matrix + ACA far-block compression: M6 wire baseline + `AFB-13` multi-level **40k-edge 3D RWG H-Matrix** (Rust ABI v3 + near-block ILU GMRES). | Scaling to 20k–40k+ edge 3D AESAs & wire arrays |
| **[NEC_ADAPTER.md](NEC_ADAPTER.md)** | External user-installed `nec2c` subprocess adapter, card generation, and punch parsing. | Cross-verifying wire models with NEC-2 |
| **[FEATURE_PARITY.md](FEATURE_PARITY.md)** | Capability-by-capability matrix mapping shipped `M0–M10 / v0.3.0` features and planned volumetric FEM/FDTD & EDA tracks (`M11–M12`). | Tracking feature coverage |
| **[DEPENDENCIES.md](DEPENDENCIES.md)** | Complete dependency & license inventory (`[gui]`, `[gpu]`, `[ai]`, zero-dep Rust crate, Apache-2.0, MIT, BSD, LGPL-3.0, NVIDIA CUDA EULA). | Auditing licenses & redistribution obligations |
| **[RELEASE.md](RELEASE.md)** | `v0.3.0` versioning, `scripts/release.sh` gates, macOS `.dmg` / Homebrew / Windows portable (`-HostCuda`/`-BundleCuda`) / Linux `.AppImage` builds, SBOM, and checksums. | Cutting verified releases |
| **[ROADMAP.md](../ROADMAP.md)** & **[PLAN.md](../PLAN.md)** | Living milestone roadmap (`M0–M9+`, `v0.2.0`, and `v0.3.0` `AFB-11`–`AFB-15` shipped; upcoming `v0.4.0` M11 external Palace FEM / openEMS FDTD & PCB/enclosure/chip ecosystem; `v1.0+` M12 native Rust/GPU FEM & FDTD). | Planning upcoming features & releases |
| **[v0.2.0 Agent Implementation Plan](plans/v0.2.0/README.md)** | Audited master plan and 10 agent-ready specs (`AFB-01`…`AFB-10`) with fixed physics oracles, schema rules, and test matrices. | Reference specs for `v0.2.0` workbench features |
| **[AGENTS.md](../AGENTS.md)** | Mandatory contributor & AI agent engineering rules: headless boundary, honest refusals, EN/RU parity, and doc sync. | Modifying or extending EMFieldBench |
| **[SECURITY.md](../SECURITY.md)** & **[CODE_SIGNING_POLICY.md](../CODE_SIGNING_POLICY.md)** | Vulnerability reporting, download SHA-256 verification, offline privacy policy, and build provenance. | Security & compliance review |

---

## Recommended Reading Order by Role

- **Antenna / RF Engineer:** [USER_GUIDE.md](USER_GUIDE.md) → [VALIDATED_MODELS.md](VALIDATED_MODELS.md) → [HARDWARE_BENCHMARKS.md](HARDWARE_BENCHMARKS.md) → [NUMERICAL_CONVENTIONS.md](NUMERICAL_CONVENTIONS.md) → in-app **Docs (`F1`)**.
- **AI / MCP Automation User:** [USER_GUIDE.md](USER_GUIDE.md#10-ai-copilot--external-mcp-agents) → [AI_MCP.md](AI_MCP.md) → [CLI_REFERENCE.md](CLI_REFERENCE.md).
- **Production / DevOps / CI Engineer:** [CLI_REFERENCE.md](CLI_REFERENCE.md) → [BATCH_AND_PRODUCTION.md](BATCH_AND_PRODUCTION.md) → [RELEASE.md](RELEASE.md) → [VERIFICATION.md](VERIFICATION.md).
- **Contributor / Coding Agent:** [AGENTS.md](../AGENTS.md) → [ARCHITECTURE.md](ARCHITECTURE.md) → [MODULES_REFERENCE.md](MODULES_REFERENCE.md) → [ROADMAP.md](../ROADMAP.md).
