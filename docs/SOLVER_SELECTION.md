# EMFieldBench — Solver Selection & `--backend auto` Policy

> **Status (`v0.3.0` update):** The M7 CPU wire bake-off table below (§1) is preserved
> verbatim as the historical baseline for `AFB-EFIE-PULSE-1.0`. Since M7, **live Apple M5
> Metal & RTX 4090 CUDA FP64 benchmarks** (`docs/GPU_BASELINE.md` §1.5), **Rust native
> CPU kernels** (`AFB-12`, accelerating Sommerfeld `Q` by **70×–162×** and RWG by
> **12×–23×**), **multi-level 40k-edge 3D RWG `hmat`** (`AFB-13`,
> `docs/HIERARCHICAL.md` §7), **native dielectric/substrate solvers** (`pmchwt_rwg`,
> `multilayer_25d_mom`, `AFB-15`), and the **GUI solver/auto picker** have all shipped.
> Code: `solver/selection.py` (`AutoBackend` + `decide_backend`), `analysis/bakeoff.py` +
> `emfieldbench bakeoff`.

Every rule below cites the measurement it comes from — several of
which refuted our own earlier expectations (#35 Jacobi no-op, #37 the
retracted matrix_free wall-time claim). That is what makes the table
trustworthy: it encodes what the machines did, not what the
asymptotics promised.

## 1. The measured dashboard (all six committed decks, one command each)

Wall ms = min over 1 warmup + 3 timed full solves (discretize →
answer), this machine; `dZin` = |ΔZin|/|Zin| vs reference_dense
(nec2c: comparison only — never parity-gated, docs/NEC_ADAPTER.md §3).
Iteration/audit numbers live in the JSON artifacts.

| deck | reference | mixed fp32 | matrix_free | hmat | nec2c (external) |
|---|---|---|---|---|---|
| free_u41 | **0.36** | 0.39 (dZin 1.1e-14) | 3.2 (dZin 7.5e-11) | 2.2 | 5.0 |
| free_u201 | **5.4** | 5.3 (6.1e-13) | 48.9 (3.3e-11) | 18.5 | 9.4 |
| free_u401 | **21.0** | 20.6 (1.3e-11) | 243.6 (1.3e-11) | 75.1 | 26.9 |
| real_pec_h02 | **0.72** | 0.78 (1.7e-14) | 7.1 (8.7e-14) | 4.6 | refused — GN-0 NAN limit (register #31) |
| loop_164 (junction) | **3.9** | 4.1 (1.3e-12) | 52.4 (3.8e-12) | refused (junction band = M7+ scope) | 7.4 |
| sommerfeld_u41 | 418.0 (quadrature) | 420.3 (1.3e-14) | refused by name | refused by name | **12.8** |

Reading:

- **Dense FP64 wins CPU wall time everywhere it fits** — at every N
  measured from 41 to 3201 (HIERARCHICAL §4 extends this: reference
  1.87 s vs hmat 46.5 s vs matrix_free 163 s at N=3201). The
  iterative/hierarchical paths exist for the out-of-capacity memory
  regime and as the GPU operator foundation.
- **mixed fp32 ≈ dense speed** (factorization still dominates; refine
  2–3 iterations) but dZin ≤ 1.3e-11 everywhere — same answer class,
  no CPU win yet; the speed play is the 4090 Tensor Core runbook
  (MIXED_PRECISION §4).
- **hmat is the CPU iterative winner** (1.5–3.2× over matrix_free even
  at small N now, more at large N) and the memory path (9.3× less
  than dense at N=6401).
- **Sommerfeld is where the external engine pays**: nec2c computes in
  12.8 ms what AFB's dense surface-integral quadrature needs 418 ms
  for — same physics family, documented convention drift, NOT
  cross-parity-gated. AFB's own Sommerfeld speed is a documented
  follow-on (quadrature caching/cut-off, open work).

Regenerate any artifact:
`emfieldbench bakeoff benchmarks/bakeoffs/decks/<deck>.emfb.json --out <file>`
(JSON schema `emfieldbench/bakeoff@0.1`: env block with platform +
numpy/scipy versions + dense cap, per-entry min/median wall, refusal
status by exception TYPE — refusals are data, harness bugs are the
only raises). Wall times are never test-pinned; the harness STRUCTURE
is (test_m7_selection.py).

## 2. The policy (`solve --backend auto`)

Deterministic pre-decision from model features (`solver/selection.py:AutoBackend.solve()`)
— no runtime surprise fallbacks; every answer carries `diagnostics["auto_selection"]`
(chosen backend + reason string + feature audit).

### 3D Surface, Dielectric & Multilayer PCB Routing (evaluated first)

| condition (`antennas[].surface` present) | choice | why (source) |
|---|---|---|
| `dielectric_dra` or `substrate.model == "pmchwt_3d"` | `pmchwt_rwg` | Coupled `(J_s, M_s)` homogeneous 3D dielectric MoM (`AFB-15`) |
| `substrate.model == "multilayer_25d"` | `multilayer_25d_mom` | Arbitrary $L$-layer grounded PCB MPIE (`AFB-15`) |
| metallic 3D surface with RWG edges `M > max_surface_rwg_edges` | `hmat` | Multi-level Rust ABI v3 3D RWG H-Matrix (`AFB-13`, up to 40k+ edges) |
| metallic 3D surface within dense RWG cap | `rwg_surface` | Dense FP64 RWG EFIE (Rust native CPU multi-core; GUI defaults to `gpu_metal` / `gpu_dense` when configured) |

### Wire-Model Routing (`decide_backend()`)

| condition (measured wire envelope) | choice | why (source) |
|---|---|---|
| precision ≠ fp64, fits dense | `mixed_dense` | M4 measured envelope; FP64 fallback inside on envelope miss |
| precision ≠ fp64, out of dense cap | **refuse by name** | reduced modes are dense-class; iterative paths are FP64-only (MIXED_PRECISION §4) |
| sommerfeld ground | `reference_dense` (dense cap then applies) | matrix_free/hmat refuse the remainder BY NAME (MATRIX_FREE §2, HIERARCHICAL §5) |
| fits dense cap (16·N² ≤ 4 GiB) | `reference_dense` | measured wall-time king at all measured N (HIERARCHICAL §4 + #37) |
| out of cap, junctions | `matrix_free` | the only iterative path with junction support (dense-reduced band) |
| out of cap, no junctions | `hmat` | measured iterative winner: 46.5 s vs 163.3 s at N=3201; memory ~O(N) |

The delegate's provenance is kept verbatim — `auto` never claims
authorship of a solve it did not perform. Gates pin each branch
(policy table, out-of-cap routing via cap override, refusal branch,
audit trail, sweeps).

## 3. Historical M7 Notes & `v0.3.0` Status

- **Live GPU & Rust measurements landed (`GPU_BASELINE.md` §1.5 & §5):**
  Apple M5 Metal (`26×–48×` vs 1T) and RTX 4090 CUDA FP64 (`67×–88×` vs 1T,
  `rel |ΔZin| ~ 1e-14`, plus CUDA Mixed-Precision IR for `M ≥ 2048`) are
  measured and reproducible via `uv run python scripts/bench_mac_desktop.py`.
  Rust native kernels (`AFB-12`) cut Sommerfeld `Q` time by **70×–162×** and
  accelerate 3D RWG (`12×–23×`) and `matrix_free` (`19×–23×`) on CPU-only hosts.
- **Dense-vs-iterative crossover:** On CPU thin wires, dense LU stays fastest
  within RAM; for large 3D RWG arrays (`M > max_surface_rwg_edges`, default
  `8,500`), multi-level Rust `hmat` (`AFB-13`) solves up to `39,790` edges
  in `35.6 s` (`2.71 GB` vs `25.33 GB` dense).
- **GUI integration:** The desktop workbench exposes `auto` alongside all
  explicit backends and displays the active auto-policy reason string directly
  in the Solve Results summary.
