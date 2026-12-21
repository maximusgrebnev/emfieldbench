# AntFieldBench — Solver Selection: the M7 Decision Report

Status: **decision table + `--backend auto` policy + reproducible
bake-off dashboard, all delivered and measured (CPU, this machine,
2026-12-22).** The GPU column is an honest refusal until the 4090 runs
(docs/GPU_BASELINE.md §3). Code: `solver/selection.py` (policy),
`analysis/bakeoff.py` + `antfieldbench bakeoff` (dashboard generator),
artifacts under `benchmarks/bakeoffs/`.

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
`antfieldbench bakeoff benchmarks/bakeoffs/decks/<deck>.afb.json --out <file>`
(JSON schema `antfieldbench/bakeoff@0.1`: env block with platform +
numpy/scipy versions + dense cap, per-entry min/median wall, refusal
status by exception TYPE — refusals are data, harness bugs are the
only raises). Wall times are never test-pinned; the harness STRUCTURE
is (test_m7_selection.py).

## 2. The policy (`solve --backend auto`)

Deterministic pre-decision from model features — no runtime surprise
fallbacks; every answer carries `diagnostics["auto_selection"]`
(chosen backend + reason string citing the table above + the feature
audit: N, dense Z bytes vs cap, junction rows, ground modes,
precision).

| condition (measured envelope) | choice | why (source) |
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

## 3. What `auto` is NOT (yet)

- **Not frequency-geometry aware beyond the classes measured.** The
  dense-vs-iterative crossover on CPU is a MEMORY boundary, not a
  size boundary — that is the #37 finding; there is no measured CPU
  size at which the iterative paths win wall time yet (they would
  need native/GPU matvecs).
- **No GPU preference logic** until the 4090 bake-off (PLAN §12.2:
  performance rules are only registered as frozen measurements).
- **No band-width / block-size auto-tuning**: band 12 and B=128/eta 2
  are the measured defaults; the band-width ceiling at N=3201 (120
  iterations) says a bw-vs-N policy is needed — M7+ open item.
- The MMANA-GAL-style "automatic strategy selection" FEATURE_PARITY
  row stays PARTIAL: the proposal here is the policy + evidence;
  making `auto` the default UX (GUI picker showing the reason string)
  lands with the GUI milestone.

## 4. M7 decision inputs recorded for the GPU milestone

The same bake-off on the 4090 must report (and this document ingest as
frozen measurements): gpu_dense vs reference crossover N, mixed-mode
Tensor Core throughput vs the CPU dZin column, the matrix-free/hmat
device matvec per the port paths in MATRIX_FREE §5 and HIERARCHICAL §6,
and the resulting updated policy table. Until then the GPU column in
every dashboard reads `refused_not_implemented` — never a silent CPU
substitution.
