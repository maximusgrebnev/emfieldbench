# EMFieldBench — Hierarchical Low-Rank Operator (`hmat` — M6 Wire + `AFB-13` 40k-Edge 3D RWG)

Status: **M6 single-level wire prototype (§1–§6) + `v0.3.0` (`AFB-13`)
multi-level symmetric 40k-edge 3D RWG H-Matrix (§7, Rust ABI v3 + near-block
ILU GMRES + `AutoBackend` overflow routing), both shipped and measured.**
Code: `src/emfieldbench/solver/hmat/` (`aca.py`, `partition.py`, `pws_operator.py`,
`rwg_operator.py`) and `native/emfieldbench_native/src/rwg_hmat.rs`.
§1–§6 preserve the original M6 wire measurement record; see **§7 below** for the
production `v0.3.0` 3D RWG H-Matrix solving 469-element / 39,790-edge AESAs in
`35.6 s` (`2.71 GB` vs `25.33 GB` dense).

## 1. Construction

- **Partition**: median-split octree over segment midpoints, leaves of
  ≤ `block_size` segments; bounding boxes over segment ENDPOINTS.
- **Far/near split** (admissibility): center distance ≥ `eta`·(r_p + r_q).
- **Near blocks**: exact dense, built via `efie.z_pair` — the byte-equal
  pairwise entry evaluator (same frozen evaluation order as the dense
  assembly, M5 register-adjacent gates; diagonal blocks are therefore
  never approximated — the near field is exactly where a low-rank
  surrogate would lie).
- **Far blocks**: weak ACA (Bebendorf), complex pivots, rank per block
  to `tol`·|first pivot|, cap `max_rank`. Entry access is the same
  `z_pair` callback — the approximation is made against the FROZEN
  matrix entries.
- **Solve**: GMRES(m=30) + band LU (M5 machinery) on the APPROXIMATE
  operator, then **polish GMRES on the EXACT matrix-free operator**
  warm-started, then the residual gate on the EXACT operator.
  Precision label `fp64-hmat`.

The design invariant (the M4 discipline lifted from precision to
algorithm): **the approximation can never reach the reported answer.**
An over-aggressive setting costs polish iterations or refuses; the
final residual gate has reference semantics. Pinned by
`test_polish_gate_is_computed_against_exact_operator` and
`test_degenerate_approximation_answer_still_exact` (max_rank=1: far
blocks crippled, saturation warning fires, Zin still matches the
reference to 1e-9).

## 2. Register #36 — the ACA stop tolerance is NOT an error bound

Measured (free_u401, block 32, tol 1e-6): at eta = 1 every far block
reports its stop estimate ≤ 1e-6 while the TRUE matvec error against
the dense assembly is ~1e-3..1e-2. The stop scale is the first
candidate-row pivot (weak ACA's random candidate subset underestimates
the block norm) and barely-separated blocks are not low-rank at all.
The accuracy knob is ADMISSIBILITY (eta), not the stop tol. Per-block
`stop_reason`/`stop_ratio` are audit evidence, never accuracy claims.
Gate: `test_eta_accuracy_ladder_measured`.

## 3. Measured accuracy + rank (this machine, 2026-12-21)

free_u401, tol 1e-6; matvec error = max|A_h v − A v|/max|A v|,
random v; rank = far-block rank min/mean/max:

| eta | B=32 err | B=32 rank | B=64 err | B=64 rank | B=128 err | B=128 rank |
|---|---|---|---|---|---|---|
| 1.0 | 2.7e-3 | 3.8 (max 7) | 1.4e-2 | 4.5 (max 7) | 4.7e-2 | 5.4 (max 7) |
| 2.0 | 3.3e-11 | 3.4 (max 5) | 2.5e-10 | 3.8 (max 5) | 5.5e-14 | 4.0 (max 4) |
| 4.0 | 6.5e-13 | 3.1 (max 4) | 7.2e-14 | 3.2 (max 4) | — (no far blocks) | — |

Physics result (the MLFMA premise, validated on OUR matrices): far
blocks of the frozen pulse-basis impedance matrix are genuinely
low-rank — **rank 4–7 for 1e-6 relative entry accuracy**, essentially
block-size independent, and admissibility (eta) drives accuracy 11
orders. A single far block (max separation, B=64, eta=2): rank 5,
entry error 1.6e-7 rel — note it sits near the stop tol scale, another
face of register #36.

Backend defaults (measured sweet spot for electrically small decks):
`block_size=128, eta=2.0, tol=1e-6, max_rank=64`.

## 4. Measured costs and scaling

Single-level (tol 1e-6, B=128, eta=2, free 2 m dipoles; build is pure
Python — treat every wall time here as an upper bound that a native
build could only improve):

| N | blocks | near/far pairs | rank max | matvec err | build s | hmat MB (dense MB) | hmat mv ms (tiled-recompute ms) |
|---|---|---|---|---|---|---|---|
| 401 | 4 | 14/2 | 4 | 5.5e-14 | 0.03 | 2.3 (2.6) | 0.04 (23) |
| 801 | 8 | 28/36 | 5 | 1.3e-11 | 0.25 | 4.9 (10.3) | 0.15 (86) |
| 1601 | 16 | 54/202 | 5 | 1.7e-11 | 1.1 | 10.9 (41.0) | 0.67 (348) |
| 3201 | 32 | 120/904 | 5 | — | 4.5 | 28.2 (163.9) | 2.7 (1302) |
| 6401 | 64 | 234/3862 | 5 | — | 15.1 | 70.3 (655.6) | 9.2 (5017) |

(“tiled-recompute” = the M5 matrix-free matvec: same answer, but Z is
rebuilt every call. hmat pays O(N·B + (N/B)²·r·B) ONCE at build. The
N=401 recompute figure is from the λ/2 Δ/a≥8 deck of the register #37
truth run; the 801+ rows are this table’s ladder deck (6401 from the
first ladder run — same numerics, earlier code snapshot). At 6401 the
band-12 GMRES needed 360 iterations on BOTH operators (κ outruns
half-width 12 — see the bw-ceiling note) and the approximate answer
sits at 1.5e-6 vs the exact solve. The far-block RANK stays at 5 from
N=401 to 6401 — the low-rank far field is size-stable, which is the
multilevel-feeding observation.)

End-to-end full solve (all three backends, same decks, discretize →
answer; hmat: GMRES(m=30) rtol 1e-9, band 12, two-stage):

| N | reference_dense wall s | matrix_free wall s | hmat wall s (iters approx+polish) |
|---|---|---|---|
| 801 | 0.12 | 1.66 | **0.49** (14+0) |
| 1601 | 0.46 | 9.86 | 14.4 (25+30) |
| 3201 | 1.87 | 163.3 | **46.5** (120+30) |

Honest reading (pre-registered predictions vs measurement):

- **Memory: real win** — 5.8× below dense at N=3201, 9.3× at 6401,
  growing ~O(N) against dense O(N²).
- **Matvec after build: 545× cheaper than matrix-free recompute**
  at N=6401 (9.2 ms vs 5017 ms). THIS is the hierarchy’s CPU payoff.
- **But CPU wall time still belongs to LAPACK at all measured N**:
  reference_dense wins at every size measured (1.9 s at 3201 where
  the iterative paths need 47–163 s). Python-level kernel evaluation
  (~450 ns per entry per matvec) against LAPACK (~ns per flop) is the
  wall; the asymptotic matvec-vs-LU crossover extrapolates to
  N ~ 1e5+ segments — EXTRAPOLATION, stated as such (register #37
  discipline). The GPU port (M7) is what turns the hmat matvec
  economics (build once, reuse 30–150×) into wall time.
- **hmat vs matrix_free crossover is MEASURED-BRACKETED between
  N=1601 and 3201**: hmat loses at 1601 (14.4 vs 9.9 s — build + the
  30-iteration exact-polish leg), wins 3.5× at 3201 (46.5 vs 163.3 s).
- **Warm polish: free only when the approximation already met rtol**
  (N=801: polish 0 iterations, answer error 4.4e-10); when the
  approximate solution was 2.6e-7 off (1601/3201) the exact-operator
  GMRES still spent a FULL m=30 cycle — no partial credit measured
  (register #35 iteration-no-op family, now at algorithm level).
- **Band width ceiling**: band-12 iterations grew to 120 at N=3201
  (κ growth outruns half-width 12; the M5 bw table was measured only
  to N=801). A bw policy vs N is M7 bake-off material.

Backend two-stage solves at small decks (block 16, eta 2): free_u41
4+0 iterations (approx + polish), free_u101 6+6, real_pec_h02 4+0;
|ΔZin|/|Zin| vs reference: 2.7e-10 / 1.2e-13 / 1.0e-11.

## 5. Envelope and refusals

| case | behavior |
|---|---|
| 3D RWG metallic surfaces (`rwg_operator.py`, up to 40k+ edges) | ✅ `AFB-13` multi-level symmetric Rust ABI v3 H-Matrix + near-block ILU GMRES (see §7; auto-routed by `AutoBackend` above `max_surface_rwg_edges`) |
| free / perfect / real+pec (wires) | ✅ hmat path |
| real + sommerfeld | refused by NAME (dense global remainder, M2d-B — not a pairwise 1/R family; hierarchical treatment open) |
| junction decks | refused → use `matrix_free` (band of dense reduced operator; hmat reduced-band is M7) |
| precision ≠ fp64 | refused (reduced-mode hierarchy awaits 4090 measurements) |
| approx-stage GMRES stall | rc 2 refusal naming the residual + eta/tol guidance |
| polish-stage stall | rc 2 refusal ("use 'matrix_free' directly") |
| rank cap hit | ANSWER still exact (polish), WARNING in diagnostics + `rank_saturated` audit flag |

## 6. M7 decision inputs (what this prototype was FOR)

1. Far-block rank law measured: r ≈ 4–7 (tol 1e-6) for a 1-D wire —
   supports the addition-theorem-free H approach; MLFMA-class
   translation ranks should be comparable.
2. eta is the accuracy knob; the ACA stop is not a bound (#36) — any
   production path must keep the exact-verification leg or a posteriori
   residual gates.
3. Single level ≈ constant-factor only; next candidates in cost order:
   (a) native (numpy-vectorized or GPU) block build to kill the
   Python overhead, (b) multilevel nesting for the far term, (c)
   cross-skeleton (H^2/MLFMA) to kill the O(N²/B) far-block storage.
4. Band-LU preconditioner remained the iteration anchor (κ(M⁻¹A)=5.5,
   M5) — hmat does NOT replace the preconditioner; it replaces the
   matvec operator.

---

## 7. Multi-Level 3D Surface RWG H-Matrix (`AFB-13`, Verified 2026-12-31)

`AFB-13` extends `HmatBackend` (`--backend hmat`) to native solid 3D metallic
surfaces (`AFB-EFIE-RWG-3D-1.0`) via a **multi-level balanced spatial binary
cluster tree**, **complex-reciprocity symmetry** ($Z = Z^T$, cutting build
time and RAM in half), **native Rust ABI v3 ACA + lock-free multi-threaded
matvec** (`native/emfieldbench_native/src/rwg_hmat.rs`), and a **zero-extra-eval
sparse near-block ILU preconditioner** (`emfb_rwg_hmat_extract_near_topk` +
`spilu(MMD_AT_PLUS_A)`, with Block-SGS / Block-Jacobi options).

- **Honest memory cap & dense guard lifting:** `hmat` lifts the dense
  `max_surface_rwg_edges` cap and instead checks upfront compressed H-Matrix
  memory against host RAM (`0.80 × system RAM`, or `memory_cap_bytes` in
  `options.extra`), refusing honestly via `ModelGuardError` before allocation
  if compressed storage would exceed the cap. `AutoBackend` (`--backend auto`)
  automatically routes 3D surfaces exceeding `max_surface_rwg_edges` to `hmat`.
- **Overlapping Dense vs. H-Matrix Parity (`tests/test_rwg_hmat_solver.py`):**
  - `leo_ku_hex_aesa_19el` (`M = 1,600`): `rel |ΔZin| = 1.37e-4` (`< 1e-3`),
    `|ΔGmax| = 0.0004 dB` (`< 0.02 dB`), `26` GMRES iters (`0.309 s`), `2.00×`
    compression (`20.5 MB` vs `41.0 MB` dense).
  - `ka_sotm_array_tapered` (`M = 2,657`): `rel |ΔZin| = 1.46e-4` (`< 1e-3`),
    `|ΔGmax| = 0.0012 dB` (`< 0.02 dB`), `40` GMRES iters (`0.783 s`), `2.42×`
    compression (`46.7 MB` vs `113.0 MB` dense).
  - `spacecraft_leo_dra_37el` (`M = 3,250`): `rel |ΔZin| = 7.54e-5`,
    `|ΔGmax| = 0.0002 dB`, `33` GMRES iters (`0.887 s`), `2.33×` compression.

### Measured Large-`M` 3D RWG Scaling Ladder (Apple M5 10-Core, Rust ABI v3)

Hexagonal Ku-band AESA (`hex_patch_aesa`, `n_rings = 3 .. 12`, `tol = 1e-5`,
`eta = 1.5`, `max_rank = 64`, near-ILU `k = 48`, GMRES `rtol = 1e-5`):

| `n_rings` (Elements) | `M` (RWG Edges) | Total Wall Time | Build / Precond / Solve | GMRES Iters | H-Mat RAM | Dense RAM | Compression | Relative Residual |
|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 3 (37-el) | 3,124 | **0.81 s** | `0.48 s / 0.21 s / 0.11 s` | 31 | **65.1 MB** | 156.2 MB | **2.40×** | `9.51e-6` |
| 5 (91-el) | 7,702 | **2.82 s** | `1.24 s / 1.05 s / 0.50 s` | 42 | **264.9 MB** | 949.1 MB | **3.58×** | `7.87e-6` |
| 7 (169-el) | 14,320 | **6.53 s** | `2.21 s / 3.12 s / 1.15 s` | 51 | **666.4 MB** | 3,281.0 MB | **4.92×** | `8.34e-6` |
| 9 (271-el) | 22,978 | **13.99 s** | `4.04 s / 7.13 s / 2.75 s` | 61 | **1,270.1 MB** | 8,447.8 MB | **6.65×** | `9.10e-6` |
| 12 (469-el) | **39,790** | **35.57 s** | `8.01 s / 20.22 s / 7.20 s` | **76** | **2,709.1 MB** | **25,331.9 MB** | **9.35×** | `8.94e-6` |

*(Windows 11 + RTX 4090 cross-host timings will be appended on the next
Windows verification run; Apple M5 numbers above are live-measured 2026-12-31.)*
