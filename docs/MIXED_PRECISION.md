# EMFieldBench — Mixed Precision & Tensor Cores (M4, Strategy C)

Status: **CPU numerics core (`mixed_dense`) delivered + measured; CUDA
`complex64` LU + `FP64` iterative refinement (`solve_device_mixed_ir`,
$M \ge 2{,}048$) landed in `AFB-13` (`docs/GPU_BASELINE.md` §5); TF32/BF16
Tensor Core matmul modes remain open.** Code: `src/emfieldbench/solver/
mixed_precision/` (numerical core) + `solver/mixed_dense/` (canonical
backend, `solve --backend mixed_dense --precision <mode>`) +
`solver/gpu_dense/backend.py`.

## 1. The discipline

Reduced mode ONLY for the factorization. Residuals are always FP64
against the original frozen-assembly Z; refinement iterates until the
FP64 residual target (1e-12 rel) or honestly falls back to a direct FP64
solve — flagged in `diagnostics['solver_extra']` (mode, per-iteration
history, iterations, fallback flag). That audit trail *is* the promotion
record: "only promote modes that pass all engineering checks"
(PLAN.md §4 C) is enforced by data, not vibes. Provenance records
precision as `<mode>+fp64_refine`.

Mode storage on CPU is exact mantissa quantization of FP32 (TF32: 10
explicit bits, BF16: 7, RNE — same value quantization a Tensor Core
input conversion performs; FP16 via the real dtype; `split_fp32` = real
2N×2N block representation, algebraically identical to the complex
solve, pinned by a 1e-12 identity gate).

## 2. The measured envelope (this machine, 2026-12-21)

Decks: `free_u41` = λ/2 dipole free space (N=41); `real_pec_h02` = same
wire at h = 0.02λ over real ground (PEC-image Z, N=45) — feed-column
RHS. Refinement target 1e-12, budget 60 iters, stall guard (4 iterations
without 10% improvement → fallback). κ = `np.linalg.cond(Z)` FP64.

| deck | mode | κ | raw rel residual | iters | final | fallback |
|---|---|---|---|---|---|---|
| free_u41 | fp32 | 399.1 | 1.22e-06 | 2 | 3.55e-15 | no |
| free_u41 | tf32 | 399.1 | 1.66e-03 | 6 | 6.22e-13 | no |
| free_u41 | fp16 | 399.1 | 1.66e-03 | 6 | 6.22e-13 | no |
| free_u41 | bf16 | 399.1 | 1.91e-02 | 23 | 5.99e-13 | no |
| free_u41 | split_fp32 | 399.1 | 3.19e-06 | 2 | 3.55e-15 | no |
| real_pec_h02 | fp32 | 792.8 | 2.37e-06 | 2 | 7.11e-15 | no |
| real_pec_h02 | tf32 | 792.8 | 1.30e-03 | 6 | 1.07e-13 | no |
| real_pec_h02 | fp16 | 792.8 | 1.30e-03 | 6 | 1.07e-13 | no |
| real_pec_h02 | bf16 | 792.8 | 3.75e-02 | **60** | 7.11e-15 | **yes → FP64** |
| real_pec_h02 | split_fp32 | 792.8 | 3.89e-06 | 2 | 5.33e-15 | no |

Reading: raw (unrefined) error tracks significand width (fp32 ~1e-6,
tf32=fp16 ~1.3–1.7e-3, bf16 ~2–4e-2); refinement converges for every
mode/κ product with κ·ε_mode ≲ 0.3 per iteration; bf16 on the
near-ground deck (κ·ε ≈ 0.76/iter) exhausts the budget and FALLS BACK —
the returned solution is still FP64-exact, but the mode is NOT promoted
for that problem class. End-to-end proof: `mixed_dense --precision fp32`
on the bench-009 deck returns the pinned FP64 Zin
(102.077243 + 60.940487j) — refinement erases the mode difference
entirely.

## 3. Refuted expectation (negative-results rule)

**"A higher-κ deck must contract strictly slower for the same mode"** —
REFUTED by measurement: tf32 contraction is 0.028/iter (free u41,
κ=399) vs 0.022/iter (near-ground, κ=793) — the κ·ε_mode heuristic
bounds the worst case but does not ORDER decks; the quantization-error
structure δA (not κ alone) sets the constant. bf16 DOES show deck
ordering (0.30 vs 0.76/iter) — which is why the envelope map is built
from MEASURED deck×mode tables (`test_real_z_envelope`), never
extrapolated from κ.

## 4. GPU Mixed-Precision Status & Tensor Core Runbook

In `v0.3.0` (`AFB-13`), `gpu_dense` gained on-device **`complex64` LU + `FP64`
iterative refinement** (`solve_device_mixed_ir` in `solver/gpu_dense/backend.py`,
active for $M \ge 2{,}048$ or `solve_precision="mixed_ir"`, verified to
`rel_err = 2.89e-14` in 2 IR steps — see `docs/GPU_BASELINE.md` §5). Lower-bit
cuBLAS **TF32 / BF16 Tensor Core** matmul accumulation modes remain refused on
purpose until measured against the same parity discipline:
1. reproduce this deck×mode table with REAL TF32/BF16 kernels
   (`cupy.matmul` TF32 flags; compare against the CPU emulation — any
   deviation is an accumulation-order finding worth its own row);
2. mixed-precision factorization (FP16/BF16 storage + FP32 solve) and
   refinement iteration counts on device (expect the same κ·ε law — if
   it differs, that is a headline finding);
3. speed-vs-accuracy payoff per mode: factorization time at reduced
   precision vs refinement overhead — the promotion decision at M7.
Until then: no throughput claims, and `docs/GPU_BASELINE.md §4`
refusals stay in force.

## 5. Envelope & refusals

Modes: `fp32 | tf32 | fp16 | bf16 | split_fp32` (zin/currents, same
discretization guards as the reference). `fp64` belongs to
reference_dense (which now points at mixed_dense instead of "planned").
Outputs beyond zin/currents: same envelope as the reference. Reduced
modes never change the FROZEN formulation: Z assembly stays FP64
(sha256-pinned, `tests/test_m3_gpu_dense.py::FROZEN_Z_SHA256`).
