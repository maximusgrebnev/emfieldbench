# EMFieldBench — Matrix-Free Iterative Solves (M5, Strategy D)

Status: **delivered + measured on CPU (2026-12-21; wall-time column corrected
2026-12-22, register #37); `v0.3.0` (`AFB-12`) added `pws_operator.py` and
zero-dependency Rust native `matrix_free` matvec acceleration (`19.0×` on Apple
M5 / `22.8×` on Windows vs multi-core Python — see `docs/GPU_BASELINE.md` §1.5).**
Code: `src/emfieldbench/solver/matrix_free/` — GMRES core, tiled operator,
PWS operator, banded preconditioner, canonical backend (`solve --backend
matrix_free`). CLI `--backend matrix_free`; sweep works via
`sweep_frequencies(..., backend_name="matrix_free")`.

## 1. The discipline

The impedance matrix is **never materialized**: every matvec recomputes
row tiles of the SAME frozen formulation blocks the CPU reference and
the M3 GPU assembler share (`free_z_block` / `image_z_block`) — one
kernel source of truth, Z only ever exists as a row window. Loads stay a
diagonal vector (reference's `Z[s,s] += Z_load` semantics), the junction
elimination T is applied inside the operator (`y = T^H[(Z+L)(Tv)]`), and
the pipeline keeps every reference guard: same preflight, `C @ T = 0`
assertion, finiteness check, residual gate, provenance (precision label
`fp64-iterative`). Convergence is judged on the TRUE residual (a real
matvec at every restart) — the Givens estimate only stops inner loops.
A GMRES stall is a refusal (rc 2) naming the achieved residual and
budget, never a reported iterate.

The banded preconditioner reads Z's diagonals at O(N·bw) via
`efie.z_band` + `kernels.psi_pairs`. Anti-drift: the band is **byte-equal
to the dense assembly's diagonals** (all deck families), including the
ulp-level evaluation-order asymmetry the dense Z itself has (the zs
bracket evaluates `(a−b−c)+d` at (i,j) but `(a−c−b)+d` at (j,i)) — a
naive "mirror the upper triangle" band builder fails the gate.

## 2. Ground & feature envelope

| ground | operator | preconditioner | notes |
|---|---|---|---|
| free | ✅ matrix-free tiled | ✅ band | measured family |
| perfect (PEC image) | ✅ | ✅ | same block path |
| real + pec mode | ✅ | ✅ | `real_pec_h02` deck |
| real + sommerfeld | ❌ refused by name | ❌ | dense global remainder (M2d-B); hierarchical treatment still open (M6 scope) |
| junction decks | ✅ (T inside operator) | ⚠ band built from the dense reduced operator (those decks are small; T-folding of the band is M7) | loop_164 measured |

Precision: FP64 arithmetic only at M5 (reduced-mode Krylov awaits the
4090 Tensor Core measurements — MIXED_PRECISION §4). Outputs: zin +
currents, same as the reference.

## 3. The measured envelope (this machine)

### Iterations (test-pinned, measured 2026-12-21, unchanged)

λ/2 dipole, seg = N, radius scaled to keep the thin-wire guard Δ/a ≥ 8;
feed-column RHS; GMRES(m=30), rtol 1e-9, band LU half-width 12. Iters /
restarts per RHS (41–401 pinned exactly by `test_measured_envelope_map`):

| N | κ(Z) | GMRES none | GMRES jacobi | GMRES band12 |
|---|---|---|---|---|
| 41 | 4.0e2 | 21/1 | 21/1 | **4/1** |
| 101 | 1.7e3 | 360/12 | 360/12 | **6/1** |
| 201 | 4.7e3 | 1410/47 | 1410/47 | **7/1** |
| 401 | 1.7e4 | **stall** (3.4e-4) | stall | **10/1** |
| 801 | 6.1e4 | **stall** (1.1e-2) | stall | **12/1** (bench 2026-12-22, unpinned) |

Reading: unpreconditioned restarted GMRES does NOT scale on this
family (restart stagnation from N≈200); the band LU does — 4→12
iterations across a 20× size range, single restart. This is why
`matrix_free` defaults to `precond=band`: the matrix-free path is only
practical WITH a strong preconditioner, measured.

### Wall time — RETRACTED then re-measured (2026-12-22, register #37)

The original §3 carried `LU ms` / `band12 ms` columns claiming band12
GMRES "already faster than LU at N=801" (3.8 vs 7.7 ms). **That timing
column was an artifact of an unverified ad-hoc bench script** (its
GMRES timing loop omitted the matvec cost). Re-measured honestly
(same deck family, wall-clock, whole solve phase):

| N | assemble ms | dense LU ms | tiled matvec ms/iter | GMRES band12 wall ms | iters |
|---|---|---|---|---|---|
| 201 | 7.1 | 0.4 | 6.2 | 56.5 | 7/1 |
| 401 | 24.8 | 1.7 | 23.2 | 261.0 | 9/1 |
| 801 | 103.1 | 10.4 | 96.1 | 1331.3 | 12/1 |

The honest CPU picture: `matrix_free` is **not a CPU throughput win at
measured sizes** — it is ~130× slower than dense LU at N=801, because
each Python-level matvec recomputes O(N²) kernel entries (~150 ns per
entry) while LAPACK factorizes at ~1 ns per flop. The asymptotics
(matvec O(N²)·iters vs LU O(N³)) do eventually cross — measured
ratio GMRES/LU falls ~1/N, putting parity around N≈1e5 segments, which
is EXTRAPOLATION beyond the measured range and stated as such. What
`matrix_free` delivers today, measured: constant memory (no N×N
materialization, band O(N·bw)) and the operator foundation the GPU
matvec (M7) and the hmat exact-polish leg (M6) consume. Lesson
registered: wall-time claims get the same gate discipline as
numerical claims — pinned structurally by
`test_tiled_matvec_pays_recompute_cost_structurally`.

Conditioning (free_u201, measured): κ(Z) = 4.7e3; band12 → κ(M⁻¹A) =
**5.5** (≈850× reduction). Jacobi: κ(Z·D⁻¹) = 4.7e3 — **unchanged**
(register #35: Jacobi is measurably a no-op on wire-grid impedance
matrices; that is why it is not offered, and why its GMRES column above
matches `none` exactly).

Band width sensitivity (iterations, m=30):

| N | bw 4 | bw 8 | bw 12 | bw 16 | bw 32 |
|---|---|---|---|---|---|
| 101 | 9/1 | 6/1 | 6/1 | 5/1 | 4/1 |
| 401 | 19/1 | 12/1 | 10/1 | 8/1 | 6/1 |
| 801 | 60/2 | 19/1 | 14/1 | 12/1 | 8/1 |

Default bw=12: near-minimal iterations per unit of O(N·bw²) work.

Backend-measured map (pinned exactly in `test_measured_envelope_map`):
real_pec_h02 band 4/1; loop_164 (junction path) band 12/1; free_u41
none 21/1; free_u201 none 1385/47 (improved from 1410 after correcting
the inner Givens stop criterion from `/ beta` to `/ nb` so late restarts
terminate on the true global tolerance rather than over-iterating);
free_u401 none → refusal.

Warm start (gmres `x0=` hook): measured minimal change on this family —
1% frequency steps: cold 6 → warm 5 (u101, after `/ nb` inner-stop fix),
10 → 10 (u401); the hook stays for harder classes but no sweep-warm-start
is wired (register docstring in
`test_warm_start_is_measured_noop_on_this_class`).

End-to-end parity: matrix_free vs reference_dense on all six gate decks:
|ΔZin|/|Zin| < 1e-7, currents < 1e-6, identical provenance hash/formulation.

## 4. Traps recorded (both about the SOLVER, not the physics)

**#33 — right-preconditioning seeding.** Arnoldi must be seeded with the
RAW residual r₀ (Saad Alg. 10.5). Seeding with M⁻¹r₀ while applying
A·M⁻¹ produces an invalid Krylov problem that converges HAPPILY on its
internal residual (2e-10 measured) while the true error stays 1.0 —
silent wrong answer, caught only because this codebase re-checks the
true residual externally. Pinned by `test_right_precond_seeding_pitfall`
(the broken variant is re-implemented in the gate to prove its silence).

**#34 — refuted debugging claim: "loss of orthogonality caused the band
stalls".** Production Arnoldi reorthogonalizes (second MGS pass,
standard insurance), and during development the stalls looked like
false happy-breakdowns. Control test: single-pass MGS with CORRECT
seeding converges on the same decks (u201/u401: restart 1). The stalls
were entirely #33. Reorthogonalization stays (cheap: measured identical
iteration count, 7 on u201 band12) but the attribution is REFUTED and
pinned both ways in `test_reorthogonalization_is_iteration_neutral`.

## 5. GPU (M7) port path

`ImpedanceOperator` consumes the xp-parameterized frozen blocks — the
same call the M3 GPU assembly uses — so the port is: host arrays to
device once, matvec = tiled blocks on device, gmres temporaries on
device, band LU stays host (or cusolver banded). Transfer accounting
follows GPU_BASELINE. The banded LU factor-cache (LAPACK zgbtrf/zgbtrs
instead of per-call solve_banded) lands with the port. No throughput
claims before the 4090 runs; the CPU iteration law above (§3) is the
prediction the GPU run must confirm or refute.
