# EMFieldBench — M1–M2 Validation Report (Historical Ledger)

> **Note (`v0.3.0`):** This document preserves the foundational M1–M2 thin-wire
> (`AFB-EFIE-PULSE-1.0`) validation ledger verbatim. For `v0.3.0` 3D RWG,
> PMCHWT dielectric, 2.5D multilayer PCB, Rust/GPU parity, and the 9 SHA-256
> measured-hardware cards, see [HARDWARE_BENCHMARKS.md](HARDWARE_BENCHMARKS.md),
> [VALIDATED_MODELS.md](VALIDATED_MODELS.md), and [GPU_BASELINE.md](GPU_BASELINE.md).

**Milestone M1 gate** (PLAN.md §6, M1 row): straight thin wires, one explicit
EFIE formulation, basis/testing, PEC/free-space ground, defined feed, dense
complex FP64 assembly and solve — confirmed by analytical references,
self/near-term tests, convergence, power/reciprocity checks, tamper tests, a
documented size envelope, and benchmark cards 001–003 within card tolerances.

**Formulation:** `AFB-EFIE-PULSE-1.0` — MININEC/NEC pulse-class thin-wire EFIE
(e^{+jωt} phasors, peak values, SI). Full specification, guards, and the
refuted-variants register: `docs/NUMERICAL_CONVENTIONS.md` (v1 M1-freeze).
Independent oracle: `validation/m1_frozen_v3.py` (frozen prototype, byte-identical
vendor copy, sha256 `683e0e54…f1482`).

**Measurement environment:** CPython 3.12.16 (uv venv), macOS 27.2.1 arm64
(Apple Silicon), NumPy 2.5.5, dense LAPACK. CPU-only — M1 is strictly CPU FP64
by design (PLAN.md: RTX 4090 work starts M3). All numbers below are
reproducible with the commands in `validation/README.md`.

---

## 1. Gate checklist → evidence

| M1 gate item | Evidence | Status |
|---|---|---|
| One explicit EFIE formulation, basis/testing | AFB-EFIE-PULSE-1.0, NUMERICAL_CONVENTIONS §4–§5 | ✅ FROZEN |
| Straight thin wires, PEC/free ground | kernels + image theory; Z-symmetry incl. PEC ≤ 1e-12 Ω | ✅ §3 |
| Defined feed (delta-gap) | V = 1 on centre segment, gap = centre-segment width | ✅ §3 |
| Dense complex FP64 assembly + solve | `ReferenceDenseBackend`; residual gate ‖Zr·Jr−Vr‖/‖Vr‖ ≤ 1e-6 | ✅ §2 |
| Analytical references | short-dipole oracle (6.6e-5 rel), quadrature Σw = 4π, self-term closed form | ✅ §4 |
| Self/near-term tests | unified coincidence kernel; E0 ≡ B0 bit-identity *(M2b: superseded — see §8 note 5)*; guards §7 | ✅ §6 |
| Convergence | dipole ladder N = 41 → 2561, monotone | ✅ §5 |
| Power / reciprocity checks | power balance ≤ 1.3e-4 Ω; Z-symmetry; monopole image identity | ✅ §3 |
| Tamper tests | model_hash verify, duplicate-wire refusal, 4-GiB preflight refusal, M2 guards | ✅ §6 |
| Documented size envelope | §5 table: N = 2561 ≈ 1 s, Z 100.1 MiB, peak 757.3 MiB | ✅ §5 |
| Cards 001–003 within tolerance | v2 cards, `emfieldbench bench` rc 0, deltas 0.000e+00 | ✅ §7 |

Test suite: **131 passed** (`uv run pytest -q`), of which
`tests/test_m1_numerics.py` = 38 M1 numeric gates, `tests/test_cli.py` = 24,
`tests/test_benchmark_cards.py` = 17, `tests/test_schema.py` = 33, plus
constants/protocol/GUI. Lint clean: `uv run ruff check src tests`.

---

## 2. Structural fidelity: repo backend vs frozen prototype

The repo `ReferenceDenseBackend` (modular: `formulation/`, `operators/`,
`solver/reference_dense/`) must reproduce the **frozen prototype**
`validation/m1_frozen_v3.py` — written during the formulation research phase
and never refactored against repo code — on all three v2 cards.

**Gate:** |Δ| ≤ 1e-8 Ω per complex component. **Measured (worst 3.962e-9 Ω): PASS.**

| Card | Repo Zin [Ω] | Prototype Zin [Ω] | \|Δ\| [Ω] | Time repo/proto [s] |
|---|---|---|---|---|
| 001 half-wave dipole (N=1281, free, C0) | +79.795716877035 +46.454192619155j | +79.795716876828 +46.454192615199j | 3.962e-9 | 0.242 / 0.224 |
| 002 λ/4 monopole, PEC (N=641, B0) | +39.877805257142 +23.238163098706j | +39.877805257113 +23.238163097684j | 1.023e-9 | 0.106 / 0.105 |
| 003 square loop C=0.1λ (N=164, 4 junction rows) | +0.013631863218 +210.932229250989j | +0.013631863218 +210.932229251265j | 2.751e-10 | 0.004 / 0.004 |

Re-run: `uv run python validation/fidelity_gate.py` (exit 0 = all gates pass).

Residual differences are BLAS/kernel-order rounding at the 1e-9 Ω level — the
two implementations share no code, only the frozen specification.

**Vocabulary note:** the prototype's ground vocabulary is `"pec"`; the repo
document vocabulary is `"perfect"`. The mapping lives only in
`validation/fidelity_gate.py` (validation layer), never in repo code.

---

## 3. Physics checks: power, reciprocity, image theory

### 3.1 Power balance (2·P_rad vs Re(Zin), feed V = 1 V)

| Problem | N | 2P_rad [Ω] | Re(Zin) [Ω] | Residual [Ω] |
|---|---|---|---|---|
| Dipole, free space, C0 | 41 | 85.215997403 | 85.232938168 | 1.694e-2 |
| Dipole, free space, C0 | 161 | 80.944271745 | 80.945323047 | 1.051e-3 |
| Dipole, free space, C0 | 641 | 79.939850167 | 79.939915786 | 6.562e-5 |
| Loop (junctions on) | 21/side | 0.013588047917 | 0.013588061396 | 1.348e-8 |
| Loop (junctions on) | 41/side | 0.013631859663 | 0.013631863218 | 3.555e-9 |
| Monopole arm+image, full sphere | 161 | 40.083016295 | 40.083146605 | 1.303e-4 |
| Monopole arm+image, full sphere | 641 | 39.877797071 | 39.877805257 | 8.186e-6 |

Dipole residual shrinks ~O(N^{-1.7}) with segmentation — radiation-integral
quadrature error, not a kernel error. Test gates (in `test_m1_numerics.py`):
dipole N=161 ≤ 1e-2; loop N=41 ≤ 1e-6; monopole N=161 ≤ 1e-3 — all pass.

**Monopole gate semantics (frozen):** full-sphere integral over the combined
arm+image = Re(Zin_mono), no factor 2; the upper-hemisphere-only variant is
REFUTED (register §11 #10).

### 3.2 Reciprocity / symmetry

- Z symmetric to ≤ 1e-12 Ω in free space **and** with PEC image (measured
  ~1e-16) — image construction preserves symmetry exactly.
- PEC ground: position flip `[1,1,−1]`, tangent flip `[−1,−1,1]`, scalar image
  term carries overall minus; guard refuses any wire point z < −1e-12.
- Multi-source: each RHS column is the response to that source **alone**
  (column 0 measured bit-identical to a solo feed-0 solve; `zin_per_source`
  matches solo Zins exactly). `Solution.currents` exposes column 0 only.

### 3.3 Image-theory identities

- **Monopole = ½-dipole image identity** holds to ~0.05 % (gap-width mismatch
  makes it approximate); test gate |Δ| ≤ 0.05 Ω — pass.
- **Free-space monopole arm** (no ground) = 5.7776 − 48527.9j at N=641 B0 —
  divergent capacitive, **non-physical reference, never gated** (register §11).
- Textbook dipole 73 + 42.5j is the *induced-EMF* value; the delta-gap solve
  carries a genuine ~+6.8 Re / ~+3.95 Im offset (documented, not a bug).
- Loop Rr: pulse-basis delta-gap gives +12 % over the small-loop closed form
  (0.013632 vs η₀k⁴A²/6π = 0.012168 Ω); momwire pulse anchor shows the same
  ratio → genuine basis phenomenon, Rr gated, reactance spread recorded.
  Card-003 v1 Rr = 1.973921 Ω is REFUTED (wrong exponent, register §11 #5).

---

## 4. Analytical kernel / quadrature checks

| Check | Result | Gate |
|---|---|---|
| Short-dipole oracle (uniform current, L = 0.01λ): P_quad vs closed form | rel err 6.579e-5 | ≤ 1e-3 ✅ |
| Quadrature weights Σw over sphere | = 4π exactly (weights NOT halved — register §11 #11 regression) | exact ✅ |
| Coincident-segment self-term closed form | ψ_self = ln(ℓ/a)/(2πℓ) − jk/(4π), ℓ = √(L_a·L_b) | analytic ✅ |
| Scalar self-term = [2·ψ_coinc − 2·ψ(Δ)]/(jωε₀) | four `psi_mat` calls, coincidence internal; NOT zero | analytic ✅ |
| Pulse `E` offsets | M1 enforces offset 0 → E0 ≡ B0 bit-identical *(M2b: M1 envelope only; end-count semantics restored, §8 note 5)* | exact ✅ |

Delta-gap sensitivity note (why tolerances live on solved observables only):
a 1.3e-6 relative kernel perturbation shifts Im(Zin) by ~12j through the
1/I_feed² lever at the feed point. Kernel-level constants are gated
analytically; solved observables are gated per card.

---

## 5. Convergence ladder + size/timing envelope

Dipole, free space, C0 delta-gap, a = 1 mm (except N=2561 — see note), FREQ =
14.05 MHz. Measured with `tracemalloc`; Z dense = 16·N² bytes (complex128).

| N | a [mm] | Δ/a | Zin [Ω] | Solve [s] | Peak-traced [MiB] | Z dense [MiB] |
|---|---|---|---|---|---|---|
| 41 | 1.0 | 260.9 | +85.23294 +78.70487j | 0.001 | 0.2 | 0.03 |
| 161 | 1.0 | 66.5 | +80.94532 +53.46646j | 0.005 | 3.0 | 0.4 |
| 641 | 1.0 | 16.7 | +79.93992 +47.38668j | 0.060 | 47.5 | 6.3 |
| 1281 | 1.0 | 8.33 | +79.79572 +46.45419j | 0.240 | 189.6 | 25.0 |
| 2561 | 0.5 | 8.33 | +78.99343 +45.69003j | 0.956 | 757.3 | 100.1 |

Convergence is monotone toward the pinned card-001 value (79.79572 +
46.45419j) — the ladder's N=1281 row **is** card 001.

**Envelope notes:**

- **N=2561 radius:** the probe uses a = 0.5 mm because a = 1 mm at N=2561
  gives Δ = λ/2562 → Δ/a = 4.17, violating the frozen Δ/a ≥ 8 kernel-validity
  guard (NUMERICAL_CONVENTIONS §7). At a = 0.5 mm, Δ/a = 8.33 — guard-compliant.
  The 41→1281 ladder at a = 1 mm is fully guard-compliant as pinned.
- **Scaling:** time ~N^2.6, memory ~N^2 (dense) + assembly workspace — the
  4× jump 1281→2561 costs ~4× time and ~4× memory, as expected for dense O(N³)
  solve dominated by LAPACK at this size.
- **Preflight policy (frozen):** memory estimate 16·N² bytes, refusal above
  4 GiB (test: N=17000 refused, rc 2); N > 2561 emits a warning only.
- **Dense ceiling:** N ≈ 2561 in ~1 s / <1 GiB is the documented M1 envelope.
  Scalable MoM + GPU (MLFMM, iterative, RTX 4090) is M3+ per the revised plan.
  Uniform-count cap at a = 1 mm: Δ/a ≥ 8 ⇒ Δ ≥ 8 mm ⇒ **N ≤ ⌊L/8 mm⌋ ≈ 1333**
  for the canonical 10.67 m dipole (N=2161 and dm1=3200 tapers are refused by
  the guard — honest, never clamped).
- Template smoke value (20 m dipole @ 10 m, seg=41, 14.05 MHz):
  4020.736372230292 − 1271.3232416653523j; λ-mode bit-identical to m-mode.

### 5.1 M2c taper convergence study (2026-12-20)

Same canonical dipole (λ = 21.337541, L = 10.668772 m, a = 1 mm, free space,
14.05 MHz). Taper series: SEG −1, **DM1 = 2400, SC = 1.2** (gentle growth so
the middle segment shrinks steadily), DM2 ∈ {120, 240, 480, 960, 1920}. Feed
on the segment containing the wire centre (one-sided gap — the documented
whole-segment delta-gap consequence, NUMERICAL_CONVENTIONS §7). Reference
column: **gap-matched uniform C0** — N_u = round(L/gap), +1 if even, so both
grids carry the SAME delta-gap width (the fair comparison; NUMERICAL_CONVENTIONS
§11 #20).

| DM2 | N taper | feed | Zin taper [Ω] | rel diff vs gap-matched uniform | power balance rel |
|---|---|---|---|---|---|
| 120 | 82 | B40 | +110.084234 +228.416945j | 1.507 | 9.433e-05 |
| 240 | 136 | B67 | +91.238177 +114.412682j | 0.596 | 2.309e-05 |
| 480 | 248 | B123 | +83.606660 +69.042207j | 0.195 | 5.902e-06 |
| 960 | 484 | B242 | +80.71763416 +51.95805862j | 0.0426 | 1.462e-06 |
| 1920 | 960 | B479 | +79.88015893 +46.98277893j | 0.00249 | 3.664e-07 |

Verdicts:

- **Monotone convergence** to the gap-matched uniform C0 solution
  (79.79572 + 46.45419j at N=1281, card bench-001) — the taper engine is
  validated; the coarse-gap Zin discrepancy is the **wide-gap delta-gap
  artifact**, not a kernel bug: the Z assembly was hand-verified to 1e-16
  against direct integration and the apparent self-term mismatch is exactly
  the vector self-term of the wide middle segment (register §11 #20).
- **Power balance closes** as the grid refines (3.664e-07 at N=960):
  2·P_rad vs Re(Zin) on the taper currents.
- **Mirror symmetry exact at every scale:** at DM2 = 960 the centre lands
  exactly on the cum[242] boundary; the true mirror pair B241/B242 differs by
  |dZ| = 1.478e-12 (an earlier 8.28e-03 "blip" was a script index bug —
  B242/B243 compared instead). Pinned taper oracle (bench-007 recipe family):
  B242 = 80.71763415711553 + 51.95805862168794j.
- Canonical recipe defaults (DM1=200/DM2=20/SC=2/EC=1) pin at **N=14**,
  Zin = 177.34284784231514 + 594.1603054013754j (card bench-007) — a recipe
  oracle with a documented λ/17.14-wide feed segment, not a physical feed
  impedance.
- Envelope interaction: `s_min = max(λ/DM1, 2a)` can force Δ/a = 2 on thick
  wires (a > λ/400) → guard refusal; uniform pins are capped at N ≈ 1333
  (a = 1 mm) by Δ/a ≥ 8.

---

## 6. Self/near-term, guards, tamper tests

All enforced in code and covered by `tests/test_m1_numerics.py` (38 tests):

- **Coincidence:** unified `psi_mat(A,B,La,Lb,aa,ab,k)` handles coincidence
  internally (R < min(L)·1e-6 → analytic constant); naive pulse-window scalar
  without it is REFUTED (register §11 #4).
- **Hard guards:** Δ/a ≥ 8 (M2c: keyed on the SHORTEST segment); C0-odd-N
  (feed must sit on a segment centre; SEG −1 tapers are even-N ⇒ C0 refused);
  ~~radius ≤ 0 → refusal M2~~ *(M2c: negative radius = taper marker
  delivered, |radius| bit-identical; radius 0 insulated stays refused)*;
  ~~pulse offsets ≠ 0 → refusal M2~~ *(M2b: signed
  offsets delivered, §5)*; ~~`seg = -1`/`seg_expr` → refusal M2~~ *(M2c:
  tapering delivered, §5.1; SC ≤ 1 and `seg < -3` are hard refusals)*;
  ~~real ground → refusal M2d~~ *(M2d-A: reflection-coefficient real ground
  delivered — §10; contact / sub-plane / multi-layer / non-PEC-impedance stay
  honest refusals inside the M2d-A validity window)*;
  `add_height` / `virtual_ground` /
  ~~loads~~ → refusal as named *(loads delivered M2b, §6)* (NotImplementedError →
  rc 3; sub-plane penetration is ModelGuardError → rc 2). **Warnings only:**
  shortest segment < λ/1000 (fine segmentation,
  expected on all v2 cards); longest segment > λ/4.
- **Never silent:** singular solve → `ModelGuardError` (rc 2); `LinAlgError` →
  `ModelGuardError`; residual gate ‖Zr·Jr−Vr‖/‖Vr‖ ≤ 1e-6 + isfinite;
  duplicate-wire singularity refused; `problem.freq_hz` must equal
  `doc.meta.freq_hz` exactly.
- **Junctions (loop card):** endpoint clusters spanning ≥ 2 wires get KCL rows
  (hi +1, lo −1); reduced solve via T with C·T = 0 runtime-asserted (atol 1e-12).
  Measured corner current jumps = **exactly 0** at all four loop corners;
  junction_rows = 4, reduced dofs = 160 of 164.
- **Provenance:** every solution carries
  `Provenance(solver="efie_mom", precision="fp64", backend="reference_dense",
  model_hash, version, formulation)`; `model_hash` = sha256 of canonical JSON
  (sorted keys, compact separators, UTF-8) of the card `problem` block.
- **Precision policy (frozen §9):** M1 = FP64 only; FP32/FP64-mixed and GPU
  paths arrive M3 with their own card gates.

---

## 7. Benchmark cards 001–003 (v2) — pinned and passing

v2 cards pin values **measured by the repo `ReferenceDenseBackend`** (the M1
reference), each with `size.model_hash` verified at run time (tamper → rc 2).
Tolerance per component: |Δ| ≤ max(abs, rel·|expected|). v1 cards are
**retired, not edited** (formulation status `TBD-M1` → honest refusal, rc 3).

| Card | Pinned Zin [Ω] (repo backend) | N | Hash (sha256:…) |
|---|---|---|---|
| 001 half-wave dipole | 79.7957168770348 + 46.454192619155485j | 1281 | `723c1323…cf1bc8` |
| 002 λ/4 monopole PEC | 39.877805257142306 + 23.23816309870573j | 641 (B0) | `040dc2cb…db22a3` |
| 003 square loop | 0.013631863217900563 + 210.93222925098942j | 164, 4 junction rows | `fef83395…949bc1a` |

Gates: 002/001 gate full complex Zin; 003 gates `zin_ohm_re` only (reactance
spread is basis-class, recorded not gated). Lifecycle, runner semantics, and
exit-code precedence: `benchmarks/README.md`.

```bash
uv run emfieldbench bench benchmarks/cards/*-v2.json   # v2: all passed, rc 0, deltas 0.000e+00
uv run emfieldbench bench benchmarks/cards/bench-001-halfwave-dipole.json   # v1 → refused, rc 3
```

Note: a bare `emfieldbench bench` (default dir) also sweeps the retired v1
cards, so it exits **3** — the refusal precedence is the retirement record,
not a regression. Gate active cards with the `-v2` glob.

---

## 8. Refuted variants

Full register with evidence: `docs/NUMERICAL_CONVENTIONS.md` §11 (17 entries,
negative-results rule per PLAN.md §7). Highlights relevant to M1:

1. Exact-1D-convolution vector kernel → +10.7…+11.7j Im bias — REFUTED.
2. Card-003 v1 Rr = 1.973921 Ω ("20π²(C/λ)²") → wrong exponent — REFUTED.
3. Upper-hemisphere-only monopole power integral → REFUTED (full sphere required).
4. Free-space monopole arm as reference → non-physical, never gated.
5. `E → n−1` ("end") reading of pulse `E<offset>` → REFUTED; E0 ≡ B0 ≡ segment 0.
   **[M2b CORRECTION — this refutation was a mis-diagnosis and is hereby
   corrected.]** The evidence ("feeding at the end diverges") was open-end-feed
   *physics*, not end-count semantics: feeding any open-ended wire at its tip
   gives a huge capacitive Zin regardless of what the code means (re-measured
   at M2b: λ/2 dipole E0 → 1444.6 − j5356.5 Ω at N=41). The frozen prototype
   (`validation/m1_frozen_v3.py`: `E0 → base + nw − 1`) and legacy `.maa` documented
   "feed at the end" semantics agree on end-counting; M1's "E0 ≡ B0 ≡ segment 0"
   was an envelope restriction (offsets forced to 0), not a validated
   equivalence. M2b restores E = last-segment base with signed offsets
   (NUMERICAL_CONVENTIONS §5, register §11 #17). No pinned M1 value moves:
   cards 001–005 all feed C0/B0 on symmetric-or-centre problems.
6. Radiation cosθ weights halved → REFUTED (Σw = 4π regression test).
7. `float(np.dot)` on complex arrays → discards imaginary part — prototype bug
   history, fixed, do not reintroduce (`validation/README.md`).

---

## 9. Known limitations (honest scope, M1)

- Dense O(N³) solve: envelope documented in §5; scalable solvers are M3+.
- Real ground: *reflection-coefficient fields delivered at M2d-A* (§10;
  NUMERICAL_CONVENTIONS §4/§8.7) — Z keeps the PEC image (MININEC PEC-image semantics),
  contact / sub-plane / multi-layer ground refuse honestly (rc 3/2). The
  Sommerfeld compose mode (ground loss inside Z, contact-capable) was
  *delivered at M2d-B* (§11); `add_height` / `virtual_ground` remain
  refusals. Loads and pulse offsets: *delivered at M2b*
  (NUMERICAL_CONVENTIONS §5–§6) — this M1-era limitation list predates them.
- Abrupt fine↔coarse Δ-jumps at junction interfaces (non-uniform
  segmentation, Δ-ratio ≳ 1.5) are **outside the validated envelope**
  (M2d-B finding, §11.4; NUMERICAL_CONVENTIONS §4 caveat, §11 #25–#27):
  the scalar adjacent-mutual coincidence corner diverges Im(Zin)
  identically in every ground mode. Uniform and smoothly graded
  segmentation remain the validated domain.
- Tapered segmentation (`seg=−1`, `seg_expr`): *delivered at M2c* (§5.1);
  the insulated-wire kernel (radius = 0) remains a named refusal.
- Multi-source currents beyond column 0: per-source Zin computed and reported;
  per-source current columns land M2/M8.
- Fields (`fields/`, `.emfb.nf.json`) and sweeps: *delivered at M2a*
  (NUMERICAL_CONVENTIONS §8); optimization: M8 per PLAN.md.

**M1 verdict: GATE PASSED.** All eleven checklist items (§1) have passing,
re-runnable evidence; cards 001–003 v2 reproduce pinned values exactly.

---

## 10. M2d-A real-ground validation (2026-12-20)

Frozen problem (the M2d-A validation geometry, shared by the cross-check,
`tests/test_m2d_ground.py`, and bench-008): horizontal center-fed dipole
L = 20 m at z = 10 m, 41 segments, a = 2 mm (Δ/a ≈ 244), 14.05 MHz, average
soil εr = 13, σ = 5 mS/m. Semantics (NUMERICAL_CONVENTIONS §4/§8.7): Z always
uses the perfect-ground PEC image; the half-space enters the fields only,
through Fresnel reflection coefficients of the direct + image ray system.

### 10.1 Moment-level oracle cross-check — PASSED (frozen gate)

Oracle: momwire v0.108.0 (MIT), `_far_readout.py` / `_ground_refl.py`. Method
(frozen): the **moment-level algebraic** check is the gate — AFB's `ground.py`
outputs are compared against momwire's formulas inlined value-for-value;
engine-level comparison is sanity-only (§10.2). The committed tests inline
the oracle hermetically (momwire is not an AFB dependency). Measured
(`m2d_oracle_xcheck.py`, full output `m2d_xcheck_out.txt`; test gates carry
≥ 5× margin, each recorded in the test docstrings):

| check | measured | gate |
|---|---|---|
| ε̃ vs momwire literal-EPS0 expression | \|diff\| 4.482e-10 | < 1e-9 |
| ρ_v / ρ_h vs `_image_coeffs` (408-direction grid) | 7.4e-12 / 5.1e-12 | < 1e-10 |
| p̂ ≡ φ̂, v̂ ≡ −θ̂ basis identities | 2.2e-16 / 1.1e-16 | < 1e-14 |
| composition F_θ/F_φ vs momwire v/h readout | rel 2.908e-12 | < 1e-10 |
| full-vector diff r̂-part ≡ ρ_v(n_img·r̂)r̂ | 1.371e-18 | < 1e-15 |
| residual after removing the r̂-part | 8.023e-14 | < 1e-12 |
| Φ-mode weights ≡ `phi_mode_coeffs` composition | 0.0 exact, all 4 modes | bit-exact |
| free limit (ε̃ = 1) far field vs free space | rel 1.000e-15 | < 1e-14 |
| free limit near field vs free space | bitwise 0.0 (common-valid mask) | exact |
| PEC limit (ε̃ = 1e16) currents / Zin | bitwise identical | exact |
| PEC limit pattern (1%-of-peak nulls masked) | 4.520e-07 / 4.821e-08 | < 1e-5 |
| PEC limit p_rad ratio | 0.999999986390 | > 1 − 1e-6 |
| PEC limit near E / H | 1.334e-07 / 1.708e-08 | < 1e-5 |

Notes (register §11 #23–24): the ε̃/ρ residuals are the **oracle-constant
floor** — momwire hardcodes EPS0 = 8.854_187_817e-12 (10 significant digits)
while AFB derives EPS0 = 1/(MU0·C0²); rel ~7e-11 in ε₀, not an AFB defect.
The free-space far-field limit is deliberately **not** gated bitwise
(`1 − sin²θ` vs `cos²θ` rounding leaves ρ ≈ 1e-17 at ε̃ = 1); the near field
is bitwise because the ε̃ = 1 charge weight is exactly 0 there. Zenith 90° is
excluded from free-limit grids (0/0-singular at ε̃ = 1 exactly).

Real-mode solved values on the frozen problem (all pinned in bench-008):
Zin = 3688.3449853869433 − 173.94934332275227j Ω (bitwise == `perfect`),
p_rad = 1.001869e-04 W (upper-hemisphere D-weighted), p_acc = 1.352613e-04 W,
power_balance_rel = 2.593e-01 (honest: PEC-image Zin excludes ground
absorption), max Ga = 8.6433 dBi.

### 10.2 Engine-level sanity vs momwire — PASSED (no tight gate)

Script `m2d_engine_sanity.py`, full output `m2d_engine_out.txt`; momwire
`HarringtonSolver` (pulse basis, GN 0 refl-coef, `ground_phi_mode='normal'`)
on the identical deck. Interpretation frozen (three points):

1. **AFB real Zin == perfect BITWISE is the M2d-A semantic, confirmed.**
   momwire GN 0 Zin differs (3954.120 − 657.588j vs AFB 3688.345 − 173.949j;
   offset 265.775 − 483.639j) because momwire's refl-coef fill weights the
   image INSIDE Z (PotentialGround). That difference is M2d-B
   (Sommerfeld compose) territory — EXPECTED, not a failure.
2. **The ~1.1e2 Ω (~3%) free-space/perfect Zin offset between engines at
   N = 41 is pre-existing** kernel/basis discretization (AFB free 3664.82 −
   1290.16j vs momwire GN −1 3773.89 − 1312.41j; AFB perfect 3688.34 −
   173.95j vs momwire GN 1 3795.56 − 162.75j). M1 never gated engine-level
   Zin against momwire (only the loop Rr ratio anchor, §3.2) — documented
   honestly, not introduced by M2d.
3. **[C3] decomposition validates the field formula engine-level:** feeding
   momwire GN 0 currents through AFB's real-field formula reproduces
   momwire's own refl-coef readout to ratio 1.000235 (θ) / 1.000195 (φ),
   spread ~6e-4 — the Fresnel dyad, image rays, and phases agree once the
   currents match; the spread is the same N = 41 kernel detail as [C1]
   (PEC pipeline ratio 0.9862 ± 1.4e-2).

Supporting measurements: [B] segment midpoints agree to 3.553e-15 and momwire
moments are confirmed VECTOR (perpendicular part exactly 0.0 — moment ∥
tangent); [C2] real-pattern peaks agree after azimuth folding (zenith 60 /
azimuth 75 in both engines; momwire max gain 8.7292 dBi horiz vs AFB 8.6433
dBi — the 0.086 dB difference tracks the Z-semantics offset of point 1).

### 10.3 Committed evidence

`tests/test_m2d_ground.py` (15 tests: hermetic oracle inlines with source
citations, limit gates, refusal branches, provenance honesty) +
`tests/test_m1_numerics.py::test_real_ground_subplane_penetration_refusal` +
`tests/test_cli.py::test_solve_real_ground_accept_rc0` (the `cli new`
template — elevated dipole, 0.47λ clearance — solves over real ground) +
bench-008 (pinned Zin / gain / honest power balance). Suite at M2d-A:
**237 passed**, ruff clean, 8/8 v2 cards rc 0.

---

## 11. M2d-B Sommerfeld compose-ground validation (2026-12-20)

Problem family: the hermetic golden-deck dipole (momwire
tests/fixtures_refl_coef_geoms.py — single wire y ∈ [−Y, +Y] at
h = frac·λ, Y = 2.545656014102564 m, a = 0.5 mm, C0 centre feed 1 V,
28.47 MHz, λ = 10.53011794871795 m), AFB mapping single uniform seg=n
wire (frozen golden strategy — NUMERICAL_CONVENTIONS §11 #26). Engine:
`formulation/sommerfeld.py` — NEC-2 theory manual (NOSC TD-316) eqs 123,
136–172 Sommerfeld surface integrals; math core ported WITH attribution
from momwire v0.108.0 (MIT) `_sommerfeld.py` (NOTICE / DEPENDENCIES.md).
Semantics: `z = z_free + C₂·(image) − Q`, C₂ = (ε̃−1)/(ε̃+1) applied to the
additive image block in place; ground contact allowed, sub-plane refused.

### 11.1 Engine identities — PASSED (gates in tests/test_m2d_sommerfeld.py)

| Identity | Measured worst | Gate |
|---|---|---|
| Sommerfeld identity exp(−jkR₁)/R₁ = integral representation (J / H) | 5.08e-10 / 5.77e-10 | < 1e-8 |
| Scalar Helmholtz residual six[0]+six[3]+λ²·six[4] = 0 (J / H) | 1.76e-16 / 2.43e-16 | < 1e-12 |
| J-form ≡ H-form on the ρ = h diagonal | 7.90e-10 | < 1e-8 |
| Surfaces free limit (ε̃ = 1), all four components | EXACT 0.0 | exact zeros |
| Surfaces PEC decay (ε = 1e8·(1−1e-3j)) | 5.04e-4 of lossy scale; per-decade ~0.100 | < 1e-2 |
| R₁ → 0 continuity vs the analytic near-source limit | 1.39e-3 | < 5e-3 |
| R₁ = 0 routing to `_limits_r1_zero` | EXACT 0.0 | exact |
| Near-free linear vanishing ratio (δ = 1e-2 / δ = 1e-3) | 9.903 | 8 … 12 |
| q-ladder drift (6/8/10, normalized by \|Q\|max) | 1.80e-6 | < 1e-4 |
| Remainder Q symmetry | 3.09e-16 | < 1e-13 |

### 11.2 Figure oracle (TD-316 figs 7–11) — PASSED

Re/Im extrema of the four surface components digitized from the theory
manual's plots (Idl = 1 A·wavelength at 10 MHz ⇒ computed values
normalized by λ_m = 29.9792458 m), mesh R₁ ∈ [1e-3, 1]λ × θ ∈ [0°, 90°]
(31×13), rtol 1e-7. Gates: 6% lossy (εr = 4, σ = 1 mS/m — four
components) / 15% lossless (fig 11: εr = 16, σ = 0). Measured worst
deviation 0.028.

### 11.3 Compose algebra limits — PASSED

- Free limit (real ε̃ = 1 + Sommerfeld) ≡ free-space solve: **bitwise
  equal** (h = 0.02λ and 0.2λ — the ε̃ = 1 short-circuit makes Q exactly
  zero and C₂ = 0).
- PEC limit (ε = 1e16 + Sommerfeld → 'perfect'): rel 9.964e-09 at
  h = 0.2λ (gate < 2e-8). HEIGHT-DEPENDENT: 7.03e-06 at h = 0.02λ —
  the gate is pinned at the frozen measurement geometry and the h = 0.02
  value is documented in the test docstring (NUMERICAL_CONVENTIONS §11
  #29), never blindly tightened.
- C₂ is the IMAGE coefficient (ε̃−1)/(ε̃+1) — bit-exact vs
  `phi_mode_coeffs("image", ε̃)[0]`, DISTINCT from the M2d-A far-field Φ
  weight "normal" (§11 #24; the two quantities are never confused in
  code or tests).
- Oracle separation sanity at h = 0.02λ: |Z_somm − Z_gn2| /
  |Z_pec − Z_gn2| = 0.2945 < 0.5 — the compose mode is strictly closer
  to the NEC2 golden than the PEC image, and ground loss genuinely
  enters Z (|Z_somm − Z_pec| = 118 Ω; Z_pec = 0.936−0.527j is the
  near-cancellation of a horizontal dipole 0.02λ above a PEC).

### 11.4 Golden residuals + envelope findings

Uniform N = 45 mapping vs the inlined oracle literals (gn2 = nec2c real
NEC-2, pec = PyNEC): Sommerfeld |d| 29.30–32.04 Ω across
h ∈ {0.02, 0.05, 0.2, 0.5}λ and grounds (10, 0.002) / (3, 0.001) /
(13, 0.005); pec |d| 24.60–33.64 Ω. The residual is the delta-gap
feed-width discretization (M1 frozen property), first-order in N:
pec |d| 24.60 → 12.18 → 6.31 Ω for N = 45 → 91 → 181 (somm
29.37 → 15.38 → 8.82 Ω) — gated by the in-test convergence ladder.
Free-space feed-width convergence toward the momwire/NEC2 value
(71.28−5.18j): 75.95+24.61j (N = 45) → 72.49+2.65j (N = 181) →
71.95−0.80j (N = 361).

**Envelope finding (new, honest):** abrupt fine↔coarse Δ-jumps at
junction interfaces (the oracle decks' fine feed segments; inverted_l
Δ-ratio ~15) are OUTSIDE the validated M1 envelope — the scalar
adjacent-mutual coincidence corner blows Im(Zin) up to ≈ −4086j
identically in ALL ground modes (free / pec / sommerfeld), while Re
tracks the oracle (pec Re Δ = 0.0026 Ω). No ell-mean generalization
repairs the corner (all five candidates refuted — NUMERICAL_CONVENTIONS
§11 #25); the defect is an assembly issue at the coincidence corner,
NOT KCL and NOT Sommerfeld (§11 #27). Golden layers therefore use
uniform segmentation; the inverted_l / yagi decks are excluded from
passing tests (documented limitation).

### 11.5 Committed evidence

`tests/test_m2d_sommerfeld.py` (39 tests: engine identities, figure
extrema, compose limits, golden residuals + convergence ladder,
guards/refusals — momwire oracles inlined with file citations) +
bench-009 (pinned Sommerfeld Zin / gain / honest power balance —
problem.setup passthrough added to the card schema for
`ground_impedance_mode`). Suite at M2d-B: **278 passed** (237 + 39
Sommerfeld + 2 card-gate parametrizations for bench-009), ruff clean on
all changed files, 9/9 frozen cards rc 0.

## 12. M2e NEC-adapter oracle reproduction (2026-12-20)

Strategy H spike (`src/emfieldbench/solver/nec2c/`, docs/NEC_ADAPTER.md):
the AFB card translator drives an external nec2c and must reproduce, on
this machine, the nec2c golden literals momwire recorded (its
`tests/golden_refl_coef_ground.py` "finite" block — captured from the
nec2c CLI — geometry `tests/fixtures_refl_coef_geoms.py`: 3-wire
collinear dipole [21,3,21] segments, fine centre wire fed at its centre
pulse, a = 0.5 mm, 28.47 MHz, λ = 10.53011794871795 m).

Note: the [21,3,21] deck is the segmentation §11 #26 REFUTED for the
AFB solver (its `psi_coincident` non-uniform defect). The NEC-2
thin-wire kernel has no such defect — nec2c solves the deck as written,
so the adapter maps it segment-for-segment. The refutation was
engine-specific, not deck-specific.

### 12.1 Oracle matrix — 18/18 PASSED

Zin [Ω] from `nec_card()` → nec2c (KJ7LNW fork) → punch, vs the momwire
literals; worst deviation **1e-4 Ω** (= punch print ulp, bit-for-bit at
printed precision). Grounds: (εr, σ) = (10, 2 mS/m), (13, 5), (3, 1).

| h/λ | (10, 2) | (13, 5) | (3, 1) |
|---|---|---|---|
| 0.02 | 95.080 + 32.413j | 90.901 + 29.764j | 93.061 + 30.685j |
| 0.05 | 68.002 + 1.5507j | 63.196 + 1.3935j | 76.802 + 5.8999j |
| 0.10 | 56.441 + 2.5788j | 53.514 + 4.6743j | 68.086 + 0.50869j |
| 0.20 | 69.026 + 10.815j | 69.484 + 12.972j | 71.133 + 1.983j |
| 0.35 | 81.360 − 6.5091j | 82.581 − 7.0222j | 75.445 − 6.7459j |
| 0.50 | 66.015 − 13.438j | 65.516 − 14.224j | 66.854 − 9.1696j |

AFB emits these through its own card writer (`EX 0 2 2` fine-feed
mapping, `GN 2 0 0 0 eps sigma` with σ converted mS/m → S/m) — gate:
`tests/test_m2e_nec_adapter.py::test_live_oracle_matrix` (abs < 2e-3 Ω
per case, env-gated skip when no engine installed).

### 12.2 Engine quirks found (all pinned in tests / refusal text)

1. nec2c is NOT fixed-column NEC-2: free-format, ints scanned before
   reals, `GW` has no NDX slot, comments must start `#`, command cards
   after `GE`, run triggers only on `RP`/`XQ` (1.3.x) — §2 of
   docs/NEC_ADAPTER.md; a `GM` card missing one int silently ROTATES
   instead of translating (no error — wire solved inside the ground).
2. nec2c `-i/-o` names land in `char[81]` buffers: macOS's deep default
   `$TMPDIR` aborts with "Input file name too long" (rc 255, no output
   file). The adapter shortens its scratch dir.
3. `GN 0` (PEC image) of a horizontal wire at h = 0.02λ → singular
   banded matrix, punch prints NAN currents (both nec2c builds;
   PyNEC survives). Engine limitation: adapter raises
   `ModelGuardError` naming it, never a NaN `Solution`. `GN 1` at the
   same height reproduces the PyNEC PEC literal to 0.02 Ω.

### 12.3 Cross-engine comparison metadata (uniform-45 deck, bench-009
geometry, h = 0.02λ, εr = 10, σ = 2 mS/m, single wire seg=45, C0 feed)

| Case | nec2c | AFB reference_dense | AFB − nec2c |
|---|---|---|---|
| free space | 71.285 − 5.200j | 75.949 + 24.611j | 4.664 + 29.811j |
| gn 2 (Sommerfeld) | 96.926 + 33.308j | 102.077 + 60.940j | 5.151 + 27.632j |

The offset is one convention family (delta-gap width + thin-wire kernel
+ testing procedure — §11 #8/#20 applies): it moves < 0.5 Ω (Re) /
2.2 Ω (Im) between free-space and ground cases, i.e. the engines AGREE
on the ground physics. nec2c free-space 71.285 − 5.200j also matches
the recorded NEC-2 71.28 − 5.18j for the λ/2 dipole — sanity anchor.
Gate: `test_live_u45_cross_offset_family` pins both nec2c values
(2e-3 Ω) and the offset stability (< 3 Ω per component).

### 12.4 Committed evidence

`tests/test_m2e_nec_adapter.py` — 33 tests with a live engine
(14 hermetic: card-dialect golden, pulse/grid mapping, refusals, punch
fixtures incl. NAN-row refusal; 19 live: oracle matrix + cross-offset
family, skipped with a named reason when no engine is installed);
CLI `nec-export` + `solve --backend nec2c` smoke-verified (Zin
96.926 + 33.308j, rc 0; rc 3 refusal without engine names
`EMFIELDBENCH_NEC2C`). Suite at M2e: **311 passed** with a live engine
(292 passed + 19 engine-gated skips without one; 278 → +33 at M2e),
ruff clean on all changed files, 9/9 frozen cards rc 0.