# AntFieldBench — Numerical Conventions (v1, M1 freeze)

Status: **M1 freeze (2026-12-20).** PLAN.md §3.1 required the physical
formulation to be *frozen and documented* before broad solver-parity claims;
that freeze landed with the dense CPU FP64 reference solver
(`solver/reference_dense/`, formulation id **AFB-EFIE-PULSE-1.0**). Items
marked **FROZEN** are binding; **PROPOSED** items are scheduled and must not
be implemented silently ahead of their milestone; **TBD** items are named in
a milestone. Validation evidence for every frozen numeric choice:
[docs/M1_VALIDATION.md](M1_VALIDATION.md).

Change rule: one experiment never changes formulation + precision + algorithm
together (PLAN.md §3.1). Every benchmark card records the formulation version
it targets. Formulation changes require a new formulation version + new card
versions — never silent edits (benchmarks/README.md lifecycle rules).

---

## 1. Scope

Thin-wire Method of Moments (EFIE) in the MININEC/NEC2 algorithm family,
public-domain references only (MININEC PDS, MININEC Report 516, NRL NEC2).
No MMANA-GAL code, binaries, or assets are consulted (PLAN.md §11).

## 2. Units and modes — FROZEN

- SI throughout the core: metres, hertz, volts, amperes, ohms, farads, henrys.
- Project `unit_mode` is `"m"` or `"lambda"` (docs/FILE_FORMATS.md §1).
  Radius units follow the mode: in **`"m"` mode the `radius_mm` field holds
  millimetres** (×10⁻³ → metres; the M0 card rationale pins this —
  `radius_mm: 1.0` means "radius 1 mm", a/λ ≈ 4.7e-5 at 14.05 MHz), while
  coordinates are metres. In **`"lambda"` mode every length — coordinates
  AND radius — is expressed in free-space wavelengths** (×λ₀(f) → metres);
  the JSON field name `radius_mm` is kept for `.maa` round-trip fidelity
  only. The reference solver converts to metres once, at discretization,
  and never mixes units afterwards.
- Wire radius is stored per MMANA semantics: `0` = insulated link,
  negative = taper marker (absolute value used). **M1 envelope:** insulated
  links and taper markers are honest refusals (M2) — the M1 kernel requires
  `radius > 0` and uniform radius per wire (docs §7).
- `constants.py` is the single source: `C0 = 299 792 458 m/s` (exact),
  `MU0 = 4π·10⁻⁷ H/m` (conventional post-2019 value), `EPS0 = 1/(MU0·C0²)`,
  `ETA0 = MU0·C0 ≈ 376.730313412 Ω`. The frozen prototype used the same exact
  SI constants; the rounded "toy" constants (`MU0_TOY`, `EPS0_TOY`) exist only
  as a provenance-separation experiment (§12) and are not part of the solver.

## 3. Time and phasor convention — FROZEN

- Time convention **e^{+jωt}** (matches the NEC2/MININEC lineage and the
  e^{−jkR} propagation factor below).
- Phasors are **peak** values (not RMS). Source voltage 1.0 V ⇒ Zin = V/I
  directly at the delta gap.
- Impedance written **Z = R + jX**; inductive X > 0, capacitive X < 0.

## 4. Kernel, quadrature, ground — FROZEN (formulation AFB-EFIE-PULSE-1.0)

Scalar Green's kernel (free space, e^{−jkR} outgoing):

    ψ(R) = exp(−j·k·R) / (4·π·R)

**Basis/testing:** pulse (piecewise-constant) current per segment, direction
p1 → p2; **no testing functions** (collocation class — the validated
MININEC/NEC2 pulse family). One delta-gap feed per wire.

**Vector (inductive) term — midpoint-sampled reduced kernel, no numerical
quadrature:**

    Zv[m,n] = j·ω·μ₀ · (t̂_m · t̂_n) · L_m · L_n · ψ(|r_m − r_n|)

with `r` segment midpoints, `t̂` unit tangents, `L` segment lengths. The
`L_m·L_n` factors carry the pulse-basis current×length weighting; the
reduced-kernel form absorbs the ∫ds integration analytically at midpoint
sampling (exact for the pulse class to O(Δ²); validated == momwire pulse
class, specimen 70.89−8.67j vs published 70.9−8.7j).

**Scalar (capacitive) term — four-corner charge-route window difference:**

    Zs[m,n] = [ ψ(hi_m,hi_n) − ψ(lo_m,hi_n) − ψ(hi_m,lo_n) + ψ(lo_m,lo_n) ]
              / (j·ω·ε₀)

the MININEC-class exact endpoint-charge route (continuity → endpoint charges
→ potential), sharing the same ψ and the same coincidence constant as the
vector term. Sign verified: inductive reactance at resonance approach,
power balance closes (≤ 6.6e-5 Ω on the dipole ladder), NEC2-class published
values reproduced.

**Unified analytic coincidence (self AND near terms):**

    R < min(L_a, L_b)·1e-6   →   ψ_self = ln(ell/a_pair)/(2π·ell) − j·k/(4π)
    ell     = sqrt(L_a·L_b)     (geometric mean of owning segment lengths)
    a_pair  = sqrt(a_a·a_b)     (geometric mean of owning radii)

One constant serves every coincident/near-coincident pair (self diagonal,
adjacent segments, junction neighbours) — generalized from uniform to
non-uniform segmentation without new codes. For uniform segmentation
`ell = L`, `a_pair = a`, recovering the validated toy constants bit-for-bit.

**No numerical quadrature exists in M1 Z assembly** (analytic midpoint +
four-corner forms above). Gauss–Lobatto-style quadrature enters only with
the M2 field integrators if needed; the radiation integral (§8, validation)
uses 400-pt Gauss cosθ × 720-pt φ — validated against an infinitesimal-dipole
oracle (0.078897 vs 0.078957) and the power-balance invariant.

**Ground modes** (`ground.mode`, schema v0 + M1 additive `"free"`):

- `"free"` — no ground; free-space ψ only. Requires empty `layers`.
- `"perfect"` — PEC half-space z ≤ 0 via **image theory**, exact for any wire
  orientation. Image rules (FROZEN, derived + validated to ~0.05% against the
  analytic half-dipole relation):
  - position flip: `(x, y, z) → (x, y, −z)`;
  - image tangent: `(tx, ty, tz) → (−tx, −ty, tz)`;
  - **vector image term** uses the image tangent directly with amplitude +I
    (the parametrisation-direction flip and the image-current reversal cancel);
  - **scalar image term** carries an overall **MINUS** sign: in the mirrored
    segment's own parametrisation the current amplitude is −I, and the
    four-corner bracket is linear in amplitude;
  - observation points stay physical; `Z` remains symmetric (reciprocity —
    proven algebraically for straight segments and verified numerically to
    ~2e-16 relative, including PEC).
  - Guard: with `"perfect"` ground no wire point may lie below z = 0
    (tolerance −1e-12) — unphysical penetration of the PEC half-space.
- `"real"` — Sommerfeld-half-space kernel (M2). M1 honest refusal.
- `setup.ground_impedance_mode` (`"pec"`) documents the MININEC Z-semantics
  choice (FEATURE_PARITY §2); `add_height_m` / `virtual_ground` are
  schema-legal but **not applied** at M1 — honest refusal (M2).

**Validation status (M1):** structural fidelity vs the frozen prototype
≤ 2e-9 Ω; full-sphere power balance 2·P_rad = Re(Zin) ≤ 6.6e-5 Ω (dipole
N=641), ≤ 3.6e-8 Ω (loop), ≤ 3.3e-5 Ω (monopole arm+image); external
momwire anchors within basis-class spread (docs/M1_VALIDATION.md).

## 5. Feed, sources, signs — FROZEN

- **Delta-gap** excitation at a pulse position: V volts across the feed
  segment (gap = centre-segment width for C0). Pulse codes follow the MMANA
  convention `W#C/B/E<offset>` stored per-wire as `C0`/`B0`/`E0` in the IR.
- **M1 envelope: offsets 0 only.** `C0` requires an **odd** per-wire segment
  count (a centre segment must exist — hard guard, ModelGuardError);
  `B0`/`E0` accept any N ≥ 1. Non-zero pulse offsets are an honest refusal
  (M2). Two sources resolving to the same wire+segment is a contradiction
  (guard).
- Current positive direction: **p1 → p2** along each wire.
- Multi-source: independent voltage + phase per source (phasor `V·e^{jφ}`);
  the dense backend solves all sources in one factorization (one RHS matrix).
  `Solution.zin` / `Solution.currents` refer to the **reference (first)
  source**; per-source Zin of all sources is reported in `diagnostics`.
- Zin extraction: feed-point V/I at the delta gap. With multiple active
  sources this is the driven-feed ratio (all sources active), not an
  open-circuit Z-matrix entry — documented, MMANA-consistent.
- **Delta-gap sensitivity (documented, not a bug):** thin-wire delta-gap Zin
  is inherently sensitive to near-feed kernel regularization; a 1.3e-6
  relative kernel perturbation moved Im(Zin) by ~12 Ω through the 1/I_feed²
  lever (§12). Tolerances are placed on *solved observables* with power-balance
  cross-checks, never on raw matrix entries.

## 6. Loads — interface FROZEN, solver insertion M2

- Loads add a **series impedance** at the pulse position of a wire (diagonal
  contribution to the impedance matrix row/column pair).
- Kinds (schema v0): `rlc` (series R-L-C), `trap` (parallel L‖C with quality
  factor Q — MMANA LC trap; self-resonance displayed), `rjx` (R + jX),
  `laplace` (rational Z(s) = A(s)/B(s), MMANA S-parameter load).
- **M1: honest refusal** (named error, rc 3) for any document containing
  loads. Solver insertion lands at **M2** — frequency sweeps and trap/match
  workflows are the driving use case; the M8 "HF components" GUI workflow
  builds on top. Passivity check (Re Z ≥ 0 where expected) is a verification
  invariant (PLAN.md §6 Level 4) from that milestone on.

## 7. Segmentation, junctions, and validity guards — FROZEN

- **M1 segmentation: uniform per wire only.** `Wire.seg > 0` = explicit
  uniform segment count (the MMANA SEG positive-code semantics, already in
  schema v0 — no schema change). `seg = -1` (MMANA default tapering) and
  `seg_expr` (DM1/DM2/SC/EC per wire) are honest refusals naming **M2**;
  `seg ≤ -2` or `seg = 0` are malformed-input errors (rc 2). MMANA taper
  parameters will be implemented exactly for `.maa` import fidelity (M2).
- **Honesty guards** (honest-refusal contract, AGENTS.md §1.2). Hard guards
  raise `ModelGuardError` (CLI rc 2); unimplemented-feature refusals raise
  `NotImplementedError` naming the milestone (CLI rc 3):

  | Rule | Class | Evidence / rationale |
  |---|---|---|
  | segment length / radius **Δ/a ≥ 8** | hard reject | Thin-wire kernel validity (NEC2 guideline, www.nec2.org/part_3/secii.html). Evidence: pinned dipole N=1281 → Δ/a = 8.33 ✓ (gates pass); N=2561 → Δ/a = 4.16 ✗ — 1281 is the max useful uniform pin, which is exactly what card bench-001-v2 freezes. |
  | segment length < λ/1000 | **warning** (was: reject) | v0 rule refuted: N=1281 → Δ = λ/2562 solves cleanly (power balance 6.6e-5 Ω, momwire-class agreement). Fine segmentation is expensive/ill-conditioned-prone, not invalid. Warning only. |
  | segment length > λ/4 | warning | Coarse: pulse-class accuracy degrades; recorded in diagnostics, not rejected. |
  | `C0` with even per-wire N | hard reject | No centre segment exists → feed position undefined. |
  | radius = 0 (insulated) / radius < 0 (taper marker) | refuse, M2 | M1 kernel requires uniform `a > 0` per wire; insulated-wire (Pogorzelski/Cragin-class) and taper kernels are M2 features. |
  | wire point z < 0 with `perfect` ground | hard reject | PEC half-space penetration is unphysical (tol −1e-12). |
  | `ground.mode = "real"`, loads, pulse offsets ≠ 0, `add_height_m ≠ 0`, `virtual_ground`, `seg = -1`/`seg_expr`, precision ≠ fp64, outputs ∉ {zin, currents} | refuse, M2/M3/M4/M8 as named | Feature not implemented — never silently approximated. |
  | zero-length wire, duplicate/conflicting feed segment | hard reject | Structurally ill-posed. |
  | singular / ill-conditioned solve | named failure | Post-solve residual check ‖Z·I − V‖ (explicit `np.isfinite` on currents per AGENTS §1.5); failure names the cause, never a silent plausible answer (PLAN.md §8 fallback policy applies from M3+). |

- **Junctions (M1 envelope: endpoint clusters only).** An endpoint cluster
  where ≥ 2 distinct wires meet (exactly-equal endpoint coordinates per the
  schema's wire-connection semantics, clustered at 1e-9 rounding) carries one
  charge-conservation (KCL) row: Σ I_in = Σ I_out over the cluster's segment
  endpoints (MININEC Report 516 §2.2 — bends are junctions). Collinear
  interior nodes of one wire stay pulse-discontinuous, as in the validated
  pulse basis class. Reduced solve via structured elimination T with
  C·T = 0 (runtime-asserted), feed-clean. Verified: corner continuity exact
  when ON (|ratio−1| ≤ 5e-21), natural 0.18% pulse discontinuity when OFF.
  Wires touching at midpoints / crossing wires are **not** detected at M1
  (M2 connectivity graph) — documented envelope limit, not a silent pass.
- **Documented size envelope (M1, dense FP64):** validated N ≤ 2561 segments
  (Z ≈ 105 MB complex128); measured assembly/solve times and peak memory:
  docs/M1_VALIDATION.md §5. Beyond that: M5 matrix-free / M6 hierarchical.

## 8. Derived quantities — PROPOSED (freeze at M2 with the field engine)

- SWR from Z and `setup.zref_ohm`: standard |Γ| formula.
- Gain: **Ga in dBi referenced to accepted power with real-ground losses
  included**; dBd = Ga − 2.15 dB (hidden when ground is modeled, MMANA rule).
- F/B: max forward gain minus max gain within the configurable rear sector
  (default 120°, `setup.fb_rear_sector_deg`).
- Far-field normalization, polarization decomposition (V/H/Total/Superposed),
  peak-vs-RMS field conventions: frozen with `FieldDataset` at M2
  (PLAN.md §9).
- Radiation power (validation use, FROZEN recipe): full-sphere integral of
  |N_perp|² with 400-pt Gauss cosθ ∈ [−1,1] (**weights not halved** — a 2×
  error here was a real prototype bug, §12) × 720-pt φ;
  P = (k²·η₀/32π²)·Σ w·|N_perp|². Free-space gate: 2·P_rad(I normalized to
  I_feed = 1) = Re(Zin). PEC monopole gate: full sphere over the **combined
  arm + z-mirrored image** segments (parametrisation amplitude −I on the
  image) = Re(Zin_mono) — the "upper hemisphere of the real arm only"
  variant is refuted (§12).

## 9. Precision policy — FROZEN

- CPU FP64 is the correctness reference (Strategy A); every faster mode is an
  *approximation* that must declare itself in `Solution.provenance` and pass
  the benchmark confirmation matrix (PLAN.md §2.3, §5.3).
- Mixed precision requires FP64 residual evaluation + iterative refinement or
  documented approximate mode; ill-conditioned cases must trigger fallback or
  explicit failure.
- Comparisons use observable-specific absolute/relative tolerances — never a
  single global threshold (PLAN.md §5.2).
- Code-level rules: explicit `np.isfinite` checks; `math.isclose` for
  round-trip comparisons; log domain for deep stopband/low-gain values.

## 10. Provenance and model_hash — FROZEN

Every `Solution` carries `Provenance` (solver, precision, backend,
formulation id, model_hash, antfieldbench_version — PLAN.md §9, §12.2).

**Canonical-JSON recipe (FROZEN):**

    sha256( json.dumps(obj, sort_keys=True, separators=(",", ":"),
                       ensure_ascii=False, allow_nan=False).encode("utf-8") )

Two hash domains share the recipe (implementation: `model/hashing.py`):

- `document_model_hash(doc)` — over the solution-bearing content
  `{freq_hz, unit_mode, ground, setup, antennas}`; bookkeeping (`meta.name`,
  `meta.created`, version) and outputs (`results`, `optimizer_history`) are
  excluded. Recorded in `Solution.provenance.model_hash` as `sha256:<hex>`.
- benchmark-card `size.model_hash` — over the card's `problem` block, same
  `sha256:<hex>` form. The M1 runner **verifies** card integrity against it
  and fails loudly on mismatch (a card is only draft-status when null).

Reproducibility contract: same document + same formulation version + same
model_hash ⇒ results agree within the card tolerance envelope on any
supported platform (cross-platform FP64/LAPACK variation ≪ tolerances,
justified per card in `tolerance_rationale`).

## 11. Refuted-variants register (negative-results rule, PLAN.md §7)

Abandoned variants are recorded, never silently deleted. Full evidence:
docs/M1_VALIDATION.md and the M1 experiment logs.

| # | Variant | Verdict | Evidence |
|---|---|---|---|
| 1 | Exact-1D-convolution vector kernel + corner scalar | **REFUTED** | +10.7…+11.7j Im bias vs validated pulse class; momwire pulse anchor disagrees; power balance violated. |
| 2 | "nq=6-only quadrature hypothesis" for the same bias | **REFUTED** | Bias persists at all nq — not a quadrature-resolution issue. |
| 3 | Point-collocation scalar (sin(kR)/R at midpoints, diag5 form) | **REFUTED** | Sign error in the continuous-scalar formula; four-corner charge route is the validated form. |
| 4 | Naive pulse-window scalar (no analytic coincidence limit) | **REFUTED** | Diverges from NEC2-class values; the unified analytic coincidence constant (§4) is required. |
| 5 | Card-003 v1 expected Rr = 1.973921 Ω from "20π²(C/λ)²" | **REFUTED** | Wrong exponent: small-loop Rr = 20π²(C/λ)⁴ ≈ 0.0197 Ω (circular); square C=0.1λ closed form η₀k⁴A²/(6π) = 0.012168 Ω. v1 card superseded by bench-003-v2 (immutable-history rule). |
| 6 | Upper-hemisphere-of-real-arm-only monopole radiation gate | **REFUTED** | 2·P_upper = 10.72 vs Re(Zin) = 39.94. Physical upper-half field is E_arm + E_image; correct gate = full sphere over arm+image (§8). |
| 7 | Free-space (no-ground) monopole arm as a physical reference | **REFUTED as gate** | Diverging capacitive Zin (7.88−33099j @ N=321, 5.78−48528j @ N=641) — no return path; non-physical, label-only, never gated. |
| 8 | Textbook 73+42.5j / 36.5+21.2j as tight M1 gates | **SUPERSEDED** | Those are induced-EMF (a→0, sinusoidal-current) values; delta-gap pulse-class feed model carries a genuine offset (~+6.4…+6.7 Re, ~+3 Im on the dipole). v1 cards kept literature values with loose gates; v2 cards pin the formulation's own regression values with the offset documented. |
| 9 | v0 guard "segment < λ/1000 → reject" | **REFUTED** | The pinned, power-balance-closed dipole N=1281 runs at Δ = λ/2562. Replaced by the Δ/a ≥ 8 kernel-validity guard + λ/1000 *warning* (§7). |
| 10 | "Exact-vector pulls the limit toward 73–77 + 42–45" | **REFUTED** | True pulse-class limit ≈ 79.5–79.7 + 45.5–45.6 (Richardson); the pull claim came from variant #1. |
| 11 | Radiation-weight halving (`_wu = 0.5·_wg`) | **REFUTED (bug)** | cosθ∈[−1,1] full-sphere Gauss weights must NOT be halved; any radiation integral off by exactly 2× → check the weight first. |
| 12 | `float(np.dot(G, w))` on complex arrays | **REFUTED (bug)** | Discards the imaginary part; use complex dot products throughout. |

## 12. References

- MININEC — public-domain program description (PDS); MININEC Report 516
  (thin-wire junction/KCL semantics, §2.2).
- NRL/NEC2 — U.S. Government public-domain release; kernel, ground, cards;
  validity guidelines (www.nec2.org/part_3/secii.html: thin kernel Δ/a > 8,
  avoid segments < 0.001λ).
- momwire (stevenmburns/momwire) — open-source MoM used as an **external
  anchor only** (pulse/sinusoidal/SG/BS2 basis comparison; no code copied).
- Balanis, *Antenna Theory: Analysis and Design* — canonical antenna values
  used by benchmark cards.
- MMANA-GAL manuals (gal-ana.de / tcpsas.com) — consulted for **behavioral
  semantics only** (feature descriptions, `.maa`/SEG text format); no code or
  assets copied.