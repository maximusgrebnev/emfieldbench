# AntFieldBench — Numerical Conventions (v0)

Status: **M0 specification.** PLAN.md §3.1 requires the physical formulation
to be *frozen and documented* before broad solver-parity claims. Items marked
**FROZEN** are binding now; **PROPOSED** items are the v0 defaults the M1
reference solver must implement or explicitly amend (via a new card/formulation
version — never silently); **TBD** items are scheduled.

Change rule: one experiment never changes formulation + precision + algorithm
together (PLAN.md §3.1). Every benchmark card records the formulation version
it targets.

---

## 1. Scope

Thin-wire Method of Moments (EFIE) in the MININEC/NEC2 algorithm family,
public-domain references only (MININEC PDS, NRL NEC2). No MMANA-GAL code,
binaries, or assets are consulted (PLAN.md §11).

## 2. Units and modes — FROZEN

- SI throughout the core: metres, hertz, volts, amperes, ohms, farads, henrys.
- Project `unit_mode` is `"m"` or `"lambda"` (docs/FILE_FORMATS.md §1). In
  `"lambda"` mode **every length — including wire radius — is expressed in
  free-space wavelengths**; the JSON field name `radius_mm` is kept for `.maa`
  round-trip fidelity only.
- Wire radius is stored per MMANA semantics: `0` = insulated link,
  negative = taper marker (absolute value used).
- `constants.py` is the single source: `C0 = 299 792 458 m/s` (exact),
  `MU0 = 4π·10⁻⁷ H/m` (conventional post-2019 value), `EPS0 = 1/(MU0·C0²)`,
  `ETA0 = MU0·C0 ≈ 376.730313412 Ω`.

## 3. Time and phasor convention — PROPOSED (freeze at M1)

- Time convention **e^{+jωt}** (matches the NEC2/MININEC lineage and the
  e^{−jkR} propagation factor below).
- Phasors are **peak** values (not RMS). Source voltage 1.0 V ⇒ Zin = V/I
  directly at the delta gap.
- Impedance written **Z = R + jX**; inductive X > 0, capacitive X < 0.

## 4. Kernel and ground — PROPOSED (freeze at M1; ground layers TBD-M2)

- Free-space scalar potential kernel: G(R) = e^{−jkR} / (4πR), plus the
  standard vector-potential term for the EFIE (exact integral form frozen at
  M1 together with quadrature and self/near-singular treatment).
- **Perfect ground** = image theory. Per MININEC semantics (documented quirk,
  FEATURE_PARITY §2): input **Z assumes PEC ground** while far-field uses real
  ground; `setup.ground_impedance_mode` records the choice (`"pec"` in v0).
- **Real ground** (M2): Sommerfeld-half-space kernel terms, NEC2-style multi
  layer cards (ε, σ in mS/m), add-height offset, optional virtual ground.
- Wires below ~0.2λ above real ground: Z accuracy caveat documented to users
  (MMANA itself defers to NEC2 there); real-ground-Z offered as explicit M2
  option.

## 5. Feed, sources, signs — PROPOSED (freeze at M1)

- **Delta-gap** excitation at pulse positions; pulse codes follow the MMANA
  convention `W#C/B/E<offset>` (C = center, B = begin, E = end; stored
  per-wire as `C0`/`B3`/… in the IR).
- Current positive direction: **p1 → p2** along each wire.
- Multi-source: independent voltage + phase per source (phasor
  `V·e^{jφ}`); phased arrays supported from M1 (one solve, many sources).
- Zin extraction: feed-point V/I at the delta gap of the reference (first)
  source; other sources' Zin reported alongside.

## 6. Loads — PROPOSED (interface FROZEN, formulas TBD-M1)

- Loads add a **series impedance** at the pulse position of a wire (diagonal
  contribution to the impedance matrix row/column pair).
- Kinds (schema v0): `rlc` (series R-L-C), `trap` (parallel L‖C with quality
  factor Q — MMANA LC trap; self-resonance displayed), `rjx` (R + jX),
  `laplace` (rational Z(s) = A(s)/B(s), MMANA S-parameter load).
- Passivity check (Re Z ≥ 0 where expected) is a verification-pyramid
  invariant (PLAN.md §6 Level 4); frequency-dependent loads must state their
  convention.

## 7. Segmentation and validity guards — PROPOSED (guards FROZEN, taper TBD-M2)

- Default segmentation: uniform λ/10 with refinement at junctions/bends/feeds;
  MMANA taper parameters (DM1, DM2, SC, EC) implemented exactly for `.maa`
  import fidelity (M2).
- Honesty guards (honest-refusal contract, AGENTS.md §1.2):
  - segment length < λ/1000 → reject (numerically meaningless);
  - segment length / radius > 4 → warn (thin-wire theory stretched);
  - crossed/duplicate wires, disconnected feeds → M2 connectivity checks;
  - singular/ill-conditioned matrices → named failure + fallback policy
    (PLAN.md §8), never a silent plausible answer.

## 8. Derived quantities — PROPOSED (freeze at M2 with the field engine)

- SWR from Z and `setup.zref_ohm`: standard |Γ| formula.
- Gain: **Ga in dBi referenced to accepted power with real-ground losses
  included**; dBd = Ga − 2.15 dB (hidden when ground is modeled, MMANA rule).
- F/B: max forward gain minus max gain within the configurable rear sector
  (default 120°, `setup.fb_rear_sector_deg`).
- Far-field normalization, polarization decomposition (V/H/Total/Superposed),
  peak-vs-RMS field conventions: frozen with `FieldDataset` at M2
  (PLAN.md §9).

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

## 10. References

- MININEC — public-domain program description (PDS), thin-wire MoM lineage.
- NRL/NEC2 — U.S. Government public-domain release; kernel, ground, cards.
- Balanis, *Antenna Theory: Analysis and Design* — canonical antenna values
  used by benchmark cards.
- MMANA-GAL manuals (gal-ana.de) — consulted for **behavioral semantics only**
  (feature descriptions, `.maa` text format); no code or assets copied.