# EMFieldBench — Numerical Conventions (v2, M1 core + M2a fields + M2b loads/offsets + M2c taper freeze + M2d-A real ground)

Status: **M1 freeze (2026-12-20) + M2a field freeze (2026-12-20) + M2b loads/
offsets (2026-12-20) + M2c tapering segmentation (2026-12-20) + M2d-A real
ground (2026-12-20).**
PLAN.md §3.1 required the physical formulation to be *frozen and documented*
before broad solver-parity claims; that freeze landed with the dense CPU FP64
reference solver (`solver/reference_dense/`, formulation id
**AFB-EFIE-PULSE-1.0**). M2a froze the far/near-field conventions and derived
quantities (§8) with the 21-test oracle suite `tests/test_m2_fields.py` and
benchmark cards 004/005. M2d-A froze the real-ground reflection-coefficient
algebra (§4, §8.7) with the hermetic momwire oracle suite
`tests/test_m2d_ground.py` and benchmark card 008. Items marked **FROZEN** are
binding; **PROPOSED** items are scheduled and must not be implemented silently
ahead of their milestone; **TBD** items are named in a milestone. Validation
evidence for every frozen numeric choice: [docs/M1_VALIDATION.md](M1_VALIDATION.md).

Change rule: one experiment never changes formulation + precision + algorithm
together (PLAN.md §3.1). Every benchmark card records the formulation version
it targets. Formulation changes require a new formulation version + new card
versions — never silent edits (benchmarks/README.md lifecycle rules).

---

## 1. Scope

This document freezes the foundational thin-wire Method of Moments (`AFB-EFIE-PULSE-1.0`)
conventions — time-harmonic sign (`e^{+jωt}`), units, coordinates, feed/load
signs, tapering segmentation, field normalization, and the negative-results
register — shared across EMFieldBench. Additional `v0.2.0`–`v0.3.0` frozen
formulations build on these exact conventions:

- **`AFB-EFIE-PWS-3.0`** (`formulation/pws.py`) — primary exact-kernel piecewise-sinusoidal Galerkin wire MoM.
- **`AFB-EFIE-RWG-3D-1.0`** (`formulation/rwg.py`) — full-wave 3D solid metallic surface RWG MoM with exact Wilton (1984) `1/R` singularity extraction.
- **`AFB-MPIE-25D-SUBSTRATE-1.0`** (`formulation/substrate_25d.py`) — arbitrary $L$-layer grounded PCB & Dual-PCB MPIE (Michalski–Zheng Formulation C, deformed Sommerfeld contour, `TM₀` surface-wave closure).
- **`AFB-PMCHWT-RWG-3D-1.0`** (`formulation/pmchwt.py`) — coupled `(J_s, M_s)` homogeneous 3D dielectric RWG MoM verified against Mie (1908) scattering (`docs/HARDWARE_BENCHMARKS.md`).

All formulations use public-domain references only; no proprietary third-party
code, binaries, or assets are consulted (PLAN.md §11).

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
- Wire radius semantics: `0` = insulated link,
  negative = taper marker (absolute value used). **M2c delivered:** the taper
  marker resolves to `|radius|` — geometry bit-identical to the positive
  marker. Insulated links (radius 0) remain an honest named refusal: the
  pulse kernel requires `radius > 0` per wire (docs §7).
- `constants.py` is the single source: `C0 = 299 792 458 m/s` (exact),
  `MU0 = 4π·10⁻⁷ H/m` (conventional post-2019 value), `EPS0 = 1/(MU0·C0²)`,
  `ETA0 = MU0·C0 ≈ 376.730313412 Ω`. The frozen prototype used the same exact
  SI constants; the rounded "toy" constants (`MU0_TOY`, `EPS0_TOY`) exist only
  as a provenance-separation experiment from the frozen prototype and are not
  part of the solver.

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

**Envelope caveat (M2d-B, 2026-12-20):** the unified constant is validated
for uniform and smoothly graded segmentation only. Abrupt fine↔coarse
Δ-jumps at junction interfaces (the golden oracle decks' fine feed segments,
Δ-ratio ≥ 1.5) sit OUTSIDE the validated envelope: the scalar
adjacent-mutual coincidence corner at such interfaces is non-robust for
every ell-mean candidate tested (sqrt / arith / harm / min / max — all five
refuted, §11 #25), identically in free space and in every ground mode
(§11 #27). Test golden layers therefore use uniform segmentation (§11 #26);
the limitation is documented, never patched around silently.

**No numerical quadrature exists in M1 Z assembly** (analytic midpoint +
four-corner forms above). Gauss–Lobatto-style quadrature enters only with
the M2 field integrators if needed; the radiation integral (§8, validation)
uses 400-pt Gauss cosθ × 720-pt φ — validated against an infinitesimal-dipole
oracle (0.078897 vs 0.078957) and the power-balance invariant.

**Code structure (M3, 2026-12-20 — numerics unchanged):** the frozen
composition above is assembled by the xp-parameterized block helpers
`free_z_block` / `image_z_block` (`formulation/efie.py`; `psi_mat(...,
xp=...)` in `formulation/kernels.py`), shared verbatim by the CPU
reference (`xp=numpy`, full rows) and the Strategy B GPU backend
(`xp=cupy`, row tiles). This is a refactor, not a formulation change:
raw Z-byte sha256 checksums captured from the pre-refactor code are
pinned in `tests/test_m3_gpu_dense.py::FROZEN_Z_SHA256` (bit-identical,
4 decks), and tiled == full assembly is pinned byte-for-byte under
`xp=numpy` — tiling is a memory strategy, never a numerical one.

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
- `"real"` — **M2d-A reflection-coefficient model** (MININEC PEC-image semantics,
  FROZEN 2026-12-20): the impedance matrix keeps the **perfect-ground (PEC)
  image** path — Zin is bitwise identical to `"perfect"` (gated) — and the
  half-space enters the **fields only**, through Fresnel reflection
  coefficients of the direct + image ray system (NEC IPERF=0 / MININEC3
  model). The Norton surface-wave term is out of scope (documented); the
  Sommerfeld compose impedance mode (contact-capable, ground-loss-in-Z) is
  M2d-B. Algebra lives in `formulation/ground.py` ONLY (numpy + constants;
  no runtime `discretization/`/`fields/` imports; `ground_medium(model)` is
  the single place both field modules read the medium):
  - medium: ε̃ = εr − j·σ/(ω·ε₀) from `layers[0]` (single homogeneous
    half-space; > 1 layer → honest NotImplementedError); σ stored as mS/m in
    the schema, converted ×1e-3 exactly once in discretization;
  - principal-branch `root = sqrt(ε̃ − sin²θ)` with Im ≤ 0 (numpy's branch is
    automatic for Im(ε̃) ≤ 0 passive ground); ρ_v = (ε̃cosθ − root)/(ε̃cosθ +
    root), ρ_h = (cosθ − root)/(cosθ + root); PEC limit ρ_v → +1, ρ_h → −1;
    free limit ε̃ = 1 → ρ = 0 for cosθ > 0 (the formula is singular at
    cosθ ≤ 0 for ε̃ = 1 exactly — outside the real-ground validity domain,
    zenith > 90° is computed-but-invalid anyway);
  - specular ray from the **image source midpoint** built from REAL
    midpoints with `dz = z_m + z_n − 2·ground_z`; `|d|` accumulated
    left-to-right; `_TINY = 1e-30` guard AFTER the sqrt (oracle order);
    degenerate p̂ → x̂ (harmless: ρ_v = −ρ_h at θ = 0 makes D isotropic);
  - field dyad `D·v = ρ_v·v − (ρ_v + ρ_h)·(v·p̂)·p̂` ≡
    `D = ρ_v(I − p̂p̂) − ρ_h p̂p̂`; far field
    `N_total(r̂) = N_dir(r̂) + D(r̂)·N_img_pec(r̂)` (§8.7);
  - Φ-term weight mode FROZEN default **"normal"**: `PHI_MODES =
    ("rho_v", "image", "normal", "blend")` in `ground.py` only — no schema
    knob at M2d-A. "normal" ⇒ scalar (√ε̃ − 1)/(√ε̃ + 1) on the image charges.
    Choice evidence (PyNEC golden measurements): max|ΔZ| 2.45 Ω for "normal"
    vs 6.97 (rho_v), 11.70 (image), 41.2 (PEC); cross-solver floor ≈ 1.4 Ω;
    momwire's own HarringtonSolver default is `ground_phi_mode="normal"`
    (pulse.py:513) — same frozen default;
  - validity window: every wire stands **clear** of the plane — ground
    contact (wire END within 1e-6·length of z = 0; the momwire
    `ground_touch_tol` value) AND sub-plane penetration (z < −1e-12) are
    honest refusals (measured contact numbers in §11 #22); `ground_z` is
    always 0.0 (the plane-offset knob stays an `add_height_m` refusal);
  - `setup.ground_impedance_mode`: `"pec"` (M2d-A reflection-coefficient fields
    with PEC-image Z) or `"sommerfeld"` (**delivered M2d-B**, NEC-2 `gn-2`
    composed ground loss inside Z, contact-capable — `docs/M1_VALIDATION.md` §11).
- `add_height_m` / `virtual_ground` are schema-legal but **not applied** —
  honest refusal (M2).

**Validation status (M1):** structural fidelity vs the frozen prototype
≤ 2e-9 Ω; full-sphere power balance 2·P_rad = Re(Zin) ≤ 6.6e-5 Ω (dipole
N=641), ≤ 3.6e-8 Ω (loop), ≤ 3.3e-5 Ω (monopole arm+image); external
momwire anchors within basis-class spread (docs/M1_VALIDATION.md).

## 5. Feed, sources, signs — FROZEN

- **Delta-gap** excitation at a pulse position: V volts across the feed
  segment (gap = centre-segment width for C0). Pulse codes follow the legacy `.maa`
  convention `W#C/B/E<offset>` stored per-wire in the IR as `C/B/E` + a
  **signed** offset.
- **Pulse resolution (M2b — FROZEN).** Per-wire segment
  count N; bases: `B` = first segment (0), `C` = centre ((N−1)/2, requires
  **odd** N — hard guard, ModelGuardError), `E` = last segment (N−1). The
  signed offset steps **toward the wire end (p2) when positive** and toward
  the beginning (p1) when negative: resolved local index = base + offset.
  Offsets resolving outside `[0, N−1]` are **refused** (ModelGuardError) —
  EMFieldBench never silently clamps out-of-range feed/load indices (a clamped
  feed/load is a silent reinterpretation of user intent). Two sources
  resolving to the same wire+segment is a contradiction (guard).
  *History: M1 enforced offset 0 only and recorded `E0 ≡ B0`; that
  "end-reading refuted" note was a mis-diagnosis of open-end-feed physics —
  corrected at M2b (M1_VALIDATION §8 note 5, register §11 #17).*
- Current positive direction: **p1 → p2** along each wire.
- Multi-source: independent voltage + phase per source (phasor `V·e^{jφ}`);
  the dense backend solves all sources in one factorization (one RHS matrix).
  `Solution.zin` / `Solution.currents` refer to the **reference (first)
  source**; per-source Zin of all sources is reported in `diagnostics`.
- Zin extraction: feed-point V/I at the delta gap. With multiple active
  sources this is the driven-feed ratio (all sources active), not an
  open-circuit Z-matrix entry — documented driven-element convention.
- **Delta-gap sensitivity (documented, not a bug):** thin-wire delta-gap Zin
  is inherently sensitive to near-feed kernel regularization; a 1.3e-6
  relative kernel perturbation moved Im(Zin) by ~12 Ω through the 1/I_feed²
  lever (M1_VALIDATION.md §4). Tolerances are placed on *solved observables* with power-balance
  cross-checks, never on raw matrix entries.

## 6. Loads — FROZEN (delivered M2b, 2026-12-20)

- Loads add a **series impedance** at the pulse position of a wire: a
  diagonal insertion `Z[s, s] += Z_load` at the load's resolved pulse
  segment (same C/B/E + signed-offset resolution as feeds, §5), applied
  **outside** the frozen kernel assembly (`formulation/efie.py` untouched —
  load-free models stay bit-identical; NEC2 GL-card class semantics).
  Several loads on one segment sum; resolved loads are reported in
  `diagnostics` (`n_loads`, `load_segments`, `load_impedances_ohm`).
- Kinds (schema v0, `formulation/loads.py` — pure functions, evaluated at
  the **solve** frequency so sweeps track load reactance):
  - `rlc` — series R-L-C: `Z = R + j(wL − 1/(wC))`; zero elements drop
    their term (schema requires ≥ 1 non-zero element).
  - `trap` — parallel LC trap: parallel L‖C with unloaded quality factor Q;
    the inductive branch carries the loss `R_loss = wL/Q` (Q = 0 →
    lossless), `Z = 1/(1/(R_loss + jwL) + jwC)`. Below self-resonance the
    trap is inductive (magnitude above wL); at resonance with Q > 0 it is
    the practical-resonance form `Z ≈ wL·(Q − j)` (hand-derived, gated).
    A **lossless** trap at (numerically) exact self-resonance is an open
    circuit → ModelGuardError (relative-threshold guard — unit round-trips
    uH/pF→H/F can miss exact resonance by ~1 ulp), never a fabricated
    finite impedance. `trap_self_resonance_hz` is display-only.
  - `rjx` — explicit `Z = R + jX` (schema requires both keys).
  - `laplace` — rational `Z(s) = A(s)/B(s)`, **ascending-power real
    coefficients** (`a[k]` multiplies `s^k`, `A0..An / B0..Bn` order),
    Horner-evaluated at `s = jw`; a pole on the jw axis (`B(jw) == 0`) →
    ModelGuardError (the load is not describable at that frequency).
- **Exact feed-segment identity (frozen, gated by card bench-006-v2):** for
  a single delta-gap source, a load Z_L on the source's own feed segment
  gives `Zin_loaded = Zin_0 + Z_L` **exactly** (rank-1 Sherman–Morrison:
  `Zin = 1/[(Z + Z_L·e_s·e_sᵀ)⁻¹]_ss`). Loads on *other* segments
  redistribute currents — no such identity (documented, tested).
- Passivity check (Re Z ≥ 0 where expected) is a verification invariant
  (PLAN.md §6 Level 4) for loaded models; the M8 "HF components" GUI
  workflow builds on this.

## 7. Segmentation, junctions, and validity guards — FROZEN

- **SEGMENTATION CODES — full SEG code set delivered M2c (2026-12-20).**
  `Wire.seg` dispatch (`discretization/segment.py`):
  - `seg > 0` — manual uniform count; the frozen M1 arange formulation,
    bit-identical (cards 001–006 unaffected). `seg_expr` here is a hard
    rejection (rc 2): no parameter space to override.
  - `seg = 0` — automatic uniform: `n = max(1, ceil(L / (λ/DM2)))`
    equal segments; per-wire `seg_expr` applies (only DM2 is effective for a
    uniform division).
  - `seg = -1 / -2 / -3` — tapered segmentation: both ends / p1-side end only /
    p2-side end only, via the frozen recipe below. Taper wires use cumulative
    tiling: adjacent segments share end points **exactly** (junction
    clustering and the pulse basis need continuity).
  - `seg < -3` — malformed SEG code, hard rejection (rc 2).
  - **Taper parameters:** per-wire `seg_expr` (DM1/DM2/SC/EC) merges over
    project `setup.seg_defaults`, falling back to `TAPER_PARAM_DEFAULTS`
    (DM1=200, DM2=20, SC=2, EC=1 — the canonical recipe). Schema floor is
    SC > 0 at parse time; the engine additionally refuses **SC ≤ 1** (the
    geometric candidate series would never terminate — hard rc 2).
- **TAPERING RECIPE — FROZEN** (OK1M-PyminiNEC3 `docs/engine.md` §2;
  identical pulse positions at 14.2/21.25/28.5 MHz; competing readings RA6FOO
  DM2=main-length and OpenNEC-corpus DM1=max-count are documented in §11).
  Per wire piece L, radius a:
  1. `s_min = max(λ/DM1, 2a)`, `s_max = λ/DM2`.
  2. End candidates: `EC × s_min`, then `s_min·SC, s_min·SC², …` while
     `≤ s_max`.
  3. From the tapered end, accept candidate `s` only if the remaining wire
     passes the 2.5·s rule **with the per-end sum**: both ends
     `L − 2·(sum+s) ≥ 2.5·s`; one-sided `L − (sum+s) ≥ 2.5·s` (AFB extension,
     §11 #18). The sequence increases, so the first failure breaks it.
  4. Middle gap `G = L − 2·sum` (or `L − sum`) splits into
     `n = floor(G / min(1.25·s_last, s_max))` equal segments, rounded DOWN to
     **even**, `n ≥ 2`.
  5. Fallback: no end step fits ⇒ `s_last = s_min` (uniform middle at the
     s_min scale).
  Worked example (canonical card bench-007): λ/2 dipole, λ = 21.3375,
  L = 10.668772 m, a = 1 mm, recipe defaults → ends [λ/200, λ/100, λ/50,
  λ/25] ×2, G = 7.468141 m, n = floor(7.0) → 6, middle = λ/17.14, **N = 14**
  (§11 #19: the pre-fix bookkeeping variant mis-shaped this wire).
- **Consequences of whole-segment delta-gaps (documented, not hidden):** a
  feed pulse lands on ONE WHOLE segment — on a taper that segment can be
  wide (bench-007: B6 spans one λ/17.14 middle segment centred 0.62 m off the
  wire centre). Pinned taper values are recipe oracles, not physical feed
  impedances; the convergence study (docs/M1_VALIDATION.md §5.1) shows the
  taper series converging to the gap-matched uniform C0 solution as the middle
  segment shrinks. SEG −1 always yields even N ⇒ `C0` feeds on taper wires are
  hard-refused (§5 odd-N rule); use a B-offset.
- **Honesty guards** (honest-refusal contract, AGENTS.md §1.2). Hard guards
  raise `ModelGuardError` (CLI rc 2); unimplemented-feature refusals raise
  `NotImplementedError` naming the milestone (CLI rc 3):

  | Rule | Class | Evidence / rationale |
  |---|---|---|
  | **shortest** segment / radius **Δ_min/a ≥ 8** | hard reject | Thin-wire kernel validity (NEC2 guideline, www.nec2.org/part_3/secii.html); M2c keys the guard on the SHORTEST taper segment. Evidence: pinned dipole N=1281 → Δ/a = 8.33 ✓ (gates pass); N=2561 → Δ/a = 4.16 ✗; max useful uniform N ≈ 1333 at a = 1 mm. Thick wires (a > λ/400) force `s_min = 2a` ⇒ Δ/a = 2 — honest refusal, never clamped. |
  | shortest segment < λ/1000 | **warning** (was: reject) | v0 rule refuted (§11 #9): N=1281 → Δ = λ/2562 solves cleanly. M2c: the finest taper segment drives the warning. Warning only. |
  | longest segment > λ/4 | warning | Coarse: pulse-class accuracy degrades; recorded in diagnostics, not rejected. M2c: the coarsest taper segment drives the warning. |
  | `C0` with even per-wire N | hard reject | No centre segment exists → feed position undefined. SEG −1 tapers are always even-N ⇒ C0-on-taper is this rule (§5). |
  | `seg_expr` with manual `seg > 0` | hard reject | No parameter space to override an explicit count. |
  | taper SC ≤ 1 | hard reject | Geometric candidate series never terminates; schema floor (SC > 0) already catches SC ≤ 0 at parse. |
  | `seg < -3` | hard reject | Malformed SEG code (valid SEG set is −3…+∞). |
  | radius = 0 (insulated) | refuse, named | M2c taper marker (negative radius) **delivered** — `|radius|`, bit-identical; the insulated-wire kernel (Pogorzelski/Cragin-class) remains a future named refusal. |
  | wire point z < 0 with `perfect` or `real` ground | hard reject | PEC/reflection-coef half-space penetration is unphysical (tol −1e-12; ModelGuardError, both grounded modes). |
  | real-ground CONTACT under `ground_impedance_mode == "pec"` or multi-layer soil stacking | refuse, named | Under M2d-A `"pec"` mode every wire must stand clear of `z = 0`; use `ground_impedance_mode: "sommerfeld"` (**delivered M2d-B**) for ground-contact real-ground loss. Multi-layer soil remains honestly refused. |
  | `add_height_m ≠ 0`, `virtual_ground`, radius = 0 (insulated kernel) | refuse, named | Feature not implemented — never silently approximated. (Loads/offsets **delivered M2b**, tapering **M2c**, Fresnel/Sommerfeld real ground **M2d-A/B**, reduced precision `mixed_dense` **M4** per §9, far/near-field outputs **M2a/M8a**.) |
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

## 8. Derived quantities and field conventions — FROZEN (M2a, 2026-12-20)

Implementation: `analysis/derived.py` (pure functions, no solver imports),
`fields/farfield.py`, `fields/nearfield.py`, `fields/dataset.py`,
`fields/pec_image.py`, `analysis/sweep.py`. Validation evidence:
`tests/test_m2_fields.py` (21 tests, including the oracles below).

### 8.1 Far-field normalization — FROZEN

- Phasor convention `e^{+jωt}` (§3), peak values. Far field stores the
  pattern vector **F [V]** such that `E(r) ≈ F·exp(−jkR)/R`; near field
  stores physical E [V/m] / H [A/m] on the Cartesian grid.
- `F_θ/F_φ = −(j·k·η₀/4π)·(θ̂/φ̂ · N)` with the transverse projection
  `N_t = N − r̂(r̂·N)`; sign verified against Balanis §4.3 and cross-validated
  by the power closure below. `N` is the standard radiation vector from the
  unified `psi_mat` kernel machinery (same segment representation as §4).
- Sphere quadrature recipe (FROZEN, shared with `radiation_power`): 400-pt
  Gauss cosθ ∈ [−1,1] (**weights NOT halved** — §11 #11) × 720-pt φ.
- Grid: zenith 0…180° inclusive × azimuth 0…<360°, zenith-major ravel;
  default 5°×5°; CLI steps must divide 180/360 exactly (no partial cells).
  A grid revision is a new benchmark card version.
- Cross-validation identity (test): `∮|F|²dΩ/(2η₀) == P_rad` to quadrature
  accuracy on both free-space and PEC problems.
- All-invalid grids (e.g. explicit lower-hemisphere sampling over PEC) are
  handled gracefully: `max_gain_dbi` → None, `fb_db` → None, max-gain
  direction → None. Never fabricated, never a crash.

### 8.2 PEC ground — FROZEN halving proof

PEC uses the unified segment representation (`fields/pec_image.py`): image
endpoints = direct mirror keeping parametrisation order; mirrored tangent =
(tx, ty, −tz); amplitude = −I; effective vector current I·(−tx, −ty, tz).
For **any** PEC image system, `M·N(M·r̂) = −N(r̂)` with M = diag(1, 1, −1),
hence F_θ is even and F_φ odd under the zenith mirror ⇒ |F|² is
horizon-symmetric ⇒ the combined-arm+image full-sphere integral satisfies
`p_rad = ½·P_combined` **exactly** (not approximately). Stored PEC far
field: `p_rad = ½·P_combined`; zenith > 90° samples are `valid == False`.
Extra diagnostics carry `ground_mode`, `p_rad_combined_w`, and
`power_balance_rel = |p_rad − p_acc|/p_acc` ≈ 0 in both lossless modes
(measured ~2.1e-07 on cards 004/005, 2.6e-04 on the coarse smoke grid).
Expected monopole max gain ≈ 5.16 dBi at zenith 90° (bench-005 gates
5.17826190116991; = bench-004 gain + 10·log10(2) to 4.2e-7 dB).

### 8.3 Gain reference, SWR, F/B, polarization — FROZEN

- **Ga** = 10·log10(4π·U/p_ref), U = |F|²/(2η₀), referenced to **accepted
  power** `p_ref = ½·|I_feed|²·Re(Zin)` (`p_acc_w` in extras). Ground-loss
  bookkeeping: at M2d-A the PEC-image Zin does NOT include ground absorption,
  so `power_balance_rel` stays honestly > 0 for `"real"` ground (measured
  0.2593 on bench-008) — never rounded toward zero; ground loss enters Z
  with the M2d-B Sommerfeld compose mode. dBd = Ga − 2.15 dB (hidden when
  ground is modeled, standard free-space dipole reference rule).
- **SWR** from Γ = (Z − Z_ref)/(Z + Z_ref), Z_ref = `setup.zref_ohm`;
  `|Γ| ≥ 1` → +inf (never nan).
- **F/B** = G(forward maximum) − max G(rear sector). Rear sector = the FULL
  cone of half-angle `setup.fb_rear_sector_deg`/2 about the **antipode** of
  the forward direction; default 120° full angle. Empty sector → None
  (never a fabricated number).
- Polarization: V = |F_θ|, H = |F_φ|; CSV "V+H" column = power-sum total
  polarization gain 10·log10((|F_θ|² + |F_φ|²)/(2η₀·p_ref)).
- All derived quantities are pure functions in `analysis/derived.py` —
  no solver or field-engine imports (GUI/CLI reuse without leakage).

### 8.4 Near field — FROZEN conventions

- Outgoing Green's function `e^{−jkR}/R` with `e^{+jωt}` (§3).
- `E = −jω·A − ∇Φ` with `∇Φ = −(1/4πε₀)·Σ Q·(1 + jkR)/R²·e^{−jkR}·r̂`
  (**minus sign** — the static limit must reproduce Coulomb; a + sign was a
  real prototype bug, §11 #13). Charges from continuity: `Q_lo = −amp/(jω)`,
  `Q_hi = +amp/(jω)` per pulse end (ρ = −(1/jω)·∇·J).
- `H = (1/4π)·∫ (1 + jkR)/R²·e^{−jkR}·(t × r̂)·I dl` — **no μ₀ factor**;
  with μ₀ this returns B, not H (§11 #14).
- Adaptive bisection (depth ≤ 28, 10-pt Gauss–Legendre per level) whenever
  `dist < 2h` or `h > λ/8`; plain midpoint rule otherwise.
- PEC ground: samples below the plane are zero-filled and `valid == False`;
  `"real"` ground (M2d-A) uses the SAME mask — below-ground samples are
  zero-filled + invalid in BOTH grounded modes (no meaning below the plane;
  `n_samples_below_ground_zeroed` in extras).
- Far-limit check (test): at R = 50λ, E → F·e^{−jkR}/R and H = r̂ × E/η₀.

### 8.5 Radiation power (validation use, FROZEN recipe)

Full-sphere integral of |N_perp|² with 400-pt Gauss cosθ ∈ [−1,1]
(**weights not halved** — a 2× error here was a real prototype bug, §11 #11)
× 720-pt φ; P = (k²·η₀/32π²)·Σ w·|N_perp|². Free-space gate: 2·P_rad(I
normalized to I_feed = 1) = Re(Zin). PEC monopole gate: full sphere over
the **combined arm + z-mirrored image** segments (parametrisation amplitude
−I on the image) = Re(Zin_mono) — the "upper hemisphere of the real arm
only" variant is refuted (§11 #6).

### 8.6 Sweep semantics — FROZEN

`analysis/sweep.py`: per-frequency point = freq / Zin / SWR / optional Ga /
F/B / power balance + per-point provenance; **fail-fast** on the first point
failure (never a silently shortened sweep); the source document is never
mutated; `to_row()` emits the flat `*_sweep.csv` rows.

### 8.7 Real ground (M2d-A) — FROZEN field conventions

Implementation: `formulation/ground.py` (algebra, §4), wired into
`fields/farfield.py` + `fields/nearfield.py` via `ground_medium(model)`.
Validation: `tests/test_m2d_ground.py` (hermetic momwire oracle inline +
limit gates), `tests/test_m1_numerics.py` (refusals), bench-008, and the
moment-level + engine-level cross-checks in docs/M1_VALIDATION.md.

- **Far field** — SPLIT representation: `pattern_vector` returns
  `N_total(r̂) = N_dir(r̂) + D(r̂)·N_img_pec(r̂)` with the direction-only
  specular weights `far_field_specular_weights` (R → ∞ limit of the pair
  tables: every ray parallel to r̂). Validity domain: the upper hemisphere
  (zenith ≤ 90° + tol); below-horizon samples computed-but-invalid (same
  contract as `"perfect"`).
- **Radiated power** — `p_rad_w` = the UPPER-HEMISPHERE **D-weighted**
  integral of the frozen 400×720 recipe (NO halving — the halving is a
  `"perfect"`-mode symmetry artifact, §8.2; here the D weights carry the
  ground physics). `p_rad_combined_w` = **None** for `"real"` (the
  full-sphere integral of a Fresnel-weighted image has no meaning — never
  fabricated). `power_balance_rel` honestly > 0 (§8.3).
- **Near field** — AFB design (not a momwire port): the SAME vector dyad D
  per (sample point, PARENT segment) applied to the image A and H sums
  (D constant per pair — NEC IPERF=0 semantics); D geometry from the
  specular ray image-midpoint(parent) → sample point; sub-interval rows
  inherit the parent id via the `_ids` channel; direct and image sums via
  two independent `_adaptive_intervals` calls; image charges carry the
  frozen Φ-mode weight (§4, "normal") with `amp = −I` so the frozen charge
  convention (`Q_lo = −amp/(jω)`, `Q_hi = +amp/(jω)`) yields the image
  charges automatically. `combined_arrays` REFUSES the stacked
  (direct+image-in-one-array) form for `"real"` — a silently unweighted
  stack would be a free-space answer dressed as real ground.
- **Provenance** — far-field extras: `ground_eps_r`, `ground_sigma_s_per_m`
  (S/m), `ground_z`, `ground_mode`; near-field extras: `ground_phi_mode`
  (the frozen weight mode) + the same medium keys +
  `n_samples_below_ground_zeroed`.
- **Oracle status** — the reflection algebra is cross-checked at MOMENT
  level against momwire v0.108.0 (MIT) and PASSED (docs/M1_VALIDATION.md);
  engine-level comparison is sanity-only (the two engines carry a
  pre-existing ~3% kernel/basis Zin offset at N=41 that M1 never gated).

## 9. Precision policy — FROZEN

- CPU FP64 is the correctness reference (Strategy A); every faster mode is an
  *approximation* that must declare itself in `Solution.provenance` and pass
  the benchmark confirmation matrix (PLAN.md §2.3, §5.3).
- Mixed precision requires FP64 residual evaluation + iterative refinement or
  documented approximate mode; ill-conditioned cases must trigger fallback or
  explicit failure. *(Delivered M4: `mixed_dense` — refinement to 1e-12 rel
  residual, measured deck×mode envelope + honest FP64 fallback, audit trail
  in `diagnostics['solver_extra']`; docs/MIXED_PRECISION.md §2–§3.)*
- Comparisons use observable-specific absolute/relative tolerances — never a
  single global threshold (PLAN.md §5.2).
- Code-level rules: explicit `np.isfinite` checks; `math.isclose` for
  round-trip comparisons; log domain for deep stopband/low-gain values.

## 10. Provenance and model_hash — FROZEN

Every `Solution` carries `Provenance` (solver, precision, backend,
formulation id, model_hash, emfieldbench_version — PLAN.md §9, §12.2).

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
| 13 | Near-field `∇Φ` with **+** sign (`E = −jωA + ∇Φ`) | **REFUTED (bug, found+fixed M2a)** | The E-error was exactly `2·∇Φ`; the static limit must reproduce Coulomb ⇒ `∇Φ = −(1/4πε₀)ΣQ(1+jkr)/r²·e^{−jkr}·r̂` (§8.4). Regression gate: `tests/test_m2_fields.py` far-limit + static-limit checks. |
| 14 | Near-field H with `μ₀/(4π)` prefactor | **REFUTED (bug, found+fixed M2a)** | Returned **B**, not H — H ratio was exactly 1.2565e-6 ≈ μ₀. Correct: `H = (1/4π)∫(1+jkr)/r²·e^{−jkr}(t×r̂)I dl`, no μ₀ (§8.4). Gate: H = r̂×E/η₀ far-limit test. |
| 15 | Near-field single-sample broadcast `(x−los) @ t.T` | **REFUTED (bug, found+fixed M2a)** | Wrong for 1-D sample batches; must be `np.sum((x−los)*t, axis=1)` in both `_point_segment_distances` and `_adaptive_intervals`. Gate: multi-point near-field symmetry tests. |
| 16 | Far-field crash on all-invalid grids | **REFUTED (bug, found+fixed M2a)** | Explicit lower-hemisphere grids over PEC produced `nan`/crash in max-gain search; honest contract = None extras (`max_gain_dbi`, `fb_db`, direction), never fabricated values, never a crash (§8.1). |
| 17 | M1 register claim "`E → n−1` (end) reading of pulse `E<offset>` REFUTED; E0 ≡ B0 ≡ segment 0" | **CORRECTED at M2b (mis-diagnosis)** | The "divergent capacitive Zin" evidence was open-end-feed *physics* (feeding any open wire at its tip: λ/2 dipole E0 → 1444.6 − j5356.5 Ω @ N=41), not end-count semantics. The frozen prototype (`m1_frozen_v3.py`) and `.maa` pulse semantics both use E = last segment. M2b restores `E` base = N−1 with signed offsets (§5); no pinned card value moves (all C0/B0). Lesson: a physically divergent observable is not evidence against a code's *meaning* — check the physics before refuting the semantics. |
| 18 | One-sided taper middle rule (SEG −2/−3) | **EMFB EXTENSION** | Public OK1M tapering notes do not specify the middle-segment count for one-sided tapering. EMFieldBench applies the same frozen floor rule with the one-sided remainder `G = L − sum`: `n = floor(G / min(1.25·s_last, s_max))` rounded down to even, n ≥ 2. Documented explicitly as a solver extension. |
| 19 | Taper 2.5·s rule with double-counted end sums (pre-fix M2c variant) | **REFUTED (bug, found+fixed during M2c)** | The acceptance rule compared `L − (sum+s)` against `2.5·s` while `sum` already carried BOTH ends' contributions — the rule double-counted and mis-shaped wires (the canonical dipole came out covering only ~70% of its length). Correct form: per-end sums with `L − 2·(sum+s) ≥ 2.5·s` (both ends). Corrected canonical taper: ends [λ/200, λ/100, λ/50, λ/25] ×2 + 6 × λ/17.14, **N = 14** (bench-007). Discriminating invariant: the tiling identity ΣΔ == L to 0.0 relative error + exact endpoint continuity — check it before any solve. |
| 20 | "Coarse-taper Zin far from uniform C0 ⇒ taper kernel / self-term bug" | **REFUTED (mis-diagnosis, M2c)** | At dm2 = 120 the taper Zin differs from uniform C0 by rel 1.507 — alarming until the Z assembly was hand-verified to 1e-16 against direct integration: the apparent self-term mismatch is exactly the vector self-term of the WIDE middle segment. The feed pulse lands on one whole segment, so the delta-gap width differs between taper and uniform grids (wide-gap artifact, §7). The taper series converges monotonically to the gap-matched uniform C0 solution as the middle shrinks: rel diff 1.507 → 0.596 → 0.195 → 0.043 → 0.00249 over dm2 = 120 → 1920 (sc = 1.2 series, docs/M1_VALIDATION.md §5.1). Lesson: compare delta-gap impedances at MATCHED GAP, not matched N. |
| 21 | momwire-style PotentialGround fill (reflection-coef-weighted image INSIDE Z) for `"real"` ground | **DEFERRED to M2d-B (M2d-A semantic decision)** | M2d-A keeps MININEC PEC-image Z semantics: Z always uses the perfect-ground PEC image; the half-space enters the FIELDS only (Fresnel coefficients of direct + image rays). Engine-level evidence (m2d_engine_out.txt [A]): AFB real Zin == perfect BITWISE, while momwire GN 0 Zin differs (3954.1−657.6j vs 3795.6−162.8j on the bench-008 geometry — a 265.8−483.6j offset) because momwire's refl-coef fill weights the image inside Z. That difference is M2d-B (Sommerfeld compose) territory — EXPECTED, not a failure. The M2d-B bit-identity contract is frozen in PLAN.md §7 (left-coefficient application, C₂ = (ε̃−1)/(ε̃+1)·image + Q, ε̃→∞/ε̃→1 gates, NEC2 Z anchors 69.64−j18.21 / 77.28+j6.74 Ω). |
| 22 | Ground CONTACT (wire end in the plane) under the reflection-coefficient model | **REFUSED at M2d-A (validity window), numbers recorded** | The reflection-coefficient image has no valid specular ray at zero clearance. Measured contact-monopole comparison (quarter-wave, a = 1 mm, 14.05 MHz): refl-coef model 27.0+12.6j Ω vs NEC-5 Sommerfeld 52.4+22.7j vs PEC 40.7+23.3j — the refl-coef number is *a different number, not a degraded approximation* of the Sommerfeld one (NEC-2's own refl-coef prints 175−779j Ω there, wildly off both). M2d-A therefore refuses contact (NotImplementedError; tol = 1e-6·wire length, the momwire `ground_touch_tol` value) and sub-plane penetration (ModelGuardError), pointing at the 0.1–0.5λ raise-wire-clear window or M2d-B Sommerfeld (contact-capable). momwire's pulse solver carries matching refusals (pulse.py:691–696). |
| 23 | "Free-space limit (ε̃ = 1) reduces BITWISE to free-space fields" | **REFUTED (far field) / CONFIRMED (near field), M2d-A** | Measured (m2d_xcheck_out.txt [5]): far-field pattern rel diff 1.000e-15 — NOT bitwise, because the `1 − sin²θ` vs `cos²θ` spelling leaves ρ ≈ 1e-17 at ε̃ = 1; test gates must be tolerance rel < 1e-14, never `array_equal`. The NEAR field IS bitwise (diff exactly 0.0) on the common-valid mask — there the ε̃ = 1 charge weight is exactly 0. Zenith = 90° must be excluded from free-limit grids (0/0-singular at ε̃ = 1 exactly). |
| 24 | Φ-term weight mode: `"rho_v"` (specular-angle ρ_v) or `"image"` (plain image charge) as the M2d-A default | **REFUTED by PyNEC golden measurements** | On the PyNEC golden comparison set, max|ΔZ| vs the reference: "normal" 2.45 Ω (best), "rho_v" 6.97 Ω, "image" 11.70 Ω, PEC 41.2 Ω; the cross-solver floor is ≈ 1.4 Ω, so "normal" is within ~1 Ω of the floor. momwire's own HarringtonSolver default is `ground_phi_mode="normal"` (pulse.py:513). "normal" (scalar (√ε̃−1)/(√ε̃+1)) is the FROZEN M2d-A default; the other three modes exist in `ground.py` for M2d-B experiments — no schema knob at M2d-A. |
| 25 | ell-mean generalizations (arith / harm / min / max instead of the frozen sqrt(L_a·L_b)) at abrupt fine↔coarse Δ-jump interfaces | **REFUTED (all five candidates, M2d-B)** | Monkey-patched `efie.psi_mat` with ell ∈ {sqrt (frozen), arith, harm, min, max} on the four ratio cases: NO candidate repairs the ratio ≥ 1.5 coincidence corner (at ratio 1.5: sqrt 65.2−766j / arith 53.5−2223j / harm 81.9+1095j / min 1163.2−81450j / max 18.0−8087j; healthy band Re ~70–90, |Im| ≲ 90), and min/max additionally break even the ratio-1.00 near-uniform case (~45j shift). The abrupt-Δ-jump envelope limitation is documented (§4 caveat), not patched. Evidence: afb_ell_probe.py (2026-12-20). |
| 26 | Exact-match golden mapping — reproducing the oracle decks' segmentations (dipole n_per_edge [21,3,21]; inverted_l 1/15/7 + 4×5 arms) segment-for-segment in the AFB test layer | **REFUTED as a test strategy (M2d-B)** | The fine feed segments (Δ-ratio 3.57 dipole; ~15 inverted_l) hit the non-uniform assembly defect of #25/#27: inverted_l Im(Zin) blows up to ≈ −4086j in ALL ground modes (free 17.98−4088.50j, pec 29.68−4084.25j, somm 25.66−4085.59j) while Re tracks the oracle (pec Re Δ = 0.0026 Ω) — a Z-assembly defect, not Sommerfeld, not KCL (#27). ADOPTED strategy: single uniform seg=n wire; the remaining oracle residual is the delta-gap feed-width discretization, first-order in N (pec |d| 24.60 → 12.18 → 6.31 Ω, somm 29.37 → 15.38 → 8.82 Ω for N = 45 → 91 → 181), gated by an in-test convergence ladder. The inverted_l golden deck is EXCLUDED from passing tests (documented envelope limitation); yagi droppable (3.1 s, consistent residual family). Evidence: afb_somm_golden_out.txt, afb_refined_golden.py, afb_il_merged.py. |
| 27 | "Non-uniform-junction blowup = KCL / junction-handling bug" | **REFUTED (mis-diagnosis, M2d-B)** | The blowup is IDENTICAL across all three ground modes and persists in free space — a KCL/junction defect would not be ground-mode-independent, and Re(Zin) tracks the oracle to 0.003 Ω while Im diverges. Root cause isolated to the scalar adjacent-mutual coincidence corner (`psi_coincident`, ell = sqrt(L_a·L_b) at the shared node) at a fine↔coarse interface. Lesson: when an observable diverges identically across independent code paths, suspect the shared INPUT (segment lengths at the interface), not the branch logic. |
| 28 | "NEC2 Z anchors 69.64−j18.21 / 77.28+j6.74 Ω (register #21, PLAN.md §7) as the M2d-B compose gates" | **DROPPED (provenance unrecoverable, M2d-B)** | The recorded anchors carry no recoverable deck / segmentation / engine provenance — gating on them would gate on numbers of unverifiable meaning. M2d-B gates rebuilt on four hermetic pillars: (1) momwire golden-deck literals inlined with file citations (tests/golden_refl_coef_ground.py; gn2 = nec2c real NEC-2, pec = PyNEC; geometry from tests/fixtures_refl_coef_geoms.py), (2) exact limit identities (free-space bitwise, PEC rel < 2e-8, ε̃ = 1 exact zeros), (3) NEC-2 theory manual (NOSC TD-316) figs 7–11 extrema after the pinned Idl = 1 A·λ @ 10 MHz normalization, (4) the pinned `iv_surfaces_direct` figure mesh. Register #21's compose algebra contract (left-coefficient application, C₂, ε̃→∞/ε̃→1 gates) SURVIVES — only the anchor numbers are dropped. Pinned card: bench-009. |
| 29 | "Compose PEC-limit residual is one height-independent constant" | **REFUTED (M2d-B)** | Measured rel residual vs 'perfect' ground: 9.964e-09 at h = 0.2λ but 7.03e-06 at h = 0.02λ (same N = 45 deck) — the residual is height-dependent (surface-integral quadrature resolution scales with electrical distance). The test gate is pinned at the frozen measurement geometry (h = 0.2λ, gate < 2e-8) with the h = 0.02 value documented honestly in the test docstring; a single global constant is never blindly tightened. The free limit stays bitwise at BOTH heights. |
| 30 | Classic fixed-column NEC-2 card image (`0` comment prefix, `GW` with NDX slot, commands before `GE`) for the nec2c adapter | **REFUTED (M2e spike)** | nec2c 1.3.x/fork parses free-format: ints scanned before reals (a decimal point in an int slot aborts), `GW` = 2 ints + 7 reals (no NDX), comments must start `#`, `EX`/`GN`/`FR`/`RP` must come AFTER `GE`, execution triggers only on `RP`/`XQ`. A `GM` card one int short silently ROTATES instead of translating (structure left inside the ground, no error — first oracle runs looked "wrong" for exactly this reason). Frozen dialect + evidence: docs/NEC_ADAPTER.md §2, golden-card test `test_card_dialect_golden`. Same family: `-i/-o` paths overflow nec2c's `char[81]` buffers on deep macOS `$TMPDIR`. |
| 31 | "nec2c NAN currents for the h = 0.02λ horizontal wire over perfect ground = AFB adapter bug" | **REFUTED (M2e) — engine capability limit** | Both local nec2c builds (1.3.1, KJ7LNW fork) produce NAN currents for `GN 0` + very low HORIZONTAL wires (singular banded LU; near-cancelling image term); PyNEC survives the same physics. The adapter converts NAN rows into `ModelGuardError` naming the limitation, never a silent NaN `Solution`; `GN 1` reproduces the PyNEC PEC literal to 0.02 Ω at the same height. Gate: `test_parse_punch_failures` + docs/NEC_ADAPTER.md §2. |
| 32 | "`EX 0 w p 0 V phase` — last two reals = magnitude + phase (radians)" for the nec2c adapter | **REFUTED (M2e audit, 2026-12-21 — engine-verified)** | NEC-2 `EX` carries the REAL and IMAGINARY parts of the incident voltage (magnitude+phase belongs to `EZ`). Measured on nec2c: `EX 0 1 11 0 1. 90.` behaves as V = 1+90j (current magnitude ×90.0, rotation +89.36° = atan2(90,1), not a 90° rotation); every validated oracle deck had θ = 0, which masked it. Correct mapping: `V·cos φ  V·sin φ` from the AFB phasor (§5). Gates: `test_card_source_phase_is_real_imag_voltage` (card) + `test_live_source_phase_semantics` (live engine: Zin invariant, currents rotate ~90°). |
| 33 | "Right-preconditioned GMRES can seed Arnoldi with M⁻¹r₀" | **REFUTED (M5, 2026-12-21 — silent wrong answer)** | Saad Alg. 10.5 seeds the right-preconditioned recursion (operator A·M⁻¹) with the RAW r₀ and updates x += M⁻¹Vy. The mixed variant (seed M⁻¹r₀, apply A·M⁻¹) minimizes over an invalid Krylov space: measured on free_u201 + band12 — internal residual 2.1e-10 (looks converged), TRUE error 1.0, identical restart after restart. Production gmres seeds r₀ and gates convergence on a real matvec; `test_right_precond_seeding_pitfall` re-implements the broken variant to pin its silence. |
| 34 | "The banded-preconditioner GMRES stalls were caused by single-pass MGS losing orthogonality (false happy breakdown)" | **REFUTED (M5 control experiment)** | With CORRECT seeding (#33 fixed), single-pass MGS converges on the same decks (u201/u401 band12: restart 1). The stalls were entirely the seeding bug. Production Arnoldi keeps the reorthogonalization pass as standard insurance (Saad §4.2) — measured iteration-neutral (7 == 7 on u201 band12). Gate: `test_reorthogonalization_is_iteration_neutral`. |
| 35 | "Jacobi preconditioning helps wire-grid impedance matrices" | **REFUTED (M5, measured)** | On free_u201: κ(Z) = 4.7e3, κ(Z·D⁻¹) = 4.7e3 — diagonal scaling does not touch the condition number; GMRES iteration maps are identical to unpreconditioned, and both stall at fine N where band LU (κ(M⁻¹A) = 5.5) converges in single digits. `matrix_free` offers only `band`/`none`; a `jacobi` request is refused naming this measurement. Gate: `test_band_preconditioner_is_strong_jacobi_is_a_noop`. |
| 36 | "ACA's pivot-stop tolerance bounds the far-block error" | **REFUTED (M6, measured — same trap family as #33)** | Weak ACA stops when the next pivot ≤ tol·|first pivot|; measured on free_u401 (block 32, tol 1e-6): at eta = 1 every far block reports a stop estimate ≤ 1e-6 while the TRUE matvec error vs dense is ~1e-3..1e-2. Cause: the stop scale is the FIRST candidate-row pivot (weak ACA's random candidate subset underestimates the block norm), and near-adjacent "far" blocks (eta = 1) are barely low-rank at all. The accuracy knob is ADMISSIBILITY (eta: measured matvec error 2.7e-3 → 5.5e-14 from eta 1 → 2 → 4), not the stop tol. Reported per-block `stop_reason`/`stop_ratio` are an audit ESTIMATE, never an accuracy claim; final-answer accuracy is guaranteed by the EXACT-operator polish + exact residual gate, not by the approximation. Gate: `test_eta_accuracy_ladder_measured` (+ `test_degenerate_approximation_answer_still_exact`). |
| 37 | "matrix_free GMRES already beats dense LU wall time at N=801 (3.8 ms vs 7.7 ms)" | **REFUTED — SELF-AUDIT (M6, 2026-12-22: our own bench artifact)** | The M5 §3 wall-time column came from an ad-hoc bench script whose GMRES timing loop omitted the matvec cost. Truth re-measured (λ/2 Δ/a≥8 family): tiled matvec 96 ms/iter at N=801 → band12 GMRES wall 1.33 s vs dense LU 10.4 ms — `matrix_free` is ~130× SLOWER on CPU wall time at measured sizes; it is a constant-MEMORY path and the GPU/hmat operator foundation, not a CPU throughput play at N ≤ 1601 (crossover extrapolates to ~1e5 segments — stated as extrapolation, not measurement). The ITERATION columns (4→12, single restart) were pinned by `test_measured_envelope_map` and survived the audit untouched — which is exactly the point: WALL-TIME claims need the same pinning discipline as numerical claims. Gates: `test_tiled_matvec_pays_recompute_cost_structurally` (machine-robust structural inequality, no wall-clock thresholds). |

## 12. References

- MININEC — public-domain program description (PDS); MININEC Report 516
  (thin-wire junction/KCL semantics, §2.2).
- NRL/NEC2 — U.S. Government public-domain release; kernel, ground, cards;
  validity guidelines (www.nec2.org/part_3/secii.html: thin kernel Δ/a > 8,
  avoid segments < 0.001λ).
- momwire (stevenmburns/momwire, MIT, © 2026 Steven Burns) — external anchor
  (pulse/sinusoidal/SG/BS2 basis comparison) AND, since M2d-B, the port
  source of `formulation/sommerfeld.py` (the `_sommerfeld.py` math core,
  ported WITH attribution — NOTICE / docs/DEPENDENCIES.md). No GPL
  Sommerfeld code was consulted.
- Balanis, *Antenna Theory: Analysis and Design* — canonical antenna values
  used by benchmark cards.
- Public `.maa` text format surveys (OpenNEC format survey, OK1M-PyminiNEC3
  segmentation notes) — consulted for clean-room text format interoperability
  only; no proprietary code or assets copied.