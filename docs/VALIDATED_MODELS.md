# Validated model classes & operating envelopes (M9a)

What AntFieldBench may be used for *today*, per evidence — anything
outside these rows is "unvalidated", not "assumed fine". Every row
names its evidence artifacts; tolerances and hardware are in those
documents (CPU-only unless stated; wall-time claims follow the
register-#37 discipline).

## Model classes

| Model class | Evidence | Validated envelope | Known limits / refusals |
|---|---|---|---|
| Center-fed thin-wire dipole, free space | cards 001/004/006/007; M1_VALIDATION §1–§5 (analytic Rin, convergence, reciprocity) | L ≈ 0.1–2 λ, wire radius ≪ L, N = 20…6401 segments | R=0 (insulated) link → NotImplementedError refusal (kernel not implemented) |
| Monopole over PERFECT ground plane | cards 002/005; M1 image-oracle agreement rel ~1e-9 | h ≈ 0.05–0.3 λ, N ≥ 20 | — |
| Elevated dipole over REAL ground, MMANA/pec impedance mode (image Z + Fresnel fields) | card 008; M2d-A (§docs), NEC_ADAPTER tolerances vs nec2c | standard NEC soil table (σ 1–100 mS/m), h ≤ ~0.5 λ | field-2 ambiguity is ours only at .maa import (reported); no anisotropic ground |
| Sommerfeld composed ground (NEC2 gn-2 semantics) | card 009; M2d-B; nec2c cross | same soil table | nec2c itself NANs on some PEC configs (register #31) — refusal is data |
| Small wire loop (junctions) | card 003 (closed-form R_rad + KCL junction rows, M1 §"junction_rows=4") | C ≤ ~0.1 λ, square/rect, junction refinement on | larger loops: unvalidated |
| Multi-wire junction clusters | M1 loop convergence; junction constraints feed `auto` selection (SOLVER_SELECTION §junctions) | endpoint clusters spanning ≥2 wires | tapered wires MEETING at junctions for very sharp angles: untested corner |
| Lumped loads: rjx / LC (series/parallel) / S-parameter | card 006; docs/M1 §load kinds, NUMERICAL_CONVENTIONS §6 | solve-frequency evaluation; passivity enforced | negative R → refusal; .mA-side LC loads refused by name at import |
| Tapering segmentation (MMANA SEG set, DM1/DM2/SC/EC) | card 007; M2c frozen OK1M recipe, NUMERICAL_CONVENTIONS §7 | full SEG code set −3…+∞ | recipe convergence validated for wire dipoles; exotic taper stacks unvalidated |

## Backend × envelope matrix (CPU, this machine — measured)

| Backend | Validated for | Where |
|---|---|---|
| `reference_dense` (fp64) | everything in the table above | M1 + all cards |
| `mixed_dense` | in-cap reduced precision with FP64 refinement | MIXED_PRECISION.md (modes that passed all checks only) |
| `matrix_free` (GMRES + band LU) | large N (measured to 6401); junctions: selection policy uses it at junction-heavy out-of-cap decks | MATRIX_FREE.md; **~130× slower wall-time than dense LU on this CPU (register #37) — memory-bound choice, not a speed claim** |
| `hmat` (single-level H/ACA + exact polish) | large N (6401 measured; far-block rank stable vs N) | HIERARCHICAL.md; accuracy = exact-operator polish + residual gate |
| `nec2c` (external) | free-space & real-ground wires within nec2c's own limits | NEC_ADAPTER.md; subprocess-only, never bundled |
| `gpu_dense` | code + bitwise CPU/GPU kernel parity | GPU_BASELINE.md; **rc-3 refusal on this machine (no CUDA)** until the 4090 runbook executes |
| `auto` | deterministic pre-decision per frozen M7 policy | SOLVER_SELECTION.md; no runtime fallbacks, audit trail in `diagnostics["auto_selection"]` |

## Sizing & scale (measured, CPU fp64, this machine)

- Dense cap for `auto`: 4 GiB (16·N² bytes) → N ≈ 16k segments before
  leaving dense on 40 GiB-class desktops; hmat memory 9.3× below
  dense at N=6401 (HIERARCHICAL §4).
- Sweep cost is linear in points × per-point solve (sweep engine);
  iteration-count pins per deck family exist (M6 ladder test).

## Explicit non-claims (current state)

- No cross-platform CI RESULTS yet (workflows exist, repo un-hosted —
  VERIFICATION.md packaging row).
- No native installers claimed (sdist+wheel only, RELEASE.md).
- GUI i18n: chrome EN/RU shipped (M9c, leak-scan gated); action log
  and core diagnostics are English by design (CLI parity). The report
  dossier is EN/RU (M8e).
- Modal editors, matching-network tools, PRO 3D surface options
  (scales/slices/overlays): deferral notes in FEATURE_PARITY /
  CLI_REFERENCE. (3D baseline — wires, |I| colors, gain surface —
  shipped M8i.)
- Any GPU performance statement: prohibited until
  docs/GPU_BASELINE.md §3 runbook runs on hardware.

## PWS-3.0 exact cylindrical kernel (wire)

- `galerkin_pws` (default, FP64): exact cylindrical-cell kernel for thin
  wires; validated against the FP64 reference path on the model classes
  above. Validity boundary: thin-wire regime only (radius ≪ λ, segment
  length within the frozen recipe); no surface/volume currents.

## RWG 3D solid metallic surfaces (`rwg_surface`)

- 3D surface MoM (RWG triangular patches) for closed/open PEC solids:
  validated on 5 templates — patch, bowtie, strip, corner reflector,
  parabolic dish. Validity boundary: perfectly conducting, zero-thickness
  surfaces in free space; dielectrics, thick shells, and wire-to-surface
  junctions are outside the validated envelope.

## Coherent multi-source phased / smart arrays

- Simultaneous multi-source excitation (V_k ∠ φ_k superposition) with
  coherent pattern combination; validated for wire arrays built from the
  model classes above. Boundary: linear superposition of the wire kernel —
  mutual coupling included, but feed-network hardware and active
  impedance drift are not modeled.

## Reactively loaded planar reflectarrays

- Wire-dipole phase-compensated unit cells (`build_reflectarray`, solved via
  `galerkin_pws`) illuminated by a focal dipole feed over a backing wire-grid
  screen. Boundary: thin-wire cells with lossless single-frequency `rjx`
  phase loads; broadband and dielectric-substrate reflectarrays are unvalidated.
