# EMFieldBench — Benchmark Cards

A **benchmark card** is a versioned scientific artifact (PLAN.md §5), not an
informal stopwatch run. Each card freezes one problem — geometry,
segmentation, formulation, frequency, ground, excitation — together with
**independent expected results and tolerance rationale**, so every algorithm /
precision / backend combination can be confirmed against it.

Card schema: `emfieldbench/benchmark-card@0.1`, validated strictly by
`src/emfieldbench/benchmarks/card.py` (load-time `ModelGuardError`, rc 2).

## Lifecycle rules

1. **Cards are immutable once used.** Corrections create a new card version
   (new `id` suffix), never an edit — benchmark history must stay auditable.
   Applied: the three M0 starter cards (`bench-001/002/003`, formulation
   `TBD-M1`) are **retired**; the M1-freeze replacements carry `-v2` suffixes.
2. **Never report a speedup without accuracy and memory data** (PLAN.md §5.4,
   AGENTS.md §1.5). Timing rows in reports must pair with the card's
   observables.
3. **Environment is part of the record:** GPU model/VBIOS state, clocks,
   power limit, driver, CUDA toolkit, temperature, throttling; stock vs
   unlocked RTX 4090 profiles are reported separately (PLAN.md §5.6) and the
   application never requires an unlocked profile. (M1 is CPU-only; GPU
   recording starts M3.)
4. **Negative results are valuable:** an abandoned strategy gets a documented
   benchmark report, not a silent deletion (PLAN.md §7; refuted-variants
   register: `docs/NUMERICAL_CONVENTIONS.md` §11).
5. **`size.model_hash`:** sha256 of the canonical JSON (sorted keys, compact
   separators, UTF-8) of the card `problem` block, recorded as `sha256:<hex>`.
   The runner verifies it before solving — a mismatch is a tamper signal
   (rc 2). `null` = draft status: skipped with a warning, never silently run.

## Card structure

| Key | Meaning |
|---|---|
| `card_schema` | must be `emfieldbench/benchmark-card@0.1` |
| `id` | unique, prefixed `bench-`, versioned |
| `title` / `milestone` / `created` | human metadata; `milestone` = first milestone that must run this card |
| `formulation` | `status: "FROZEN"` + `id: "AFB-EFIE-PULSE-1.0"` (NUMERICAL_CONVENTIONS §4–§5). Non-FROZEN → honest refusal (rc 3, "not implemented"); FROZEN but wrong id → `ModelGuardError` (rc 2) |
| `problem` | `freq_hz`, `unit_mode`, `ground`, `segmentation`, `antennas[]` — same wire/source/load structure as `.emfb.json` (docs/FILE_FORMATS.md §1), so cards load directly into the document IR; optional `setup` object (strict project-schema keys only, e.g. `ground_impedance_mode`) is merged over the default `zref_ohm: 50` |
| `expected[]` | observables with `value_re`/`value_im`, `tolerance` (`abs` required > 0, `rel` optional ≥ 0), and a `reference` citation (required) |
| `provenance` | `reference_sources[]` + `tolerance_rationale` |
| `size` | `unknowns_estimate`, `model_hash` (`sha256:<hex>` or `null` = draft) |
| `tags` | free-form classification (canonical, convergence, ill-conditioned, …) |

## Tolerance policy (PLAN.md §5.2)

- No single relative-error threshold on input impedance. Measure complex Zin,
  current vector (L2/L∞/phase), fields, powers, residual, convergence — each
  with observable-specific absolute/relative criteria.
- Per-component gate: `|Δ| ≤ max(abs, rel·|expected|)` against the pinned
  value. Literature values are *starting* expectations; when the M1 reference
  solver measured the true values, a new card version pinned them with the
  measurement rationale (v2 cards). Further revisions create new versions.

## Card status — M2

**v2 cards (active).** Pinned values measured by the repo
`ReferenceDenseBackend` (AFB-EFIE-PULSE-1.0, FP64); full evidence:
`docs/M1_VALIDATION.md` (M1 cards), `tests/test_m2_fields.py` + cards below
(M2 field cards).

| Card | Problem | Pinned observable(s) | Gate |
|---|---|---|---|
| `bench-001-halfwave-dipole-v2` | thin λ/2 dipole, free space, N=1281, C0 | Zin = 79.7957168770348 + 46.454192619155485j Ω | full complex Zin |
| `bench-002-quarterwave-monopole-pec-v2` | λ/4 monopole over PEC, N=641, B0 | Zin = 39.877805257142306 + 23.23816309870573j Ω | full complex Zin |
| `bench-003-small-square-loop-v2` | square loop C=0.1λ, N=164, 4 junction rows | Zin = 0.013631863217900563 + 210.93222925098942j Ω | `zin_ohm_re` only (reactance spread is basis-class: recorded, not gated) |
| `bench-004-dipole-far-field-gain-v2` | same problem as 001 (identical model_hash) | `max_gain_dbi` = 2.167962360611147, `power_balance_rel` = 2.0559351514039295e-07 | both, scalar envelope |
| `bench-005-monopole-pec-gain-v2` | same problem as 002 (identical model_hash) | `max_gain_dbi` = 5.17826190116991, `power_balance_rel` = 2.0527297016259778e-07 | both, scalar envelope |
| `bench-006-dipole-feed-load-v2` | problem 001 + 50+j0 Ω rjx load at C0 (M2b) | Zin = 129.7957168770348 + 46.454192619155485j Ω | full complex Zin — analytic Sherman–Morrison expectation: 001's pinned Zin + exactly 50 Ω (feed-segment load identity, §6) |
| `bench-007-dipole-taper-seg-v2` | problem 001 wire with tapered wire segmentation SEG −1, recipe defaults DM1=200/DM2=20/SC=2/EC=1 → N=14, feed B6 (M2c) | Zin = 177.34284784231514 + 594.1603054013754j Ω | full complex Zin — frozen-recipe oracle (OK1M §2); B6 spans one whole λ/17.14 middle segment (documented wide-gap consequence, §7); pins the per-end tiling bookkeeping (§11 #19) |
| `bench-008-real-ground-elevated-dipole-v2` | elevated horizontal dipole L=20 m @ z=10 m (0.47λ), N=41, a=2 mm, real ground εr=13 / σ=5 mS/m (M2d-A) | Zin = 3688.3449853869433 − 173.94934332275227j Ω, `max_gain_dbi` = 8.643334999482185, `power_balance_rel` = 0.259308132443889 | full complex Zin (bitwise == `perfect`-mode solve — the M2d-A semantic) + both scalars; `power_balance_rel` is an HONESTY observable (genuinely > 0: PEC-image Zin excludes ground absorption; a broken real-ground field path moves it ≥ 1e-2) |
| `bench-009-sommerfeld-compose-ground-dipole-v2` | golden-deck horizontal dipole L=5.09 m (0.48λ) @ h=0.02λ, 28.47 MHz, N=45, a=0.5 mm, real ground εr=10 / σ=2 mS/m, `setup.ground_impedance_mode: "sommerfeld"` (M2d-B) | Zin = 102.07724340144712 + 60.940487147655936j Ω, `max_gain_dbi` = −4.687905105167163, `power_balance_rel` = 0.931775365985517 | full complex Zin + both scalars; hermetic nec2c golden residual 29.37 Ω (delta-gap feed-width discretization, first-order in N — convergence ladder 29.37 → 15.38 → 8.82 Ω for N = 45 → 91 → 181 in tests/test_m2d_sommerfeld.py); compose strictly closer to the NEC2 golden than the PEC image (ratio 0.2945, \|Z_somm−Z_pec\| = 118 Ω proves ground loss inside Z); `power_balance_rel` is an HONESTY observable — with Sommerfeld Z it includes ground absorption inside Z (93.2% of accepted power), which PEC-image Zin cannot express |

M2 field cards reuse the M1 problem blocks verbatim — the field engine
consumes the frozen EFIE currents, so any kernel regression trips both the
Zin cards and the field cards. Card 006 (M2b) extends 001 with a feed-segment
load: its expectation is *derived analytically* (rank-1 Sherman–Morrison
identity — a load on the feed segment adds exactly to Zin), so it gates the
load-insertion path without inventing a new measurement. Card 007 (M2c)
replaces 001's uniform grid with the frozen wire-taper recipe: its pin is a
*measured recipe oracle* (the wide-gap delta-gap value is physics of the
recipe, documented — convergence evidence in M1_VALIDATION §5.1), gating the
candidate sequence, per-end bookkeeping, middle parity rule and taper tiling
in one value. Card 008 (M2d-A) is the real-ground oracle: the elevated
geometry sits inside the reflection-coefficient validity window, its Zin pin
is bitwise the `perfect`-mode solve (the frozen semantic — real ground moves
the FIELDS only), and its `power_balance_rel` pin is an honesty observable
(the ground-loss fraction, never rounded toward zero). Card 009 (M2d-B) is
the Sommerfeld compose oracle: the golden-deck low dipole with ground loss
inside Z — its Zin pin is strictly closer to the hermetic nec2c golden than
the PEC image (ratio 0.2945; |Z_somm−Z_pec| = 118 Ω proves ground loss
genuinely enters Z), and its `power_balance_rel` pin (0.9318) is the
ground-absorption fraction PEC-image Zin cannot express. The 400×720
radiation integral runs **only for cards that declare M2 observables**
(~12 s per card at benchmark sizes; never paid by default). Gain reference:
accepted power, NUMERICAL_CONVENTIONS §8; grid frozen at the default 5°×5°
recipe — a grid revision is a new card version.

Delta-gap sensitivity note: the textbook induced-EMF dipole value
73 + 42.5j differs from the delta-gap solve by a genuine ~+6.8 Re / ~+3.95 Im
offset (documented, M1_VALIDATION §3.3); small-loop Rr shows a genuine +12 %
pulse-basis excess vs the closed form (momwire-anchored). v1 literature pins
(e.g. Rr = 1.974 Ω) were refuted — see NUMERICAL_CONVENTIONS §11.

**v1 cards (retired).** `bench-001/002/003-*.json` (no `-v2`), formulation
`TBD-M1`. Kept for audit history; the runner refuses them honestly (rc 3,
"not implemented … pre-freeze cards are not runnable at M1"). Never edit or
delete them — retirement is the record.

## Runner (live at M1)

`src/emfieldbench/benchmarks/runner.py` + CLI `emfieldbench bench`:

```bash
uv run emfieldbench bench                      # default dir: benchmarks/cards
uv run emfieldbench bench path/to/card.json    # explicit cards
uv run emfieldbench bench --dir DIR --json     # machine-readable report
```

Per-card statuses: `passed` / `failed` (tolerance or hash violation) /
`refused` (NotImplementedError — pre-freeze card, or a feature the backend
honestly does not implement) / `error` (`ModelGuardError` — corrupt/tampered
card, schema violation).

**Exit-code precedence (frozen):** any `failed`/`error` or empty result set →
`2`; else any `refused` → `3`; else → `0`. A non-zero exit always carries the
reason on stderr (`error:` / `not implemented:` prefixed lines); `--json`
emits the full per-card report on stdout regardless.

Note: the default card directory also contains the retired v1 cards, so a bare
`emfieldbench bench` exits **3** (refusal precedence = the retirement record,
not a regression). Gate the active cards explicitly:
`emfieldbench bench benchmarks/cards/*-v2.json` → rc 0.

Future backends (M3+ GPU, M2d-B Sommerfeld-compose ground) add their own card
gates; the pinned v2 values are the M1 FP64 reference contract.