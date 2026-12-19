# AntFieldBench — Benchmark Cards

A **benchmark card** is a versioned scientific artifact (PLAN.md §5), not an
informal stopwatch run. Each card freezes one problem — geometry,
segmentation, formulation, frequency, ground, excitation — together with
**independent expected results and tolerance rationale**, so every algorithm /
precision / backend combination can be confirmed against it.

Card schema: `antfieldbench/benchmark-card@0.1` (this file is the spec until
a machine-readable schema lands with the M2 runner).

## Lifecycle rules

1. **Cards are immutable once used.** Corrections create a new card version
   (new `id` suffix), never an edit — benchmark history must stay auditable.
2. **Never report a speedup without accuracy and memory data** (PLAN.md §5.4,
   AGENTS.md §1.5). Timing rows in reports must pair with the card's
   observables.
3. **Environment is part of the record:** GPU model/VBIOS state, clocks,
   power limit, driver, CUDA toolkit, temperature, throttling; stock vs
   unlocked RTX 4090 profiles are reported separately (PLAN.md §5.6) and the
   application never requires an unlocked profile.
4. **Negative results are valuable:** an abandoned strategy gets a documented
   benchmark report, not a silent deletion (PLAN.md §7).
5. `size.model_hash` is computed by the M1 reference solver over the frozen
   problem; until then it is `null` and the card is *draft* status.

## Card structure

| Key | Meaning |
|---|---|
| `card_schema` | must be `antfieldbench/benchmark-card@0.1` |
| `id` | unique, prefixed `bench-`, versioned |
| `title` / `milestone` / `created` | human metadata; `milestone` = first milestone that must run this card |
| `formulation` | EFIE formulation, basis/testing, kernel version — `status: "TBD-M1"` until PLAN.md §3.1 freeze |
| `problem` | `freq_hz`, `unit_mode`, `ground`, `segmentation`, `antennas[]` — same wire/source/load structure as `.afb.json` (docs/FILE_FORMATS.md §1), so cards load directly into the document IR |
| `expected[]` | observables with `value_re`/`value_im`, `tolerance` (`abs`, optional `rel`), and a `reference` citation |
| `provenance` | `reference_sources[]` + `tolerance_rationale` |
| `size` | `unknowns_estimate`, `model_hash` (null until M1) |
| `tags` | free-form classification (canonical, convergence, ill-conditioned, …) |

## Tolerance policy (PLAN.md §5.2)

- No single relative-error threshold on input impedance. Measure complex Zin,
  current vector (L2/L∞/phase), fields, powers, residual, convergence — each
  with observable-specific absolute/relative criteria.
- Literature values (cited in each card) are *starting* expectations; the
  validity envelope is confirmed — and the tolerance justified or revised —
  when the M1 reference solver lands. Revisions create a new card version.

## Starter cards (M1 targets)

| Card | Problem | Expected (literature) |
|---|---|---|
| `bench-001-halfwave-dipole` | thin λ/2 dipole, free space | Zin ≈ 73 + j42.5 Ω (Balanis) |
| `bench-002-quarterwave-monopole-pec` | λ/4 monopole over perfect ground | Zin ≈ 36.5 + j21.2 Ω (image theory) |
| `bench-003-small-square-loop` | square loop, C = 0.1λ | Rr ≈ 1.974 Ω = 20π²(C/λ)² (small-loop) |

## Runner (planned M2)

`antfieldbench bench benchmarks/cards/*.json --backend <name>` will assemble
each card through the document IR, solve with the selected backend, compare
against `expected[]` with the card tolerances, and emit a report pairing
accuracy + runtime + memory + environment metadata.