# AntFieldBench — NEC-2 Engine Adapter (M2e spike)

Status: **spike delivered M2e** — Strategy H (PLAN.md §4) first slice:
card export + subprocess adapter + punch parsing, with the gn-2 oracle
channel *verified end-to-end on this machine*. All outside-envelope
features are honest refusals (rc 3). Code:
`src/antfieldbench/solver/nec2c/` (`cardgen`, `engine`, `punch`,
`backend`).

## 1. What it is (and is not)

An **independent comparison source within its documented model class**
(PLAN.md §4 Strategy H). AntFieldBench never links, embeds, or
redistributes NEC code: it translates the project document into NEC
input cards, runs a **user-installed `nec2c`** binary as a subprocess,
and parses the punch into the canonical `Solution`. Provenance always
records `solver="nec2c"` and `formulation="EXTERNAL-NEC2 (nec2c)"` —
external results are never presented as AFB-engine results, and no
AFB residual gate is claimed for them.

Engine resolution: `ANTFIELDBENCH_NEC2C=/path/to/nec2c`, else `nec2c`
on `PATH`. Missing engine → honest refusal naming the env var (rc 3).
Engine used for the recorded verification (2026-12-20): nec2c 1.3.1 +
the KJ7LNW maintained fork, built from source on macOS arm64
(`cc -O2` over the flat file list — autotools not required).

## 2. Card dialect (the part that will bite you)

nec2c (1.3.x / fork) does **not** accept classic fixed-column NEC-2
cards. Its parser scans integers first, then reals, per card, and
rejects a decimal point inside an integer slot. Every rule below was
established empirically (2026-12-20) and is pinned by
`tests/test_m2e_nec_adapter.py::test_card_dialect_golden`:

| Rule | Verified behaviour |
|---|---|
| Comments | start with `#`; the classic `0` prefix parses as a geometry card → abort |
| `GW` | 2 ints + 7 reals, **no NDX slot**: `GW n nseg x1 y1 z1 x2 y2 z2 rad` |
| `GM` | 2 ints + 7 reals; BOTH a rotation triple *and* a translation triple: `GM 0 0 0 0 0 0 0 tx ty tz` — drop one int and a translation silently becomes a rotation (structure not lifted, no error) |
| Command cards | 4 ints + 6 reals: `EX 0 w p 0 V_re V_im` (**real + imaginary parts** of the incident voltage — magnitude/phase is the `EZ` card; verified: `EX ... 1. 90.` behaves as V = 1+90j), `GN iperf 0 0 0 eps sigma`, `FR 0 1 0 0 mhz` |
| Card order | structure before `GE`; `EX`/`GN`/`FR`/`RP` **after** `GE` |
| Run trigger | nec2c 1.3.x executes + prints only on an `RP`/`XQ` card (newer nec2c runs at EOF); the adapter always emits a 1-sample `RP 0 1 1 0 0 0 0 0` |
| File names | the `-i`/`-o` arguments land in `char[81]` buffers — macOS's default deep `$TMPDIR` overflows them ("Input file name too long"); the adapter shortens its scratch dir |

**Engine capability quirk (nec2c itself, both 1.3.1 and the fork):**
`GN 0` (perfect-ground images) of *very low horizontal wires* produces
a singular banded matrix → the punch prints `NAN` currents. The
adapter converts that into a `ModelGuardError` naming the limitation,
never a silent NaN solution. (At h = 0.02λ, `GN 1` is numerically the
robust PEC proxy: it reproduces the PyNEC perfect-ground literal to
0.02 Ω.)

## 3. Comparison metadata (read before interpreting any difference)

NEC-2 and `AFB-EFIE-PULSE-1.0` share the pulse basis but differ in
testing (point matching vs sinusoidal Galerkin), the thin-wire kernel
(NEC-2 applies the extended thin-wire kernel to straight segments) and
delta-gap placement details. On the **identical uniform-45 deck** (the
bench-009 geometry) the measured AFB-minus-nec2c impedance offsets:

| Case | nec2c (gn) | AFB reference_dense | AFB − nec2c |
|---|---|---|---|
| free space, u45 | 71.285 − 5.200j | 75.949 + 24.611j | 4.664 + 29.811j |
| h = 0.02λ, gn 2 (ε=10, σ=2 mS/m) | 96.926 + 33.308j | 102.077 + 60.940j | 5.151 + 27.632j |

The offset is **the same convention family**: the ground-case offset
stays within 0.5 Ω (Re) / 2.2 Ω (Im) of the free-space offset — the
engines agree on the ground physics and disagree by an excitation/
kernel constant. `test_live_u45_cross_offset_family` pins this claim
(component-wise < 3 Ω) plus the nec2c values themselves (2e-3 Ω punch
precision). Cross-solver *agreement targets* for future milestones
(M4 comparisons) derive from this family, not from ad-hoc tolerances.

## 4. Validation record

The adapter's card translation was validated by **reproducing momwire's
nec2c gn-2 golden matrix** (18 dipole cases: h ∈ {0.02 … 0.5}λ ×
grounds (10, 2 mS/m), (13, 5), (3, 1); `tests/golden_refl_coef_ground.py`
"finite" literals, geometry `tests/fixtures_refl_coef_geoms.py`):
**18/18 reproduced, worst deviation 1e-4 Ω** = punch print ulp — i.e.
bit-for-bit at printed precision. Full table: docs/M1_VALIDATION.md §12.
The 3-wire [21,3,21] fine-feed mapping (`EX 0 2 2` = centre fine
segment) is the exact oracle deck.

## 5. Spike envelope (honest refusals)

Supported: straight wires (`GW`), explicit uniform `seg > 0`,
single source with C/B/E + signed-offset pulses on odd-N grids,
single logical antenna list, ground `free` / `perfect` / single-layer
`real` (GN 0 for `ground_impedance_mode: "pec"`, GN 2 for
`"sommerfeld"` — the semantic mapping is exact, not approximate),
lambda unit mode, `zref`-independent outputs `zin` + `currents`.

Refused (each `NotImplementedError` naming its path forward): loads
(NEC `LD`/`TL` mapping), multi-source decks, tapered/auto segmentation
(`GX`/`GC`), insulated radii, multi-layer ground, `add_height_m`,
`virtual_ground`, far-field/near-field punch mapping, even-N feed
grids.

## 6. Security/licensing

nec2c: the original NEC-2 is public domain (LLNL); nec2c's author
declares the translation public domain too, while some distros package
it GPL-3. Either way AFB's stance is uniform: **external tool, not a
dependency** — never linked, never bundled, never redistributed
(same policy as momwire). The adapter code is Apache-2.0; a GPL-tagged
nec2c binary cannot reach AFB's build (subprocess + plain files only).
See docs/DEPENDENCIES.md (external tools table).
