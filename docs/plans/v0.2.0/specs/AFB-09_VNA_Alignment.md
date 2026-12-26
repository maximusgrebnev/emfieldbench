# AFB-09 — NanoVNA `.s1p` Live Overlay, Vector Phasing & Trace Arithmetic

**Source note:** reconstructed from `Add NanoVNA .s1p Live Measurement.md`
(the `AGENT_ANTFIELDBENCH_VNA_ALIGNMENT.md` referenced by the Complete
Engine plan was **not in the zip**). **Depends on:** AFB-05 (per-source
fields for phasing). **Effort:** 4–5 days. **Gate:** §7.

## 1. Goal

Close the loop between simulation and bench: import NanoVNA/Touchstone
`.s1p` measurements (with live auto-reload), see simulated-vs-measured
deltas, steer multi-source arrays by coax delay/phase from cached fields
(zero solver calls), and do trace arithmetic (`A−B`, XPD, `|Z_A−Z_B|`).

## 2. Verified anchors — what already exists

- `io/exports.py:write_touchstone_s1p` writes **Z-format RI only**
  (`# Hz Z RI R 1`, fixed by a CHANGELOG audit). There is **no reader**.
  This phase adds the reader; do not modify the writer's format.
- `analysis/derived.py:reflection_coefficient` for `Γ ↔ Z` conversion.
- Multi-source fields: `Solution.currents_total`, per-source far field via
  AFB-05's short-circuit / `Z0`-terminated convention. Phasing superposes
  **cached** per-port fields — if AFB-05 has not landed, AFB-09 must not start
  (hard dep). For `doc.has_surface` models: `.s1p` import & overlay works
  identically against `rwg_surface` sweeps; vector phasing (`alignment.py`)
  refuses honestly with `ModelGuardError` (no multi-source wire feeds).
- File watching: `PySide6.QtCore.QFileSystemWatcher` (GUI only — the
  reader itself stays headless).

## 3. Core 1 — `io/touchstone.py` (headless) + watch mode (GUI)

```python
@dataclass
class Touchstone1Port:
    freqs_hz: np.ndarray; gamma: np.ndarray   # renormalized to zref_ohm
    z0_file_ohm: float; data_format: str; freq_unit: str; source: str

def read_s1p(path, *, zref_ohm=50.0) -> Touchstone1Port
def gamma_to_z(gamma, z0) -> np.ndarray; def z_to_gamma(z, z0) -> np.ndarray
```

**Frozen parsing rules (Audit Fix — Touchstone 1.0 `S` & `Z`):**
- Header: `# <unit> <param> <format> R <z0>` where `unit ∈ {Hz,kHz,MHz,GHz}`,
  `param ∈ {S, Z}` (1-port — supporting `Z` enables round-tripping
  AntFieldBench's own `io/exports.py:write_touchstone_s1p` `# Hz Z RI R 1`
  exports as well as all NanoVNA `S` files!), `format ∈ {RI, MA, DB}`.
  Missing header ⇒ `ProjectFileError`. Data lines: `freq  v1  v2`; comments
  start with `!`. Blank lines ignored.
- Conversion:
  - When `param == "S"` (standard NanoVNA):
    - `RI`: **`Γ = v1 + 1j * v2` directly** (real/imag of `S11`, NOT `Z`!).
    - `MA`: `Γ = v1 * exp(1j * deg2rad(v2))` (linear magnitude + phase deg).
    - `DB`: `Γ = (10 ** (v1 / 20)) * exp(1j * deg2rad(v2))`.
  - When `param == "Z"` (e.g. AntFieldBench `# Hz Z RI R 1`):
    - `RI`: `Z = z0_file * (v1 + 1j * v2)`; `MA`/`DB` analogous for `Z / z0_file`;
      then `Γ = (Z − z0_file) / (Z + z0_file)`.
  - **Renormalization to `zref_ohm`** (when `z0_file != zref_ohm`):
    convert via `Z = z0_file * (1 + Γ) / (1 − Γ)` (guard `|1 - Γ| < 1e-12` →
    open `Γ_new = +1`), then `Γ_new = (Z − zref) / (Z + zref)`.
  - Passive guard (aligned with AFB-07): `|Γ| > 1 + 1e-9` ⇒
    `ProjectFileError` (clamp tiny numerical overshoot `1 < |Γ| ≤ 1 + 1e-9`
    to `1.0`, allowing open/short `|Γ| == 1` calibration checks).
- Refuse (`ProjectFileError`): non-finite values, ≤ 1 data point,
  non-increasing frequencies, duplicate frequencies, unknown unit/format.
- **Auto-reload watch:** GUI `QFileSystemWatcher` on the imported path;
  on change, re-parse (headless reader) and refresh the overlay within
  one event-loop turn; a malformed rewrite shows the parse error and
  **keeps the last good curve** (never blank the chart on a half-written
  file). Watch is opt-in ("Live VNA Watch" toggle), off by default.
- **Delta readout:** at the simulated design frequency (interpolated):
  `Δf₀` (measured vs simulated min-SWR frequency, MHz), `ΔSWR_min`,
  `ΔZ_in` (complex, Ω). Displayed under the Smith/Sweep chart; computed
  by `analysis/trace_math.py` (§5), not ad hoc in the widget.

## 4. Core 2 — `analysis/alignment.py` (headless)

```python
@dataclass(frozen=True)
class SourcePhase:
    delay_m: float = 0.0    # coax length ΔL [m]
    vf: float = 1.0
    delay_s: float = 0.0    # explicit time delay Δt [s]
    phase_deg: float = 0.0
    invert: bool = False    # Ø 180°

def superpose_fields(per_port_fields, phases, freq_hz) -> SuperposedField
#   F_total(θ,φ) = Σ_k  w_k · exp(-j(2πf·(delay_m/(c·vf) + delay_s)) + j·phase_deg)
#                  · (-1 if invert) · F_k(θ,φ)
#   w_k from the port's source amplitude (preserved from the solve)
```

- Pure function over cached complex field grids (same `(θ, φ)` grids for
  all ports — validate shape match, refuse otherwise).
- **Apply Weights to Sources:** writes the *equivalent* source phase
  `φ_k + phase_deg − 360°·f·(delay…)` and voltage scaling into the
  document via the guarded edit path (pending edit + undo snapshot), so a
  subsequent Solve reproduces the superposed pattern. The drawer states
  plainly: "Apply converts coax delay to an equivalent phase at the
  design frequency only — a true delay is frequency-dependent."
- GUI drawer: per-source sliders/steppers (ΔL m, Δt ns, Δφ deg, invert),
  live 2D/3D pattern preview from cache. Zero solver calls while dragging
  (asserted by solve counter in test).

## 5. Core 3 — `analysis/trace_math.py` (headless)

```python
def trace_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray          # A − B (dB domain inputs)
def trace_sum(a: np.ndarray, b: np.ndarray) -> np.ndarray           # A + B (complex inputs)
def impedance_error(z_a, z_b) -> np.ndarray                         # |Z_A − Z_B| [Ω]
def xpd(gain_co: np.ndarray, gain_cross: np.ndarray) -> np.ndarray  # Gain_co − Gain_cross [dB]
```
All validate equal shapes / finite inputs (`ValueError` otherwise).
GUI "Trace Math" selector on Sweep/Pattern charts: `A`, `B` pickers
(simulated vs measured, matched vs unmatched, two revisions via AFB-01),
operation selector, result trace in a distinct theme colour.

## 6. CLI

```
antfieldbench vna-import <file.s1p> [--zref 50] [--json]
antfieldbench align <path> --weights "1@0deg,1@90deg" [--freq HZ] [--json]
```
`vna-import` prints freq range, point count, `Z0` file vs target, and
min-SWR summary. `align` recomputes the superposed pattern summary
(max gain, direction) for the given weights and prints it (no file write
unless `--apply OUT`).

## 7. Tests — `tests/test_vna_alignment.py`

- `.s1p` RI/MA/DB fixtures (hand-computed): identical Γ from all three
  formats within 1e-12; unit scaling Hz→GHz exact; renormalization
  `Z0_file=75 → zref=50` matches the `Z`-round-trip formula; malformed
  (non-finite, duplicate freq, unknown unit, `|Γ|>1`) ⇒ `ProjectFileError`.
- Phasing parity: superposed field from `alignment.py` vs a full
  multi-source solve with equivalent source phases ⇒ max-gain direction
  within 1°, gain within 0.05 dB. Zero solver calls while adjusting
  sliders (counter test).
- Trace math: `A−B` on known dB arrays; XPD on co/cross arrays; shape
  mismatch refuses.
- GUI offscreen: watch toggle on a temp file, rewrite ⇒ overlay refreshes
  with new data; malformed rewrite ⇒ last good curve retained + error
  shown. `test_m9c_i18n.py` green.

## 8. Acceptance

- [ ] §7 green; reader never modifies the writer's `.s1p` format.
- [ ] Watch mode never crashes the GUI on a malformed file.
- [ ] Docs: `docs/FILE_FORMATS.md` (reader), `docs/CLI_REFERENCE.md`, help.

## 9. Non-goals

No Touchstone v2 / multi-port `.s2p` *import* (AFB-05 exports `.sNp`;
importing measured S₂₁ is a v0.3.0 item), no VNA hardware drivers
(file-based only), no calibration routines.
