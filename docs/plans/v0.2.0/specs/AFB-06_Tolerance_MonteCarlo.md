# AFB-06 — Tolerance Sensitivity (Tornado) & Monte Carlo Yield

**Source note:** `AGENT_MONTE_CARLO.md`. **Depends on:** **AFB-02**
(yield is evaluated against `setup.limits`). **Effort:** 4–5 days. **Gate:** §6.

## 1. Goal

Manufacturing-tolerance analysis: one-at-a-time sensitivity ranked as a
tornado chart (which dimension/load dominates SWR, resonance shift, gain),
and seeded Monte Carlo yield (% of trials passing `setup.limits` / a target
SWR) with percentile envelopes. Uses `gpu_dense` when CUDA is present,
falls back honestly to `galerkin_pws`.

## 2. Verified anchors

- Gated solve pattern: `analysis/sweep.py:sweep_frequencies` (fail-fast,
  provenance per point). Mutation via guarded clone + `from_dict` rebuild
  (as AFB-04). Limits: `analysis/limits.py:evaluate_limits` (AFB-02) —
  Monte Carlo calls it, never re-implements pass/fail.
- Backends: `gpu_dense` (CUDA FP64 `AFB-EFIE-PWS-3.0`, upgraded Dec 24) raises
  an honest refusal without CUDA (`solver/gpu_dense/device.py`). Default auto
  rule when `backend_name=None`: `gpu_dense` if `is_cuda_available()`, else
  `galerkin_pws` (with fallback recorded in provenance). Explicit `--backend`
  overrides are strict — a failed explicit override raises a hard error (no
  silent fallback).
- **3D solid surfaces (`doc.has_surface`):** refuse honestly with
  `ModelGuardError("wire tolerance/Monte Carlo requires a wire model")` in
  v0.2.0.
- No existing tolerance code (`analysis/` has `bakeoff, derived, hfcalc,
  matching, optimizer, sweep` only).

## 3. Core — `src/antfieldbench/analysis/tolerance.py` (headless)

```python
@dataclass(frozen=True)
class ToleranceParam:
    target: str          # "wire_length" | "wire_coord" | "radius_mm" | "height_z" | "load_value"
    wire_id: int | None = None; endpoint: str | None = None; axis: str | None = None
    load_index: int | None = None  # 0-based index in antennas[0].loads (Load has no id field)
    param: str | None = None       # rlc: l_h|c_f|r_ohm; trap: l_uh|c_pf|q; rjx: r_ohm|x_ohm
    tol: float           # magnitude (SI, or fraction when percent=True)
    percent: bool = False
    distribution: str = "normal"   # "normal" (3σ = tol) | "uniform" (±tol)

@dataclass
class SensitivityRow:  # one tornado bar
    param: ToleranceParam; baseline: dict; plus: dict; minus: dict
    span_swr: float; span_f0_hz: float; span_gain_dbi: float; span_fb_db: float
    # spans = |value( +tol ) − value( −tol )|; f0 = resonance freq (min-SWR freq)

@dataclass
class MonteCarloReport:
    n_trials: int; n_ok: int; n_refused: int; refusals: list[str]  # first 20 reasons
    seed: int; backend: str; provenance: dict
    yield_percent: float
    swr_percentiles: dict  # {"p05","p50","p95"} per frequency (single-freq: scalars)
    freqs_hz: list[float] | None
    def to_dict(self) -> dict: ...

def run_sensitivity(doc, params, *, freqs_hz, backend_name=…) -> list[SensitivityRow]  # sorted by span_swr desc
def run_monte_carlo(doc, params, *, n_trials=100, seed=42, freqs_hz=None,
                    backend_name=None, limit_rules=None, target_swr=None,
                    progress_cb=None, cancel_check=None) -> MonteCarloReport
```

**Frozen rules:**
- Sensitivity: baseline + `±tol` per parameter (3 solves/parameter at a
  coarse 3-point band around `meta.freq_hz` by default — enough to locate
  `f0` = min-SWR frequency; `freqs_hz` override for finer bands). Guard
  refusals on a `±` point → that row records `status="refused"` with the
  reason and **excludes** the parameter from ranking (never ranks a
  fabricated span). Rows sorted by `span_swr` descending.
- Monte Carlo: `np.random.default_rng(seed)` — **seeded, deterministic**:
  same seed + same inputs ⇒ identical report (assert in test). `normal`:
  `σ = tol/3` (3σ = tol); `uniform`: `±tol`. Draws are per-parameter
  independent. Default evaluation: single frequency `meta.freq_hz`
  (fast); `freqs_hz` enables envelope mode (percentiles per frequency).
- Pass criterion: if `limit_rules` given (default: `doc.setup.limits` when
  non-empty), trial passes iff `evaluate_limits` passes; else iff
  `swr <= target_swr` (default 2.0). Refused trials count as **not passing**
  and are listed (capped at 20 reasons) — `yield_percent = 100·n_pass/n_trials`
  over **all** trials, not only successful solves. State this in the report.
- `percent=True`: tolerance is a fraction of the parameter's nominal
  value (e.g. 0.01 = ±1 %); nominal read from the document at draw time.
- Cancellation: `cancel_check` returning True raises a headless
  `ComputeCancelled` exception defined in `model/errors.py` (re-exported by
  `ui/workers.py` — **NEVER import from `ui/workers.py` in `analysis/`**, as
  that violates headless purity!) — CLI `--max-trials` cap also enforced.

## 4. CLI — `antfieldbench tolerance <path> --spec SPEC … --trials 100 [--seed 42] [--backend B] [--json] [--range F1 F2 N]`

`--spec` grammar (repeatable):
`wire_length:<int_id>:<tol>[:pct]`, `wire_coord:<int_id>:<p1|p2>:<x|y|z>:<tol>[:pct]`,
`radius:<int_id>:<tol_mm>`, `height:<tol>[:pct]`,
`load:<0_based_idx>:<l_h|c_f|l_uh|c_pf|q|r_ohm|x_ohm>:<tol>[:pct]`.
Prints the tornado ranking + `Production Yield: XX.X% (n=100, seed=42)`;
`--json` emits the full report. Exit 0 always on completion (yield < 100%
is a result, not an error); exit 2 on invalid spec/backend.

## 5. GUI

`Tools ▸ Tolerance & Monte Carlo…` dialog: parameter tolerance table
(editable), Trials, Backend selector (default per §2 rule, with CUDA
availability shown), `QThread` progress + cancel. Results: tornado bar
chart (matplotlib, sorted) beside an SWR cloud/envelope plot, big
**Production Yield: XX.X%** badge, refusal count with reasons on demand.
EN/RU + 4 themes. Dialog is modal and does not modify the document.

## 6. Tests — `tests/test_tolerance.py`

- Determinism: two runs, same seed ⇒ identical `yield_percent` and
  percentiles (bit-identical JSON).
- Ranking oracle: half-wave dipole, length tol ±1% vs radius tol ±10% ⇒
  **length dominates** (span_swr larger by ≥ 2×). Load C ±5% dominates
  over R ±5% on a matched dipole with a series capacitor.
- Distribution shapes: uniform draws stay within `±tol` (assert on a
  stubbed RNG hook or by checking realised values); normal 3σ = tol
  (statistical check with fixed seed, loose bounds).
- Honest refusals: a tolerance that drives a wire below ground ⇒ refused
  trials counted, yield computed over all trials, reasons listed.
- Backend auto-selection vs explicit override: `backend_name=None` on a
  CUDA-less host selects `galerkin_pws` and records it in provenance; an
  explicit `backend_name="gpu_dense"` on a CUDA-less host raises an honest
  refusal (no silent fallback when explicitly requested).
- CLI/GUI offscreen: `--json` schema; dialog opens, runs 10 trials.
- `test_m9c_i18n.py` green.

## 7. Acceptance

- [ ] §6 green; yield uses AFB-02 `evaluate_limits` (grep: no local
      pass/fail re-implementation in `tolerance.py`).
- [ ] Seeded runs reproduce exactly; provenance records backend, fallback,
      seed, n_trials, and the limit rules/target used.
- [ ] Docs: `docs/CLI_REFERENCE.md`, help dialog, `CHANGELOG.md`.

## 8. Non-goals

No yield *optimization* (no search over tolerances), no correlated
tolerances, no GPU batching of trials beyond using `gpu_dense` per solve.
