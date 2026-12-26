# AFB-02 — Pass/Fail Specification Limit Masks (`setup.limits`)

**Source note:** `AGENT_LIMIT_MASKS.md`. **Depends on:** nothing.
**Unlocks:** AFB-06 (yield vs masks), AFB-08 (mask strip), AFB-10
(`af_check_limits`). **Effort:** 2–3 days. **Gate:** §6.

## 1. Goal

Keysight-ADS-style limit lines on SWR / gain / F/B (plus R, X) plots:
shaded violation zones, a signed margin, a global PASS/FAIL pill, and a
machine-readable evaluator that `optimize`, Monte Carlo, and MCP all call.
Pure analysis; no solver changes.

## 2. Verified anchors

- `model/document.py:SolveSetup` — fields `zref_ohm`, `fb_rear_sector_deg`,
  `seg_defaults`, `ground_impedance_mode`, `wire_conductivity_s_per_m`;
  `from_dict` uses `_no_unknown_keys` — **`limits` must be added to the
  allowed-key tuple, `to_dict`, and `from_dict` together**, default `[]`.
  ⚠ **FROZEN HASH CONVENTION:** `model/hashing.py:document_model_hash()`
  must **exclude `setup.limits`** from the physics hash so adding/editing
  visual pass/fail masks does not invalidate cached EM solves or trigger false
  re-solves (while `AFB-01` `diff_revisions` still diffs `setup.limits` in its
  `setup` section).
- Evaluation inputs already exist: `analysis/sweep.py:SweepPoint`
  (`freq_hz`, `zin_ohm`, `swr`, `max_gain_dbi`, `fb_db`) and
  `analysis/derived.py:swr_from_zin`. For 3D solid surfaces (`doc.has_surface`),
  route single-solve and `--range` checks through `rwg_surface` +
  `compute_surface_far_field` (matching `analysis/sweep.py:175`).
- Charts: **`ui/sweep_plot.py`** is Matplotlib (`FigureCanvasQTAgg`);
  **`ui/pattern_view.py` and `ui/smith_view.py` are pure `QPainter` widgets**
  (NOT Matplotlib), sharing `ui/chart_plates.py`. Header/results strip lives
  in `ui/main_window.py` next to the sync status.

## 3. Core — `src/antfieldbench/analysis/limits.py` (headless, numpy only)

```python
@dataclass(frozen=True)
class LimitRule:
    id: str; metric: str; op: str; threshold: float
    f_min_hz: float | None = None; f_max_hz: float | None = None
    # metric ∈ {"swr","gain_dbi","fb_db","r_ohm","x_ohm"}; op ∈ {"<=",">="}

@dataclass
class RuleResult:  # per-rule breakdown
    rule_id: str; passed: bool; worst_margin: float; worst_freq_hz: float | None
    fail_intervals: list[tuple[float, float]]   # contiguous failing freq ranges

@dataclass
class LimitReport:
    passed: bool; rules: list[RuleResult]
    def to_dict(self) -> dict: ...  # JSON-stable, used by CLI --json and MCP

def parse_limits(raw: list[dict]) -> list[LimitRule]     # raises ProjectFileError
def evaluate_limits(rules, points) -> LimitReport        # points: seq of dicts
```

**Semantics (frozen):**
- Band filter: a sample is checked iff `(f_min_hz is None or f >= f_min_hz)`
  and `(f_max_hz is None or f <= f_max_hz)` (inclusive). A rule whose band
  contains **no samples** → `passed=False`? No — **refuse**: `evaluate_limits`
  raises `ValueError("limit rule '<id>' band contains no samples")`. An
  empty evaluation must never silently PASS.
- Margin is signed headroom in the metric's own units:
  `op == "<="` → `margin = threshold - value`; `op == ">="` →
  `margin = value - threshold`. Positive = passing. `worst_margin` is the
  minimum over checked samples (most negative = worst violation).
- Missing metric value (`gain_dbi is None` / `fb_db is None`, e.g. no
  far-field run) → the rule is **not evaluable**: `RuleResult.passed=False`,
  `worst_margin = float("nan")` serialized as `null`, `fail_intervals=[]`,
  and `LimitReport.passed=False` with the rule flagged
  `evaluable: False`. Never treat `None` as a pass.
- `fail_intervals`: maximal contiguous runs of failing samples, reported as
  `(first_failing_freq, last_failing_freq)` of the run (not interpolated
  crossings — interpolation is a display concern, not an evaluation one).
- `parse_limits` validation: `id` non-empty and unique; metric/op in the
  enums; `threshold` finite; band bounds finite, `0 < f_min <= f_max` when
  both set. Any violation → `ProjectFileError` at load time (via
  `SolveSetup.from_dict`), so a bad mask can never reach the solver.

## 4. CLI — `antfieldbench check-limits <path> [--json] [--backend B]`

Runs a sweep over the project's design band? **No** — frozen scope: it
solves at `meta.freq_hz` only and evaluates single-frequency rules; rules
with a band narrower than the single point are still checked against that
point if inside the band, and rules whose band excludes the point raise the
no-samples error (exit 2). A `--range F1 F2 N` flag (added in the same
change, mirroring `sweep`) enables multi-point evaluation. Exit codes:
`0` PASS, `2` FAIL or invalid rules (print the failing rules + margins).
Human output: `PASS (worst margin +0.24 SWR)` / `FAIL: 2 rules violated`.

## 5. GUI

- **Limit editor:** dialog/drawer (from Sweep chart options and the
  Solve/Sweep tab) — table with `Metric`, `<=`/`>=`, `Value`, `Band Min/Max
  MHz`, add/edit/remove. Edits write `setup.limits` through the existing
  pending-edit + undo-snapshot path and log the CLI equivalent
  (`check-limits` + the JSON rule). Persisted on Save only, like other
  setup fields.
- **Chart overlays:** horizontal (or stepped, when the band is bounded)
  threshold line + translucent red shading on the violation side
  (above for `<=`, below for `>=`), band edges marked. Smith chart: no
  shading (impedance masks are R/X rules on the sweep chart only — state
  this in the help text; do not draw misleading Smith masks).
- **Status pill** in the header/results strip next to sync status:
  `PASS (Margin: +0.24 SWR)` / `FAIL (2 rules violated)` / `—` (no rules).
  Re-evaluated on every new solve/sweep; stale pill clears on edit.
- EN/RU keys in `ui/i18n.py`; all 4 themes (shade alpha from theme tokens).

## 6. Tests — `tests/test_limits.py`

Positive: SWR `<= 1.5` on a synthetic sweep (pass with exact margin, fail
with exact worst frequency and one fail interval); gain `>= 7` with a
multi-band rule (`f_min/f_max`) that passes inside and is ignored outside;
R/X rules from `zin_ohm`; boundary sample exactly at threshold passes
(`margin == 0.0`); JSON round-trip through `SolveSetup.to_dict/from_dict`.
Tamper/negative (must fail): rule with no samples in band; `gain_dbi=None`
marks unevaluable and overall FAIL; duplicate `id`; `f_min > f_max`;
non-finite threshold; unknown metric. CLI: exit 0 on PASS fixture, exit 2
on FAIL and on invalid rule; `--json` schema asserted. GUI offscreen:
editor dialog opens, pill updates after a solve. `test_m9c_i18n.py` green.

## 7. Acceptance

- [ ] §6 green; legacy file without `setup.limits` loads/solves/saves
      unchanged (assert `limits` absent from re-saved file when empty —
      omit-when-empty, like `wire_conductivity_s_per_m`).
- [ ] Optimizer/MCP integration points exist but are *wired* only in
      AFB-06/AFB-10 — this phase ships the evaluator + CLI + GUI only.
- [ ] Docs: `docs/FILE_FORMATS.md`, `docs/CLI_REFERENCE.md`, help dialog.

## 8. Non-goals

No mask *optimization* (that's `optimize` + AFB-06), no Smith-chart masks,
no frequency-dependent threshold curves (stepped bands only). Rules are
scalar thresholds; do not add polygon masks.
