# AFB-04 — Dynamic Parameter Scrub (Precomputed Grid + Mouse-Wheel Tuning)

**Source note:** `AGENT_DYNAMIC_SCRUB.md` (= `Scrub.md`, deduplicated).
**Depends on:** **AFB-01** (Apply commits a revision). **Effort:** 5–7 days.
**Gate:** §7.

## 1. Goal

Precompute a dense, guarded parametric grid once (background `QThread`),
then scrub through pre-verified states at interactive rates with the mouse
wheel, slider, or arrow keys — updating 3D geometry/currents/pattern,
2D polar cuts, Smith locus, and `Zin/SWR/Ga/F/B` readouts **from cache, no
solver calls per step**. **Apply** commits the chosen frame through the
undo path and (with AFB-01) records a revision.

## 2. Verified anchors

- Mutation must go through the same guarded path as editing: clone the
  `AntennaDocument`, apply the parameter, rebuild via
  `AntennaDocument.from_dict(doc.to_dict())` (schema guards) and let the
  solver's `ModelGuardError` surface per grid point (Δ/a, intersections,
  ground penetration). Do not hand-edit wire lists.
- Solvers: `solver.get_backend(name)`, `SolveProblem(document, freq_hz,
  outputs=…)`, `SolverOptions(backend=…)`, `fields/farfield.py:compute_far_field`.
  `analysis/sweep.py` shows the gated-solve pattern to mirror.
- Background work: `ui/workers.py:ComputeWorker(QThread)` with
  cancellation (`ComputeCancelled`) — reuse it; progress goes to the
  header `ActivityPill` (see `main_window.py`).
- Undo: snapshot list `_undo_stack` (§ AFB-01) — Apply pushes the
  pre-scrub document first.
- Wire geometry edits in the GUI use project length units (`meta.unit_mode`)
  — scrub targets are in **SI metres / Hz / Ω / V / deg** at the core
  boundary and converted at the UI edge only.

## 3. Core — `src/antfieldbench/analysis/param_scrub.py` (headless)

```python
@dataclass(frozen=True)
class ParamTarget:
    kind: str            # "wire_coord" | "height_z" | "load_value" | "source_value" | "frequency"
    wire_id: int | None = None       # Wire.id is int (document.py:189)
    endpoint: str | None = None      # "p1" | "p2"  (wire_coord only)
    axis: str | None = None          # "x" | "y" | "z" | "length" (symmetric length scale)
    load_index: int | None = None    # 0-based index in antennas[0].loads (Load has no id field)
    param: str | None = None         # rlc: l_h|c_f|r_ohm; trap: l_uh|c_pf|q; rjx: r_ohm|x_ohm
    source_index: int | None = None  # 0-based index in antennas[0].sources (Source has no id field)
    def validate(self, doc) -> None  # unknown index/id/kind or doc.has_surface → ModelGuardError

@dataclass
class ScrubFrame:
    value: float; status: str          # "ok" | "refused"
    reason: str | None = None          # exact guard message when refused
    doc_snapshot: dict | None = None   # serialized AntennaDocument (ok only)
    zin_ohm: complex | None = None; swr: float | None = None
    max_gain_dbi: float | None = None; fb_db: float | None = None
    currents: np.ndarray | None = None # per-segment, solve order
    ff_2d: dict | None = None          # {"zenith_deg","azimuth_deg","gain_dbi","fb_db"?} cuts
    ff_3d: object | None = None        # FieldDataset-like summary, only if requested

@dataclass
class ParametricCache:
    target: ParamTarget; values: np.ndarray
    frames: list[ScrubFrame]
    zin_array: np.ndarray   # complex, NaN where refused
    swr_array: np.ndarray; gain_array: np.ndarray
    best_swr_idx: int | None  # min SWR among ok frames, else None

def build_parametric_cache(base_doc, target, v_min, v_max, *, n_steps=31,
                           backend_name="galerkin_pws",
                           include_3d_pattern=False, progress_cb=None,
                           cancel_check=None) -> ParametricCache
```

**Frozen rules:**
- `n_steps` must be odd (default 31) so the centre index is the nominal
  grid point; even → `ValueError`. `v_min < v_max`, both finite, `n_steps ≥ 3`.
  Grid is `np.linspace(v_min, v_max, n_steps)`.
- Per point: clone → apply → guarded rebuild → gated solve
  (`outputs=("zin","currents")` + far-field only when `include_3d_pattern`
  or 2D cuts are requested — 2D cuts are always computed for ok frames:
  principal-plane cuts at 5° steps). Any `ModelGuardError`/`ValueError`
  from guards or solver ⇒ `status="refused"`, `reason=str(exc)`, **continue
  with the next point**. A refusal never aborts the cache.
- `height_z` translates **all** wires (and loads/sources stay attached to
  wires by pulse code — no separate repositioning). `wire_coord:length`
  scales the wire symmetrically about its midpoint, preserving radius.
  `load_value`/`source_value` edit the named element's field; `frequency`
  sets `meta.freq_hz` only.
- `best_swr_idx` ignores refused frames. If **all** frames are refused,
  `best_swr_idx=None` and the cache is still returned (the UI shows the
  refusal banner) — do not raise.
- Caches are **in-memory only** (currents + snapshots can be large). No
  disk persistence in v0.2.0.

## 4. UI — `src/antfieldbench/ui/param_scrub_bar.py` (new) + `main_window.py` wiring

Entry points: `Tools ▸ Dynamic Parameter Scrub…` and right-click on a
Geometry/Elements row → "Scrub this parameter…".
- **Setup:** parameter selector (populated from the current document:
  wires × endpoints × axes, loads, sources, height, frequency), Min/Max/
  Steps spinboxes, **Precompute Grid** button → `ComputeWorker`, progress
  in `ActivityPill`, **Cancel** supported (partial cache discarded — state
  this; a partial cache would mislead `best_swr_idx`).
- **Scrubbing:** `WheelScrubSlider` (custom `QSlider` subclass accepting
  wheel notches ±1 frame; `Alt+Wheel` over the 3D viewport / Smith chart
  does the same), numeric readout (`value` + units), `<`/`>` step buttons,
  `Left`/`Right` ±1, `Home`/`End` bounds, `B` → `best_swr_idx`.
- **Refused frame:** amber/red banner with the exact `reason`, last valid
  plot retained (or a clear "no valid frame" overlay if none yet). The
  slider still moves; readouts show `—` and never the previous frame's
  numbers presented as current.
- **Multi-view update (budget <16 ms/step, measured — see §7):** Smith
  draws the full `zin_array` locus once (thin line) + live marker per step;
  3D updates wire geometry + current scalars + pattern surface **in place**
  (no VTK render-window rebuild); 2D polar + HUD readouts update from the
  frame. All reads are from `frames[idx]` — a unit test counts solver
  invocations during a 10-step scrub and asserts zero.
- **Apply Value:** push undo snapshot, load `frames[idx].doc_snapshot`
  through `from_dict`, exit scrub mode, log the reproducible CLI
  equivalent (`param-sweep …` + the applied value), and — when AFB-01
  state exists — offer/perform a `commit_revision` with message
  `Scrub <target> → <value>`. **Cancel/Restore:** discard cache, document
  untouched (assert hash equality in test).

## 5. CLI — `antfieldbench param-sweep <path> --target … --min … --max … --steps N [--json] [--backend B] [--include-3d]`

`--target` grammar (documented, parsed strictly):
`wire:<int_id>:<p1|p2>:<x|y|z|length>`, `height`,
`load:<0_based_idx>:<l_h|c_f|l_uh|c_pf|q|r_ohm|x_ohm>`,
`source:<0_based_idx>:<voltage_v|phase_deg>`, `frequency`.
*(In `document.py:318-329`, `rlc` uses `l_h` [H] / `c_f` [F], while `trap`
uses `l_uh` [µH] / `c_pf` [pF] / `q`, and `rjx` uses `r_ohm` / `x_ohm`.)*
Prints the trajectory
table (`value, status, Zin, SWR, Ga, F/B` or refusal reason) and, with
`--json`, the cache summary (`values, zin_array` as `{r_ohm,x_ohm}`,
`swr_array, gain_array, best_swr_idx, best_value`). Exit 2 on invalid
target/range; exit 0 even with some refused frames (they are data, not
failure); exit 2 if **all** frames refused.

## 6. i18n / themes

New `CATALOG` keys for the bar, banner, and Tools entry (EN/RU);
`WheelScrubSlider` styling from `ui/theme.py` tokens only.

## 7. Tests — `tests/test_param_scrub.py`

Positive: dipole `length` sweep (31 steps) — `best_swr_idx` lands at the
resonant frame (SWR minimum < 1.3); `height_z` sweep monotonic in `Ga`
within tolerance on a free-space dipole; `frequency` sweep reproduces
`sweep_frequencies` Zin at the same frequencies (≤1e-9 rel). Refusal:
sweep whose low end drives a wire below ground / Δ/a < 8 → those frames
`refused` with a guard reason, remaining frames `ok`, cache still built.
Apply: core-level apply of the best frame yields `model_hash` equal to the
frame's snapshot; GUI offscreen: precompute (small grid, 5 steps) → wheel
step changes readout → Apply changes document, Cancel leaves hash
unchanged. Performance (recorded, not flaky-gated): median step-update
time on the dipole/31-frame cache printed by the test and asserted
`< 16 ms` only when `AFB_PERF_GATE=1` is set (CI default: report only).
`test_m9c_i18n.py` green.

## 8. Acceptance

- [ ] §7 green; zero solver calls during scrubbing (counted).
- [ ] Refused frames are visibly distinct in GUI and CLI; no fabricated numbers.
- [ ] Apply→undo restores the pre-scrub document exactly; Apply→commit
      appears in `rev log`.
- [ ] Docs: `docs/CLI_REFERENCE.md`, help dialog, `CHANGELOG.md`.

## 9. Non-goals

No 2-parameter scrubbing, no real-time solving while scrolling (the grid
*is* the feature), no cache persistence, no scrubbing of surface-template
dimensions in v0.2.0 (wire documents only — `has_surface` ⇒ refusal with a
clear message).
