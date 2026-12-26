# AFB-08 — REW-Inspired Interactive Chart UI (Legend, Band Strip, Load Cards, Waterfall)

**Source note:** reconstructed from `Add REW-Inspired Interactive Chart.md`
(the `AGENT_ANTFIELDBENCH_REW_UI.md` referenced by the Complete Engine plan
was **not in the zip**). **Depends on:** AFB-01 (compare overlay), AFB-02
(mask rendering). **Effort:** 4–5 days. **Gate:** §7.

## 1. Goal

Bring REW/miniDSP interaction patterns to the Sweep/Smith/Pattern views:
a live crosshair legend strip, an amateur-band ribbon, miniDSP-style load
tuning cards, and a frequency-pattern waterfall — all on existing data,
no solver changes.

## 2. Verified anchors

- Charts (**Audit Fix**): **`ui/sweep_plot.py`** is Matplotlib
  (`FigureCanvasQTAgg`), whereas **`ui/pattern_view.py` and `ui/smith_view.py`
  are pure `QPainter` `QWidget`s** (using Qt `mouseMoveEvent`, NOT Matplotlib
  `motion_notify`). All three ALREADY implement interactive hover crosshairs,
  snapped markers, floating callouts, and click-to-pin via `ui/chart_plates.py`
  — **extend those existing crosshair signals/events**, do not fork or break
  them!
- Loads: `model/document.py` load kinds `rlc` (`l_h`/`c_f`/`r_ohm`), `trap`
  (`l_uh`/`c_pf`/`q`), `rjx` (`r_ohm`/`x_ohm`), `laplace` (`a`/`b`). The
  Elements tab (`_build_elements_tab`) ALREADY hosts `ui/circuit_widget.py`
  (`AntennaCircuitWidget`, interactive visual rails + feed/load symbols).
  Integrate AFB-08 load tuning cards as a collapsible drawer/strip beside or
  below the existing schematic without breaking `AntennaCircuitWidget`.
- **3D solid surfaces (`doc.has_surface`):** load tuning cards are hidden/
  disabled (no wire loads); `Sweep ▸ Pattern Waterfall` uses
  `compute_surface_far_field` when `doc.has_surface` is True.
- Far-field sweep: `analysis/sweep.py` with `far_field=True` gives
  `SweepPoint.max_gain_dbi` / `fb_db` per frequency — **not** the full
  (angle, frequency) grid. The waterfall needs the full grid: reuse
  `fields/farfield.py:compute_far_field` per frequency in a worker
  (AFB-08 §4) — do not approximate the waterfall from `max_gain_dbi`.
- Band definitions are new constants (`analysis/band_strip.py`).

## 3. §3.1 Live crosshair legend strip (under Sweep & Pattern charts)

Replace static legends with a horizontal strip below each canvas:
- Per-trace visibility checkboxes with line-style swatches:
  `Unmatched` (baseline), `Target Mask` (AFB-02 rules), `Matched / Active`,
  `Reference Overlay` (AFB-01 pinned revision, dashed).
- Live readout at the active crosshair: e.g.
  `14.150 MHz | SWR: 1.18 | R: 46.2 Ω | X: -4.1 Ω | Ga: 7.4 dBi`
  (values interpolated linearly between the two nearest samples; driven by
  `motion_notify` on Matplotlib `sweep_plot.py` and Qt hover signals on
  QPainter `pattern_view.py` / `smith_view.py` — throttle to one update per
  event, budget <16 ms measured on a 41-point sweep).
- Coloured axis pills on X and Y axes showing crosshair coordinates.
- Toggles are per-chart, session state (not persisted). When no crosshair
  is active, the strip shows the design-frequency values and says so.

## 4. §3.2 Top frequency band strip (Sweep X-axis ribbon)

Thin colour-coded ribbon along the top of the Sweep X-axis showing only
bands overlapping the current sweep range, with a chart-options toggle.
**Frozen band table** (MHz, `analysis/band_strip.py:BANDS`):

| Band | Range MHz | Band | Range MHz |
|---|---|---|---|
| 160m | 1.8–2.0 | 20m | 14.0–14.35 |
| 80m | 3.5–4.0 | 15m | 21.0–21.45 |
| 40m | 7.0–7.3 | 10m | 28.0–29.7 |
| 6m | 50.0–54.0 | 2m | 144.0–148.0 |
| 70cm | 430.0–440.0 | ISM 915 | 902.0–928.0 |
| ISM 2.4G | 2400–2483.5 | ISM 5.8G | 5725–5875 |

Label only when the band is ≥ 4% of the axis width (else colour only).
`band_strip.overlaps(bands, f_min, f_max)` is the pure function under test.

## 5. §3.3 Lumped load / trap tuning cards (Elements + Sweep views)

Vertical cards for each active load, miniDSP/REW style:
- Colour tag (by kind, theme token), bypass toggle (removes the load from
  the *next* solve via the pending-edit path — bypass is an edit, not a
  display flag), miniature `X(f)` preview curve around the design
  frequency (±20 %), and `+/−` steppers for `L` (µH), `C` (pF), or trap
  `f₀` (MHz) depending on kind. Steppers apply through the existing
  undo-snapshot + re-solve-on-Solve workflow (no surprise re-solves on
  every click — batch like the Elements table).
- `rjx` loads: steppers for `R` (Ω) and `X` (Ω). `laplace`: read-only
  card (formula parameters are not single-knob) — state this.
- Mini curve uses the closed-form reactance; it must match the solver's
  load model (`formulation/loads.py`) — test one RLC and one trap against
  a solved `Zin` shift.

## 6. §3.4 Pattern waterfall + UWB ringing spectrogram

- **Pattern Waterfall** (`Sweep ▸ Pattern Waterfall`): 3D surface
  `Gain [dBi]` (or `F/B [dB]` selector) over `(Angle, Frequency)` from a
  far-field sweep at the user's zenith/azimuth steps. Computed in a
  `ComputeWorker` (one `compute_far_field` per frequency), cached by
  `model_hash` + grid params. Rendered with matplotlib `Axes3D` in the
  existing chart infrastructure (no new 3D dependency). Export PNG/CSV
  through the existing export paths.
- **UWB Ringing Spectrogram** (`TDR ▸ Wavelet / Waterfall`): Morlet
  continuous wavelet transform of the wideband `Γ(f)` impulse response
  from AFB-07 (`analysis/waterfall.py:cwt_spectrogram(h, dt, scales)`)
  → time–frequency power map. ⚠ Implement the Morlet CWT with numpy only
  (no `pywt` dependency): `ψ(t) = π^{-1/4} e^{iω₀t} e^{-t²/2}`, `ω₀=6`.
  Highlight note in help: high-Q ringing appears as a persistent ridge.
  Boundary: AFB-07 owns `Z(x)`; this phase owns only the spectrogram.

- **CLI (`pattern-waterfall`):** `antfieldbench pattern-waterfall <path>
  --range F1 F2 N [--cut E|H|az] [--step 5] [--json] [--out FILE.csv]`
  computes the `(n_freq, n_angle)` gain/F/B matrix headlessly via
  `analysis/waterfall.py` (mirroring the GUI Pattern Waterfall view for
  CLI↔GUI parity). Exit 2 on guard errors.

## 7. Tests — `tests/test_rew_ui_features.py`

- `band_strip.overlaps`: range inside one band, spanning two, none, and
  edge-touching (inclusive) cases; label-suppression threshold.
- Crosshair interpolation: known two-sample trace, crosshair at midpoint
  ⇒ interpolated value to 1e-9; outside range ⇒ no readout (not clamped
  silently — assert the "no crosshair" state).
- Load cards: `+/−` on `L` changes `doc` by exactly one step and pushes
  one undo snapshot; bypass removes the load on next solve; mini `X(f)`
  at resonance ⇒ `|X| < 1e-6·Xmax` for an RLC.
- Waterfall: synthetic gain grid ⇒ array shape `(n_freq, n_angle)` and
  monotone frequency axis; CWT of a decaying sinusoid ⇒ ridge at the
  sinusoid frequency within one scale bin.
- GUI offscreen: legend strip renders with 4 traces, band ribbon appears
  only for overlapping bands, load cards render for an `rlc`+`trap`
  fixture. `test_m9c_i18n.py` green.

## 8. Acceptance

- [ ] §7 green; no new plotting dependency; waterfall computed off the
      main thread (UI stays responsive on a 11×19 grid — recorded).
- [ ] Docs: help dialog, `CHANGELOG.md`; screenshots not required.

## 9. Non-goals

No direct dragging of load cards on the chart (cards use steppers — drag
is AFB-04's job), no band editing (fixed table), no spectrogram export
beyond PNG.
