# AFB-07 — Time-Domain Reflectometry (TDR) Impedance Profile

**Source note:** `AGENT_TDR.md`. **Depends on:** nothing (`.s1p` input is
added by AFB-09; first cut is sweep-only). **Effort:** 2–3 days. **Gate:** §6.

## 1. Goal

Turn a wideband `Γ(f) = S₁₁(f)` sweep into a distance-resolved impedance
profile `Z(x)` / reflection `ρ(x)` so impedance steps, open stubs, traps,
and long-wire discontinuities can be located in metres — with honest
resolution limits (`Δx ≈ c·vf / (2·BW)`).

## 2. Verified anchors

- Sweep source: `analysis/sweep.py:sweep_frequencies` → `SweepPoint.zin_ohm`
  per frequency; `analysis/derived.py:reflection_coefficient(zin, zref)`.
  The TDR input is `(freqs_hz, gamma)` — decoupled from the solver so
  AFB-09 can feed it measured `.s1p` data later.
- No existing TDR/wavelet code. No new dependency: `numpy` only
  (`np.fft.irfft`).

## 3. Core — `src/antfieldbench/analysis/tdr.py` (headless, numpy only)

```python
@dataclass
class TDRProfile:
    distance_m: np.ndarray; z_ohm: np.ndarray        # Z(x), may contain ±inf at |ρ|→1
    rho: np.ndarray                                   # step response ρ(x)
    impulse: np.ndarray                               # h(t) on the same x grid
    time_s: np.ndarray
    resolution_m: float; bandwidth_hz: float; window: str
    warnings: list[str]                               # e.g. narrow-band warning
    def to_dict(self) -> dict: ...

def compute_tdr_profile(freqs_hz, gamma, *, z0_ohm=50.0, vf=1.0,
                        window="hann", kaiser_beta=8.6, n_fft=4096) -> TDRProfile
```

**Frozen algorithm:**
1. Validate: ≥ 8 points, strictly increasing finite frequencies, finite
   `|Γ| ≤ 1 + 1e-9` (allow tiny numerical overshoot, clamp to 1.0 with a
   warning; `|Γ| > 1 + 1e-9` ⇒ `ValueError` — passive data only).
   ⚠ **Non-uniform grids are refused** in v0.2.0 (resample at the caller
   if needed — AFB-09's `.s1p` loader resamples; say so in the docstring).
2. **Low-pass Hermitian spectrum construction (Audit Fix — Bandpass vs Low-pass):**
   To produce a true step response `ρ(t)` that holds `Z(x) ≈ 75 Ω` past a
   50→75 Ω step (rather than decaying to 0 as a zero-DC bandpass IFFT would):
   - Build a uniform low-pass grid `f_m = m · Δf` from `m = 0` to `M = round(f_max / Δf)`.
   - Place the measured/swept `Γ(f_k)` samples at their true harmonic indices
     `m = round(f_k / Δf)` (linearly interpolating complex `Γ` onto `m·Δf` if
     `f_0` is not an exact integer multiple of `Δf`), and fill the missing
     sub-`f_0` bins `0 ≤ m < m_0` with the honest real DC extrapolation
     `Γ(0) = float(np.real(Γ[0]))` (constant real fill up to `m_0` — document
     this explicitly in `warnings` when `f_0 > Δf`!).
   - Apply a one-sided low-pass window `W[m]` (`"hann"` = `0.5*(1 + cos(π m / M))`,
     `"rectangular"` = `1`, or `"kaiser"` half-window) normalized by its DC
     value (`W[0] = 1`), zero-pad to `n_fft` (≥ next pow2 of `2*(M+1)`,
     default `4096`), and take `h = np.fft.irfft(spec, n=n_fft) * (n_fft / (2 * M + 1))`
     (exact scaling so a constant `Γ(f) ≡ Γ_0` produces step response
     `ρ(t) → Γ_0`!).
   - Step response: `ρ(t) = np.cumsum(h)`. Discontinuity peaks are detected on
     **`|h(t)|`** (the impulse response — a step produces a plateau in `ρ(t)`
     and a sharp peak in `|h(t)|`!).
4. Distance: `x = c·vf·t / 2` (two-way). Impedance:
   `Z(x) = Z0 · (1 + ρ(x)) / (1 − ρ(x))`, computed with `np.errstate`
   and `|1−ρ| < 1e-12` ⇒ `±inf` (sign from `ρ−1`); `np.inf` serializes
   as `null` + a flag in `to_dict` (never `Infinity` in JSON).
5. `resolution_m = c·vf / (2·BW)`, `BW = f_max − f_min`. If
   `resolution_m > 1.0` m, append warning
   `"bandwidth … gives Δx ≈ … m — sub-metre localisation is not possible"`.
   The profile is still returned (warning, not refusal).

## 4. CLI — `antfieldbench tdr <path> --range F1 F2 N [--vf 1.0] [--window hann] [--json] [--out FILE.csv]`

Runs the sweep (backend default `galerkin_pws`; routes `doc.has_surface` to
`rwg_surface`), converts `Zin → Γ` vs `setup.zref_ohm`, computes the profile,
prints peak discontinuities (local maxima of **`|h(t)|`** above a 10%-of-max
threshold, with `x` and post-step `Z(x)`) and the resolution/warnings. `--json` emits `TDRProfile.to_dict()` +
provenance (backend, model_hash). Exit 2 on guard errors.

## 5. GUI

Sweep tab ▸ **TDR** sub-view: plot `Z(x)` [Ω, log-scale option] and
`ρ(x)` vs distance [m] (dual axes, theme tokens), `Vf` input
(1.0 free-space, 0.66/0.85 coax presets), window selector, peak
discontinuity markers with labels. Recomputes on Solve/Sweep only —
no live re-solve. EN/RU + 4 themes.

## 6. Tests — `tests/test_tdr.py`

Oracles (synthetic, exact — no solver needed for the core):
- **Step localisation:** analytic Γ for a 10 m transmission line with a
  50 Ω → 75 Ω step at `x=10 m` (vf=1.0, BW 10–200 MHz): peak **`|h(t)|`**
  within `±resolution_m` of 10 m; `Z(x)` just past the step ≈ 75 Ω within 5%.
- **Open stub:** Γ of a λ/4 open stub ⇒ ρ peak at the stub length.
- **Resolution honesty:** BW = 10 MHz ⇒ warning present, `resolution_m`
  ≈ 15 m.
- **Window effect:** Hann sidelobes < rectangular sidelobes on the step
  test (assert peak sidelobe ratio).
- Tamper/negative: non-uniform grid refuses; `|Γ| > 1.01` refuses;
  `< 8` points refuses; `vf <= 0` refuses.
- End-to-end: `tdr` CLI on a dipole fixture returns JSON with finite
  `distance_m`/`rho` and a warning-free profile when BW is adequate.

## 7. Acceptance

- [ ] §6 green; profile is reproducible (same input ⇒ identical arrays).
- [ ] Docs: `docs/CLI_REFERENCE.md`, help dialog (state the `f_0` time
      origin and the no-detrend artifact), `CHANGELOG.md`.

## 8. Non-goals

No de-embedding/calibration, no nonlinear (time-varying) analysis, no
wavelet/spectrogram view in this phase (that is AFB-08 §4).
