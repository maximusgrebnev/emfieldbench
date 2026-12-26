# AFB-03 — Post-Processing Trio: Feedline/Balun, 3D Phase Animation, I/Q Hotspots

**Source note:** `AGENT_POSTPROC_TRIO.md`. **Depends on:** AFB-01 only for
schema discipline (no revisions needed). **Effort:** 4–5 days. **Gate:** §6.

## 1. Goal

Three zero-solver-cost post-processing tools on top of the cached
`Solution`: (1) transform antenna-terminal `Zin` through a lossy line +
balun to the transceiver end, honestly showing loss; (2) animate
instantaneous current `Re(Ī·e^{jφ})` in 3D; (3) locate current/charge
hotspots via continuity. No MoM kernel changes; raw `Zin` is never
overwritten.

## 2. Verified anchors

- `solver/protocol.py:Solution` — `currents` (complex, solve order),
  `currents_total` (superposed multi-source), `effective_currents()`,
  `zin`, `diagnostics`, `provenance`. Backends already populate
  `zin_per_source` in diagnostics.
- `analysis/derived.py` — `reflection_coefficient`, `swr_from_zin` (reuse).
- 3D: `ui/viewport_qt.py` (VTK/PyVistaQt) + `ui/view3d.py` (**imports
  `pyvista` directly** — UI-only, NOT headless); current mode colours
  segments by `|I|`. `ui/smith_view.py` (QPainter) and `ui/sweep_plot.py`
  (Matplotlib) show `Zin`/`SWR`. `ui/workers.py:ComputeWorker` for off-thread
  work.
- **3D solid surfaces (`doc.has_surface`):** `feedline.py` works identically
  on `rwg_surface`/`gpu_dense`/`gpu_metal` terminal `Zin`. 3D current phase
  animation and wire continuity `hotspots.py` apply to wire models only —
  disable/refuse honestly on `has_surface` documents (`ModelGuardError` in
  `hotspots.py`; animation controls disabled with tooltip in GUI).
- Discretization: segment/pulse mapping in `discretization/segment.py` and
  `formulation/loads.py` — hotspots must use the same pulse→segment index
  the solver used, not a re-derived one.

## 3. Core 1 — `analysis/feedline.py` (headless)

```python
CABLE_PRESETS: dict[str, CablePreset]  # frozen dataclasses:
# ideal_50: Z0=50, vf=1.00, alpha_100mhz_db_per_100m=0.0
# rg58:     Z0=50, vf=0.66, alpha=6.0     rg213:  Z0=50, vf=0.66, alpha=3.0
# lmr400:   Z0=50, vf=0.85, alpha=2.2     rg6_75: Z0=75, vf=0.82, alpha=5.5
# ladder_450: Z0=450, vf=0.91, alpha=1.6  custom: all fields explicit
# ⚠ alpha values are TYPICAL catalogue values at 100 MHz — document them as
#   presets, not measurements; `custom` must supply its own alpha.

@dataclass(frozen=True)
class FeedlineSpec:
    cable: str = "ideal_50"; length_m: float = 0.0
    balun_ratio: str = "1:1"   # "1:1" | "4:1" | "9:1" | "1:4"
    zref_ohm: float = 50.0     # shack-end reference (default: setup.zref_ohm)

def alpha_np_per_m(cable, freq_hz) -> float
def transform(z_ant: complex, freq_hz, spec) -> FeedlineResult
def sweep_transform(points, spec) -> list[FeedlineResult]
```

**Frozen formulas (order matters):** balun first, then line.

```
N = numerator/denominator of balun_ratio          # "4:1" → N=4
Z_bal = Z_ant / N                                  # ideal transformer
α(f) = α100 * sqrt(f / 100 MHz) / 100 m            # skin-effect law (Np/m after dB→Np: α_Np = α_dB * ln(10)/20)
β(f) = 2πf / (c * vf);  γ = α + jβ
Z_shack = Z0 * (Z_bal + Z0*tanh(γL)) / (Z0 + Z_bal*tanh(γL))
```
⚠ The sqrt(f) skin law is a **convention for v0.2.0** (dielectric ∝ f term
omitted; catalogue α100 already lumps both at 100 MHz). Record `vf`,
`alpha_100mhz_db_per_100m`, and the law in every result's `provenance` dict
so a later dielectric model is a visible change, not a silent one.
`FeedlineResult` carries: `z_shack`, `swr_shack` (vs `zref_ohm`),
`gamma_shack`, `line_loss_db` (matched-load loss `20·log10(e^{αL})` sign
convention: **negative** dB, e.g. `-2.34`), `delivered_power_fraction`
(accepted power at antenna terminals ÷ power delivered by a `zref` source
with the line+balun in place — compute from the ABCD cascade, not from
`line_loss_db` alone, so mismatch loss is included), and `provenance`.
Refuse (`ValueError`) on: non-finite/negative length, `vf` outside
`(0, 1]`, unknown preset/balun, `zref <= 0`.

**UI:** compact **Reference Plane** bar on Smith + Sweep tabs:
`Antenna Terminals | Transceiver End` toggle, balun selector, cable
dropdown, length spinbox, badge `Line Loss: -X.XX dB · Power to Antenna:
XX.X%`. Toggling to Transceiver End redraws the *displayed* trace only;
the stored `Solution` and `Zin` readouts keep the terminal values and the
badge states which plane is shown. **CLI:** `antfieldbench feedline <path>
--cable rg58 --length 20 --balun 4:1 [--freq HZ] [--json]` (single-freq
report; no file write).

## 4. Core 2 — 3D current phase animation (`ui/viewport_qt.py` + `ui/view3d.py`)

UI-only (no new analysis module). In **Currents** mode add: **▶ Animate**
toggle, speed `0.5×/1×/2×`, phase slider `0°…360°`, `QTimer` at ~30 FPS
advancing φ by `6°` per tick at 1× (12°/24° at 2×/0.5× — i.e. step =
`6° * speed`). Per tick, scalar per segment =
`Re(Ī_segment · e^{jφ})` from the **cached** `Solution.effective_currents()`
— **zero solver calls** (assert in a test by counting solves). Colormap:
symmetric bipolar (`coolwarm`-equivalent via `ui/theme.py` palette),
range `[-Imax, +Imax]` computed once per solve; scalar bar shows signed
units (A). Stopping, changing solve, or leaving Currents mode resets φ to
0° and restores the `|I|` view. Animation state is transient (not saved).

## 5. Core 3 — `analysis/hotspots.py` (headless) + viewport selector

```python
def charge_density_per_wire(
    model: DiscretizedModel,
    currents: np.ndarray,
) -> np.ndarray  # relative |q| per segment (aligned with model.mids)

def find_hotspots(
    model: DiscretizedModel,
    currents: np.ndarray,
    *,
    top_n: int = 3,
) -> HotspotReport
# Hotspot: {"wire": int, "pulse": str, "segment_index": int,
#           "kind": "current"|"charge", "value": float,
#           "location_m": {"x","y","z"} (model.mids[segment_index])}
```

⚠ **Frozen discretization:** takes `model: DiscretizedModel` (which already
provides per-wire segment slices `model.wires`, `model.lengths`, `model.mids`,
`model.wire_of`, and `model.omega`) plus `currents` (shape `(n_segments,)`).
Relative charge density per segment `q_n ∝ | (1/ω) · ΔĪ_n / Δl_n |`, where
`ΔĪ_n = Ī_{n+1} − Ī_n` (central difference on interior segments, one-sided at
wire ends — **never differentiate across a wire boundary**) and `Δl_n` is
segment length — **relative only** (do not present absolute C/m). Refuse
empty/non-finite input or length mismatch (`ValueError`).
**UI:** scalar selector `Current |I| | Charge |Q|` + **Hotspots** toggle
that drops callout pins on the top inductive (`|I|` local maxima) and
capacitive (`|q|` local maxima) segments; pin tooltip shows
`W1:C0 · |I| = 0.42 A` / `W1:E0 · |q| ∝ 1.8e-3`.

## 6. Tests — `tests/test_postproc_trio.py`

- Feedline: `ideal_50`, L=0 ⇒ `Z_shack == Z_ant` exactly (balun 1:1);
  50 Ω load on any cable ⇒ `Z_shack == 50 Ω` for all L (matched invariance);
  lossy line on 50 Ω load ⇒ `line_loss_db == -20·log10(e^{αL})` within
  1e-9; balun 4:1 on `Z_ant=200` ⇒ `Z_bal=50` ⇒ matched at any L;
  `delivered_power_fraction < 1` and decreases with L; open/short at the
  far end gives the expected tanh extremes (sanity, not exact catalogue
  values). Tamper: negative length / `vf=1.5` / unknown preset refuse.
- Animation: offscreen — start/stop, slider sets φ, **solve counter does
  not increase** across 10 ticks; scalar range is symmetric.
- Hotspots: half-wave dipole (feed at centre) ⇒ `|I|` maximum at the feed
  segment, `|q|` maxima near the two end segments; a single straight wire
  with uniform current ⇒ `|q|` ≈ 0 everywhere except ends; refusal on
  empty input. GUI offscreen: selector switches scalar mode, Hotspots
  toggle creates pins.
- `test_m9c_i18n.py` green; headless grep clean.

## 7. Acceptance

- [ ] §6 green; `feedline` CLI matches the GUI badge to 0.01 dB.
- [ ] No result ever overwrites terminal `Zin` — grep the diff for
      assignments to `Solution.zin` outside solvers (must be zero).
- [ ] Docs: `docs/CLI_REFERENCE.md`, help dialog, `CHANGELOG.md`.

## 8. Non-goals

No real balun loss/Q model (ideal transformer only, labelled as such);
no near-field charge visualization; no animation of pattern surfaces
(pattern is static per solve — AFB-04 scrubs between solves instead).
