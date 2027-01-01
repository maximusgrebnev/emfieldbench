# EMFieldBench — File Formats & Interoperability

Status: **active** (`emfieldbench/project@0.1`). Native format first; legacy
`.maa` text-format interoperability is clean-room and best-effort (see PLAN §11).

---

## 1. `.emfb.json` — native project format (primary)

Schema-validated JSON (strict finite-number and schema validation with
backward-compatible migrations). Single file consolidates model geometry,
setup, results snapshots, revision history, and optimizer history (superseding
split `.maa` / `.mab` / `.mao` legacy files).

```jsonc
{
  "schema": "emfieldbench/project@0.1",
  "meta":  { "name": "20m dipole", "unit_mode": "m",          // "m" | "lambda"
             "freq_hz": 14.05e6, "created": "...", "emfieldbench_version": "0.3.0" },
  "ground": { "mode": "real",                                 // "free" | "perfect" | "real"
              "layers": [ {"eps": 5, "sigma_ms_per_m": 1.0} ], // first layer h=0;
              "add_height_m": 0.0, "virtual_ground": false },  // "free" => layers must be []
  "setup": { "zref_ohm": 50.0, "fb_rear_sector_deg": 120,
             "seg_defaults": { "mode": "taper", "dm1": 200, "dm2": 20,
                               "sc": 2.0, "ec": 1 },
             "ground_impedance_mode": "pec" },                 // "pec" = MININEC Z-on-PEC-image;
                                                              // "sommerfeld" (M2d-B) = ground loss inside Z, contact-capable
  "antennas": [ {                                              // PRO merge = n entries
      "name": "A1",
      "wires": [ { "id": 1,
                   "p1": {"x": 0, "y": -2.46, "z": 10},        // expr strings kept alongside
                   "p2": {"x": 0, "y":  2.46, "z": 10},
                   "radius_mm": 0.8, "seg": -1,
                   "seg_expr": {"dm1": 200, "dm2": 20, "sc": 2.0, "ec": 1} } ],
      "sources": [ { "wire": 1, "pulse": "C0",                 // W#C/B/E convention
                     "voltage_v": 1.0, "phase_deg": 0.0 } ],
      "loads":   [ { "kind": "trap", "wire": 2, "pulse": "B3",
                     "l_uh": 0.05, "c_pf": 1.2, "q": 0.0 } ]   // rlc | rjx | laplace too
  } ],
  "results": [ { "id": "r1", "freq_hz": 14.05e6,
                 "z_ohm": [71.5, -1.913], "swr": 1.43, "ga_dbi": 2.1,
                 "provenance": {                                 // PLAN §9: every result
                   "solver": "reference_dense", "precision": "fp64",
                   "backend": "cpu", "convergence": {...},
                   "env": {...}, "model_hash": "sha256:..." },
                 "snapshot_ref": "snapshots/r1.npz" } ],        // heavy arrays sidecar
  "optimizer_history": [ { "step": 1, "variables": {...}, "goals": {...}, "ts": "..." } ]
}
```

Rules: all numbers finite (no NaN/Inf); expressions stored *and* resolved;
unit mode explicit; results snapshots may live in a sibling `snapshots/` dir
(npz) referenced by the project — large complex arrays are **never** base64 in
JSON (PLAN §9); the container choice (project directory vs single-file ZIP vs
JSON + sidecars) is finalized in M0 per PLAN §9; every result carries
provenance (solver, precision, backend, convergence, environment, model hash —
canonical-JSON sha256 recipe frozen at M1, docs/NUMERICAL_CONVENTIONS.md §10);
project loads are atomic + versioned.

M1 additions (additive within schema major 0 — old files keep loading):

- `ground.mode` gains **`"free"`** (free-space problems; requires empty
  `layers` — contradiction guard). `"perfect"` = PEC image theory (M1);
  `"real"` = Fresnel reflection-coefficient fields (`ground_impedance_mode:
  "pec"`, M2d-A) or NEC-2 `gn-2` Sommerfeld composed ground
  (`ground_impedance_mode: "sommerfeld"`, **delivered M2d-B**, contact-capable
  with ground loss inside `Z`, card `bench-009`). Multi-layer soil stacking
  refuses honestly.
- `Wire.seg`: **full SEG code set delivered M2c** — **positive int = explicit
  uniform segment count** (M1); `0` = automatic uniform (segments
  ≤ λ/DM2); `-1`/`-2`/`-3` = tapering at both ends / start end / end end
  (frozen OK1M recipe, docs/NUMERICAL_CONVENTIONS.md §7); `seg < -3` =
  malformed (rc 2). `seg_expr` = per-wire taper parameters (DM1/DM2/SC/EC),
  merged over `setup.seg_defaults` (fallback: DM1=200/DM2=20/SC=2/EC=1);
  SC ≤ 1 refused at the engine.
- `Wire.radius_mm` units follow the project unit mode (frozen M1,
  docs/NUMERICAL_CONVENTIONS.md §2): **millimetres in `"m"` mode** (the
  example's `0.8` = 0.8 mm), **free-space wavelengths in `"lambda"` mode**;
  negative = taper marker **delivered M2c** (absolute value used, geometry
  bit-identical); `0` = insulated link stays a schema-legal honest refusal
  (insulated-wire kernel not implemented).
- **v0.2.0 additive fields (schema major 0, all optional on load, omitted when empty):**
  - `setup.limits` (`AFB-02`): optional list of pass/fail specification rules
    `{"id", "metric", "op", "threshold", "f_min_hz"?, "f_max_hz"?}` where
    `metric ∈ {"swr", "gain_dbi", "fb_db", "r_ohm", "x_ohm"}` and `op ∈ {"<=", ">="}`.
    Strictly validated at load time (`ProjectFileError` on duplicate ID, non-finite
    threshold, or `f_min_hz > f_max_hz`). **Excluded from `document_model_hash()`**
    so editing visual pass/fail masks never invalidates cached EM solves.
  - Top-level `head`, `branches`, `revisions` (`AFB-01`): in-file Git-like version
    history (`head: {"branch": str | null, "rev_id": str | null}`,
    `branches: {name: tip_rev_id | null}`, `revisions: {rev_id: {...}}`). Each
    revision stores only `model_snapshot = {meta, ground, setup, antennas}` (never
    `results`, `optimizer_history`, or nested history) and optional `metrics_summary`
    (`null` when committed without a synced solve). Pre-v0.2.0 files without these
    keys load and save without emitting empty revision blocks until the first commit.
  - **v0.3.0 additive fields (`AFB-11` / `AFB-15`, optional on load):**
    - `antennas[].surface` (`SurfaceSpec`): parametric 3D solid/dielectric/PCB
      template (`template`, `params`, `offset_m`, `rotation_deg`, `conductivity_s_per_m`),
      imported CAD mesh (`source_format`, `unit_scale_m`, `vertices_m`/`triangles` or
      compact `vertices_b64`/`triangles_b64`, `feeds`), and optional dielectric
      stackup `substrate` (`SurfaceSubstrateSpec`: `{model: "multilayer_25d"|"pmchwt_3d",
      material, layers: [{name?, thickness_m, eps_r, tan_delta, mu_r}]}`).
    - `antennas[].parametric` (`ParametricSpec`): live curve/mesh generator metadata.
    - `setup.wire_conductivity_s_per_m`: optional finite wire conductivity override (S/m).
- The `new` template ships a solvable configuration (free ground, uniform
  `seg`); its geometry — a 20 m dipole at 10 m height — also sits inside the
  real-ground validity window, so `ground.mode: "real"` with one layer
  solves from the template as-is.

## 2. `.maa` — legacy wire-geometry text format (clean-room)

**Shipped M8c** (`io/maa.py`, CLI `convert`), built exclusively from
public format descriptions — the OpenNEC project's survey of 935 public
files (two structural variants) and publicly documented wire-table semantics.
No proprietary third-party code, assets or help text consulted (PLAN §11). The M0-era
precaution "importer behind `--best-effort` until review" is retired:
the clean-room provenance is now established and recorded in the
module docstring itself.

Both surveyed variants import (A: combined `nw nl ns` counts line;
B: `***Wires***` header + per-section counts, optional title line —
letters anywhere, Cyrillic titles occur in the wild). Wire rows
(X1..Z2 [m], R [m], SEG codes `+n/0/−1/−2/−3` — the document IR has
carried the full code set + DM1/DM2/SC/EC taper recipe since M2c),
sources (`w<N><C|B|E><offset>` designators AND the variant-A numeric
form), rjx loads, segmentation row (DM1, DM2, SC, EC), G/H/M/R/AzEl/X
ground row (type 0 free / 1 perfect / 2 real→MININEC = AFB `pec` /
−1 real→SN = AFB `sommerfeld`), `###Comment###` blocks.

**Honesty contract (every import reports, never silently resolves):**
* G/H line field 2 read as **conductivity [mS/m]** (OpenNEC reading);
  some community docs label it "height" — the chosen reading is
  reported per import as a warning.
* `.maa` stores no permittivity: eps_r is derived from the standard
  NEC soil-conductivity correlation and reported in the note.
* Comments are kept **in the import report only** (project schema has
  no comment field).
* L/C loads and S-parameter loads are **refused by name** (AFB models
  rjx only) — reactive elements are never silently dropped.

**Export** emits canonical variant-B text (geometry, SEG markers,
designator sources, rjx loads, segmentation params, ground type,
zref). The Segmentation line is always spelled out in full — omitted
parameters are filled from the discretizer's defaults (an equivalent
model; a sparse project re-imports NOT byte-identical, so hash-exact
round-trip gates use explicitly-parameterized documents). Unit guard:
`.maa` is always metres; non-metric projects are refused until
converted.

**v1 scope honesty (follow-on):** λ-mode files (dimensions in
wavelengths) are NOT detected — import assumes metres like every
surveyed-variant tool; non-rjx loads; combined one-line
count+entry layouts were not among the surveyed structures and are not
parsed. Round-trip parity is gated harder than the M0 promise
("re-solve to identical Z"): the gates pin **identical model hashes**
across `in.maa → .emfb.json → out.maa → .emfb.json`.

## 3. NEC card export (`.in`) — cross-validation & ecosystem

NEC2-style cards (GW/GN/GE/EM/GA…) exported from the IR so any open NEC-family
solver can reproduce the model. Purpose: verification oracle (Level 5 of the
verification pyramid, PLAN §6) + users' existing workflows + the optional
external NEC adapter backend (PLAN §4 Strategy H). Not a guaranteed bit-exact
NEC dialect — a documented subset with a conformance test suite.

## 4. Result & data exports (CSV, Touchstone & vector reports)

Implementation: `src/emfieldbench/io/exports.py` (live at M2a). Every file
carries `#` (CSV) / `!` (Touchstone) provenance comment headers: freq,
backend, formulation id, `model_hash`, normalization/gain-reference lines.
Non-finite tokens: `inf` / `-inf` / `nan` in CSV, `null` in JSON.

| File | Content (exact columns) | Category |
|---|---|---|
| `*_currents.csv` | wire, pulse, X, Y, Z, Re(I), Im(I), \|I\|, phase° | Segment currents CSV |
| `*_farfield.csv` | zenith_deg, azimuth_deg, V_dBi, H_dBi, Total_dBi (V+H = power-sum total polarization; null-pattern samples → `-inf`) | Far-field CSV |
| `*_nf.csv` | X, Y, Z, component, Re, Im, magnitude, phase_deg | Near-field CSV |
| `*_sweep.csv` | freq_hz, r_ohm, x_ohm, swr, ga_dbi, fb_db (Ga/F-B empty without `--far-field`) | Frequency sweep CSV |
| `*.s1p` | Touchstone 1.0/2.0 1-port: `# Hz Z RI R 1` (unnormalized Z in ohms; `! zref_ohm=...` header comment) | 1-port Touchstone |
| `*.sNp` (`N ≥ 2`) | Touchstone multi-port S-parameters (`analysis/multiport.py`, CLI `s-params --out`): `# <Hz\|kHz\|MHz\|GHz> S <RI\|MA\|DB> R <zref>` with `!` provenance comments and column-major order `S11, S21, …, SN1, S12, …, SNN` per frequency | Multi-port Touchstone (`AFB-05`) |
| `report.pdf` | bilingual vector dossier (model, setup, curves, patterns, diffs) — **delivered M8e** (`io/report.py`, CLI `report`) | Vector PDF report |
| `*.png` / `*.svg` | figures (2D cuts, 3D views, geometry) — sweep + pattern cuts **delivered M8e** (`report --figs STEM --fig-format`) | Publication figures |

### 4.1 Touchstone 1-port `.s1p` reader (AFB-09) — headless

`io/touchstone.py:read_s1p(path, *, zref_ohm=50.0) -> Touchstone1Port`
parses a Touchstone 1.0 1-port file (bench VNA exports and EMFieldBench's
own exports) into `freqs_hz` / `gamma` renormalized to `zref_ohm`, plus
`z0_file_ohm`, `data_format`, `param`, `freq_unit`, and `source`.
Companion helpers: `gamma_to_z` / `z_to_gamma` and the text-level
`parse_s1p_text`. The reader is headless (pure NumPy/stdlib); live
auto-reload is a GUI-only `QFileSystemWatcher` layer on top of it.

The existing `.s1p` **writer** (`io/exports.py:write_touchstone_s1p`,
`# Hz Z RI R 1`) is **untouched** — the reader accepts that format so
EMFieldBench exports round-trip, but never modifies the writer's format.

Header: `# <unit> <param> <format> R <z0>` where `unit ∈ {Hz, kHz, MHz,
GHz}`, `param ∈ {S, Z}`, `format ∈ {RI, MA, DB}`. Data lines are
`freq v1 v2`; `!` starts a comment and blank lines are ignored.

- `S` (standard VNA): `RI` is `Γ = v1 + 1j·v2` directly (real/imag
  of `S11`, not `Z`); `MA` is `Γ = v1·exp(1j·deg2rad(v2))` (linear
  magnitude + phase in degrees); `DB` is
  `Γ = (10 ** (v1 / 20))·exp(1j·deg2rad(v2))`.
- `Z` (e.g. EMFieldBench `# Hz Z RI R 1`): values are normalized by
  `z0_file` (`RI`: `Z = z0_file·(v1 + 1j·v2)`; `MA`/`DB` analogous for
  `Z / z0_file`), then `Γ = (Z − z0_file) / (Z + z0_file)`.
- **Renormalization to `zref_ohm`** when `z0_file != zref_ohm`: via
  `Z = z0_file·(1 + Γ) / (1 − Γ)` (guard `|1 − Γ| < 1e-12` → open,
  `Γ_new = +1`), then `Γ_new = (Z − zref) / (Z + zref)`.
- **Passive guard:** `|Γ| > 1 + 1e-9` ⇒ `ProjectFileError`; tiny
  numerical overshoot `1 < |Γ| ≤ 1 + 1e-9` is clamped to `1.0`
  (open/short `|Γ| == 1` calibration checks stay legal).
- **Strict refusals (`ProjectFileError`):** missing/duplicate header,
  unknown unit/param/format, non-finite values, ≤ 1 data point,
  non-increasing or duplicate frequencies, negative `MA` magnitude,
  singular `Z + z0_file == 0`, and unreadable files.

## 5. Field dataset files (`.emfb.ff.json` / `.emfb.nf.json`) — FROZEN M2a

Schema id: `emfieldbench/field-dataset@0.1`. Written by
`io.exports.write_field_dataset(dataset, stem)`; CLI: `farfield --out STEM`
(far-field) and `nearfield --out STEM` (near-field CSV / dataset, shipped M8a).

- **Metadata:** `<stem>.emfb.ff.json` / `<stem>.emfb.nf.json` — kind, frame
  (right-handed Cartesian, z-up, SI), freq_hz, time convention (`e^{+jωt}`
  peak), amplitude convention, normalization string, units, n_samples,
  valid_samples, frozen `FieldDataset` provenance, extras, and a `sidecars`
  table (file, shape, dtype, **sha256** per array). Non-finite summary
  quantities serialize as `null`, complex as `{re, im}` (`json_safe`).
- **Sidecars:** one `.npy` per array (`allow_pickle=False`), never base64 in
  JSON. Far-field arrays: `coords` (unit direction vectors, zenith, azimuth),
  `valid`, `zenith_deg`, `azimuth_deg`, `e_theta`, `e_phi` (pattern F [V],
  `E(r) ≈ F·e^{−jkR}/R`). Near-field arrays: `coords` (x, y, z metres),
  `valid`, `e_xyz` [V/m], `h_xyz` [A/m].
- `valid[i] == False` marks out-of-domain samples (e.g. below a PEC plane,
  lower hemisphere over PEC) — zero-filled, never physical (NUMERICAL_
  CONVENTIONS §8.1–§8.4).
- **Compatibility:** `.nfd` writer as best-effort **later, only after format
  evidence** (PLAN §9 interop policy; format not publicly documented — no
  reverse engineering of proprietary code). GUI "viewer mode" opens both our
  format and CSV.

## 6. Settings & presets

- `settings.json` (`src/emfieldbench/settings.py`) — interface language
  (`en`/`ru`), **5 studio themes** (`dark`, `dark_gray`, `sodium_amber`
  [Sodium Vapor 589 nm], `light`, `light_gray`) + **8 accent color schemes**,
  default panel layout (`side_by_side`/`stacked`/`model`/`chart`), sidebar
  routing (`left_panel_mode`/`right_panel_mode`), default solver backend,
  `cpu_threads`, `max_surface_rwg_edges`, default `Zref`, transcript visibility,
  AI Copilot settings (`ai_opencode_config`, `ai_workspace_dir`, `ai_permissions`),
  `suppress_cuda_prompt`, and last export directory. Stored per user
  (`$XDG_CONFIG_HOME/emfieldbench/settings.json`,
  `~/Library/Application Support/emfieldbench/settings.json` on macOS,
  `%APPDATA%/emfieldbench/settings.json` on Windows, or
  `~/.config/emfieldbench/settings.json`), written atomically with fsync.
- `presets.json` / built-in presets (`src/emfieldbench/presets.py`) —
  starter models rebuilt through guarded builders + user-saved validated
  documents. Own original designs only — no third-party library files.

## 7. Versioning & migration

- `schema` field semver; loader supports N and N−1 with automatic migration
  hooks; unknown-major → honest refusal.
- `.emfb.json` is git-friendly: stable key order, no timestamps in model
  sections (timestamps live only in results/history).
