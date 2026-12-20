# AntFieldBench — File Formats & Interoperability

Status: **proposal** (M0 delivers schema v0). Native format first; MMANA-GAL
interoperability is clean-room and best-effort (see PLAN §11 Legal).

---

## 1. `.afb.json` — native project format (primary)

Schema-validated JSON (FilterBench `project.py` pattern: strict finite-number
and schema validation, backward-compatible migrations). Single file replaces
MMANA's `.maa` + `.mab` + `.mao` trio: model, setup, results snapshots,
optimizer history.

```jsonc
{
  "schema": "antfieldbench/project@0.1",
  "meta":  { "name": "20m dipole", "unit_mode": "m",          // "m" | "lambda"
             "freq_hz": 14.05e6, "created": "...", "antfieldbench_version": "0.1.0" },
  "ground": { "mode": "real",                                 // "free" | "perfect" | "real"
              "layers": [ {"eps": 5, "sigma_ms_per_m": 1.0} ], // first layer h=0;
              "add_height_m": 0.0, "virtual_ground": false },  // "free" => layers must be []
  "setup": { "zref_ohm": 50.0, "fb_rear_sector_deg": 120,
             "seg_defaults": { "mode": "taper", "dm1": 200, "dm2": 20,
                               "sc": 2.0, "ec": 1 },
             "ground_impedance_mode": "pec" },                 // "pec" = MININEC/MMANA Z-on-PEC-image;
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
  `layers` — contradiction guard). `"perfect"` = PEC image theory (solved at
  M1); `"real"` = **delivered M2d-A** as the reflection-coefficient model
  (single homogeneous half-space from `layers[0]`; fields weighted by Fresnel
  coefficients, Z stays on the PEC image — docs/NUMERICAL_CONVENTIONS.md
  §4/§8.7); the Sommerfeld compose impedance mode is M2d-B. Multi-layer
  ground, contact and sub-plane geometries refuse honestly until then.
- `Wire.seg`: **full MMANA set delivered M2c** — **positive int = explicit
  uniform segment count** (M1); `0` = MMANA automatic uniform (segments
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
- The example above shows the full format surface. As of **M2d-A** the solver
  implements tapering segmentation, loads/offsets (M2b) and real ground
  (reflection-coefficient fields for wires clear of the plane, PEC-image Z —
  docs/NUMERICAL_CONVENTIONS.md §4/§8.7) on top of the M1 surface; it still
  honestly refuses the parts not implemented yet (ground contact /
  sub-plane / multi-layer at M2d-A, add height, insulated radius — §6–§7).
  The `new` template ships a solvable configuration (free ground, uniform
  `seg`); its geometry — a 20 m dipole at 10 m height — also sits inside the
  real-ground validity window, so `ground.mode: "real"` with one layer
  solves from the template as-is.

## 2. `.maa` — MMANA-GAL model interoperability (clean-room)

Text format documented in MMANA's own manual; sections observed in the wild:

```
*    14.15    ***Comment***
***Wires***
1    0.0,  -2.46, 10.0,   0.0,   2.46, 10.0,   0.8,  -1
***Source***
1,   1     w1c,   0.0,    1.0
***Load***
1,   1     w2c,   0,      0.03,  0.0,  0.0
***Segmentation***
200,   20,   2.0,   1
***G/H/M/R/AzEl/X***
2,   0.0,   4,   50.0,   120,   60,   0.0
```

Semantics to support on **import**: wire rows (X1..Z2, R mm, SEG codes
+1/0/−1/−2/−3 — the full code set and the DM1/DM2/SC/EC taper recipe are
implemented in the document IR as of M2c), negative R (taper marker,
resolved M2c), R=0 (insulated, still refused), source rows
(`w<N><C|B|E><offset>`), load rows (LC with Q, R+jX, S-parameter),
segmentation row (DM1, DM2, SC, EC), G/H/M/R/AzEl/X row (ground/polarization
setup), comment lines, λ-mode files (dimensions in wavelengths).

On **export**: emit canonical MMANA-compatible text so user models remain
usable in MMANA-GAL. Parity gate: `convert in.maa → .afb.json → out.maa`
round-trip must re-solve to identical Z (tolerance documented) before the
writer is enabled by default.

⚠️ Legal flag (PLAN §11): importer ships behind `--best-effort` until review;
no MMANA binaries/assets distributed.

## 3. NEC card export (`.in`) — cross-validation & ecosystem

NEC2-style cards (GW/GN/GE/EM/GA…) exported from the IR so any open NEC-family
solver can reproduce the model. Purpose: verification oracle (Level 5 of the
verification pyramid, PLAN §6) + users' existing workflows + the optional
external NEC adapter backend (PLAN §4 Strategy H). Not a guaranteed bit-exact
NEC dialect — a documented subset with a conformance test suite.

## 4. Result & data exports (mirror MMANA's CSV set + modern additions)

Implementation: `src/antfieldbench/io/exports.py` (live at M2a). Every file
carries `#` (CSV) / `!` (Touchstone) provenance comment headers: freq,
backend, formulation id, `model_hash`, normalization/gain-reference lines.
Non-finite tokens: `inf` / `-inf` / `nan` in CSV, `null` in JSON.

| File | Content (exact columns) | MMANA analogue |
|---|---|---|
| `*_currents.csv` | wire, pulse, X, Y, Z, Re(I), Im(I), \|I\|, phase° | currents CSV (same columns) |
| `*_farfield.csv` | zenith_deg, azimuth_deg, V_dBi, H_dBi, Total_dBi (V+H = power-sum total polarization; null-pattern samples → `-inf`) | far-field CSV (same columns) |
| `*_nf.csv` | X, Y, Z, component, Re, Im, magnitude, phase_deg | near-field CSV (same columns) |
| `*_sweep.csv` | freq_hz, r_ohm, x_ohm, swr, ga_dbi, fb_db (Ga/F-B empty without `--far-field`) | frequency characteristics CSV |
| `*.s1p` | Touchstone 1-port: `# Hz Z RI R z0` at the design frequency | 🆕 (FilterBench `exports.py` pattern) |
| `report.pdf` | bilingual vector dossier (model, setup, curves, patterns, diffs) — M8 | 🆕 (FilterBench `pdf_report.py` pattern) |
| `*.png` / `*.svg` | figures (2D cuts, 3D views, geometry) — M8 GUI | replaces bitmap copy |

## 5. Field dataset files (`.afb.ff.json` / `.afb.nf.json`) — FROZEN M2a

Schema id: `antfieldbench/field-dataset@0.1`. Written by
`io.exports.write_field_dataset(dataset, stem)`; CLI: `farfield --out STEM`
(far-field) — near-field export is library-only until M8.

- **Metadata:** `<stem>.afb.ff.json` / `<stem>.afb.nf.json` — kind, frame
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

- `settings.json` — theme, language, defaults (Zref, seg defaults, F/B sector),
  recent files — FilterBench `settings.py` pattern; portable beside-binary in
  frozen builds, `~/.antfieldbench/` when installed (`runtime.py`).
- `presets.json` / built-in presets — starter models (dipole, GP, Yagi, quad,
  loop, traps) + optimization goal presets; EN/RU titles (FilterBench presets
  pattern). Own designs only — no MMANA library files.

## 7. Versioning & migration

- `schema` field semver; loader supports N and N−1 with automatic migration
  hooks; unknown-major → honest refusal (FilterBench contract).
- `.afb.json` is git-friendly: stable key order, no timestamps in model
  sections (timestamps live only in results/history).
