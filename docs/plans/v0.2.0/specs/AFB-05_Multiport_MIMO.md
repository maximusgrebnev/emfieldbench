# AFB-05 — Multi-Port S-Parameters, Isolation & MIMO ECC

**Source note:** `AGENT_MULTIPORT_MIMO.md`. **Depends on:** nothing new
(multi-RHS solves already exist). **Discharges:** M10 part 1 (see roadmap
§5). **Effort:** 5–7 days. **Gate:** §6.

## 1. Goal

From multi-source solves, build the full complex N×N port impedance matrix,
convert to S-parameters vs `setup.zref_ohm`, report isolation and active
impedance/SWR under arbitrary excitation, and compute 3D-pattern ECC,
diversity gain, and TARC for MIMO. Touchstone `.sNp` export included.

## 2. Verified anchors — and the exact port-matrix physics convention

- `galerkin_pws/backend.py` (and peers `gpu_dense`, `gpu_metal`,
  `galerkin_dense`) already solve **all sources as RHS columns** (`Z_dof @ I = V`)
  and expose `diagnostics["zin_per_source"]` and `Solution.currents_total`.
- ⚠ **FROZEN CONVENTION (Audit Fix — Short-Circuit Admittance `Y_port → Z_port`):**
  Removing a delta-gap voltage source while leaving the wire continuous enforces
  **`V_k = 0` (SHORT CIRCUIT)**, NOT an open circuit (`I_k = 0`). Therefore:
  1. Drive port `j` with unit voltage `V_j = 1 V` while all other ports
     `k ≠ j` have `V_k = 0 V` (unbroken continuous wire — the exact multi-RHS
     linear solve `Z_dof @ I_dof = RHS` with unit columns!).
  2. Read the complex short-circuit port currents at every feed segment:
     `Y_port[k, j] = I_k^(j) / V_j` (either expose `currents_per_source` on
     `Solution` / `diagnostics` from a single multi-RHS solve, or run `N`
     single-source clones keeping the wire continuous at passive ports and
     reading `currents[feed_k.segment]` — both give the exact same `Y_port`).
  3. Compute the exact open-circuit impedance matrix and S-matrix:
     ```
     Z_port = inv(Y_port)                                   # exact open-circuit Z
     S      = (I − Z0·Y_port) · (I + Z0·Y_port)^−1          # ≡ (Z_port − Z0·I)(Z_port + Z0·I)^−1
     ```
     (Refuse via `ModelGuardError` if `Y_port` or `I + Z0·Y_port` is singular,
     reporting condition number.)
- **Embedded element patterns for IEEE MIMO ECC (Frozen Convention):**
  Standard MIMO ECC requires **`Z0`-terminated** (`setup.zref_ohm`, typically
  50 Ω) embedded element patterns `F_j^(Z0)(θ, φ)` (port `j` driven with
  matched source, all other ports terminated in `Z0`). Obtain them either by
  adding `rjx(r_ohm=zref_ohm, x_ohm=0.0)` loads at passive ports `k ≠ j`, OR
  equivalently (and faster, zero extra solves) by linear superposition of the
  short-circuit basis fields `F_k^(sc)` via `F^(Z0) = F^(sc) · (I + Z0·Y_port)^−1`.
  Pin the chosen method in `provenance["ecc_termination"] = "zref_terminated"`.
- **3D solid surfaces (`doc.has_surface`):** refuse honestly with
  `ModelGuardError("multi-port S-parameters require a multi-source wire model")`
  until M11 multi-port RWG feeds land.

## 3. Core — `src/antfieldbench/analysis/multiport.py` (headless)

```python
@dataclass(frozen=True)
class SParamsResult:
    freq_hz: float; zref_ohm: float
    z_port: np.ndarray          # complex (N, N)
    s_params: np.ndarray        # complex (N, N), referenced to zref_ohm
    active_z: list[complex]     # under the requested excitation weights
    active_swr: list[float]
    provenance: dict            # backend, formulation, model_hash, port convention
    def s_db(self) -> np.ndarray        # 20*log10(|S|), -inf preserved as -inf
    def isolation_db(self, i, j) -> float
    def to_touchstone(self, *, freq_unit="MHz", data_format="RI") -> str  # .sNp text

def compute_s_params(doc, freq_hz, *, backend_name="galerkin_pws",
                     weights: list[complex] | None = None) -> SParamsResult
def sweep_s_params(doc, freqs_hz, *, backend_name=…, weights=None) -> list[SParamsResult]
def compute_mimo_metrics(per_port_fields, *, theta_deg, phi_deg) -> MimoReport
# MimoReport: ecc (N,N), diversity_gain_db (N,N), tarc (complex), per-port gains
```

**Formulas (frozen, audit-corrected):**
```
Y_port[k, j] = I_k^(j) / V_j   (short-circuit admittance from unit voltage drive at port j)
Z_port = inv(Y_port)           (open-circuit port impedance matrix)
S = (I − Z0·Y_port) · (I + Z0·Y_port)^−1   ≡   (Z_port − Z0·I) · (Z_port + Z0·I)^−1
ECC_ij = |∫∫ F_i^(Z0) · F_j^(Z0)* dΩ|² / (∫∫|F_i^(Z0)|² dΩ · ∫∫|F_j^(Z0)|² dΩ),  dΩ = sinθ dθ dφ
DG_ij  = 10·sqrt(1 − ECC_ij)   [dB]    (hard upper bound = 10.0 dB at ECC = 0; clamp ECC ∈ [0, 1])
TARC   = sqrt( ||S · a||² / ||a||² ) = sqrt( (aᴴ Sᴴ S a) / (aᴴ a) )   ∈ [0, 1]  (real scalar)
```
- `weights` default = `[1, 0, 0, …]` (drive port 0 only) for `active_*`;
  arbitrary complex weights are normalized to unit total power for TARC.
- Refuse (`ModelGuardError`) with **< 2 sources** for both entry points
  (message: "multi-port analysis needs at least two sources"). Refuse on
  singular `Z_port + Z0·I` (report condition number in the error).
- Touchstone: header `# <unit> S <RI|MA|DB> R <zref>`, comment block with
  provenance, **column-major** order `S11, S21, S12, S22, S31, …` per
  frequency (same convention as `io/exports.py` `.s1p` writer — reuse its
  formatting helpers, do not invent a second writer). `N=1` export is
  refused (use `export touchstone`).

## 4. CLI — `antfieldbench s-params <path> [--freq HZ | --range F1 F2 N] [--mimo] [--weights "1,0.5j,…"] [--out FILE.sNp] [--json]`

Default: single frequency = `meta.freq_hz`. `--json` emits
`z_port`/`s_params` as `[[{re, im}, …]]` + `s_db`, `active_z`, `active_swr`,
and `mimo` block when `--mimo`. `--out` writes Touchstone (refuse if the
file exists without `--force`). Exit 2 on guard errors.

## 5. GUI

New **Multi-Port / MIMO** tab (output tab, next to Smith/Sweep chart):
interactive N×N table (`|S_ij|` dB, phase°, ECC, DG), frequency sweep
curves for `S_11` and `S_21` (isolation) when a range is solved,
`--mimo` results panel (ECC matrix + DG + TARC under current weights).
Weights editor: amplitude/phase steppers per port → re-evaluates
`active_*`/`TARC` **from the cached S-matrix, zero solver calls** (assert
in test). Single-source documents show the honest refusal, not an empty
table. EN/RU + 4 themes.

## 6. Tests — `tests/test_multiport_mimo.py`

Oracles (all must hold, tolerances stated):
- **Reciprocity:** `|S_ij − S_ji| < 1e-6` (absolute, complex) on a 2-element
  phased array and a 3-source case.
- **Lossless radiation passivity & power balance (Audit Fix):** a radiating
  antenna NEVER has `SᴴS = I` (that would mean 0% radiated power). Instead,
  for a free-space lossless model:
  1. `I − SᴴS` is Hermitian positive-definite (all eigenvalues `> 0`,
     passivity `||S||_2 < 1`);
  2. Total radiated power matches port power balance:
     `P_rad(a) = ½ aᴴ (I − SᴴS) a` within `1e-3` rel of `compute_far_field`
     integrated radiated power for any excitation `a`.
- **Orthogonal dipoles:** two crossed half-wave dipoles at the same centre
  ⇒ `ECC < 0.01`, `DG > 9.9 dB` (hard ceiling is `10.0 dB`).
- **Single-port sanity:** N=2, port 0 driven with port 1 unbroken (shorted):
  `1 / Y_port[0, 0]` matches `Solution.zin` of the corresponding single-source
  solve within `1e-9` rel (note: `Z_port[0, 0] ≠ 1/Y_00` when mutual coupling
  `Z_01 ≠ 0`).
- **Touchstone round-trip:** written `.s2p` re-parsed by a test-only
  parser returns the same S values (1e-9 rel); header + column order
  asserted literally.
- Tamper/negative: < 2 sources refuses; perturbing one S entry by 1% in a
  reciprocity check fails the gate (test the check function, not just the
  happy path); weights with zero norm refuse.
- CLI + GUI offscreen: `s-params --json` schema; tab renders for a
  2-source fixture; single-source fixture shows refusal text.

## 7. Acceptance

- [ ] §6 green; convention decision (§2) recorded in the module docstring
      and `docs/M1_VALIDATION.md`-style note — if the open-circuit fallback
      was needed, say so in the changelog.
- [ ] `ROADMAP.md` M10 marked **part 1 done**, not complete.
- [ ] Docs: `docs/CLI_REFERENCE.md`, `docs/FILE_FORMATS.md` (Touchstone
      .sNp), help dialog.

## 8. Non-goals

No active-matching synthesis on the S-matrix (M10 part 2), no measured-data
correlation (AFB-09), no N-port optimization loop (AFB-04/optimize stay
single-objective SWR).
