# AntFieldBench — M1 validation artifacts

Evidence layer for the M1 gate (PLAN.md §6, M1 row). Everything here is
**re-runnable**: the numbers in `docs/M1_VALIDATION.md` must be reproducible
with the commands below on any machine with the same Python/BLAS stack
(LAPACK/BLAS variation is covered by the test-suite margins).

## Files

| File | Role |
|---|---|
| `m1_frozen_v3.py` | The **frozen M1 formulation prototype** — an independent pulse-class thin-wire EFIE oracle written during the formulation research phase (Dec 2025), never refactored against repo code. Vendored **byte-identical** (sha256 `683e0e543fe7cdc7f95a811569c39c601251b4588ad52b8f5b794a7a2b9f1482`); do not edit. Clean-room: MININEC/NEC2 public-domain algorithm references only, no MMANA-GAL code or assets. |
| `fidelity_gate.py` | Structural-fidelity gate (repo `ReferenceDenseBackend` vs the frozen prototype on the three v2 cards, \|Δ\| ≤ 1e-8 Ω) + convergence-ladder / timing / memory-envelope measurement. |

## Re-verification

```bash
uv run pytest -q                      # full suite incl. tests/test_m1_numerics.py
uv run ruff check src tests           # lint
uv run python validation/fidelity_gate.py   # fidelity + envelope numbers
uv run antfieldbench bench            # v2 cards vs pinned values (rc 0)
```

## Vocabulary note (do not "fix")

The prototype's ground vocabulary is `"pec"`; the repo document vocabulary
is `"perfect"` (`docs/FILE_FORMATS.md`). The mapping exists **only** in
`fidelity_gate.py` (validation layer) — never in repo code, and never in
the prototype (it is frozen).

## N=2561 envelope probe radius

The ladder's top probe (N=2561) uses **a = 0.5 mm**, not 1 mm: at N=2561
with a=1 mm the segment length is Δ = λ/2562 ≈ 4.17·a, violating the
frozen Δ/a ≥ 8 kernel-validity guard (NUMERICAL_CONVENTIONS §7). At
a = 0.5 mm, Δ/a = 8.33 — guard-compliant. The ladder 41→1281 runs at
a = 1 mm (Δ/a = 8.33 at N=1281) and is fully guard-compliant as pinned.

## Prototype bug history (do not reintroduce)

The frozen prototype carries documented fixes from the research phase
(NUMERICAL_CONVENTIONS §11): `float(np.dot)` on complex arrays discards the
imaginary part (#12); radiation cosθ weights must NOT be halved (#11); the
PEC image scalar term carries an overall minus; segmentation uses
`floor(R/d + 0.4)`; `scipy.quad` rejects complex integrands. The repo
implementation is verified against this oracle to ≤ 4e-9 Ω, not "fixed"
independently of it.
