# EMFieldBench — Measured-Hardware & Cross-Solver Benchmarks (`AFB-14`)

> Reproducible verification of EMFieldBench's native FP64 MoM solvers (`galerkin_pws` and `rwg_surface`) against published IEEE / NBS / IEE / textbook VNA and anechoic-chamber measurements with explicit ± error bars and live `nec2c` cross-validation.

## Reproduce

```bash
uv run emfieldbench hw-bench --markdown
uv run emfieldbench hw-bench --plot hardware_benchmark_overlay.png
```

## Verified Results (`v0.3.0` / `AFB-14`, 2026-12-31)

| Card | Status | Backend | Observable | Measured (± tol) | EMFieldBench | Cross-Solver |
| :--- | :---: | :--- | :--- | ---: | ---: | ---: |
| `hw-001-nbs-yagi-5el` | PASS | `galerkin_pws` | `max_gain_dbi` | 9.50 ± 0.60 dBi | 9.27 dBi | 9.24 (`nec2c`) |
|  |  |  | `fb_db` | 17.00 ± 3.00 dB | 17.19 dB | 17.03 (`nec2c`) |
|  |  |  | `swr` | 1.85 ± 0.35 :1 | 1.85 :1 | 1.89 (`nec2c`) |
| `hw-002-balanis-halfwave-dipole` | PASS | `galerkin_pws` | `zin_ohm_re` | 76.00 ± 4.00 Ω | 79.00 Ω | 79.09 (`nec2c`) |
|  |  |  | `zin_ohm_im` | 43.50 ± 3.50 Ω | 45.22 Ω | 44.99 (`nec2c`) |
|  |  |  | `max_gain_dbi` | 2.15 ± 0.10 dBi | 2.17 dBi | 2.17 (`nec2c`) |
| `hw-003-monopole-quarterwave-pec` | PASS | `galerkin_pws` | `zin_ohm_re` | 38.00 ± 2.50 Ω | 39.46 Ω | 39.45 (`nec2c`) |
|  |  |  | `zin_ohm_im` | 21.80 ± 2.00 Ω | 22.70 Ω | 22.62 (`nec2c`) |
|  |  |  | `max_gain_dbi` | 5.15 ± 0.10 dBi | 5.18 dBi | 5.18 (`nec2c`) |
| `hw-004-kraus-axial-helix-6turn` | PASS | `galerkin_pws` | `max_gain_dbi` | 8.80 ± 1.00 dBi | 8.70 dBi | 7.94 (`nec2c`) |
|  |  |  | `peak_ar_db` | 1.20 ± 1.00 dB | 0.65 dB | 0.66 (`nec2c`) |
|  |  |  | `fb_db` | 7.50 ± 2.50 dB | 6.03 dB | 5.72 (`nec2c`) |
| `hw-005-yang-eshaped-air-patch` | PASS | `rwg_surface` | `swr` | 1.25 ± 0.35 :1 | 1.11 :1 | — *(planned: Palace / openEMS)* |
|  |  |  | `max_gain_dbi` | 9.50 ± 0.80 dBi | 10.01 dBi | — *(planned: Palace / openEMS)* |
|  |  |  | `fb_db` | 16.00 ± 3.00 dB | 15.99 dB | — *(planned: Palace / openEMS)* |
| `hw-006-hall-seq-rot-cp-2x2-patch` | PASS | `rwg_surface` | `max_gain_dbi` | 13.60 ± 0.80 dBi | 13.83 dBi | — *(planned: Palace / openEMS)* |
|  |  |  | `peak_ar_db` | 0.30 ± 0.50 dB | 0.00 dB | — *(planned: Palace / openEMS)* |
|  |  |  | `swr` | 1.30 ± 0.30 :1 | 1.31 :1 | — *(planned: Palace / openEMS)* |
| `hw-007-mie-dielectric-sphere-ref` | REFUSED | — | *Dielectric / Volumetric* | — | *Requires homogeneous dielectric PMCHWT MoM (`AFB-15`) or volumetric FEM/FDTD (`AFB-16`)* | `pmchwt_rwg`, `palace_fem`, `openems_fdtd` |
| `hw-008-rogers-patch-substrate-ref` | REFUSED | — | *Dielectric / Volumetric* | — | *Requires finite-`εr` dielectric substrate MoM (`AFB-15`) or Palace FEM / openEMS FDTD (`AFB-16`)* | `multilayer_25d_mom`, `palace_fem`, `openems_fdtd` |

## Honest Capability Boundary

Dielectric cards (`hw-007`, `hw-008`) are frozen in `benchmarks/hardware/` ahead of `AFB-15` (PMCHWT & 2.5D multilayer dielectric MoM) and `AFB-16` (Palace FEM & openEMS FDTD). Until those engines ship, the runner explicitly refuses them (`status: "refused"`) rather than approximating finite-`εr` substrates with PEC-in-air MoM.
