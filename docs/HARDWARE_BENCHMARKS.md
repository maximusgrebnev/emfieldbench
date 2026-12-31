# EMFieldBench — Measured-Hardware & Cross-Solver Benchmarks (`AFB-14` / `AFB-15`)

> Reproducible verification of EMFieldBench's native FP64 MoM solvers (`galerkin_pws`, `rwg_surface`, `pmchwt_rwg`, and `multilayer_25d_mom`) against published IEEE / NBS / IEE / textbook VNA, anechoic-chamber, and Mie analytical references with explicit ± error bars and live `nec2c` / `mie_exact` cross-validation.

## Reproduce

```bash
uv run emfieldbench hw-bench --markdown
uv run emfieldbench hw-bench --plot hardware_benchmark_overlay.png
```

## Verified Results (`v0.3.0` / `AFB-15`, 2026-12-31)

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
| `hw-007-mie-dielectric-sphere-ref` | PASS | `pmchwt_rwg` | `monostatic_rcs_dbsm` | -30.11 ± 0.35 dBsm | -29.99 dBsm | -30.11 (`mie_exact`) |
|  |  |  | `forward_rcs_dbsm` | -15.89 ± 0.35 dBsm | -15.80 dBsm | -15.89 (`mie_exact`) |
| `hw-008-rogers-patch-substrate-ref` | PASS | `multilayer_25d_mom` | `swr` | 1.15 ± 0.25 :1 | 1.11 :1 | — *(planned: Palace / openEMS)* |
|  |  |  | `max_gain_dbi` | 7.20 ± 0.60 dBi | 7.08 dBi | — *(planned: Palace / openEMS)* |
| `hw-009-inhomogeneous-pcb-shield-ref` | REFUSED | — | *Dielectric / Volumetric* | — | *Requires inhomogeneous 3D volumetric FEM (Palace) or FDTD (openEMS) backend (`AFB-16`)* | `palace_fem`, `openems_fdtd` |

## Honest Capability Boundary

Inhomogeneous 3D multi-material enclosure/PCB cards (`hw-009`) remain frozen in `benchmarks/hardware/` ahead of `AFB-16` (Palace FEM & openEMS FDTD). Until volumetric FEM/FDTD lands, the runner explicitly refuses them (`status: "refused"`) rather than silently approximating complex multi-material cavities with surface MoM.
