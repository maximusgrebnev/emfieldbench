# Measured-Hardware & Cross-Solver Benchmark Cards (`AFB-14`)

Schema: `emfieldbench/hardware-benchmark@0.1`, loaded and hash-verified by `emfieldbench.benchmarks.hardware`.

Each card pairs a reproducible antenna model with published IEEE / NBS / IEE / textbook hardware measurement targets, explicit `±uncertainty` error bars, measurement methodology, and cross-solver anchors (`nec2c` run live when installed; `pmchwt_rwg` / `palace_fem` / `openems_fdtd` recorded for dielectric cards).

## Run from CLI

```bash
uv run emfieldbench hw-bench
uv run emfieldbench hw-bench --markdown
uv run emfieldbench hw-bench --plot hardware_overlay.png --json
```

Cards requiring unimplemented physics (`requires_capability: "dielectric_mom_or_fem"`, such as `hw-007-mie-dielectric-sphere-ref` and `hw-008-rogers-patch-substrate-ref`) return honest `refused` status rather than silently approximating finite-`εr` bodies with PEC MoM.
