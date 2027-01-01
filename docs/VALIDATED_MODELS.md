# Validated Model Classes & Operating Envelopes (`v0.3.0`)

What EMFieldBench is validated for *today*, per measured evidence — anything
outside these rows is explicitly "unvalidated" or refused by name, never
silently assumed fine. Every row cites its verification artifacts (see also
[HARDWARE_BENCHMARKS.md](HARDWARE_BENCHMARKS.md), [GPU_BASELINE.md](GPU_BASELINE.md),
and [VERIFICATION.md](VERIFICATION.md)).

## Model Classes

| Model class | Evidence | Validated envelope | Known limits / refusals |
|---|---|---|---|
| Center-fed thin-wire dipole, free space | cards 001/004/006/007; `hw-001`, `hw-002`; `M1_VALIDATION.md` §1–§5 | L ≈ 0.1–2 λ, wire radius ≪ L, N = 20…6401 segments | R=0 (insulated) link → `NotImplementedError` refusal |
| Monopole over PERFECT ground plane | cards 002/005; `hw-003`; M1 image-oracle agreement rel ~1e-9 | h ≈ 0.05–0.3 λ, N ≥ 20 | — |
| Elevated dipole over REAL ground, PEC-image impedance mode | card 008; M2d-A; `NEC_ADAPTER.md` tolerances vs `nec2c` | 10 ITU-R P.527 terrains (σ 0.03–5000 mS/m), h ≤ ~0.5 λ | no anisotropic ground |
| Sommerfeld composed ground (NEC-2 `gn-2` semantics) | card 009; M2d-B; `nec2c` cross; Rust `AFB-12` 70×–162× parity `< 1e-12` | same soil table | `nec2c` itself NANs on some PEC configs (register #31) — refusal is data |
| Small wire loop & multi-wire KCL junctions | card 003; `M1_VALIDATION.md` | C ≤ ~0.1 λ, endpoint clusters spanning ≥2 wires | extreme sharp-angle tapered junctions unvalidated |
| Lumped loads: `rjx` / `LC` / `trap` / `laplace` | card 006; `NUMERICAL_CONVENTIONS.md` §6 | solve-frequency evaluation; passivity enforced | negative R → refusal; `.maa` LC loads refused by name |
| Tapering segmentation (`SEG` code set, DM1/DM2/SC/EC) | card 007; M2c frozen OK1M recipe | full `SEG` code set −3…+∞ | exotic custom taper stacks unvalidated |
| 3D solid metallic surfaces (`rwg_surface`, `gpu_metal`, `gpu_dense`, `hmat`) | `hw-005` (E-shaped patch), `hw-006` (2×2 seq-rot CP); `test_rwg_hmat_solver.py`, `test_gpu_acceleration.py` | **25 parametric 3D templates** + watertight `.stl`/`.obj` CAD meshes; up to ~40k edges via `hmat` | zero-thickness PEC shells; arbitrary wire-to-surface junctions outside validated envelope |
| Grounded single/multi-layer & Dual-PCB patches (`multilayer_25d_mom`) | `hw-008` (Rogers 5880 patch: SWR 1.11, 7.08 dBi vs Balanis); `test_afb15_dielectric_mom.py`; **14 `Trusted` presets** | arbitrary $L$-layer grounded planar dielectric stacks & multi-elevation conductors (22 RF materials, `TM₀` power closure `0.16%`) | infinite lateral slab + infinite PEC ground assumed; finite-substrate edge diffraction not modeled |
| Homogeneous 3D dielectric bodies & ceramic DRAs (`pmchwt_rwg`) | `hw-007` (Mie sphere RCS: `-29.99 / -15.80 dBsm` vs exact `-30.11 / -15.89 dBsm`); `alumina_dra_3500`; `test_afb15_dielectric_mom.py` | homogeneous dielectric spheres/DRAs (`εr` uniform per closed shell) with coupled PEC probe | inhomogeneous multi-material enclosures/PCB shields refused honestly (`hw-009` awaiting M11 FEM/FDTD) |
| Multi-port arrays & MIMO (`s-params`, `align`) | `test_multiport_mimo.py`, `test_surface_ports_and_multiport.py` | multi-feed wire & 3D surface arrays (`N×N` `Y/Z/S`, `.sNp`, ECC, DG, TARC) | `< 2` ports refused cleanly |

## Backend × Envelope Matrix (`v0.3.0`)

| Backend | Validated for | Evidence |
|---|---|---|
| `galerkin_pws` (default CPU wires) | PWS-3.0 exact cylindrical kernel thin wires + Rust `AFB-12` FP64 parity `< 1e-12` | `M1_VALIDATION.md`, `HARDWARE_BENCHMARKS.md` (`hw-001`–`hw-004`), `GPU_BASELINE.md` |
| `rwg_surface` (CPU 3D surfaces) | Full-wave 3D metallic triangular RWG surfaces + Rust `AFB-12` (`12.2×–22.6×` speedup) | `HARDWARE_BENCHMARKS.md` (`hw-005`, `hw-006`), `GPU_BASELINE.md` |
| `multilayer_25d_mom` | 2.5D multilayer / Dual-PCB grounded dielectric stackups (22 RF materials) | `HARDWARE_BENCHMARKS.md` (`hw-008`), `test_afb15_dielectric_mom.py` |
| `pmchwt_rwg` | Homogeneous 3D dielectric bodies & probe-fed DRAs | `HARDWARE_BENCHMARKS.md` (`hw-007`, Mie 1908 oracle), `test_afb15_dielectric_mom.py` |
| `hmat` (Internal) | Multi-level symmetric 3D RWG surfaces up to **39,790 edges** (`35.6 s`, `2.71 GB`, Rust ABI v3) & large wire arrays (`6401+` segs) | `HIERARCHICAL.md` §7, `test_rwg_hmat_solver.py` |
| `gpu_metal` (macOS Apple Silicon) | Full-GPU Metal 3D RWG (`rel |ΔZin| ≤ 5e-5`), PWS far-field, Accelerate LU/IR, GPU 3D far-field (**26×–48×** vs 1T on M5) | `GPU_BASELINE.md`, `test_gpu_acceleration.py` |
| `gpu_dense` (Windows/Linux NVIDIA CUDA) | Native FP64 CUDA PWS & RWG + cuSOLVER / optional Mixed-IR (**67×–88×** vs 1T on RTX 4090, `rel |ΔZin| ~ 1e-14`) | `GPU_BASELINE.md` §1.5 & §5, `test_m3_gpu_dense.py` |
| `galerkin_dense`, `reference_dense`, `mixed_dense` | Fast linear-rooftop wires, frozen M1 `AFB-EFIE-PULSE-1.0` oracle, and M4 CPU mixed-precision IR | `M1_VALIDATION.md`, `MIXED_PRECISION.md` |
| `matrix_free` *(Experimental)* | Memory-bound `O(N)` RAM wire GMRES + RCM band preconditioner (Rust-accelerated `19×–23×`) | `MATRIX_FREE.md`, `GPU_BASELINE.md` §1.5 |
| `nec2c` *(External)* | Subprocess-only thin-wire cross-validation within `nec2c`'s own limits (never bundled) | `NEC_ADAPTER.md`, `HARDWARE_BENCHMARKS.md` |
| `auto` | Deterministic pre-decision routing across dielectrics, 2.5D PCBs, 3D RWG (`> cap → hmat`), and wire models | `SOLVER_SELECTION.md` |

## Explicit Non-Claims & Boundaries (`v0.3.0`)

- **Inhomogeneous 3D volumetric dielectrics, RF shield cans, & full-board EDA trace routing:** Outside MoM scope — refused honestly (`hw-009` in `docs/HARDWARE_BENCHMARKS.md`) until external volumetric FEM/FDTD adapters (`Palace` / `openEMS`, M11 `v0.4.0`) land.
- **Finite dielectric-edge diffraction in 2.5D PCB mode:** `multilayer_25d_mom` assumes laterally infinite dielectric layers over an infinite PEC ground plane; very small ground planes (`< 0.5 λ` edge margin) are flagged by Validity Audit.
- **Wire-to-surface junctions & insulated (`R = 0`) wires:** Refused by name rather than approximated.
- **GUI i18n parity:** Workbench chrome, 6-tab Docs, Context Help, and PDF reports are bilingual EN/RU (`test_m9c_i18n.py` leak-scan gated); CLI parity Logs and core solver diagnostics remain English by design.
- **Release binaries:** Hosted GitHub Actions CI + macOS `.dmg`/Homebrew, Windows portable (`.exe`/`.zip` with optional CUDA), and Linux `.AppImage`/`.tar.gz` bundles are live and SHA-256 checksummed (`CODE_SIGNING_POLICY.md` covers unsigned first-launch steps).
