# AFB-13 — Large-Scale 3D RWG H-Matrix Solver & GPU Mixed-Precision Acceleration

> **Track:** `v0.3.0` · **Status:** Planned (depends on completed `AFB-12` Rust ABI v2 kernels)
> **Goal:** Break the dense $O(M^2)$ RAM / $O(M^3)$ LU ceiling for 3D surfaces (`20,000–60,000+` RWG edges — e.g., 12-ring 469-element Ku/Ka AESAs and fine imported CAD meshes) via `RwgHierarchicalOperator` + preconditioned GMRES, and accelerate large-`M` GPU solves & sweeps on Apple Metal and NVIDIA RTX 4090.

---

## 1. Motivation & Physical Scaling Wall

With `AFB-12` complete, dense 3D RWG solves are fast up to `~15,000–25,000` edges (Rust CPU, Apple Metal, RTX 4090 CUDA FP64), and Settings now scales hardware caps up to `22,000` (32 GB Mac) / `31,000` (64 GB Desktop). Beyond that point:
- **Dense RAM ($O(M^2)$):** A 12-ring 469-element hexagonal AESA (`~39,790` edges) needs `25.6 GiB` for $Z$ alone (`~40 GiB` peak) — exceeding 24 GB GPU VRAM and 32 GB laptop RAM.
- **Dense LU ($O(M^3)$):** On consumer NVIDIA GPUs (RTX 4090: `82.6 TFLOPS` FP32 vs `1.3 TFLOPS` FP64), pure FP64 cuSOLVER LU dominates wall time above $M \approx 3{,}000$.
- **Hybrid GPU overheads:** Thin-wire solves on `gpu_metal` / `gpu_dense` still evaluate 8×8 near pairs in Python (making pure Rust CPU faster than GPU for $N < 300$), and 11–101 pt RWG frequency sweeps rebuild identical mesh topology on every frequency point.

---

## 2. Phased Implementation Plan

### Stage 1 (`afb13-1`) — 3D RWG H-Matrix / ACA Solver Backend
- Wire [RwgHierarchicalOperator](file:///Users/mgrebnev/AntFieldBench/src/antfieldbench/solver/hmat/rwg_operator.py) into `HmatBackend` (`src/antfieldbench/solver/hmat/backend.py`) so `backend="hmat"` natively supports 3D solid metallic surfaces (`doc.has_surface`) in addition to PWS thin wires.
- Implement a **block-Jacobi / sparse near-block LU preconditioner** reusing the exact near-diagonal blocks already computed by `RwgHierarchicalOperator` (zero extra matrix evaluations) paired with restarted GMRES (`scipy.sparse.linalg.gmres`) and honest relative residual verification (`||Z I - V|| / ||V|| <= 1e-4`).
- Enforce honest memory estimation & refusal when even compressed H-Matrix memory exceeds host RAM, while lifting the dense `max_surface_rwg_edges` guard specifically for the compressed `hmat` path.

### Stage 2 (`afb13-2`) — Multi-Level H-Matrix Tree & Native Rust ACA/Matvec
- Upgrade single-level `RwgHierarchicalOperator` to a **multi-level hierarchical cluster tree** (recursive weak-admissibility splitting) so memory and build complexity scale cleanly toward $O(M \log M)$ on `10,000–60,000+` edge 2D/3D surfaces.
- Move the hot ACA pivot loop and block matvec (`near` dense GEMV + `far` `U @ (W @ v)`) into `native/antfieldbench_native/` (ABI v3) to eliminate Python per-row/col `ctypes` call overhead (cutting H-Matrix build time by an estimated 4×–8×).

### Stage 3 (`afb13-3`) — GPU Mixed-Precision LU, Sweep Mesh Caching & Hybrid Wire Offload
- **RTX 4090 Mixed-Precision Iterative Refinement (`gpu_dense`):** Optional/automatic `FP32` cuSOLVER LU factorization (`cgetrf`/`cgetrs`) followed by 1–3 `FP64` residual refinement steps against the on-device `FP64` matrix — exploiting the RTX 4090's 64× FP32/FP64 throughput ratio for an estimated **3×–5×** solve speedup on $M \ge 3{,}000$ while preserving `< 1e-12` FP64 accuracy (with automatic fallback to pure FP64 LU if condition number degrades convergence).
- **Sweep Mesh/Basis Reuse:** Cache invariant `(verts, tris, edges, feeds)` once across multi-frequency RWG sweeps (`analysis/sweep.py`, `analysis/multiport.py`) instead of re-meshing on every frequency point.
- **Hybrid GPU Thin-Wire Path:** Route PWS near-pairs (or small $N < 500$ wire models) through `rust_pws_segment_blocks` inside `gpu_metal` and `gpu_dense` so thin-wire solves on GPU backends are never slower than Rust CPU.

### Stage 4 (`afb13-4`) — Overlapping Parity Gates & Large-Scale Benchmarks
- Add `tests/test_rwg_hmat_solver.py`:
  - Overlapping dense (`rwg_surface`) vs H-Matrix (`hmat`) parity on `leo_ku_hex_aesa_19el` (`M=1,600`) and `ka_sotm_array_tapered` (`M=2,657`): `rel |ΔZin| < 1e-3`, `|ΔGmax| < 0.02 dB`, power-balance closure, and tamper/non-convergence refusal checks.
  - GPU mixed-precision vs pure FP64 parity `< 1e-12` + sweep-cache invariance test (`0.000e+00` delta).
- Measure and publish `M = 1,600 .. 40,000` memory & wall-time scaling tables across Mac (Apple M5) and Desktop (`VAULT`, RTX 4090) in `docs/GPU_BASELINE.md` and `docs/HIERARCHICAL.md`.
