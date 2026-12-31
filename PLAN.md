# EMFieldBench — Master Engineering Plan (GPU + Scalable MoM Revision)

**Working name:** EMFieldBench (Antenna Field Bench)  
**CLI / package:** `emfieldbench`  
**Status:** Living planning document — M0–M9 have landed (see [ROADMAP.md](ROADMAP.md) and [CHANGELOG.md](CHANGELOG.md) for the shipped, verified state); forward-looking sections describe design intent and open experiments, not shipped capability. No unverified performance claims are implied.  
**Primary development test platform:** NVIDIA GeForce RTX 4090 (24 GB VRAM), with the user's modified/unlocked configuration as an experimental test profile.  
**Product target:** Cross-platform, open-source antenna modeling and analysis software with a headless numerical core, CLI, and PySide6 desktop application.

This revision replaces the earlier assumption that the main accelerated path would be a Cython/Rust port of a conventional dense solver. The new strategy is deliberately experimental: retain a trustworthy CPU reference, build GPU baselines, test mixed precision and Tensor Core paths, and investigate multiple genuinely scalable interaction methods—including MLFMA/FMM and hierarchical low-rank methods. There is no arbitrary research cap on the number of strategies or experiments. Production limits will be established from measured accuracy, memory, stability, and performance.

---

## 1. Product definition

EMFieldBench is a desktop + CLI antenna laboratory for wire-antenna modeling, electromagnetic analysis, optimization, comparison, and reporting.

### Intended users
- Amateur-radio operators and antenna builders.
- RF and antenna engineers.
- Educators and students.
- Users who need batch solving, scripting, reproducible simulations, and cross-platform operation.

### Product principles
1. **Numerical trust before headline scale.** Every solver mode has documented validity conditions and independent verification.
2. **Multiple solver strategies, one result model.** CPU, GPU, external NEC-family, dense, iterative, and hierarchical methods must produce the same canonical solution representation.
3. **No premature hardware lock-in.** NVIDIA CUDA is an optional acceleration backend; CPU operation remains supported.
4. **No arbitrary research limits.** Explore small, medium, and large problems, multiple precision modes, and multiple algorithms. Apply limits only where measured resource and validation evidence justifies them.
5. **Honest capability reporting.** Never advertise a segment count based solely on memory arithmetic or a successful unverified run.
6. **Reproducibility.** Record solver version, formulation, precision, backend, GPU/driver information, convergence history, and model hash with every result.

### Core feature scope
The feature inventory in `docs/FEATURE_PARITY.md` defines the core workbench capability matrix: geometry and wire editing, sources and loads, ground models, impedance/SWR, currents, sweeps, far/near fields, optimization, HF matching tools, project comparison, import/export, and reporting.

Every supported model class and legacy file-format parser is implemented clean-room and validated independently against analytical oracles and reference solvers.

---

## 2. Development hardware and GPU strategy

### 2.1 Primary experimental platform

The first CUDA development target is the user's RTX 4090:
- 24 GB device memory.
- Ada-generation CUDA GPU.
- Conventional CUDA-core FP32/FP64 operations.
- Tensor Core paths for supported lower-precision matrix operations.
- Modified/unlocked operating profile available for experimentation.

The unlocked configuration is a **benchmark profile**, not a required application feature or a performance guarantee. Benchmark reports must distinguish stock and unlocked configurations whenever both are tested. Record the exact GPU VBIOS/firmware state, clocks, power limit, driver, CUDA toolkit, temperature, and power behavior. Do not make the application depend on modified firmware or require users to unlock hardware.

The RTX 4090 has comparatively limited FP64 throughput versus datacenter compute GPUs. Therefore:
- FP64 remains the correctness reference.
- CUDA-core FP64 must be benchmarked rather than assumed fast.
- TF32/FP32 and FP16/BF16 Tensor Core paths are experiments for approximate matrix operations.
- Tensor Core speedups must be measured on the actual complex-valued MoM workloads.
- No precision mode is accepted merely because it produces a fast result.

### 2.2 Optional GPU backend

Use a layered implementation:
- **Initial research:** Python + NumPy/SciPy for CPU reference; CuPy and/or small CUDA prototypes for GPU experiments.
- **GPU libraries:** cuBLAS/cuSOLVER through CuPy or explicit bindings where appropriate.
- **Custom kernels:** CUDA C++ only after profiling demonstrates that library operations or CuPy are insufficient.
- **Later native implementation:** C++/CUDA, Cython, or Rust may be considered for measured bottlenecks, not chosen in advance.
- **Fallback:** CPU-only installation must remain fully functional.

Keep CUDA, CuPy, PyVista, and PySide6 out of the solver-independent document schema and common result types.

### 2.3 Precision portfolio

Every benchmark should compare, where supported:

| Mode | Role | Acceptance condition |
|---|---|---|
| CPU FP64 | Reference implementation | Independent oracle and convergence checks pass |
| GPU FP64 | GPU correctness baseline | Meets the same reference tolerances |
| GPU FP32 | Fast approximate arithmetic | Error and stability measured against FP64 |
| TF32 Tensor Core | Dense/block matrix experiment | Residual and physical observables pass |
| FP16 Tensor Core + FP32 accumulation | Aggressive approximate solve/factorization | Only accepted with reliable refinement or as a documented approximate mode |
| BF16 Tensor Core | Dynamic-range experiment | Only accepted if accuracy is adequate |
| Mixed precision + FP64 iterative refinement | Candidate production acceleration | Converges to FP64 acceptance criteria over the validated conditioning range |

Complex arithmetic needs explicit design. Do not assume a complex matrix operation automatically maps efficiently to Tensor Cores. Benchmark at least:
- Native complex library paths, if available.
- Real-block representation of a complex matrix.
- Split real/imaginary operations.
- Mixed-precision factorization with FP64 residual evaluation.

For a complex system \(Z I = V\), a real-block representation is:

\[
\begin{bmatrix}
\Re Z & -\Im Z \\
\Im Z & \Re Z
\end{bmatrix}
\begin{bmatrix}
\Re I \\
\Im I
\end{bmatrix}
=
\begin{bmatrix}
\Re V \\
\Im V
\end{bmatrix}
\]

This doubles the real system dimension, so it is a candidate to benchmark—not an assumed win.

### 2.4 Mixed-precision iterative refinement

Prototype the following path:
1. Assemble the reference operator/matrix in FP64, or retain a way to evaluate it in FP64.
2. Form a lower-precision approximation suitable for the selected Tensor Core mode.
3. Factor/solve the approximate system.
4. Evaluate the residual in FP64: \(r = V - ZI\).
5. Solve a correction equation using the lower-precision factorization.
6. Update the solution and repeat.
7. Stop only when normalized backward error, solution change, and physical checks satisfy configured criteria.
8. Fall back to FP64 GMRES or another robust path if refinement stagnates, diverges, or exceeds the iteration budget.

Record condition estimates where available. Refinement is not guaranteed for ill-conditioned systems; the solver must detect failure rather than silently return a plausible-looking answer.

---

## 3. Numerical foundation and solver-independent architecture

### 3.1 Physical formulation must be frozen and documented

Before claiming broad solver parity, specify:
- Exact thin-wire EFIE formulation and kernel.
- Basis and testing functions.
- Current expansion and testing conventions.
- Self-term and near-singular interaction treatment.
- Wire radius, segment length, junction, bend, and separation validity rules.
- Delta-gap/feed model and input impedance extraction.
- Source phasor and current/voltage sign conventions.
- Time convention: \(e^{+j\omega t}\) or \(e^{-j\omega t}\).
- Ground assumptions and image/Sommerfeld treatment.
- Load impedance/admittance conventions, passivity, and frequency dependence.
- Far-field normalization, polarization, gain, and power conventions.

Do not combine changes to formulation, precision, and algorithm in a single experiment. Each benchmark must identify which formulation and approximation it uses.

### 3.2 Common problem and solution contracts

Use immutable, serializable inputs and explicit outputs.

```python
SolverBackend.solve(problem: SolveProblem, options: SolverOptions) -> Solution
```

`SolveProblem` contains:
- Canonical geometry and connectivity.
- Discretization and basis/testing definitions.
- Frequency and excitation.
- Loads and ground.
- Numerical conventions and requested outputs.

`Solution` contains:
- Complex segment/basis currents.
- Feed-point voltage/current and input impedance.
- Solver diagnostics and convergence history.
- Precision mode, backend, algorithm, and approximation metadata.
- Model/problem hash and reproducibility metadata.

A common field engine consumes `Solution` and computes far/near fields. A backend may optionally accelerate field evaluation but must return the same `FieldDataset` schema.

### 3.3 Proposed module boundaries

```text
emfieldbench/
  core/                  # headless design state & revision history (v0.2.0: revisions.py)
  model/                 # document, geometry, sources, loads, ground, errors, hashing
  discretization/        # segmentation, basis/testing, topology
  formulation/           # kernels, quadrature, self/near terms, conventions (PWS, RWG, Galerkin)
  operators/             # dense, matrix-free, near/far interaction operators
  solver/
    protocol.py
    galerkin_pws/        # default CPU FP64 exact-kernel wire solver (AFB-EFIE-PWS-3.0)
    rwg_surface/         # 3D solid surface RWG MoM (AFB-EFIE-RWG-3D-1.0)
    galerkin_dense/      # linear-rooftop Galerkin wire solver (AFB-EFIE-GALERKIN-2.0)
    gpu_dense/           # primary NVIDIA CUDA FP64 solver (PWS-3.0 + RWG-3D)
    gpu_metal/           # primary macOS Apple Silicon Metal / Accelerate GPU solver
    reference_dense/     # small transparent CPU FP64 oracle (PULSE-1.0)
    mixed_dense/         # mixed-precision FP32/FP16/BF16 + FP64 refinement
    matrix_free/         # tiled GMRES operator (PWS-3.0)
    hmat/                # single-level H-matrix + ACA + GMRES polish (PWS-3.0)
    nec2c/               # optional external NEC-2 subprocess adapter
  fields/
  io/                    # project JSON, .maa, exports, v0.2.0 Touchstone .s1p reader
  analysis/              # sweep, matching, optimizer, hfcalc, v0.2.0 limits/feedline/hotspots/
                         # param_scrub/multiport/tolerance/tdr/band_strip/waterfall/alignment/trace_math
  mcp_server.py          # v0.2.0 optional headless MCP stdio connector ([ai] extra)
  cli.py
  ui/                    # PySide6 workbench, PyVistaQt 3D viewport, QPainter/Matplotlib charts
```

No solver-specific matrix representation, CUDA pointer, CuPy array, or VTK object should leak into the domain document or persisted project model.

---

## 4. Solver and acceleration strategy portfolio

The project should run a deliberate strategy bake-off. No single strategy is assumed to win for every antenna geometry, frequency, ground model, or problem size.

### Strategy A — Dense CPU FP64 reference

**Purpose:** correctness oracle and small/medium problem baseline.

- Assemble the full dense complex impedance matrix.
- Use SciPy/LAPACK direct solve.
- Keep the implementation simple, inspectable, and independently testable.
- Add strict preflight memory estimates and configurable safety checks.
- Do not call this sparse MoM.

This implementation is not expected to reach the largest target sizes. Its value is transparency and correctness.

### Strategy B — Dense GPU FP64

**Purpose:** determine the RTX 4090's actual usefulness for conventional double-precision MoM.

- GPU impedance assembly, including tiled/chunked assembly.
- GPU dense complex matrix operations.
- cuSOLVER/CuPy solve path where supported.
- Explicit host/device transfer accounting.
- Compare full-matrix and streamed/tiled assembly.
- Measure VRAM, workspace, solve time, and accuracy separately.

This is a baseline, not the presumed large-scale solution.

### Strategy C — Dense GPU mixed precision and Tensor Cores

**Purpose:** exploit TF32/FP16/BF16 matrix throughput where it is numerically safe.

Experiments:
- TF32 with FP32 accumulation where supported.
- FP16 inputs with FP32 accumulation.
- BF16 inputs with FP32 accumulation.
- Mixed-precision LU/factorization and iterative refinement.
- Real-block and split-complex representations.
- Preconditioned iterative refinement if ordinary refinement is insufficient.

Confirmation tests:
- FP64 residual evaluation.
- Backward error and forward error against CPU FP64.
- Refinement convergence across well- and ill-conditioned test cases.
- No degradation in current distribution, feed impedance, far-field observables, or power balance beyond the declared tolerances.
- Deliberately ill-conditioned cases must trigger a fallback or explicit failure.

### Strategy D — Matrix-free GPU operator + Krylov solvers

**Purpose:** avoid storing the full dense matrix while testing iterative solution methods.

- Implement \(y = Zx\) without materializing all of \(Z\).
- Start with direct pairwise interactions in tiled CUDA kernels.
- Evaluate GMRES first; compare restarted GMRES and other appropriate Krylov methods.
- Test preconditioners: diagonal, block-diagonal, near-interaction, and other justified approximations.
- Reuse operator/preconditioner work across frequency sweeps only when mathematically valid.
- Track iteration count, residual history, stagnation, and memory.

Important: matrix-free direct pairwise products still cost approximately \(O(N^2)\) per product. They reduce matrix storage, not interaction complexity. They are a useful intermediate strategy, not the final large-scale answer.

### Strategy E — FMM / MLFMA

**Purpose:** reduce the cost of long-range electromagnetic interactions.

Investigate a thin-wire-compatible Fast Multipole Method, including Multilevel Fast Multipole Algorithm (MLFMA) where appropriate:
- Separate near interactions (computed accurately/directly) from far interactions (grouped and approximated).
- Build spatial hierarchy/octree.
- Define aggregation, translation, and disaggregation operators.
- Couple the accelerated operator to GMRES or another suitable iterative solver.
- Evaluate free-space first; add ground treatment only with a separately validated formulation.
- Investigate GPU acceleration for aggregation, translation, disaggregation, and near-field work.
- Quantify approximation order, grouping thresholds, memory, and convergence.

Do not assume every FMM implementation has the same complexity or accuracy. Benchmark actual scaling and error against the dense reference on overlapping problem sizes.

Known engineering risks:
- MLFMA implementation is substantially more complex than dense MoM.
- Low-frequency behavior and EFIE conditioning require attention.
- Thin-wire basis functions, junctions, and ground models affect admissible formulations.
- The near/far split and truncation order must be controlled and reported.
- FMM is not a blanket guarantee of linear complexity.

### Strategy F — Hierarchical low-rank matrices

**Purpose:** test alternatives or complements to FMM.

Investigate:
- H-matrices and H2-matrices.
- Adaptive Cross Approximation (ACA).
- Block low-rank compression.
- Hierarchical matrix-vector products and approximate factorization.
- Hybrid near-field dense blocks + low-rank far-field blocks.

Measure compression ratio, setup cost, matvec cost, memory, solve convergence, and error. Compare against FMM on the same benchmark cards. These methods may be easier to prototype for some kernels or geometries and may also serve as preconditioners.

### Strategy G — FFT / convolution acceleration where geometry permits

**Purpose:** exploit regularity when the interaction kernel has translation-invariant structure.

Investigate FFT-based acceleration for suitable regular or structured discretizations. Do not force arbitrary wire geometries into a regular grid merely to use FFTs. Record interpolation/gridding errors and compare with direct interactions.

### Strategy H — External NEC-family engines

**Purpose:** independent reference and potential production backend.

- Identify candidate engines and verify licenses, maintenance, supported formulations, ground models, loads, and platform support.
- Build a clean adapter that imports/exports problem data and maps results into the common `Solution`.
- Compare not only impedance but currents, patterns, and supported field quantities.
- Treat differences in basis functions, segmentation, and ground semantics as explicit comparison metadata.

An external solver is not automatically an oracle for every EMFieldBench feature. It is an independent comparison source within its documented model class.

### Strategy I — Native-language optimization

**Purpose:** optimize measured bottlenecks after algorithm choices stabilize.

Consider C++/CUDA, Cython, or Rust only after profiling:
- Python overhead.
- Kernel launch overhead.
- Memory bandwidth.
- Special-function cost.
- Matrix assembly.
- Solver/preconditioner bottlenecks.

A language port of dense \(O(N^2)\)-memory / \(O(N^3)\)-direct-solve MoM does not change its asymptotic scaling.

### Strategy J — 3D Full-Wave Electromagnetic Solvers (Dielectric MoM, External & Native 3D Volumetric FEM / FDTD)

**Purpose:** extend EMFieldBench beyond 1D thin wires and PEC surfaces to multilayer printed circuit boards (PCBs), complex inhomogeneous dielectrics, waveguides/horns, metallic/plastic device enclosures, reflector dishes, arbitrary 3D CAD assemblies, and RFIC/package routing — while keeping the same headless architecture and canonical `Solution` / `MultiPortResult` / `FieldDataset` contracts.

Explore five complementary tracks, each judged on the same verification pyramid (Section 6):

- **Track J1 — External Open-Source 3D Volumetric FEM / FDTD Adapters (`AFB-16`: Palace + Gmsh; openEMS):**
  - Subprocess-only backend adapters mirroring Strategy H (`nec2c`) — never link or silently bundle GPL dependencies; verify license compatibility before integration (**Palace / MFEM** are Apache-2.0 / BSD; **Gmsh** is GPL-2+ invoked externally via CLI meshing boundary; **openEMS** is GPL-3 and strictly user-installed external subprocess).
  - Full-wave 3D tetrahedral FEM (`H(curl)` curl-conforming Nédélec edge elements via Palace) and graded Cartesian Yee FDTD (via openEMS) with PML/CPML radiation boundaries, inhomogeneous/dispersive 3D dielectrics (`ε_r`, `tan δ`, `μ_r`, `σ`), lumped and eigenmode/wave ports, multi-port S-parameters (`S_ij`), transient TDR, and Stratton-Chu / NF2FF far-field integration.
  - Maps solved port impedances/`S_ij`, volumetric 3D near fields, and 3D radiation patterns back into EMFieldBench's canonical `Solution`, `MultiPortResult`, `FieldDataset`, Smith/Sweep/TDR/MIMO tabs, and PyVista 3D viewport (including interactive slice planes & isosurfaces).
- **Track J2 — Native 3D Surface MoM (RWG Triangular Patches — Shipped + Wire-to-Surface Extension):**
  - Native Rao–Wilton–Glisson edge basis functions on triangular surface meshes (`rwg_surface`, `gpu_metal`, `gpu_dense`, Rust native `emfieldbench_native`) modeling solid ground plates, reflector dishes, horns, patch arrays, sheet-metal panels, and imported `.stl`/`.obj` CAD geometry without requiring a volumetric air box or PML, plus planned wire-to-surface attachment basis functions.
- **Track J3 — Native Dielectric & Planar Substrate MoM (`AFB-15`: PMCHWT & 2.5D Multilayer Green's Functions):**
  - Extends the native Rust + Metal + CUDA MoM engine with coupled `(J_s, M_s)` PMCHWT surface integral equations for homogeneous 3D dielectrics (radomes, lenses, DRAs, plastic enclosures, finite patch substrates) and 2.5D stratified multilayer Green's functions for fast planar PCB microstrip/CPW/via-fed arrays.
- **Track J4 — First-Party Native Production 3D Volumetric FDTD & FEM Engines (`AFB-17`, M12 / `v1.0+`):**
  - Long-term strategic track to deliver first-party, Apache-2.0, zero-external-dependency volumetric solvers inside `native/emfieldbench_native/` (Rust) + Apple Metal + NVIDIA CUDA:
    - **`fdtd_native`:** Graded non-uniform Yee grid, CPML absorbing boundaries, dispersive Debye/Lorentz/Drude materials, thin-sheet copper/sub-cell averaging, lumped/microstrip/waveguide ports, NTFF far-field, and GPU compute shaders (Metal + CUDA) for broadband PCB, enclosure, and EMI/EMC simulations.
    - **`fem_native`:** Higher-order curl-conforming Nédélec (`H(curl)`) tetrahedral FEM with automated adaptive `h`-refinement (`Δ|S_ij|` convergence loop), sparse direct + AMG/domain-decomposition Krylov solvers, PML boundaries, wave/lumped ports, and **Hybrid FEM–BI** open-boundary coupling to our native RWG MoM engine.
  - Bootstrapped by a transparent small-scale Python Nédélec/FDTD oracle and continuously cross-verified against Palace, openEMS, analytical cavities/waveguides/Mie spheres, and measured hardware benchmarks (`AFB-14`) before promotion.
- **Track J5 — Commercial PCB, Dielectric, Enclosure & Chip/Routing Ecosystem (`AFB-18`):**
  - Extends presets, I/O integrations (KiCad `.kicad_pcb`, IPC-2581, ODB++, Gerber+Excellon, STEP/IGES mechanical assemblies, Touchstone `.sNp` SMD/IC black-box blocks, IBIS/SPICE port coupling, dispersive RF material/stackup library), and interactive editors (Multilayer PCB Stackup Editor, 3D Solid/Enclosure Boolean & Material Editor, RF Trace/Via-Fence/Chip-Launch Port Editor, 3D volumetric slice/SAR viewers).

**Engineering boundaries (no silent approximation):**
- 3D surface, volumetric dielectric, PCB stackup, enclosure, and IC-routing models require an explicit versioned schema extension (additive on top of `emfieldbench/project@0.1`, keeping 100% backward compatibility with thin-wire and PEC RWG decks).
- Every 3D FEM / FDTD / dielectric backend must report mesh element count, polynomial order or grid cell sizing, boundary condition (`PML` / `CPML` / `ABC`), convergence residual / adaptive `Δ|S_ij|`, and pass canonical benchmark cards (rectangular waveguide cutoff/`S21`, microstrip patch on FR-4/Rogers substrate, dielectric Mie sphere, metallic shield enclosure SE, and measured VNA/anechoic hardware datasets) before promotion.

---

## 5. Benchmark and confirmation-test program

A benchmark is a versioned scientific artifact, not an informal stopwatch run.

### 5.1 Benchmark card schema

Each benchmark card records:
- Geometry, wire radii, connectivity, and segmentation.
- Basis/testing formulation and kernel version.
- Frequency, ground, source, and loads.
- Expected impedance and current data where available.
- Far-field cuts/patterns and near-field samples where available.
- Reference source, provenance, and tolerance rationale.
- Problem size \(N\), matrix/operator dimensions, and model hash.

Include:
1. Analytic canonical antennas: dipole, monopole over PEC, small loop where formulation assumptions apply.
2. Segmentation-refinement series.
3. Junction, bend, close-wire, and near-singular interaction cases.
4. Multiple sources and loads.
5. Ground-model cases.
6. Frequency sweeps and resonance cases.
7. Ill-conditioned and deliberately pathological cases.
8. Independent NEC-family comparison cases.

### 5.2 Correctness metrics

Do not use a single relative-error threshold on input impedance.

Measure separately:
- Complex input impedance: absolute and relative error.
- Current vector: normalized \(L_2\), \(L_\infty\), and phase-sensitive errors.
- Far-field complex E components and derived gain/polarization.
- Near-field complex E/H components at selected points.
- Radiated, accepted, and dissipated power consistency.
- Solver residual and normalized backward error.
- Convergence under segmentation refinement.
- Iterative solver convergence/stagnation and preconditioner behavior.

Use mixed absolute/relative criteria near zero-valued quantities. Tolerances must be observable-specific and documented. Strict backend equivalence applies only when formulation and discretization are genuinely identical.

### 5.3 Numerical confirmation matrix

For every algorithm/precision/backend combination, run:
- Dense CPU FP64 reference on overlapping small cases.
- GPU FP64 parity.
- GPU FP32/TF32/FP16/BF16 comparisons where supported.
- Mixed-precision refinement, including deliberately ill-conditioned cases.
- Matrix-free operator versus explicitly assembled dense matrix-vector products.
- FMM/hierarchical operator versus dense products on overlapping sizes.
- Iterative solution versus direct solution on overlapping sizes.
- Cross-solver comparisons against independent NEC-family tools.
- Repeatability and determinism checks.
- Tamper tests that intentionally corrupt signs, self terms, near/far classification, precision, or stopping criteria and verify that tests fail.

### 5.4 Performance measurements

Record:
- Matrix/operator assembly time.
- Host-to-device and device-to-host transfer time.
- Factorization and solve time separately.
- Iteration count and per-iteration time.
- FMM/hierarchical setup time and per-matvec time.
- Far/near-field evaluation time.
- Peak host RAM and peak VRAM.
- Allocation and workspace sizes.
- GPU utilization, clocks, power, temperature, and throttling.
- Accuracy metrics alongside every timing.

Run warmups and repeated measurements; report median and spread. Benchmark both cold-start and steady-state where compilation/JIT is involved. Never report a speedup without the associated accuracy and resource data.

### 5.5 Problem-size sweep

Explore a logarithmic and geometry-representative range, for example:
- 100, 250, 500, 1k, 2k, 5k, 10k, 20k, 45k unknowns.
- Extend beyond these points if the chosen method and hardware make it meaningful.
- Include multiple geometry classes, not just one synthetic straight-wire model.

These are experiment points, not promised limits. For dense methods, stop before unsafe allocation or system instability. For matrix-free and hierarchical methods, continue as far as resources and validated convergence allow.

### 5.6 RTX 4090 test profiles

Maintain at least:
- **Profile A:** stock/default hardware configuration.
- **Profile B:** user's unlocked/modified configuration.

For each, record exact environment details. Do not compare results unless clocks, power, driver, CUDA version, precision mode, and thermal state are recorded. The application must never require Profile B.

---

## 6. Verification pyramid

All numerical backends share a common validation suite.

### Level 1 — Unit and kernel tests
- Green's-function/kernel values.
- Self and near-singular integrals.
- Basis/testing normalization.
- Complex arithmetic and sign conventions.
- CPU/GPU kernel parity.
- Memory-layout and indexing tests.

### Level 2 — Analytical and manufactured references
- Canonical dipole and monopole cases within their assumptions.
- Small-loop and other closed-form cases where applicable.
- Manufactured operator tests with known solutions.

### Level 3 — Convergence
- Segment refinement.
- Quadrature refinement.
- FMM expansion/truncation order.
- Hierarchical rank/tolerance.
- GMRES tolerance and restart sensitivity.
- Mixed-precision refinement convergence.

### Level 4 — Physics invariants
- Power balance.
- Reciprocity where applicable.
- Load passivity and energy behavior.
- Symmetry checks.
- Current continuity/KCL-like junction checks appropriate to the formulation.

### Level 5 — Independent solver comparison
- NEC-family engine comparison with explicit formulation/ground caveats.
- Compare impedance, currents, and fields, not only one scalar output.
- Preserve reference input files and solver versions.

### Level 6 — System and tamper tests
- CPU/GPU CLI parity.
- GUI/CLI parity.
- Project save/load and result provenance.
- Deliberately broken kernels and solver settings must be detected.
- Failure/fallback behavior for GPU memory exhaustion, non-convergence, unsupported precision, and unavailable CUDA.

---

## 7. Revised milestone roadmap

Milestones are gates, not a rigid single-path schedule. Several solver strategies may be explored in parallel. A strategy can be abandoned with a documented benchmark report; negative results are valuable.

| Milestone | Scope | Deliverables and confirmation gates | Status |
|---|---|---|---|
| **M0 — Project foundation** | Repo, packaging, CI, schema, CLI/GUI skeleton, numerical conventions, benchmark-card format, dependency/license inventory | Clean environment install; CPU-only tests; schema validation; reproducible benchmark metadata | **Landed** |
| **M1 — Formulation + CPU reference** | Straight thin wires, one explicit EFIE formulation, basis/testing, PEC/free-space, defined feed, dense complex FP64 assembly and solve | Analytical references; self/near-term tests; convergence; power/reciprocity checks; tamper tests; documented size envelope | **Landed** (`AFB-EFIE-PULSE-1.0` + dense CPU FP64 reference) |
| **M2 — Fields + independent baselines** | Currents, input impedance, far-field integrator, selected near-field samples, frequency sweeps, NEC adapter spike | Field/power validation; independent solver comparisons; immutable benchmark cards; canonical `Solution` and `FieldDataset` | **Landed** (field engine, real/Sommerfeld ground, nec2c adapter) |
| **M3 — GPU baseline on RTX 4090** | CuPy/CUDA experiments: GPU FP64 assembly, matrix-vector, dense solve, tiled assembly, transfer accounting | CPU/GPU FP64 parity; VRAM/time curves; stock vs unlocked profile report; no dependency on modified firmware | **In Progress** (`gpu_dense` code + gates landed; 4090 measurements pending) |
| **M4 — Tensor Core / mixed precision** | TF32, FP16, BF16, split-complex/real-block representations, mixed-precision factorization, FP64 residuals and iterative refinement | Accuracy envelope vs conditioning; refinement convergence; fallback tests; only promote modes that pass all engineering checks | **In Progress** (`mixed_dense` landed; Tensor Core modes = 4090 runbook pending) |
| **M5 — Matrix-free iterative solvers** | GPU matrix-free operator, GMRES/restarted GMRES, preconditioner experiments, CPU comparison | Operator parity with dense matrix products; convergence and conditioning study; memory scaling; frequency-sweep reuse tests | **Landed** (`matrix_free`, docs/MATRIX_FREE.md) |
| **M6 — FMM / MLFMA and hierarchical methods** | Thin-wire FMM/MLFMA prototype; H/H2 matrix and ACA prototypes; near/far partition; optional GPU kernels | Dense-overlap accuracy; truncation/rank convergence; scaling curves; memory and setup costs; documented applicability and failure cases | **In Progress** (hierarchical half landed — `hmat`; MLFMA/FMM open, folded into M11) |
| **M7 — Algorithm bake-off and hybrid solver** | Compare dense, mixed precision, matrix-free, FMM, hierarchical, FFT where applicable, and external NEC | Decision report by geometry/frequency/problem class; automatic strategy selection proposal; reproducible benchmark dashboard | **Landed** (frozen `--backend auto` policy; docs/SOLVER_SELECTION.md) |
| **M8 — Product GUI, editors, interop, optimizer** | PySide6 workbench; PyVista + VTK + PyVistaQt; `.maa` compatibility; editors; sweeps; optimizer; HF components; reports | GUI/CLI parity; field visualization checks; import/round-trip fixtures; packaging smoke tests | **Landed** (workbench, `.maa` interop, optimizer, reports, 3D viewport) |
| **M9 — Hardening and release** | Cross-platform packaging, docs, performance profiles, stable solver selection, release process | Full verification pyramid; documented validated model classes and operating envelopes; CPU fallback; reproducible release artifacts | **In Progress** (i18n, deep editing, presets, matching, GUI overhaul landed; native installers open) |
| **M9+ — Shipped solver & workbench expansion** | `[CPU] galerkin_pws` default FP64 exact-kernel wire solver (`AFB-EFIE-PWS-3.0`, single Settings default); `[GPU] gpu_dense` upgraded to full FP64 `AFB-EFIE-PWS-3.0` + `AFB-EFIE-RWG-3D-1.0` primary NVIDIA CUDA solver (verified live on RTX 4090, `rel \|Zin\| ~ 1e-14`) + `CudaSetupDialog` + `-HostCuda`/`-BundleCuda` Windows portable bundles; `[GPU] gpu_metal` Apple Silicon Metal backend; `[CPU] rwg_surface` 3D Solid Surface RWG MoM (`AFB-EFIE-RWG-3D-1.0`) with 5 solid templates; 73 built-in presets across 11 groups; 10 ITU-R P.527 real-world ground terrains; interactive circuit schematic + lumped-loads table; Hybrid 2D/3D editor; unified Add/Build wizard; Excel/CSV wire-table I/O; Compare Solvers dialog with platform-aware GPU status & literature reference targets; macOS `.dmg` build; Right Context Help sidebar (Shift+F1); 6-tab EN/RU Documentation (F1) with solver complexity guide | CLI-replay-verified preset hashes; RTX 4090 live parity & Windows offscreen GUI verification; solver cross-comparison vs `nec2c`; GUI/CLI parity log; EN/RU leak-scan | **Landed** |
| **v0.2.0 — Design-iteration workbench (`AFB-01`…`AFB-10`)** | 10-phase agent-ready feature track ([docs/plans/v0.2.0/README.md](docs/plans/v0.2.0/README.md)): in-file Git-like revisions & History tree (`AFB-01`), pass/fail limit masks (`AFB-02`), feedline/balun + 3D phase animation + I/Q hotspots (`AFB-03`), dynamic parameter scrub (`AFB-04`), multi-port `Y`/`Z`/`S` + MIMO ECC/DG/TARC (`AFB-05`, discharges M10 part 1), tolerance tornado & Monte Carlo yield (`AFB-06`), low-pass TDR impedance profile (`AFB-07`), interactive chart legend/band strip/load cards/waterfall (`AFB-08`), VNA `.s1p` live overlay + vector phasing + trace math (`AFB-09`), and headless MCP AI connector (`AFB-10`, 19 tools, stdio) | Per-phase unit/CLI/offscreen GUI/tamper tests, headless-purity grep, `test_m9c_i18n.py`, backward-compatible schema loading, docs sync; version bump `0.1.1 → 0.2.0` after `AFB-10` | **Shipped (`v0.2.0`)** |
| **v0.3.x — Scale, Rust Kernels, Trust & Dielectric MoM (`AFB-11`…`AFB-15`, M10 Pt 2)** | `AFB-11` CAD `.stl`/`.obj` import & custom arbitrary-ring AESA ✅; `AFB-12` Rust native CPU kernels (`emfieldbench_native`, ABI v3 ✅); `AFB-13` 3D RWG H-Matrix (`20k–60k+` edges) & RTX 4090 mixed-precision LU ✅; `AFB-14` 1-click Mesh Convergence Verification (`verify-mesh`), explicit Validity Envelope trust badges, and IEEE/NBS measured hardware benchmark suite ✅; `AFB-15` native PMCHWT homogeneous dielectric MoM & 2.5D multilayer planar substrate MoM; M10 Part 2 external 2-port L/Pi/T/stub ABCD + `.s2p` matching synthesizer | `< 1e-12` Rust vs Python FP64 parity (96/96 presets ✅); dense vs H-Matrix parity (`39.8k` AESA ✅); automated `Δ|S11|`/`ΔZin`/`ΔGain`/`ΔAR` convergence gates & 6/6 runnable IEEE/NBS hardware cards passing (`hw-007/008` honestly refused ✅); dielectric Mie/patch benchmarks; exact ABCD cascade & energy conservation | **In Progress** (`AFB-11`…`AFB-14` ✅; `AFB-15` & M10 Pt 2 queued) |
| **M11 (`v0.4.0`) — External Volumetric 3D FEM/FDTD (`AFB-16`) & Commercial PCB/Enclosure/Chip Ecosystem (`AFB-18`)** | Versioned volumetric/stackup/material schema extension; Track J1 (`AFB-16`) external **Palace (FEM) + Gmsh** and **openEMS (FDTD)** subprocess adapters (PML/CPML, inhomogeneous/dispersive dielectrics, wave/lumped ports, Stratton-Chu/NF2FF, volumetric 3D slice viewer); Track J5 (`AFB-18`) commercial RF presets (multilayer PCBs, radomes/DRAs/lenses, enclosures/shield cans/EMI, chip/package/RFIC launches), EDA/CAD/chip integrations (KiCad `.kicad_pcb`, IPC-2581, ODB++, Gerber+Excellon, STEP/IGES, Touchstone `.sNp` sub-blocks, IBIS/SPICE port coupling, dispersive material library), and interactive PCB Stackup / 3D Enclosure Boolean / RF Routing & Chip-Launch Editors; plus wire-to-surface junctions & MLFMA/FMM large-N acceleration | Canonical 3D benchmark cards (waveguide cutoff/`S21`, microstrip patch on FR-4/Rogers, dielectric Mie sphere, shield-can SE, measured VNA/anechoic hardware overlays); mesh-refinement convergence & power-balance gates; honest refusal when external solver/mesher is absent; full provenance | **Planned** (Track J2 PEC RWG surface MoM shipped with 20 templates; `AFB-16`, `AFB-18`, wire-surface junctions, and MLFMA/FMM queued) |
| **M12 (`v1.0+`) — First-Party Native Volumetric 3D FDTD & FEM Engines (`AFB-17`)** | Track J4 first-party Apache-2.0 volumetric solvers in `native/emfieldbench_native/` (Rust) + Apple Metal + NVIDIA CUDA with zero external solver dependencies: **`fdtd_native`** (graded Yee grid, CPML, dispersive Debye/Lorentz/Drude, thin-sheet copper, NTFF, Metal/CUDA GPU stencil kernels) and **`fem_native`** (higher-order Nédélec `H(curl)` tetrahedra, automated adaptive `h`-refinement `Δ|S_ij|` loop, sparse direct + AMG/DDM solvers, PML, wave/lumped ports, Hybrid FEM–BI radiation coupling to native RWG MoM) | Full 6-layer verification pyramid against analytical cavities/waveguides/Mie oracles, IEEE measured hardware benchmarks (`AFB-14`), and cross-solver parity against external Palace (FEM) & openEMS (FDTD) (`AFB-16`) before promotion | **Planned (`v1.0+`)** |

### Release sequencing note

The GUI can begin with geometry inspection and a basic solve workflow once M1/M2 are stable. It does not need to wait for FMM. Conversely, large-scale claims and automatic solver selection must wait for M7 evidence.

---

## 8. Strategy selection and fallback policy

The application should eventually choose a solver strategy based on problem characteristics, user preference, hardware availability, and validated capability—not simply choose the fastest advertised backend.

Possible policy:
1. Use dense CPU/GPU direct solve for small cases where it is robust and efficient.
2. Use mixed precision only when its measured conditioning/accuracy envelope is satisfied.
3. Use matrix-free iterative methods for cases where dense storage is undesirable and convergence is reliable.
4. Use FMM/MLFMA or hierarchical methods for large cases where their formulation and accuracy have been validated.
5. Offer an external NEC backend where it supports the requested physics.
6. If a method fails, report why and offer a safe validated fallback when feasible.

Every automatic choice must be visible in the solve report. Users should be able to force a backend for reproducibility.

---

## 9. Data, visualization, and interoperability

### Native project and results
- Versioned `.afb` project format.
- JSON or equivalent structured metadata plus binary arrays for large numerical results.
- Do not store large complex arrays as base64 JSON.
- Record solver configuration, precision, backend, convergence, environment, and problem hash with each result.
- Choose explicitly between a directory project, a single-file ZIP container, or JSON plus sidecars; document atomic saves and portability.

### Field data
Define canonical `FieldDataset`:
- Coordinate frame, handedness, axes, shape, and sample locations.
- Complex E/H vector components and units.
- Frequency, phasor convention, peak/RMS convention, normalization.
- Validity masks and provenance.

### Interoperability
- `.maa` import/export via clean-room implementation and fixture suite.
- NEC `.in` export and optional solver adapter.
- Touchstone `.s1p` feed impedance export.
- CSV for currents, sweeps, and field samples.
- Own documented near-field format first; `.nfd` compatibility later after format evidence.
- PNG/SVG/PDF figures and engineering reports.

### Visualization decision
Use **PyVista + VTK + PyVistaQt**:
- PyVista is the primary Python visualization API.
- VTK is the rendering/scientific visualization engine.
- PyVistaQt integrates with the PySide6 desktop application.
- Keep VTK/PyVista objects out of the solver and data model.
- Solve in worker threads/processes; update VTK scenes on the GUI thread.
- Cache geometry and update field arrays instead of rebuilding scenes unnecessarily.
- Validate packaging on Windows, macOS, and Linux early.

---

## 10. Modularity and shared workbench boundary

EMFieldBench is completely self-contained with zero runtime dependencies on any external desktop EDA application. Reusable infrastructure and EM-specific engines are separated cleanly across modules:

Shared workbench infrastructure:
- Settings/runtime paths, project validation/migrations, CLI patterns.
- Bilingual i18n/theme/docs dialog and vector PDF report generation.
- CI/test layout, packaging, logging, and provenance diagnostics.
- Smith chart, E-series utilities, matching, and Monte Carlo helpers.
- Touchstone `.s1p`/`.sNp` I/O with strict impedance and passivity checks.

EM-core domain modules:
- Antenna geometry/connectivity and segmentation.
- EFIE/MoM formulation and interaction kernels.
- CPU/GPU operators, solvers, preconditioners, FMM/hierarchical methods.
- Ground, source/load, far-field and near-field physics.
- Antenna optimizer and external NEC / legacy `.maa` adapters.

---

## 11. Legal, licensing, and scientific provenance

- Do not copy proprietary third-party code, binaries, help text, screenshots, or antenna library assets.
- Reimplement behavior from permissible public descriptions and independently documented algorithms.
- Verify the license and provenance of every external NEC/FMM library before integrating or redistributing it.
- Record source papers, algorithm references, and implementation choices for numerical kernels.
- Keep third-party dependencies and GPU library redistribution obligations in the software bill of materials.

---

## 12. Quality and engineering contract

1. No silent approximation. Report approximation type, precision, tolerance, and convergence.
2. Every solver result carries provenance and diagnostics.
3. CPU-only use remains supported.
4. GPU absence, unsupported precision, memory exhaustion, and non-convergence produce clear errors or safe fallback—not partial silent results.
5. Numerical comparisons use per-observable absolute/relative tolerances.
6. Tests include independent references and deliberate tamper cases.
7. Benchmark reports always pair performance with accuracy and memory.
8. CLI and GUI use the same core APIs; GUI shows reproducible command/configuration.
9. EN/RU localization applies to UI, logs, reports, and help.
10. Docs, tests, benchmark cards, and user-visible capability claims change together.
11. No fixed segment-count claim becomes a release promise without a reproducible benchmark and a defined accuracy envelope.

---

## 13. Open research questions (intentionally not pre-decided)

These are experiments, not blockers to beginning M0/M1:
1. Best complex Tensor Core representation on RTX 4090.
2. Whether unlocked firmware materially changes the actual solver kernels after accounting for power, clocks, thermals, and transfer overhead.
3. Mixed-precision refinement's safe condition-number range for representative antenna matrices.
4. Best GMRES variant and preconditioner for the selected EFIE formulation.
5. Thin-wire MLFMA formulation and its low-frequency behavior.
6. H/H2 + ACA versus MLFMA across different geometry classes.
7. Whether FFT acceleration is useful for any important structured model class.
8. Which external NEC-family solver provides the best independent validation and integration boundary.
9. Whether GPU-resident frequency sweeps are worthwhile given memory pressure.
10. When native CUDA/C++ or Rust is justified by profiling.
11. Best 3D full-wave integration boundary across Track J1 (Palace/MFEM 3D FEM vs openEMS 3D FDTD via Gmsh), Track J2 (native RWG surface MoM), and Track J3 (Python Nédélec oracle) for dielectric patches, horns, waveguides, and CAD meshes.
12. Wire-to-surface junction basis coupling and active-impedance / mutual-`S_ij` calibration for multi-port phased arrays.

**Decision principle:** measure broadly, validate rigorously, and keep multiple strategies available until evidence shows which one wins for each class of problem.

---

## 14. Immediate next actions

M0–M9+, `v0.2.0` (`AFB-01`…`AFB-10`), and `AFB-12` (Rust native kernels) have landed (see [ROADMAP.md](ROADMAP.md)); the active and upcoming tracks are **`v0.3.x` (`AFB-11`, `AFB-13`…`AFB-15`, M10 Pt 2)** → **`v0.4.0` (M11: `AFB-16`, `AFB-18`)** → **`v1.0+` (M12: `AFB-17`)**:

1. **`AFB-11` & `AFB-13` (`v0.3.0`) — Finish CAD Import GUI & Large-Scale 3D RWG H-Matrix / GPU Mixed Precision:** Complete `AFB-11` GUI import preview dialog + parity tests, wire `RwgHierarchicalOperator` + preconditioned GMRES into `HmatBackend` (`20k–60k+` edges), and add RTX 4090 FP32 LU + FP64 iterative refinement.
2. **`AFB-14` (`v0.3.x`) — Engineering Trust, 1-Click Mesh Convergence & Measured Hardware Benchmarks:** Ship `emfieldbench verify-mesh` / GUI **Verify Mesh** (`Δ|S11|`, `ΔZin`, `ΔGain`, `ΔAR`), explicit Validity Envelope trust warnings on every solve/report, and public IEEE/NASA measured VNA + anechoic chamber benchmark cards.
3. **`AFB-15` (`v0.3.x`) & M10 Part 2 — Native Dielectric MoM & 2-Port ABCD/Touchstone Matching:** Add PMCHWT homogeneous 3D dielectric RWG MoM and 2.5D multilayer planar substrate Green's functions inside the Rust/Metal/CUDA engine, alongside the external 2-port L/Pi/T/stub + `.s2p` ABCD matching synthesizer.
4. **`AFB-16` (`v0.4.0` / M11 Track J1) — External Volumetric 3D FEM & FDTD Adapters:** Integrate **Palace (FEM) + Gmsh** and **openEMS (FDTD)** as subprocess-only backends mapping directly into EMFieldBench's canonical `Solution`, `MultiPortResult`, `FieldDataset`, and PyVista 3D slice/isosurface viewer, with honest absence refusal and full provenance.
5. **`AFB-18` (`v0.4.0` / M11 Track J5) — Commercial PCB, Complex Dielectrics, Device Enclosures & Chip/Routing Ecosystem:** Add dedicated preset categories, EDA/CAD/chip integrations (KiCad `.kicad_pcb`, IPC-2581, ODB++, Gerber+Excellon, STEP/IGES, Touchstone `.sNp` SMD/IC blocks, IBIS/SPICE port coupling, dispersive material library), and interactive Multilayer PCB Stackup, 3D Enclosure/Dielectric Boolean, and RF Routing/Chip-Launch Editors.
6. **M11 Scale Companions:** Wire-to-surface attachment junctions (`rwg_surface` ↔ `galerkin_pws`), thin-wire MLFMA/FMM acceleration, and Windows MSI installer.
7. **`AFB-17` (`v1.0+` / M12 Track J4) — First-Party Native Volumetric 3D FDTD & FEM Engines:** Build first-party Apache-2.0 Rust + Apple Metal + NVIDIA CUDA **`fdtd_native`** and adaptive-mesh **`fem_native`** (with Hybrid FEM–BI coupling), continuously cross-validated against analytical oracles, measured hardware (`AFB-14`), and external Palace/openEMS runs (`AFB-16`).

The discipline is unchanged: every promoted capability ships with a validated reference problem, a repeatable experiment harness, and honest capability reporting.
