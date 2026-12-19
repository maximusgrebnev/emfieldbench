"""M1 structural-fidelity gate + size/timing envelope measurement.

Re-verifies the numbers in docs/M1_VALIDATION.md:

1. Structural fidelity (docs/M1_VALIDATION.md §2): the repo
   ``ReferenceDenseBackend`` must reproduce the frozen prototype
   ``m1_frozen_v3.py`` (vendored beside this script, byte-identical,
   sha256 683e0e543fe7cdc7f95a811569c39c601251b4588ad52b8f5b794a7a2b9f1482)
   on all three v2 benchmark cards to |Δ| <= 1e-8 ohm per component. The
   prototype is an INDEPENDENT oracle: it was frozen during the M1
   formulation research phase and never refactored against the repo code.

2. Convergence ladder + timing/memory envelope (docs/M1_VALIDATION.md §4-§5):
   dipole N = 41 -> 2561 with wall-clock and peak-traced memory. The N=2561
   probe uses a = 0.5 mm because a = 1 mm at N = 2561 violates the frozen
   Δ/a >= 8 guard (Δ/a = 4.17); at a = 0.5 mm, Δ/a = 8.33 (guard-compliant).

Vocabulary note: the prototype's ground vocabulary is "pec"; the repo
document vocabulary is "perfect" (docs/FILE_FORMATS.md). The mapping lives
HERE, in the validation layer — never in repo code (NUMERICAL_CONVENTIONS).

Run:  uv run python validation/fidelity_gate.py
Exit: 0 all gates pass; assertion failure otherwise.
"""
from __future__ import annotations

import importlib.util
import math
import sys
import time
import tracemalloc
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from antfieldbench.benchmarks.card import load_card  # noqa: E402
from antfieldbench.model.document import AntennaDocument  # noqa: E402
from antfieldbench.solver import get_backend  # noqa: E402
from antfieldbench.solver.protocol import SolveProblem, SolverOptions  # noqa: E402

# ---- load the frozen prototype as a module (byte-identical vendor copy)
PROTO = Path(__file__).resolve().parent / "m1_frozen_v3.py"
spec = importlib.util.spec_from_file_location("m1_frozen_v3", PROTO)
proto = importlib.util.module_from_spec(spec)
spec.loader.exec_module(proto)

FREQ = 14_050_000.0
proto._K = 2 * math.pi * FREQ / proto.C0
proto._OM = 2 * math.pi * FREQ

CARDS = REPO / "benchmarks" / "cards"
backend = get_backend("reference_dense")
CASES = {
    # card stem: (wires [(p1, p2, radius_m)], n_per_wire, feed(wire_idx, pulse),
    #            ground, junction)
    "bench-001-halfwave-dipole-v2": (
        [((0, 0, -5.334386), (0, 0, 5.334386), 1e-3)],
        1281, (0, "C0"), "free", True,
    ),
    # prototype vocabulary is "pec" (frozen_Z checks ground == "pec");
    # repo document vocabulary is "perfect" — map here, never in repo code.
    "bench-002-quarterwave-monopole-pec-v2": (
        [((0, 0, 0.0), (0, 0, 5.334386), 1e-3)],
        641, (0, "B0"), "pec", True,
    ),
    "bench-003-small-square-loop-v2": (
        [
            ((-0.266719, -0.266719, 0), (0.266719, -0.266719, 0), 1e-3),
            ((0.266719, -0.266719, 0), (0.266719, 0.266719, 0), 1e-3),
            ((0.266719, 0.266719, 0), (-0.266719, 0.266719, 0), 1e-3),
            ((-0.266719, 0.266719, 0), (-0.266719, -0.266719, 0), 1e-3),
        ],
        41, (0, "C0"), "free", True,
    ),
}

FIDELITY_GATE_OHM = 1e-8

worst = 0.0
print("=== structural fidelity: repo backend vs frozen prototype ===")
for stem, (wires, n, feed, ground, junction) in CASES.items():
    card = load_card(CARDS / f"{stem}.json")
    card.verify_model_hash()
    doc = card.document()
    problem = SolveProblem(document=doc, freq_hz=doc.meta.freq_hz)
    options = SolverOptions(backend="reference_dense", precision="fp64")
    t0 = time.perf_counter()
    sol = backend.solve(problem, options)
    t_repo = time.perf_counter() - t0
    repo_zin = sol.zin

    t0 = time.perf_counter()
    proto_zin, _I, _Z = proto.solve(wires, n, feed, ground=ground, junction=junction)
    t_proto = time.perf_counter() - t0

    d = abs(repo_zin - proto_zin)
    worst = max(worst, d)
    print(f"{stem}:")
    print(f"  repo    Zin = {repo_zin.real:+.12f} {repo_zin.imag:+.12f}j  ({t_repo:.3f} s)")
    print(f"  proto   Zin = {proto_zin.real:+.12f} {proto_zin.imag:+.12f}j  ({t_proto:.3f} s)")
    print(
        f"  |delta| = {d:.3e} ohm  -> "
        f"{'PASS' if d <= FIDELITY_GATE_OHM else 'FAIL'} (gate {FIDELITY_GATE_OHM:.0e})"
    )

print(f"\nworst |delta| = {worst:.3e} ohm")
assert worst <= FIDELITY_GATE_OHM, "structural fidelity gate FAILED"


# ---- timing / memory envelope: dipole ladder 41 -> 2561 (free space, C0)
# N=2561 at a=1 mm violates the frozen Δ/a >= 8 guard (Δ/a = 4.17) — the
# envelope probe uses a=0.5 mm (Δ/a = 8.33, guard-compliant) to measure the
# 4x memory/time scaling at the documented dense-solve ceiling.


def ladder_doc(n: int, radius_mm: float) -> AntennaDocument:
    return AntennaDocument.from_dict(
        {
            "schema": "antfieldbench/project@0.1",
            "meta": {"name": f"ladder-{n}", "unit_mode": "m", "freq_hz": FREQ},
            "ground": {"mode": "free"},
            "setup": {"zref_ohm": 50.0},
            "antennas": [
                {
                    "name": "dipole",
                    "wires": [
                        {
                            "id": 1,
                            "p1": {"x": 0.0, "y": 0.0, "z": -5.334386},
                            "p2": {"x": 0.0, "y": 0.0, "z": 5.334386},
                            "radius_mm": radius_mm,
                            "seg": n,
                        }
                    ],
                    "sources": [
                        {"wire": 1, "pulse": "C0", "voltage_v": 1.0, "phase_deg": 0.0}
                    ],
                    "loads": [],
                }
            ],
        }
    )


print("\n=== convergence ladder + timing (dipole, free space, C0) ===")
for n, rad in ((41, 1.0), (161, 1.0), (641, 1.0), (1281, 1.0), (2561, 0.5)):
    doc = ladder_doc(n, rad)
    problem = SolveProblem(document=doc, freq_hz=doc.meta.freq_hz)
    options = SolverOptions(backend="reference_dense", precision="fp64")
    tracemalloc.start()
    t0 = time.perf_counter()
    sol = backend.solve(problem, options)
    dt = time.perf_counter() - t0
    _cur, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    z_bytes = 16 * sol.diagnostics["n_segments"] ** 2
    print(
        f"  N={n:5d} a={rad}mm: Zin = {sol.zin.real:+10.5f} {sol.zin.imag:+10.5f}j"
        f"  solve {dt:7.3f} s  peak-traced {peak / 2**20:8.1f} MiB"
        f"  Z dense {z_bytes / 2**20:7.1f} MiB"
    )
print("\nALL FIDELITY + ENVELOPE MEASUREMENTS DONE")
