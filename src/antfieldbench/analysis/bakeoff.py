"""M7 solver bake-off harness (PLAN.md §7: reproducible benchmark dashboard).

Runs the FULL strategy portfolio over one deck x frequency set, with the
timing discipline that the raw M5 bench lacked (register #37: a wall-time
number is only meaningful inside a canonical, reproducible harness that
records its own environment): one warmup, then ``repeat`` timed solves;
per-entry min/median wall; refusal vs error classified BY TYPE and never
swallowed; cross-backend parity computed against reference_dense with
the AFB formulation gate (external NEC-2 is compared but NOT parity-
gated — convention drift is documented, docs/NEC_ADAPTER.md §3); an env
block (platform, versions, dense cap) so every artifact says what
hardware measured it.

The output is a JSON artifact (schema ``antfieldbench/bakeoff@0.1``,
sort_keys — diff-friendly); the committed dashboards under
benchmarks/bakeoffs/ regenerate with one CLI command
(``antfieldbench bakeoff ... --out ...``). Wall times are NEVER pinned
by tests (machine-dependent); tests pin the STRUCTURE: statuses,
refusal classes, parity bands, env keys.
"""
from __future__ import annotations

import json
import platform
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np

from .. import __version__
from ..model.document import AntennaDocument
from ..model.errors import ModelGuardError
from ..model.hashing import document_model_hash
from ..solver.protocol import SolveProblem, SolverOptions

__all__ = ["DEFAULT_SPECS", "SCHEMA", "run_bakeoff", "save_bakeoff"]

SCHEMA = "antfieldbench/bakeoff@0.1"

#: (backend, precision) specs — the whole Strategy portfolio, PLAN §4
DEFAULT_SPECS: list[tuple[str, str]] = [
    ("reference_dense", "fp64"),
    ("mixed_dense", "fp32"),
    ("matrix_free", "fp64"),
    ("hmat", "fp64"),
    ("gpu_dense", "fp64"),
    ("nec2c", "fp64"),
]


def _env_block() -> dict[str, Any]:
    from ..solver.reference_dense.backend import DENSE_MEMORY_CAP_BYTES

    return {
        "antfieldbench_version": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.node(),
        "processor": platform.processor(),
        "cpus": (platform.processor() or "")[:60],
        "numpy": np.__version__,
        "scipy": __import__("scipy").__version__,
        "dense_memory_cap_bytes": DENSE_MEMORY_CAP_BYTES,
        "timing_policy": "1 warmup + N timed; min/median reported; "
                         "macOS desktop: no clock-state control (PLAN §12.2)",
    }


def _classify(exc: Exception) -> tuple[str, str]:
    if isinstance(exc, NotImplementedError):
        return "refused_not_implemented", str(exc)
    if isinstance(exc, ModelGuardError):
        return "refused_model", str(exc)
    return "error", f"{type(exc).__name__}: {exc}"


def _iterations_from(diag: dict) -> dict[str, int]:
    extra = diag.get("solver_extra")
    out: dict[str, int] = {}
    if isinstance(extra, dict):
        per = extra.get("per_rhs")
        if isinstance(per, list) and per and isinstance(per[0], dict):
            for k, v in per[0].items():
                if isinstance(v, int):
                    out[k] = v
        for k, v in extra.items():
            if isinstance(v, int) and k not in ("per_rhs",):
                out[k] = v
        it = extra.get("iterations")
        if isinstance(it, int):
            out["iterations"] = it
    return out


def run_bakeoff(
    doc: AntennaDocument,
    freqs: list[float],
    *,
    specs: list[tuple[str, str]] | None = None,
    repeat: int = 3,
) -> dict[str, Any]:
    """Full-portfolio bake-off over ``freqs``. Never raises for a backend
    refusal — refusals are DATA (status + message), only harness bugs
    raise."""
    from ..solver import get_backend

    specs = list(specs or DEFAULT_SPECS)
    results: list[dict[str, Any]] = []
    zin_ref: dict[float, complex] = {}

    for backend, precision in specs:
        for freq in freqs:
            entry: dict[str, Any] = {
                "backend": backend,
                "precision": precision,
                "freq_hz": freq,
            }
            try:
                options = SolverOptions(backend=backend, precision=precision)
                problem = SolveProblem(document=doc, freq_hz=freq)
                get_backend(backend).solve(problem, options)  # warmup
                walls = []
                sol = None
                for _ in range(max(1, int(repeat))):
                    t0 = time.perf_counter()
                    sol = get_backend(backend).solve(problem, options)
                    walls.append(time.perf_counter() - t0)
                assert sol is not None
                entry["status"] = "ok"
                entry["wall_ms_min"] = min(walls) * 1e3
                entry["wall_ms_median"] = statistics.median(walls) * 1e3
                entry["zin_ohm"] = {"re": sol.zin.real, "im": sol.zin.imag}
                entry["formulation"] = sol.provenance.formulation
                entry["precision_label"] = sol.provenance.precision
                iters = _iterations_from(sol.diagnostics)
                if iters:
                    entry["iterations"] = iters
                if sol.provenance.formulation.startswith("EXTERNAL"):
                    entry["comparison_note"] = (
                        "external engine: compared, NOT parity-gated "
                        "(convention drift documented, docs/NEC_ADAPTER.md §3)"
                    )
                if backend == "reference_dense":
                    zin_ref[freq] = sol.zin
                elif sol.provenance.formulation == "AFB-EFIE-PULSE-1.0" \
                        and freq in zin_ref:
                    ref = zin_ref[freq]
                    entry["rel_zin_vs_reference"] = (
                        abs(sol.zin - ref) / abs(ref)
                    )
            except Exception as exc:  # noqa: BLE001 — classified below
                status, msg = _classify(exc)
                entry["status"] = status
                entry["message"] = msg[:400]
            results.append(entry)

    return {
        "schema": SCHEMA,
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "env": _env_block(),
        "deck": {
            "name": doc.meta.name,
            "model_hash": f"sha256:{document_model_hash(doc)}",
        },
        "freqs_hz": list(freqs),
        "specs": [{"backend": b, "precision": p} for b, p in specs],
        "results": results,
    }


def save_bakeoff(report: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, sort_keys=True, indent=1) + "\n", encoding="utf-8"
    )
