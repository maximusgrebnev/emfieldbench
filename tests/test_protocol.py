"""Solver contract tests (PLAN.md §3.2): validation, provenance, protocol."""
from __future__ import annotations

import numpy as np
import pytest

from antfieldbench.io.project import new_default_project
from antfieldbench.solver.protocol import (
    KNOWN_OUTPUTS,
    Provenance,
    Solution,
    SolveProblem,
    SolverBackend,
    SolverOptions,
)


def test_problem_defaults_and_validation():
    doc = new_default_project()
    problem = SolveProblem(doc, freq_hz=14.05e6)
    assert problem.outputs == ("zin", "currents")
    assert set(KNOWN_OUTPUTS) >= set(problem.outputs)

    with pytest.raises(ValueError):
        SolveProblem(doc, freq_hz=0.0)
    with pytest.raises(ValueError):
        SolveProblem(doc, freq_hz=float("nan"))
    with pytest.raises(ValueError):
        SolveProblem(doc, freq_hz=1e6, outputs=("zin", "bogus"))
    with pytest.raises(ValueError):
        SolveProblem(doc, freq_hz=1e6, outputs=())


def test_solution_and_provenance():
    solution = Solution(currents=np.zeros(4, dtype=complex), zin=73.0 + 42.5j)
    assert solution.diagnostics == {}
    assert solution.provenance is None
    solution.provenance = Provenance(
        solver="reference_dense",
        precision="fp64",
        backend="cpu",
        model_hash="sha256:0" * 64,
        antfieldbench_version="0.1.0",
    )
    assert solution.provenance.precision == "fp64"
    assert solution.zin == pytest.approx(73.0 + 42.5j)


def test_options_defaults():
    options = SolverOptions()
    assert options.backend == "reference_dense"
    assert options.precision == "fp64"
    assert options.max_iterations is None


def test_backend_protocol_is_structural():
    class DummyBackend:
        name = "dummy"

        def solve(self, problem, options):  # noqa: ARG002
            return Solution(currents=np.ones(1, dtype=complex), zin=1.0 + 0.0j)

    assert isinstance(DummyBackend(), SolverBackend)

    class NotABackend:
        pass

    assert not isinstance(NotABackend(), SolverBackend)
