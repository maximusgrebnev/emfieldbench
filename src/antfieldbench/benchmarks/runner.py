"""Benchmark runner: card -> reference-dense solve -> envelope gate (M1/M2a).

Semantics (benchmarks/README.md, docs/NUMERICAL_CONVENTIONS.md §10):

- every card is integrity-verified (``size.model_hash``) before solving;
- the solve runs through the canonical solver contract
  (:class:`~antfieldbench.solver.protocol.SolveProblem` ->
  ``reference_dense`` backend), so a passing card also proves the contract
  path end-to-end (provenance, model hash, residual verification);
- each expected component is gated by the envelope
  ``|delta| <= max(abs, rel * |expected|)`` — observable-specific
  tolerances, never one global threshold (PLAN.md §5.2);
- M2a far-field observables (``max_gain_dbi``, ``power_balance_rel``) are
  computed **only when a card declares them** (the 400×720 radiation
  integral is seconds-scale at benchmark sizes — never pay it by default);
  the field engine re-discretizes the card problem deterministically and
  consumes the solved currents through ``fields.farfield``;
- failures are reported, never rounded into passes: malformed cards and
  gate failures are input/model errors; unimplemented-feature refusals
  propagate as milestone-named ``NotImplementedError``.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..model.errors import ModelGuardError
from ..solver import get_backend
from ..solver.protocol import Solution, SolveProblem, SolverOptions
from .card import _SCALAR_OBSERVABLES, Card, load_card

#: CLI/CI exit-code policy for a bench run (documented in CLI_REFERENCE.md):
#: 0 all cards ran and passed; 2 any malformed card / hash mismatch / gate
#: failure; 3 any card refused as not-implemented (and nothing failed).
RC_PASS = 0
RC_FAIL = 2
RC_REFUSED = 3


@dataclass
class ComponentResult:
    """One gated observable component."""

    observable: str
    component: str  # "re" | "im"
    expected: float
    actual: float
    abs_tol: float
    rel_tol: float

    @property
    def delta(self) -> float:
        return abs(self.actual - self.expected)

    @property
    def envelope(self) -> float:
        return max(self.abs_tol, self.rel_tol * abs(self.expected))

    @property
    def passed(self) -> bool:
        return self.delta <= self.envelope

    def to_dict(self) -> dict[str, Any]:
        return {
            "observable": self.observable,
            "component": self.component,
            "expected": self.expected,
            "actual": self.actual,
            "delta": self.delta,
            "envelope": self.envelope,
            "passed": self.passed,
        }


@dataclass
class CardResult:
    """Outcome of running one card."""

    card_id: str
    status: str  # "passed" | "failed" | "refused" | "error"
    message: str = ""
    solution: Solution | None = None
    components: list[ComponentResult] = field(default_factory=list)
    elapsed_s: float = 0.0

    @property
    def passed(self) -> bool:
        return self.status == "passed"

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "card_id": self.card_id,
            "status": self.status,
            "elapsed_s": round(self.elapsed_s, 3),
        }
        if self.message:
            out["message"] = self.message
        if self.solution is not None:
            out["zin_ohm"] = {
                "re": self.solution.zin.real,
                "im": self.solution.zin.imag,
            }
            out["model_hash"] = (
                self.solution.provenance.model_hash
                if self.solution.provenance
                else None
            )
            out["formulation"] = (
                self.solution.provenance.formulation
                if self.solution.provenance
                else None
            )
            out["diagnostics"] = {
                k: v
                for k, v in self.solution.diagnostics.items()
                if k in ("n_segments", "n_wires", "junction_rows", "z_symmetry_rel",
                         "solve_residual_rel", "warnings")
            }
        if self.components:
            out["components"] = [c.to_dict() for c in self.components]
        return out


def _farfield_extras(doc, solution: Solution) -> dict[str, Any]:
    """Far-field summary extras for cards declaring M2 observables (M2a).

    Re-discretizes the card problem (same deterministic path as the
    backend) and runs the frozen field engine on the solved currents;
    the feed segment comes from the solver's resolved-feed diagnostics.
    """
    from ..discretization.segment import discretize_document
    from ..fields.farfield import compute_far_field

    model = discretize_document(doc, float(doc.meta.freq_hz))
    feed_segments = solution.diagnostics.get("feed_segments")
    if not feed_segments:
        raise ModelGuardError(
            "solver diagnostics carry no feed_segments — far-field card "
            "observables need a resolved feed (internal error, refusing)"
        )
    ff = compute_far_field(
        model,
        solution.currents,
        solution.provenance,
        zin=solution.zin,
        feed_segment=int(feed_segments[0]),
    )
    return dict(ff.extras)


def _actual_components(
    zin: complex, observables: list, extras: dict[str, Any] | None = None
) -> list[ComponentResult]:
    results: list[ComponentResult] = []
    for obs in observables:
        if obs.observable in _SCALAR_OBSERVABLES:
            # M2a far-field scalars: a missing summary quantity (null
            # pattern) gates as NaN — never silently passes.
            source = extras if extras is not None else {}
            actual_map = {"value": source.get(obs.observable)}
        else:
            actual_map = {"re": zin.real, "im": zin.imag}
        for component, (expected, abs_tol, rel_tol) in obs.components().items():
            value = actual_map[component]
            results.append(
                ComponentResult(
                    observable=obs.observable,
                    component=component,
                    expected=expected,
                    actual=float("nan") if value is None else float(value),
                    abs_tol=abs_tol,
                    rel_tol=rel_tol,
                )
            )
    return results


def run_card(card: Card, backend_name: str = "reference_dense") -> CardResult:
    """Load-check (already done), solve, and gate one card."""
    t0 = time.perf_counter()
    card.verify_model_hash()
    doc = card.document()
    problem = SolveProblem(
        document=doc,
        freq_hz=float(doc.meta.freq_hz),
        outputs=("zin", "currents"),
    )
    options = SolverOptions(backend=backend_name, precision="fp64")
    solution = get_backend(backend_name).solve(problem, options)

    needs_far_field = any(o.observable in _SCALAR_OBSERVABLES for o in card.observables)
    extras = _farfield_extras(doc, solution) if needs_far_field else None
    components = _actual_components(solution.zin, card.observables, extras)
    passed = all(c.passed for c in components)
    draft_note = ""
    if card.draft_hash:
        draft_note = " (draft card: size.model_hash null — integrity not verified)"
    message = "" if passed else "gate failure:" + " ".join(
        f"{c.observable}[{c.component}] {c.actual:+.9g} vs {c.expected:+.9g} "
        f"(delta {c.delta:.3e} > envelope {c.envelope:.3e})"
        for c in components
        if not c.passed
    )
    return CardResult(
        card_id=card.id,
        status="passed" if passed else "failed",
        message=(message + draft_note).strip(),
        solution=solution,
        components=components,
        elapsed_s=time.perf_counter() - t0,
    )


def run_cards(
    paths: list[Path] | None = None,
    directory: str | Path | None = None,
    backend_name: str = "reference_dense",
) -> list[CardResult]:
    """Run a list of card paths and/or every card in a directory.

    Per-card outcomes are collected, never raised: a malformed card becomes
    an ``error`` CardResult, a milestone refusal a ``refused`` one, so one
    bad card cannot hide the results of the others. Exit-code policy:
    :data:`RC_FAIL` (2) dominates :data:`RC_REFUSED` (3), which dominates
    :data:`RC_PASS` (0).
    """
    from .card import discover_cards

    if paths is None and directory is None:
        raise ModelGuardError("run_cards needs either card paths or a directory")
    resolved: list[Path] = list(paths or [])
    if directory is not None:
        resolved.extend(discover_cards(directory))

    results: list[CardResult] = []
    seen: set[Path] = set()
    for path in resolved:
        canon = path.resolve()
        if canon in seen:
            continue
        seen.add(canon)
        t0 = time.perf_counter()
        try:
            card = load_card(path)
            results.append(run_card(card, backend_name=backend_name))
        except ModelGuardError as exc:
            results.append(
                CardResult(
                    card_id=path.stem,
                    status="error",
                    message=str(exc),
                    elapsed_s=time.perf_counter() - t0,
                )
            )
        except NotImplementedError as exc:
            results.append(
                CardResult(
                    card_id=path.stem,
                    status="refused",
                    message=str(exc),
                    elapsed_s=time.perf_counter() - t0,
                )
            )
    return results


def exit_code_for(results: list[CardResult]) -> int:
    """CLI/CI exit code for a bench run (policy documented above)."""
    if not results:
        return RC_FAIL  # nothing ran == input problem
    if any(r.status in ("failed", "error") for r in results):
        return RC_FAIL
    if any(r.status == "refused" for r in results):
        return RC_REFUSED
    return RC_PASS


def format_report(results: list[CardResult]) -> str:
    """Human-readable bench report (stdout)."""
    lines: list[str] = []
    for r in results:
        mark = {"passed": "PASS", "failed": "FAIL", "refused": "REFUSED", "error": "ERROR"}[
            r.status
        ]
        lines.append(f"[{mark:>7}] {r.card_id}  ({r.elapsed_s:.2f} s)")
        if r.solution is not None:
            res_val = r.solution.diagnostics.get("solve_residual_rel")
            res_s = f"{res_val:.2e}" if isinstance(res_val, (int, float)) else "n/a"
            lines.append(
                f"          Zin = {r.solution.zin.real:+.9f} {r.solution.zin.imag:+.9f}j ohm"
                f"   N = {r.solution.diagnostics.get('n_segments')}"
                f"   residual = {res_s}"
            )
        for c in r.components:
            flag = "ok " if c.passed else "BAD"
            cmp_op = "<=" if c.passed else ">"
            lines.append(
                f"          [{flag}] {c.observable}[{c.component}]: "
                f"{c.actual:+.9f} vs {c.expected:+.9f}  "
                f"(delta {c.delta:.3e} {cmp_op} {c.envelope:.3e})"
            )
        if r.message:
            lines.append(f"          {r.message}")
    n_pass = sum(1 for r in results if r.passed)
    lines.append(f"--- {n_pass}/{len(results)} cards passed ---")
    return "\n".join(lines)


__all__ = [
    "RC_FAIL",
    "RC_PASS",
    "RC_REFUSED",
    "CardResult",
    "ComponentResult",
    "exit_code_for",
    "format_report",
    "run_card",
    "run_cards",
]
