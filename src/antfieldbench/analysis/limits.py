"""AFB-02 — Pass/Fail specification limit masks (``setup.limits``).

Headless evaluator (stdlib + numpy only — no PySide6/pyvista/vtk):
Keysight-ADS-style limit lines on SWR / gain / F/B (plus R, X) sweep
points. Semantics frozen in ``docs/plans/v0.2.0/specs/AFB-02_Limit_Masks.md`` §3:

- Band filter is inclusive: a sample is checked iff
  ``(f_min_hz is None or f >= f_min_hz)`` and ``(f_max_hz is None or f <= f_max_hz)``.
  A rule whose band contains **no samples** raises ``ValueError`` — an empty
  evaluation must never silently PASS.
- Signed margin in the metric's own units: ``op == "<="`` →
  ``margin = threshold - value``; ``op == ">="`` → ``margin = value - threshold``.
  Positive = passing; ``margin == 0.0`` (boundary) passes.
- Missing metric value (``gain_dbi is None`` / ``fb_db is None``, e.g. no
  far-field run) → the rule is **not evaluable**: ``passed=False``,
  ``worst_margin = nan`` (serialized as ``null``), ``fail_intervals=[]``.
  ``None`` is never treated as a pass.
- ``fail_intervals``: maximal contiguous runs of failing samples, reported as
  ``(first_failing_freq, last_failing_freq)`` — no interpolated crossings.
- ``parse_limits`` validation raises :class:`ProjectFileError` at load time,
  so a bad mask can never reach the solver.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ..model.document import ProjectFileError, _no_unknown_keys

#: metrics a limit rule may constrain
LIMIT_METRICS = ("swr", "gain_dbi", "fb_db", "r_ohm", "x_ohm")

#: comparison operators a limit rule may use
LIMIT_OPS = ("<=", ">=")

_RULE_KEYS = ("id", "metric", "op", "threshold", "f_min_hz", "f_max_hz")


# ---------------------------------------------------------------------------
# validation helpers (local copies — analysis stays decoupled from the GUI)
# ---------------------------------------------------------------------------

def _finite_float(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ProjectFileError(f"{name}: expected a number, got {value!r}")
    v = float(value)
    if not math.isfinite(v):
        raise ProjectFileError(f"{name}: non-finite value {value!r}")
    return v


def _positive_float(name: str, value: Any) -> float:
    v = _finite_float(name, value)
    if v <= 0.0:
        raise ProjectFileError(f"{name}: expected > 0, got {v}")
    return v


# ---------------------------------------------------------------------------
# dataclasses
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LimitRule:
    """One pass/fail limit line: ``metric op threshold`` over an optional band."""

    id: str
    metric: str
    op: str
    threshold: float
    f_min_hz: float | None = None
    f_max_hz: float | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "metric": self.metric,
            "op": self.op,
            "threshold": float(self.threshold),
        }
        if self.f_min_hz is not None:
            out["f_min_hz"] = float(self.f_min_hz)
        if self.f_max_hz is not None:
            out["f_max_hz"] = float(self.f_max_hz)
        return out


@dataclass
class RuleResult:
    """Per-rule evaluation breakdown (margins in the metric's own units)."""

    rule_id: str
    metric: str
    op: str
    threshold: float
    passed: bool
    worst_margin: float
    worst_freq_hz: float | None
    fail_intervals: list[tuple[float, float]]
    evaluable: bool = True
    checked_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "metric": self.metric,
            "op": self.op,
            "threshold": float(self.threshold),
            "passed": bool(self.passed),
            # NaN serializes as null so json.dumps(allow_nan=False) never fails
            "worst_margin": (
                None if math.isnan(self.worst_margin) else float(self.worst_margin)
            ),
            "worst_freq_hz": (
                None if self.worst_freq_hz is None else float(self.worst_freq_hz)
            ),
            "fail_intervals": [[float(f0), float(f1)] for f0, f1 in self.fail_intervals],
            "evaluable": bool(self.evaluable),
            "checked_count": int(self.checked_count),
        }


_METRIC_UNITS = {
    "swr": "SWR",
    "gain_dbi": "dBi",
    "fb_db": "dB",
    "r_ohm": "Ω",
    "x_ohm": "Ω",
}


@dataclass
class LimitReport:
    """Aggregate pass/fail report over all rules (JSON-stable, CLI/MCP)."""

    passed: bool
    rules: list[RuleResult]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": bool(self.passed),
            "rules": [r.to_dict() for r in self.rules],
            "n_rules": len(self.rules),
            "n_failed": sum(1 for r in self.rules if not r.passed),
        }

    def summary_text(self) -> str:
        if not self.rules:
            return "No limits configured"
        if self.passed:
            worst = min(self.rules, key=lambda r: r.worst_margin)
            unit = _METRIC_UNITS.get(worst.metric, worst.metric)
            return f"PASS (worst margin {worst.worst_margin:+.2f} {unit})"
        n_failed = sum(1 for r in self.rules if not r.passed)
        word = "rule" if n_failed == 1 else "rules"
        return f"FAIL: {n_failed} {word} violated"


# ---------------------------------------------------------------------------
# parsing / validation
# ---------------------------------------------------------------------------

def parse_limits(raw: list[dict] | None) -> list[LimitRule]:
    """Validate raw ``setup.limits`` entries into :class:`LimitRule` objects.

    Raises :class:`ProjectFileError` on any violation (unknown keys, empty or
    duplicate ``id``, unknown metric/op, non-finite threshold, malformed band).
    """
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ProjectFileError(f"limits: expected a list, got {type(raw).__name__}")
    rules: list[LimitRule] = []
    seen_ids: set[str] = set()
    for i, item in enumerate(raw):
        name = f"limits[{i}]"
        if not isinstance(item, dict):
            raise ProjectFileError(f"{name}: expected an object, got {type(item).__name__}")
        _no_unknown_keys(name, item, _RULE_KEYS)
        rule_id = item.get("id")
        if not isinstance(rule_id, str) or not rule_id.strip():
            raise ProjectFileError(f"{name}.id: must be a non-empty string")
        rule_id = rule_id.strip()
        if rule_id in seen_ids:
            raise ProjectFileError(f"{name}.id: duplicate rule id {rule_id!r}")
        seen_ids.add(rule_id)
        metric = item.get("metric")
        if not isinstance(metric, str) or metric not in LIMIT_METRICS:
            raise ProjectFileError(f"{name}.metric: {metric!r} not in {LIMIT_METRICS}")
        op = item.get("op")
        if not isinstance(op, str) or op not in LIMIT_OPS:
            raise ProjectFileError(f"{name}.op: {op!r} not in {LIMIT_OPS}")
        threshold = _finite_float(f"{name}.threshold", item.get("threshold"))
        f_min = item.get("f_min_hz")
        f_max = item.get("f_max_hz")
        f_min_hz = None if f_min is None else _positive_float(f"{name}.f_min_hz", f_min)
        f_max_hz = None if f_max is None else _positive_float(f"{name}.f_max_hz", f_max)
        if f_min_hz is not None and f_max_hz is not None and f_min_hz > f_max_hz:
            raise ProjectFileError(
                f"{name}: f_min_hz ({f_min_hz}) must be <= f_max_hz ({f_max_hz})"
            )
        rules.append(
            LimitRule(
                id=rule_id,
                metric=metric,
                op=op,
                threshold=threshold,
                f_min_hz=f_min_hz,
                f_max_hz=f_max_hz,
            )
        )
    return rules


# ---------------------------------------------------------------------------
# point extraction
# ---------------------------------------------------------------------------

def extract_point_dict(pt: Any) -> dict[str, Any]:
    """Normalize a sweep point (dict or ``SweepPoint``-like) to a flat dict.

    Returns keys ``freq_hz``, ``swr``, ``gain_dbi``, ``fb_db``, ``r_ohm``,
    ``x_ohm`` (values may be ``None`` when the quantity was not computed).
    Accepts ``gain_dbi``/``max_gain_dbi`` and direct ``r_ohm``/``x_ohm`` or a
    complex ``zin_ohm`` (or ``{"r_ohm", "x_ohm"}`` sub-dict).
    """
    if isinstance(pt, dict):
        freq_hz = pt.get("freq_hz")
        swr = pt.get("swr")
        gain = pt.get("gain_dbi")
        if gain is None:
            gain = pt.get("max_gain_dbi")
        fb_db = pt.get("fb_db")
        r_ohm = pt.get("r_ohm")
        x_ohm = pt.get("x_ohm")
        if r_ohm is None or x_ohm is None:
            zin = pt.get("zin_ohm")
            if isinstance(zin, dict):
                if r_ohm is None:
                    r_ohm = zin.get("r_ohm")
                if x_ohm is None:
                    x_ohm = zin.get("x_ohm")
            elif zin is not None:
                z = complex(zin)
                if r_ohm is None:
                    r_ohm = z.real
                if x_ohm is None:
                    x_ohm = z.imag
        return {
            "freq_hz": freq_hz,
            "swr": swr,
            "gain_dbi": gain,
            "fb_db": fb_db,
            "r_ohm": r_ohm,
            "x_ohm": x_ohm,
        }

    # SweepPoint-like object (analysis/sweep.py) — duck-typed attributes
    freq_hz = getattr(pt, "freq_hz", None)
    swr = getattr(pt, "swr", None)
    gain = getattr(pt, "max_gain_dbi", None)
    fb_db = getattr(pt, "fb_db", None)
    r_ohm: float | None = None
    x_ohm: float | None = None
    zin = getattr(pt, "zin_ohm", None)
    if zin is not None:
        z = complex(zin)
        r_ohm = z.real
        x_ohm = z.imag
    return {
        "freq_hz": freq_hz,
        "swr": swr,
        "gain_dbi": gain,
        "fb_db": fb_db,
        "r_ohm": r_ohm,
        "x_ohm": x_ohm,
    }


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------

def _metric_value(point: dict[str, Any], metric: str) -> float | None:
    value = point.get(metric)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _evaluate_rule(rule: LimitRule, points: Sequence[dict[str, Any]]) -> RuleResult:
    in_band = [
        p
        for p in points
        if (rule.f_min_hz is None or p["freq_hz"] >= rule.f_min_hz)
        and (rule.f_max_hz is None or p["freq_hz"] <= rule.f_max_hz)
    ]
    if not in_band:
        raise ValueError(f"limit rule '{rule.id}' band contains no samples")

    values = [_metric_value(p, rule.metric) for p in in_band]
    if any(v is None or not math.isfinite(v) for v in values):
        # missing/non-finite metric (e.g. gain_dbi=None, no far-field run):
        # never treat as a pass — flag the rule as not evaluable
        return RuleResult(
            rule_id=rule.id,
            metric=rule.metric,
            op=rule.op,
            threshold=rule.threshold,
            passed=False,
            worst_margin=float("nan"),
            worst_freq_hz=None,
            fail_intervals=[],
            evaluable=False,
            checked_count=len(in_band),
        )

    margins: list[float] = []
    for v in values:
        assert v is not None  # guarded above
        if rule.op == "<=":
            margins.append(rule.threshold - v)
        else:
            margins.append(v - rule.threshold)

    worst_margin = min(margins)
    worst_idx = margins.index(worst_margin)
    worst_freq_hz = float(in_band[worst_idx]["freq_hz"])

    fail_intervals: list[tuple[float, float]] = []
    run_start: int | None = None
    for i, m in enumerate(margins):
        if m < 0.0:
            if run_start is None:
                run_start = i
        elif run_start is not None:
            fail_intervals.append(
                (float(in_band[run_start]["freq_hz"]), float(in_band[i - 1]["freq_hz"]))
            )
            run_start = None
    if run_start is not None:
        fail_intervals.append(
            (float(in_band[run_start]["freq_hz"]), float(in_band[-1]["freq_hz"]))
        )

    return RuleResult(
        rule_id=rule.id,
        metric=rule.metric,
        op=rule.op,
        threshold=rule.threshold,
        passed=worst_margin >= 0.0,
        worst_margin=worst_margin,
        worst_freq_hz=worst_freq_hz,
        fail_intervals=fail_intervals,
        evaluable=True,
        checked_count=len(in_band),
    )


def evaluate_limits(
    rules: Sequence[LimitRule | dict], points: Sequence[Any]
) -> LimitReport:
    """Evaluate limit rules against sweep points (dicts or ``SweepPoint``-like).

    Empty ``rules`` → ``LimitReport(passed=True, rules=[])``. A rule whose
    band contains no samples raises ``ValueError`` (never a silent pass).
    """
    normalized: list[LimitRule] = []
    seen_ids: set[str] = set()
    for r in rules:
        rule_obj = parse_limits([r])[0] if isinstance(r, dict) else r
        if rule_obj.id in seen_ids:
            raise ProjectFileError(f"limits: duplicate rule id {rule_obj.id!r}")
        seen_ids.add(rule_obj.id)
        normalized.append(rule_obj)
    if not normalized:
        return LimitReport(passed=True, rules=[])

    # stable sort by frequency ascending (fail-interval contiguity depends on it)
    pts = [extract_point_dict(p) for p in points]
    pts.sort(key=lambda p: p["freq_hz"])

    results = [_evaluate_rule(rule, pts) for rule in normalized]
    passed = all(r.passed and r.evaluable for r in results)
    return LimitReport(passed=passed, rules=results)


__all__ = [
    "LIMIT_METRICS",
    "LIMIT_OPS",
    "LimitReport",
    "LimitRule",
    "RuleResult",
    "evaluate_limits",
    "extract_point_dict",
    "parse_limits",
]
