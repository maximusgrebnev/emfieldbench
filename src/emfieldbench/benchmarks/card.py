"""Benchmark-card loading, validation, and IR bridging (M1).

Card schema: ``emfieldbench/benchmark-card@0.1`` (benchmarks/README.md
lifecycle rules — cards are immutable once used; revisions create new card
versions, never edits). This module is the runner-facing half of the card
contract (docs/NUMERICAL_CONVENTIONS.md §10):

- strict structural validation mirroring tests/test_benchmark_cards.py
  (required keys, finite expected values, positive tolerances, citations);
- ``size.model_hash`` integrity verification: sha256 over the canonical JSON
  of the card's ``problem`` block (``sha256:<hex>`` form). A card whose hash
  is ``null`` is *draft* status — verification is skipped with a warning;
- ``formulation`` gate: only cards whose formulation is ``FROZEN`` and whose
  id matches the backend's formulation (AFB-EFIE-PULSE-1.0) are runnable at
  M1;
- IR bridging: the card ``problem`` block maps onto the project schema
  (``freq_hz``/``unit_mode`` -> meta, ``ground``/``antennas`` verbatim);
  ``problem.segmentation`` stays runner-facing metadata — per-wire ``seg``
  inside the wire entries is what the solver consumes.

Observables: M1 — ``zin_ohm`` (Re+Im), ``zin_ohm_re``, ``zin_ohm_im``;
M2a — scalar ``max_gain_dbi`` and ``power_balance_rel`` (far-field
quantities; the runner computes them only when a card declares them).
Envelope semantics: per component ``|delta| <= max(abs, rel * |expected|)``.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..formulation.efie import FORMULATION_ID
from ..model.document import SCHEMA_ID, AntennaDocument, ProjectFileError
from ..model.errors import ModelGuardError
from ..model.hashing import hash_json

CARD_SCHEMA = "emfieldbench/benchmark-card@0.1"
LEGACY_CARD_SCHEMA = "antfieldbench/benchmark-card@0.1"
REQUIRED_KEYS = (
    "card_schema",
    "id",
    "title",
    "milestone",
    "created",
    "formulation",
    "problem",
    "expected",
    "provenance",
    "size",
    "tags",
)
MILESTONES = {f"M{i}" for i in range(10)}
#: observables the runner can evaluate (M1 impedance set + M2a far-field scalars)
KNOWN_OBSERVABLES = (
    "zin_ohm",
    "zin_ohm_re",
    "zin_ohm_im",
    "max_gain_dbi",
    "power_balance_rel",
)
#: observables requiring each component of the expected value
#: (scalar observables carry their value in ``value_re``; no imaginary part)
_NEEDS_RE = frozenset(("zin_ohm", "zin_ohm_re", "max_gain_dbi", "power_balance_rel"))
_NEEDS_IM = frozenset(("zin_ohm", "zin_ohm_im"))
#: scalar observables — components() maps them to a single "value" component
_SCALAR_OBSERVABLES = frozenset(("max_gain_dbi", "power_balance_rel"))


@dataclass
class Observable:
    """One expected observable with its tolerance envelope."""

    observable: str
    value_re: float
    value_im: float | None
    abs_tol: float
    rel_tol: float
    reference: str

    def components(self) -> dict[str, tuple[float, float, float]]:
        """Map component name -> (expected, abs_tol, rel_tol) for evaluation.

        Scalar observables (M2a far-field set) map to a single ``value``
        component; impedance observables map to ``re``/``im`` as declared.
        """
        out: dict[str, tuple[float, float, float]] = {}
        if self.observable in _SCALAR_OBSERVABLES:
            out["value"] = (self.value_re, self.abs_tol, self.rel_tol)
            return out
        if self.observable in _NEEDS_RE:
            out["re"] = (self.value_re, self.abs_tol, self.rel_tol)
        if self.observable in _NEEDS_IM:
            assert self.value_im is not None  # enforced at load
            out["im"] = (self.value_im, self.abs_tol, self.rel_tol)
        return out


@dataclass
class Card:
    """A loaded, validated benchmark card."""

    path: Path
    data: dict[str, Any]
    observables: list[Observable] = field(default_factory=list)
    draft_hash: bool = False  # size.model_hash was null (draft status)

    @property
    def id(self) -> str:
        return str(self.data["id"])

    @property
    def milestone(self) -> str:
        return str(self.data["milestone"])

    def document(self) -> AntennaDocument:
        """Build the project-IR document from the card's problem block."""
        problem = self.data["problem"]
        project = {
            "schema": SCHEMA_ID,
            "meta": {
                "name": self.id,
                "unit_mode": problem["unit_mode"],
                "freq_hz": problem["freq_hz"],
            },
            "ground": problem["ground"],
            # Optional problem.setup passthrough (M2d-B: cards pin
            # ground_impedance_mode "sommerfeld"). The strict project
            # schema rejects unknown/invalid setup keys, so only
            # schema-valid entries can reach the document.
            "setup": {"zref_ohm": 50.0, **problem.get("setup", {})},
            "antennas": problem["antennas"],
        }
        try:
            doc = AntennaDocument.from_dict(project)
        except ProjectFileError as exc:
            raise ModelGuardError(f"card {self.id}: problem block fails schema: {exc}") from exc
        errors, _warnings = doc.audit()
        if errors:
            raise ModelGuardError(
                f"card {self.id}: model fails structural audit: {errors}"
            )
        return doc

    def verify_model_hash(self) -> None:
        """Verify size.model_hash integrity (canonical-JSON sha256, §10)."""
        recorded = self.data["size"].get("model_hash")
        if recorded is None:
            self.draft_hash = True
            return
        actual = f"sha256:{hash_json(self.data['problem'])}"
        if recorded != actual:
            raise ModelGuardError(
                f"card {self.id}: model_hash mismatch — recorded {recorded}, "
                f"problem block hashes to {actual}; the card was edited after "
                "pinning (cards are immutable — restore or re-issue a new version)"
            )


def _is_finite_num(v: Any) -> bool:
    return not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v))


def _reject_card_constant(token: str) -> float:
    raise ModelGuardError(f"card JSON contains non-finite constant {token!r}")


def _validate_expected(card_id: str, expected: Any) -> list[Observable]:
    if not isinstance(expected, list) or not expected:
        raise ModelGuardError(f"card {card_id}: expected must be a non-empty list")
    observables: list[Observable] = []
    for i, exp in enumerate(expected):
        where = f"card {card_id} expected[{i}]"
        if not isinstance(exp, dict):
            raise ModelGuardError(f"{where}: must be an object")
        obs = exp.get("observable")
        if obs not in KNOWN_OBSERVABLES:
            raise ModelGuardError(
                f"{where}: unknown observable {obs!r}; known observables: "
                f"{list(KNOWN_OBSERVABLES)}"
            )
        if obs in _NEEDS_RE:
            value_re = exp.get("value_re")
            if not _is_finite_num(value_re):
                raise ModelGuardError(f"{where}: value_re must be a finite number")
        else:
            raw_re = exp.get("value_re")
            if raw_re is None:
                value_re = 0.0
            elif _is_finite_num(raw_re):
                value_re = float(raw_re)
            else:
                raise ModelGuardError(f"{where}: value_re must be null or a finite number")
        value_im: float | None = None
        if obs in _NEEDS_IM:
            value_im = exp.get("value_im")
            if not _is_finite_num(value_im):
                raise ModelGuardError(f"{where}: value_im must be a finite number")
        tol = exp.get("tolerance")
        if not isinstance(tol, dict) or not _is_finite_num(tol.get("abs")):
            raise ModelGuardError(f"{where}: tolerance.abs must be a finite number")
        if float(tol["abs"]) <= 0.0:
            raise ModelGuardError(f"{where}: tolerance.abs must be > 0")
        rel = tol.get("rel", 0.0)
        if not _is_finite_num(rel) or float(rel) < 0.0:
            raise ModelGuardError(f"{where}: tolerance.rel must be a finite number >= 0")
        if not exp.get("reference"):
            raise ModelGuardError(f"{where}: literature reference citation required")
        observables.append(
            Observable(
                observable=str(obs),
                value_re=float(value_re),
                value_im=float(value_im) if value_im is not None else None,
                abs_tol=float(tol["abs"]),
                rel_tol=float(rel),
                reference=str(exp["reference"]),
            )
        )
    return observables


def load_card(path: str | Path) -> Card:
    """Load + fully validate one benchmark card file.

    Raises :class:`~emfieldbench.model.errors.ModelGuardError` (CLI rc 2)
    for malformed cards; hash verification is a separate explicit step
    (:meth:`Card.verify_model_hash`) so callers can order it as they wish —
    the runner calls it immediately after load.
    """
    path = Path(path)
    try:
        data = json.loads(
            path.read_text(encoding="utf-8"), parse_constant=_reject_card_constant
        )
    except (OSError, UnicodeDecodeError) as exc:
        raise ModelGuardError(f"cannot read card {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ModelGuardError(f"card {path}: invalid JSON: {exc}") from exc

    if not isinstance(data, dict):
        raise ModelGuardError(f"card {path}: top level must be an object")
    for key in REQUIRED_KEYS:
        if key not in data:
            raise ModelGuardError(f"card {path}: missing required key {key!r}")
    if data["card_schema"] not in (CARD_SCHEMA, LEGACY_CARD_SCHEMA):
        raise ModelGuardError(
            f"card {path}: card_schema {data['card_schema']!r} != {CARD_SCHEMA!r}"
        )
    if not str(data["id"]).startswith("bench-"):
        raise ModelGuardError(f"card {path}: id must start with 'bench-'")
    if data["milestone"] not in MILESTONES:
        raise ModelGuardError(f"card {path}: milestone {data['milestone']!r} invalid")

    formulation = data["formulation"]
    if not isinstance(formulation, dict) or not formulation.get("status"):
        raise ModelGuardError(f"card {path}: formulation.status required")
    if formulation["status"] != "FROZEN":
        # Pre-freeze / retired card: honest refusal, never a silent skip.
        # Classification: this is "not runnable by the current backend", not
        # corrupted data -> runner maps NotImplementedError to status
        # "refused" (CLI rc 3), per the frozen exit-code policy.
        raise NotImplementedError(
            f"card {path}: formulation status {formulation['status']!r} is not "
            "'FROZEN' — pre-freeze cards are not runnable at M1; the frozen "
            "formulation is AFB-EFIE-PULSE-1.0 (docs/NUMERICAL_CONVENTIONS.md "
            "change rule: superseded cards are retired, never edited)"
        )
    if formulation.get("id") != FORMULATION_ID:
        raise ModelGuardError(
            f"card {path}: formulation id {formulation.get('id')!r} != backend "
            f"formulation {FORMULATION_ID!r} — a FROZEN card pinned against a "
            "different formulation is a genuine inconsistency (rc 2), not a "
            "feature refusal"
        )

    problem = data["problem"]
    if not isinstance(problem, dict):
        raise ModelGuardError(f"card {path}: problem must be an object")
    freq = problem.get("freq_hz")
    if not _is_finite_num(freq) or float(freq) <= 0.0:
        raise ModelGuardError(f"card {path}: problem.freq_hz must be finite and > 0")
    if problem.get("unit_mode") not in ("m", "lambda"):
        raise ModelGuardError(f"card {path}: problem.unit_mode must be 'm' or 'lambda'")
    setup = problem.get("setup")
    if setup is not None and not isinstance(setup, dict):
        raise ModelGuardError(f"card {path}: problem.setup must be an object")
    antennas = problem.get("antennas")
    if not isinstance(antennas, list) or not antennas:
        raise ModelGuardError(f"card {path}: problem.antennas must be a non-empty list")
    for ai, antenna in enumerate(antennas):
        if not isinstance(antenna, dict):
            raise ModelGuardError(f"card {path}: antennas[{ai}] must be an object")
        ant_wire_ids: set[int] = set()
        for wi, wire in enumerate(antenna.get("wires", [])):
            if not isinstance(wire, dict):
                raise ModelGuardError(f"card {path}: antennas[{ai}].wires[{wi}] must be an object")
            for key in ("id", "p1", "p2", "radius_mm"):
                if key not in wire:
                    raise ModelGuardError(
                        f"card {path}: antennas[{ai}].wires[{wi}] missing {key!r}"
                    )
            ant_wire_ids.add(int(wire["id"]))
        for source in antenna.get("sources", []):
            if (
                not isinstance(source, dict)
                or "wire" not in source
                or int(source["wire"]) not in ant_wire_ids
            ):
                raise ModelGuardError(
                    f"card {path}: antennas[{ai}] has a dangling source wire"
                )
    if not any(a.get("sources") for a in antennas):
        raise ModelGuardError(f"card {path}: card needs a source")

    prov = data["provenance"]
    if not isinstance(prov, dict) or not prov.get("reference_sources"):
        raise ModelGuardError(f"card {path}: provenance.reference_sources required")
    if not prov.get("tolerance_rationale"):
        raise ModelGuardError(f"card {path}: provenance.tolerance_rationale required")
    if not isinstance(data["tags"], list) or not data["tags"]:
        raise ModelGuardError(f"card {path}: tags must be a non-empty list")

    card = Card(path=path, data=data)
    card.observables = _validate_expected(str(data["id"]), data["expected"])
    return card


def discover_cards(directory: str | Path) -> list[Path]:
    """Sorted list of ``*.json`` card files in ``directory``."""
    directory = Path(directory)
    if not directory.is_dir():
        raise ModelGuardError(f"cards directory not found: {directory}")
    return sorted(directory.glob("*.json"))


__all__ = [
    "CARD_SCHEMA",
    "KNOWN_OBSERVABLES",
    "REQUIRED_KEYS",
    "Card",
    "Observable",
    "discover_cards",
    "load_card",
]
