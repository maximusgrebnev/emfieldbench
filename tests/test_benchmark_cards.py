"""Benchmark-card gate: schema conformance + loadability into the document IR."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from antfieldbench.benchmarks.card import (
    _NEEDS_IM,
    _NEEDS_RE,
    _SCALAR_OBSERVABLES,
    KNOWN_OBSERVABLES,
    load_card,
)
from antfieldbench.model.document import SCHEMA_ID, AntennaDocument

CARDS_DIR = Path(__file__).resolve().parents[1] / "benchmarks" / "cards"
CARD_SCHEMA = "antfieldbench/benchmark-card@0.1"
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


def _card_paths() -> list[Path]:
    return sorted(CARDS_DIR.glob("*.json"))


def test_cards_exist():
    assert len(_card_paths()) >= 3


@pytest.mark.parametrize("path", _card_paths(), ids=lambda p: p.stem)
def test_card_schema_conformance(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))
    for key in REQUIRED_KEYS:
        assert key in data, f"{path.name}: missing required key {key!r}"
    assert data["card_schema"] == CARD_SCHEMA
    assert data["id"].startswith("bench-")
    assert data["milestone"] in MILESTONES
    assert data["formulation"]["status"]  # frozen-or-TBD marker required

    # problem mirrors the .afb.json structure
    problem = data["problem"]
    assert problem["freq_hz"] > 0.0 and math.isfinite(problem["freq_hz"])
    assert problem["unit_mode"] in ("m", "lambda")
    assert problem["antennas"], "at least one antenna required"
    wire_ids: set[int] = set()
    for antenna in problem["antennas"]:
        for wire in antenna["wires"]:
            for key in ("id", "p1", "p2", "radius_mm"):
                assert key in wire, f"{path.name}: wire missing {key!r}"
            wire_ids.add(wire["id"])
        for source in antenna.get("sources", []):
            assert source["wire"] in wire_ids, f"{path.name}: dangling source wire"
    assert any(a.get("sources") for a in problem["antennas"]), "card needs a source"

    # expected results: finite values, positive tolerances, citations.
    # Component requirement is observable-conditional, imported from the
    # runner-facing contract (single source of truth — no drift):
    #   value_re required for _NEEDS_RE observables (incl. M2a scalars)
    #   value_im required for _NEEDS_IM observables
    assert data["expected"], "expected results required"
    for exp in data["expected"]:
        obs = exp["observable"]
        assert obs in KNOWN_OBSERVABLES, f"{path.name}: unknown observable {obs!r}"
        if obs in _NEEDS_RE:
            value_re = exp["value_re"]
            assert isinstance(value_re, (int, float)) and math.isfinite(value_re)
        if obs in _NEEDS_IM:
            assert "value_im" in exp, f"{path.name}: {obs} requires value_im"
            value_im = exp["value_im"]
            assert isinstance(value_im, (int, float)) and math.isfinite(value_im)
        if obs in _SCALAR_OBSERVABLES:
            assert exp.get("value_im") is None, (
                f"{path.name}: scalar observable {obs} must not carry value_im"
            )
        assert exp["tolerance"]["abs"] > 0.0
        if "rel" in exp["tolerance"]:
            assert exp["tolerance"]["rel"] >= 0.0
        assert exp.get("reference"), "literature citation required"

    prov = data["provenance"]
    assert prov["reference_sources"], "reference sources required"
    assert prov["tolerance_rationale"]
    assert isinstance(data["tags"], list) and data["tags"]


@pytest.mark.parametrize("path", _card_paths(), ids=lambda p: p.stem)
def test_card_loads_into_document_ir(path: Path):
    """Card `problem` blocks must parse through the strict project schema."""
    data = json.loads(path.read_text(encoding="utf-8"))
    problem = data["problem"]
    project = {
        "schema": SCHEMA_ID,
        "meta": {
            "name": data["id"],
            "unit_mode": problem["unit_mode"],
            "freq_hz": problem["freq_hz"],
        },
        "ground": problem["ground"],
        # mirrors Card.document() (single source of truth — no drift):
        # optional problem.setup passthrough, defaults zref 50.
        "setup": {"zref_ohm": 50.0, **problem.get("setup", {})},
        "antennas": problem["antennas"],
    }
    doc = AntennaDocument.from_dict(project)
    errors, _warnings = doc.audit()
    assert errors == [], f"{path.name}: card model fails structural audit: {errors}"


# ---------------------------------------------------------------------------
# M1: runner-facing card module (load + hash verification + formulation gate)
# ---------------------------------------------------------------------------

from antfieldbench.model.errors import ModelGuardError  # noqa: E402


def test_v2_cards_load_and_verify():
    for path in sorted(CARDS_DIR.glob("*-v2.json")):
        card = load_card(path)
        card.verify_model_hash()
        assert not card.draft_hash
        assert card.data["formulation"]["id"] == "AFB-EFIE-PULSE-1.0"


def test_retired_v1_cards_refuse_at_load():
    for path in sorted(CARDS_DIR.glob("bench-00*.json")):
        if path.stem.endswith("-v2"):
            continue
        with pytest.raises(NotImplementedError, match="TBD-M1"):
            load_card(path)


def test_tampered_problem_block_fails_hash(tmp_path):
    src = CARDS_DIR / "bench-001-halfwave-dipole-v2.json"
    data = json.loads(src.read_text(encoding="utf-8"))
    data["problem"]["freq_hz"] = 14.06e6  # silent edit after pinning
    bad = tmp_path / "tampered.json"
    bad.write_text(json.dumps(data), encoding="utf-8")
    card = load_card(bad)
    with pytest.raises(ModelGuardError, match="model_hash mismatch"):
        card.verify_model_hash()


def test_null_hash_card_is_draft(tmp_path):
    src = CARDS_DIR / "bench-001-halfwave-dipole-v2.json"
    data = json.loads(src.read_text(encoding="utf-8"))
    data["size"]["model_hash"] = None  # draft status
    draft = tmp_path / "draft.json"
    draft.write_text(json.dumps(data), encoding="utf-8")
    card = load_card(draft)
    card.verify_model_hash()  # must not raise
    assert card.draft_hash
