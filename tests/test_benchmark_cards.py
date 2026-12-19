"""Benchmark-card gate: schema conformance + loadability into the document IR."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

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

    # expected results: finite values, positive tolerances, citations
    assert data["expected"], "expected results required"
    for exp in data["expected"]:
        value_re = exp["value_re"]
        assert isinstance(value_re, (int, float)) and math.isfinite(value_re)
        if "value_im" in exp:
            assert isinstance(exp["value_im"], (int, float)) and math.isfinite(exp["value_im"])
        assert exp["tolerance"]["abs"] > 0.0
        if "rel" in exp["tolerance"]:
            assert exp["tolerance"]["rel"] > 0.0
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
        "setup": {"zref_ohm": 50.0},
        "antennas": problem["antennas"],
    }
    doc = AntennaDocument.from_dict(project)
    errors, _warnings = doc.audit()
    assert errors == [], f"{path.name}: card model fails structural audit: {errors}"
