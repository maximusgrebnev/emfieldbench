"""Schema v0 tests: round-trip identity + tamper/negative pairs (AGENTS.md §1.3).

Every positive validation gate here is paired with a corrupted variant that
must fail loudly.
"""
from __future__ import annotations

import pytest

from emfieldbench.io.project import load_project, new_default_project, save_project
from emfieldbench.model.document import (
    SCHEMA_ID,
    AntennaDocument,
    ProjectFileError,
)


def _template_dict() -> dict:
    return new_default_project().to_dict()


# ---------------------------------------------------------------------------
# positive gates
# ---------------------------------------------------------------------------

def test_schema_string():
    assert _template_dict()["schema"] == SCHEMA_ID
    assert SCHEMA_ID == "emfieldbench/project@0.1"


def test_roundtrip_identity(tmp_path):
    doc = new_default_project(name="rt", freq_hz=14.2e6)
    path = save_project(doc, tmp_path / "rt.emfb.json")
    loaded = load_project(path)
    assert loaded.to_dict() == doc.to_dict()


def test_lambda_mode_template_rescales(tmp_path):
    doc = new_default_project(freq_hz=14.05e6, unit_mode="lambda")
    wire = doc.antennas[0].wires[0]
    # 20 m dipole at 14.05 MHz -> half-length ~0.4687 lambda
    assert 0.4 < abs(wire.p1.y) < 0.55
    assert abs(wire.p1.z - abs(wire.p1.y)) < 1e-12


def test_atomic_save_leaves_no_temp(tmp_path):
    doc = new_default_project()
    save_project(doc, tmp_path / "a.emfb.json")
    leftovers = [p.name for p in tmp_path.iterdir() if p.name != "a.emfb.json"]
    assert leftovers == []


# ---------------------------------------------------------------------------
# tamper suite — each mutation MUST raise ProjectFileError
# ---------------------------------------------------------------------------

def _tamper_nan_coord(d):
    d["antennas"][0]["wires"][0]["p1"]["x"] = float("nan")


def _tamper_inf_radius(d):
    d["antennas"][0]["wires"][0]["radius_mm"] = float("inf")


def _tamper_schema_major(d):
    d["schema"] = "emfieldbench/project@1.0"


def _tamper_schema_prefix(d):
    d["schema"] = "filterbench/project@0.1"


def _tamper_schema_garbage(d):
    d["schema"] = "emfieldbench/project@x.y"


def _tamper_unknown_top_key(d):
    d["bogus_section"] = 1


def _tamper_missing_meta(d):
    del d["meta"]


def _tamper_dangling_source_wire(d):
    d["antennas"][0]["sources"][0]["wire"] = 99


def _tamper_bad_pulse(d):
    d["antennas"][0]["sources"][0]["pulse"] = "X9"


def _tamper_zero_voltage(d):
    d["antennas"][0]["sources"][0]["voltage_v"] = 0.0


def _tamper_negative_zref(d):
    d["setup"]["zref_ohm"] = -50.0


def _tamper_fb_sector_zero(d):
    d["setup"]["fb_rear_sector_deg"] = 0.0


def _tamper_real_ground_no_layers(d):
    d["ground"]["mode"] = "real"
    d["ground"]["layers"] = []


def _tamper_free_ground_with_layers(d):
    d["ground"]["mode"] = "free"
    d["ground"]["layers"] = [{"eps": 13.0, "sigma_ms_per_m": 5.0}]


def _tamper_unknown_wire_key(d):
    d["antennas"][0]["wires"][0]["bogus"] = 1


def _tamper_negative_seg_expr(d):
    d["antennas"][0]["wires"][0]["seg_expr"] = {"dm1": -5.0}


def _tamper_trap_zero_l(d):
    d["antennas"][0]["loads"] = [
        {"kind": "trap", "wire": 1, "pulse": "C0", "params": {"l_uh": 0.0, "c_pf": 1.2}}
    ]


def _tamper_laplace_empty_a(d):
    d["antennas"][0]["loads"] = [
        {"kind": "laplace", "wire": 1, "pulse": "C0", "params": {"a": [], "b": [1.0]}}
    ]


def _tamper_duplicate_wire_ids(d):
    w = dict(d["antennas"][0]["wires"][0])
    d["antennas"][0]["wires"].append(w)


def _tamper_empty_antennas(d):
    d["antennas"] = []


def _tamper_non_dict_result(d):
    d["results"] = ["not-an-object"]


TAMPERERS = [
    _tamper_nan_coord,
    _tamper_inf_radius,
    _tamper_schema_major,
    _tamper_schema_prefix,
    _tamper_schema_garbage,
    _tamper_unknown_top_key,
    _tamper_missing_meta,
    _tamper_dangling_source_wire,
    _tamper_bad_pulse,
    _tamper_zero_voltage,
    _tamper_negative_zref,
    _tamper_fb_sector_zero,
    _tamper_real_ground_no_layers,
    _tamper_free_ground_with_layers,
    _tamper_unknown_wire_key,
    _tamper_negative_seg_expr,
    _tamper_trap_zero_l,
    _tamper_laplace_empty_a,
    _tamper_duplicate_wire_ids,
    _tamper_empty_antennas,
    _tamper_non_dict_result,
]


@pytest.mark.parametrize("tamper", TAMPERERS, ids=lambda f: f.__name__)
def test_tamper_rejected(tamper):
    data = _template_dict()
    tamper(data)
    with pytest.raises(ProjectFileError):
        AntennaDocument.from_dict(data)


def test_load_rejects_nan_json_constant(tmp_path):
    """NaN literals in the file text are rejected at parse time, not later."""
    bad = tmp_path / "bad.emfb.json"
    bad.write_text('{"schema": "emfieldbench/project@0.1", "x": NaN}', encoding="utf-8")
    with pytest.raises(ProjectFileError):
        load_project(bad)


def test_load_rejects_invalid_json(tmp_path):
    bad = tmp_path / "bad.emfb.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(ProjectFileError):
        load_project(bad)


def test_load_missing_file(tmp_path):
    with pytest.raises(ProjectFileError):
        load_project(tmp_path / "nope.emfb.json")


def test_save_rejects_tampered_document(tmp_path):
    """Boundary rule: save re-validates — a NaN mutation cannot be written."""
    doc = new_default_project()
    doc.antennas[0].wires[0].p1.x = float("nan")
    with pytest.raises(ProjectFileError):
        save_project(doc, tmp_path / "bad.emfb.json")
    assert not (tmp_path / "bad.emfb.json").exists()


# ---------------------------------------------------------------------------
# audit (CLI check backend)
# ---------------------------------------------------------------------------

def test_audit_clean_template():
    doc = new_default_project()
    errors, warnings = doc.audit()
    assert errors == []
    assert warnings == []


def test_audit_detects_zero_length_wire():
    doc = new_default_project()
    w = doc.antennas[0].wires[0]
    w.p2.x, w.p2.y, w.p2.z = w.p1.x, w.p1.y, w.p1.z
    errors, _ = doc.audit()
    assert len(errors) == 1
    assert "zero length" in errors[0]


def test_audit_detects_missing_source():
    doc = new_default_project()
    doc.antennas[0].sources = []
    _, warnings = doc.audit()
    assert any("no source" in w for w in warnings)


def test_stats_counts():
    doc = new_default_project()
    stats = doc.stats()
    assert stats == {"antennas": 1, "wires": 1, "sources": 1, "loads": 0, "results": 0}
