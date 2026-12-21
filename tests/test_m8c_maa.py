"""M8c .maa interoperability gates (clean-room parser, surveyed variants).

Fixtures are our own files exercising both surveyed structural
variants (A: combined counts line; B: per-section counts, optional
title), MMANA SEG markers (-1 taper, explicit 41), designator sources,
variant-A numeric sources, loads, segmentation parameters, real-ground
G/H lines (with the HONEST report requirements: the field-2 ambiguity
warning and the eps_r-from-soil note must be VISIBLE, never silent),
and a broadband taper-mode deck with a ###Comment### block.

Round-trip contract (pinned via model hashes): frequency, geometry,
radii, SEG markers, sources, loads, segmentation params, ground type
and zref survive; comments and eps_r are the DOCUMENTED losses.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from antfieldbench import cli
from antfieldbench.io.maa import document_to_maa, maa_to_document
from antfieldbench.model.hashing import document_model_hash

FIX = Path("tests/fixtures/maa")


def _load(name: str):
    return maa_to_document((FIX / f"{name}.maa").read_text())


def test_variant_a_dipole_ground_soil_and_load():
    doc, rep = _load("dipole_variant_a")
    assert rep.variant == "A"
    assert doc.meta.freq_hz == pytest.approx(14.05e6)
    wire = doc.antennas[0].wires[0]
    assert wire.seg == 41 and wire.radius_mm == pytest.approx(1.0)
    assert doc.ground.mode == "real"
    assert doc.setup.ground_impedance_mode == "pec"  # MMANA type 2 semantics
    assert rep.ground_soil_note is not None  # eps derivation VISIBLE
    assert any("conductivity" in w for w in rep.warnings)  # field-2 ambiguity
    src = doc.antennas[0].sources[0]
    assert src.wire == 1 and src.pulse == "C0"
    (ld,) = doc.antennas[0].loads
    assert ld.kind == "rjx" and ld.params["r_ohm"] == pytest.approx(50.0)
    assert ld.pulse == "B20"  # segment 21 -> 20 pulses from the start


def test_variant_b_titleless_and_comment_capture():
    doc, rep = _load("loop_variant_b")
    assert rep.variant == "B"
    assert doc.meta.name == "imported-from-maa"  # title was absent
    assert len(doc.antennas[0].wires) == 4
    assert doc.antennas[0].sources[0].pulse == "B0"
    assert any("round-trip fixture" in w for w in rep.warnings)  # comment kept in report


def test_broadband_taper_markers_and_comment():
    doc, rep = _load("broadband80_variant_a")
    assert doc.meta.name.startswith("Broadband antenna 80m")
    assert all(w.seg == -1 for w in doc.antennas[0].wires)  # taper mode kept
    sd = doc.setup.seg_defaults
    assert (int(sd["dm1"]), int(sd["dm2"])) == (800, 80)
    assert any("UR0GT" in w for w in rep.warnings)
    doc2, _ = maa_to_document(document_to_maa(doc))
    assert all(w.seg == -1 for w in doc2.antennas[0].wires)


def test_round_trip_model_hashes_stable():
    for name in ("dipole_variant_a", "loop_variant_b", "broadband80_variant_a"):
        doc, _ = _load(name)
        doc2, _ = maa_to_document(document_to_maa(doc))
        assert document_model_hash(doc) == document_model_hash(doc2), name


def test_lc_load_refused_by_name():
    text = (
        "LC test\n14.05\n1 1 0\n0,-1,0,0,1,0,0.001,41\n***Load***\n"
        "1, 1\n1, 21, 0, 0, 5.6, 100\n"
    )
    with pytest.raises(ValueError, match="L/C loads"):
        maa_to_document(text)


def test_broken_structure_refused():
    with pytest.raises(ValueError, match="frequency line"):
        maa_to_document("*\ngarbage-not-a-number\n")
    with pytest.raises(ValueError, match="empty"):
        maa_to_document("\n\n")


def test_cli_convert_roundtrip(tmp_path, capsys):
    out_afb = tmp_path / "imported.afb.json"
    rc = cli.main(["convert", str(FIX / "broadband80_variant_a.maa"), str(out_afb)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "variant A" in out and "warning:" in out  # honest report on stdout
    out_maa = tmp_path / "exported.maa"
    rc = cli.main(["convert", str(out_afb), str(out_maa)])
    assert rc == 0  # unit_mode 'm' projects export cleanly
    doc_a, _ = maa_to_document(out_maa.read_text())
    assert document_model_hash(doc_a) == document_model_hash(
        _load("broadband80_variant_a")[0]
    )


def test_cli_convert_direction_validation(tmp_path, capsys):
    a = tmp_path / "x.afb.json"
    a.write_text("{}")
    b = tmp_path / "y.afb.json"
    assert cli.main(["convert", str(a), str(b)]) == 2
    assert "one .maa" in capsys.readouterr().err
