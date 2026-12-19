"""CLI contract tests: exit codes, upfront validation, honest stubs."""
from __future__ import annotations

import json

import pytest

from antfieldbench import __version__, cli


def test_version_flag(capsys):
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["--version"])
    assert excinfo.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_no_command_shows_help_rc2(capsys):
    assert cli.main([]) == 2
    assert "usage" in capsys.readouterr().err.lower()


def test_new_check_info_roundtrip(tmp_path, capsys):
    path = tmp_path / "dipole.afb.json"
    assert cli.main(["new", str(path)]) == 0
    assert path.exists()

    assert cli.main(["check", str(path)]) == 0
    out = capsys.readouterr().out
    assert "OK" in out

    assert cli.main(["info", str(path), "--json"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["schema"].startswith("antfieldbench/project@")
    assert info["wires"] == 1
    assert info["sources"] == 1


def test_new_refuses_overwrite_without_force(tmp_path):
    path = tmp_path / "dipole.afb.json"
    assert cli.main(["new", str(path)]) == 0
    assert cli.main(["new", str(path)]) == 2
    assert cli.main(["new", str(path), "--force"]) == 0


def test_new_rejects_bad_unit_or_freq(tmp_path):
    path = tmp_path / "dipole.afb.json"
    assert cli.main(["new", str(path), "--freq", "0"]) == 2
    assert not path.exists()


def test_check_bad_file_rc2(tmp_path, capsys):
    bad = tmp_path / "bad.afb.json"
    bad.write_text("{not json", encoding="utf-8")
    assert cli.main(["check", str(bad)]) == 2
    assert "error:" in capsys.readouterr().err


def test_check_json_report_structure(tmp_path, capsys):
    path = tmp_path / "dipole.afb.json"
    cli.main(["new", str(path)])
    capsys.readouterr()  # drain the "created ..." line from stdout
    assert cli.main(["check", str(path), "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is True
    assert report["errors"] == []
    assert set(report["stats"]) == {"antennas", "wires", "sources", "loads", "results"}


def test_check_detects_model_error_rc2(tmp_path, capsys):
    path = tmp_path / "dipole.afb.json"
    cli.main(["new", str(path)])
    data = json.loads(path.read_text(encoding="utf-8"))
    wire = data["antennas"][0]["wires"][0]
    wire["p2"] = dict(wire["p1"])  # zero-length wire
    path.write_text(json.dumps(data), encoding="utf-8")
    assert cli.main(["check", str(path)]) == 2
    assert "zero length" in capsys.readouterr().out


@pytest.mark.parametrize(
    "command",
    ["sweep", "farfield", "nearfield", "optimize", "export", "convert"],
)
def test_planned_commands_are_honest_stubs_rc3(command, capsys):
    assert cli.main([command, "whatever.afb.json"]) == 3
    err = capsys.readouterr().err
    assert "error:" in err
    assert "not implemented" in err
    assert "M" in err  # names the milestone


# ---------------------------------------------------------------------------
# M1: solve + bench are live commands
# ---------------------------------------------------------------------------


def test_solve_template_rc0_json(tmp_path, capsys):
    path = tmp_path / "dipole.afb.json"
    assert cli.main(["new", str(path)]) == 0
    capsys.readouterr()
    assert cli.main(["solve", str(path), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["zin_ohm"]["re"] == pytest.approx(4020.736372230292, abs=1e-6)
    assert payload["zin_ohm"]["im"] == pytest.approx(-1271.3232416653523, abs=1e-6)
    assert payload["diagnostics"]["n_segments"] == 41
    assert payload["diagnostics"]["n_wires"] == 1
    assert payload["provenance"]["formulation"] == "AFB-EFIE-PULSE-1.0"
    assert payload["provenance"]["backend"] == "reference_dense"
    assert payload["provenance"]["precision"] == "fp64"
    assert payload["provenance"]["model_hash"].startswith("sha256:")


def test_solve_reports_provenance_text(tmp_path, capsys):
    path = tmp_path / "dipole.afb.json"
    cli.main(["new", str(path)])
    capsys.readouterr()
    assert cli.main(["solve", str(path)]) == 0
    out = capsys.readouterr().out
    assert "Zin =" in out
    assert "AFB-EFIE-PULSE-1.0" in out
    assert "model_hash:" in out


def test_solve_missing_file_rc2(tmp_path, capsys):
    assert cli.main(["solve", str(tmp_path / "nope.afb.json")]) == 2
    assert "error:" in capsys.readouterr().err


def test_solve_taper_seg_refusal_rc3(tmp_path, capsys):
    """seg = -1 (MMANA default taper) is an honest M2 refusal, never approximated."""
    path = tmp_path / "taper.afb.json"
    assert cli.main(["new", str(path)]) == 0
    data = json.loads(path.read_text(encoding="utf-8"))
    data["antennas"][0]["wires"][0]["seg"] = -1
    path.write_text(json.dumps(data), encoding="utf-8")
    assert cli.main(["solve", str(path)]) == 3
    err = capsys.readouterr().err
    assert "not implemented" in err
    assert "M2" in err


def test_solve_real_ground_refusal_rc3(tmp_path, capsys):
    """Real ground with layers is schema-legal but unimplemented at M1:
    honest refusal (rc 3), never a silent PEC approximation."""
    path = tmp_path / "real.afb.json"
    assert cli.main(["new", str(path)]) == 0
    data = json.loads(path.read_text(encoding="utf-8"))
    data["ground"]["mode"] = "real"
    # schema requires >= 1 layer for real mode; the M2 refusal happens in
    # discretization, not in schema validation
    data["ground"]["layers"] = [{"eps": 13.0, "sigma_ms_per_m": 5.0}]
    path.write_text(json.dumps(data), encoding="utf-8")
    assert cli.main(["solve", str(path)]) == 3
    err = capsys.readouterr().err
    assert "not implemented" in err
    assert "M2" in err


def test_bench_v2_cards_pass(capsys):
    import pathlib

    card_dir = pathlib.Path(__file__).resolve().parents[1] / "benchmarks" / "cards"
    v2 = sorted(str(p) for p in card_dir.glob("*-v2.json"))
    assert len(v2) == 3
    rc = cli.main(["bench", *v2])
    assert rc == 0
    out = capsys.readouterr().out
    assert out.count("[   PASS]") == 3
    assert "3/3 cards passed" in out


def test_bench_json_structure(tmp_path, capsys):
    import pathlib

    card_dir = pathlib.Path(__file__).resolve().parents[1] / "benchmarks" / "cards"
    card = str(card_dir / "bench-003-small-square-loop-v2.json")
    assert cli.main(["bench", card, "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert len(report) == 1
    entry = report[0]
    assert entry["card_id"] == "bench-003-small-square-loop-v2"
    assert entry["status"] == "passed"
    assert entry["formulation"] == "AFB-EFIE-PULSE-1.0"
    assert entry["model_hash"].startswith("sha256:")
    assert entry["diagnostics"]["junction_rows"] == 4
    comp = entry["components"][0]
    assert comp["observable"] == "zin_ohm_re"
    assert comp["passed"] is True


def test_bench_retired_v1_card_refused_rc3(tmp_path, capsys):
    """Pre-freeze v1 cards (formulation TBD-M1) are honest refusals, rc 3."""
    import pathlib

    card = pathlib.Path(__file__).resolve().parents[1] / "benchmarks" / "cards" / (
        "bench-001-halfwave-dipole.json"
    )
    assert cli.main(["bench", str(card)]) == 3
    err = capsys.readouterr().err
    assert "not implemented" in err  # refusal, not a crash
    assert "TBD-M1" in err


def test_bench_tampered_card_rc2(tmp_path, capsys):
    """Editing a pinned card after issuance must fail loudly (immutability)."""
    import pathlib

    src = pathlib.Path(__file__).resolve().parents[1] / "benchmarks" / "cards" / (
        "bench-003-small-square-loop-v2.json"
    )
    data = json.loads(src.read_text(encoding="utf-8"))
    data["problem"]["freq_hz"] = 14.06e6  # silent edit after pinning
    bad = tmp_path / "tampered.json"
    bad.write_text(json.dumps(data), encoding="utf-8")
    assert cli.main(["bench", str(bad)]) == 2
    err = capsys.readouterr().err
    assert "model_hash mismatch" in err


def test_bench_no_cards_rc2(tmp_path, capsys):
    empty = tmp_path / "empty"
    empty.mkdir()
    assert cli.main(["bench", "--dir", str(empty)]) == 2
    assert "error:" in capsys.readouterr().err
