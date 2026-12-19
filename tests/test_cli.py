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
    ["solve", "sweep", "farfield", "nearfield", "optimize", "export", "convert"],
)
def test_planned_commands_are_honest_stubs_rc3(command, capsys):
    assert cli.main([command, "whatever.afb.json"]) == 3
    err = capsys.readouterr().err
    assert "error:" in err
    assert "not implemented" in err
    assert "M" in err  # names the milestone
