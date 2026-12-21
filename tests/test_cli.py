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


@pytest.mark.parametrize("command", ["convert"])
def test_planned_commands_are_honest_stubs_rc3(command, capsys):
    # ('nearfield' left this list at M8a, 'optimize' at M8b: real
    # commands, gated in test_m8a_nearfield.py / test_m8b_optimizer.py)
    assert cli.main([command, "whatever.afb.json"]) == 3
    err = capsys.readouterr().err
    assert "error:" in err
    assert "not implemented" in err
    assert "M" in err  # names the milestone


# ---------------------------------------------------------------------------
# M2a: farfield / sweep / export are live commands
# ---------------------------------------------------------------------------


def test_farfield_template_rc0_json(tmp_path, capsys):
    path = tmp_path / "dipole.afb.json"
    assert cli.main(["new", str(path)]) == 0
    capsys.readouterr()
    out = tmp_path / "ds"
    assert (
        cli.main(
            ["farfield", str(path), "--json", "--zenith-step", "10", "--azimuth-step", "30",
             "--out", str(out)]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["kind"] == "farfield"
    assert payload["n_samples"] == 19 * 12  # 180/10+1 zenith x 360/30 azimuth
    ex = payload["extras"]
    assert ex["ground_mode"] == "free"
    assert ex["p_rad_w"] > 0.0 and ex["p_acc_w"] > 0.0
    assert ex["power_balance_rel"] < 1e-2  # lossless free space: closure gate
    assert ex["max_gain_dbi"] is not None
    # §5 dataset: metadata + sidecars written
    assert (tmp_path / "ds.afb.ff.json").exists()
    assert (tmp_path / "ds.e_theta.npy").exists()
    assert payload["written"]


def test_sweep_range_rc0_and_fail_fast(tmp_path, capsys):
    path = tmp_path / "dipole.afb.json"
    assert cli.main(["new", str(path)]) == 0
    capsys.readouterr()
    csv_out = tmp_path / "sw.csv"
    assert (
        cli.main(
            ["sweep", str(path), "--range", "14e6", "14.2e6", "3", "--out", str(csv_out)]
        )
        == 0
    )
    text = capsys.readouterr().out
    assert "1.400000e+07" in text and "1.420000e+07" in text
    lines = [ln for ln in csv_out.read_text().splitlines() if not ln.startswith("#")]
    assert len(lines) == 4  # header + 3 points
    assert lines[0] == "freq_hz,r_ohm,x_ohm,swr,ga_dbi,fb_db"
    # no far field -> Ga/F-B columns empty, never zero-filled
    assert all(ln.endswith(",,") for ln in lines[1:])


def test_sweep_json_and_zref(tmp_path, capsys):
    path = tmp_path / "dipole.afb.json"
    assert cli.main(["new", str(path)]) == 0
    capsys.readouterr()
    assert cli.main(["sweep", str(path), "--freqs", "14.05e6", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["zref_ohm"] == 50.0
    assert payload["far_field"] is False
    pt = payload["points"][0]
    assert pt["r_ohm"] == pytest.approx(4020.736372230292, abs=1e-6)
    assert pt["x_ohm"] == pytest.approx(-1271.3232416653523, abs=1e-6)
    assert pt["ga_dbi"] is None  # far field off by default


def test_sweep_missing_freq_args_exits_2(tmp_path):
    path = tmp_path / "dipole.afb.json"
    assert cli.main(["new", str(path)]) == 0
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["sweep", str(path)])  # --freqs / --range required
    assert excinfo.value.code == 2


def test_sweep_bad_frequency_rc2(tmp_path, capsys):
    path = tmp_path / "dipole.afb.json"
    assert cli.main(["new", str(path)]) == 0
    capsys.readouterr()
    assert cli.main(["sweep", str(path), "--freqs", "-5"]) == 2
    assert "error:" in capsys.readouterr().err


def test_export_currents_and_touchstone(tmp_path, capsys):
    path = tmp_path / "dipole.afb.json"
    assert cli.main(["new", str(path)]) == 0
    capsys.readouterr()
    stem = tmp_path / "res"
    assert cli.main(["export", str(path), "currents", "--out", str(stem)]) == 0
    capsys.readouterr()
    cur = tmp_path / "res_currents.csv"
    assert cur.exists()
    rows = [ln for ln in cur.read_text().splitlines() if not ln.startswith("#")]
    assert rows[0] == "wire,pulse,X,Y,Z,Re(I),Im(I),|I|,phase_deg"
    assert len(rows) == 1 + 41  # template N = 41 segments

    assert cli.main(["export", str(path), "touchstone", "--out", str(stem)]) == 0
    capsys.readouterr()
    s1p = (tmp_path / "res.s1p").read_text()
    assert "# Hz Z RI R 50" in s1p
    assert "4.0207363722e+03" in s1p  # pinned template Re(Zin)


def test_export_farfield_writes_dataset_and_csv(tmp_path, capsys):
    path = tmp_path / "dipole.afb.json"
    assert cli.main(["new", str(path)]) == 0
    capsys.readouterr()
    stem = tmp_path / "res"
    assert (
        cli.main(
            ["export", str(path), "farfield", "--out", str(stem),
             "--zenith-step", "10", "--azimuth-step", "30"]
        )
        == 0
    )
    capsys.readouterr()
    assert (tmp_path / "res.afb.ff.json").exists()
    ff_csv = tmp_path / "res_farfield.csv"
    assert ff_csv.exists()
    rows = [ln for ln in ff_csv.read_text().splitlines() if not ln.startswith("#")]
    assert rows[0] == "zenith_deg,azimuth_deg,V_dBi,H_dBi,Total_dBi"
    assert len(rows) == 1 + 19 * 12  # valid samples only (free ground: all valid)


def test_export_sweep_kind(tmp_path, capsys):
    path = tmp_path / "dipole.afb.json"
    assert cli.main(["new", str(path)]) == 0
    capsys.readouterr()
    out = tmp_path / "sw.csv"
    assert (
        cli.main(["export", str(path), "sweep", "--range", "14e6", "14.1e6", "2",
                  "--out", str(out)])
        == 0
    )
    capsys.readouterr()
    assert out.exists()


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


def test_solve_taper_seg_m2c(tmp_path, capsys):
    """M2c: seg = -1 (MMANA taper) solves; the template's C0 feed is refused
    on the resulting even-N taper (honest rc 2), an explicit B-offset works."""
    path = tmp_path / "taper.afb.json"
    assert cli.main(["new", str(path)]) == 0
    data = json.loads(path.read_text(encoding="utf-8"))
    data["antennas"][0]["wires"][0]["seg"] = -1
    path.write_text(json.dumps(data), encoding="utf-8")
    # 20 m wire, recipe defaults -> N = 22 (even) -> C0 refused, never clamped
    assert cli.main(["solve", str(path)]) == 2
    err = capsys.readouterr().err
    assert "error:" in err
    assert "odd per-wire" in err
    # B11 resolves inside the taper (segments 10/11 straddle the centre)
    data["antennas"][0]["sources"][0]["pulse"] = "B11"
    path.write_text(json.dumps(data), encoding="utf-8")
    assert cli.main(["solve", str(path)]) == 0
    out = capsys.readouterr().out
    assert "Zin =" in out
    assert "N = 22 segments" in out


def test_solve_malformed_seg_rc2(tmp_path, capsys):
    """seg < -3 is malformed (MMANA SEG code set is -3..+inf, §7)."""
    path = tmp_path / "badseg.afb.json"
    assert cli.main(["new", str(path)]) == 0
    data = json.loads(path.read_text(encoding="utf-8"))
    data["antennas"][0]["wires"][0]["seg"] = -4
    path.write_text(json.dumps(data), encoding="utf-8")
    assert cli.main(["solve", str(path)]) == 2
    err = capsys.readouterr().err
    assert "error:" in err
    assert "malformed" in err


def test_solve_auto_uniform_seg_zero_rc0(tmp_path, capsys):
    """seg = 0 (MMANA auto uniform, <= λ/DM2): 20 m wire -> N = 19 (odd),
    the template C0 feed resolves; uniform path stays bit-identical to M1."""
    path = tmp_path / "auto.afb.json"
    assert cli.main(["new", str(path)]) == 0
    data = json.loads(path.read_text(encoding="utf-8"))
    data["antennas"][0]["wires"][0]["seg"] = 0
    path.write_text(json.dumps(data), encoding="utf-8")
    assert cli.main(["solve", str(path)]) == 0
    out = capsys.readouterr().out
    assert "Zin =" in out
    assert "N = 19 segments" in out


def test_solve_real_ground_accept_rc0(tmp_path, capsys):
    """M2d-A: real ground (reflection-coefficient fields, PEC-image Z) is
    implemented for wires standing clear of the plane. The ``cli new``
    template — 20 m horizontal dipole at 10 m height (0.47 lambda) — sits
    inside the validity window, so the solve succeeds (rc 0) with the same
    Zin as perfect ground (the M2d-A semantic: Z never sees the half-space).
    Contact / sub-plane / multi-layer refusals stay honest (rc 2/3) and are
    tested in test_m1_numerics.py / test_m2d_ground.py."""
    path = tmp_path / "real.afb.json"
    assert cli.main(["new", str(path)]) == 0
    data = json.loads(path.read_text(encoding="utf-8"))
    data["ground"]["mode"] = "real"
    data["ground"]["layers"] = [{"eps": 13.0, "sigma_ms_per_m": 5.0}]
    path.write_text(json.dumps(data), encoding="utf-8")
    assert cli.main(["solve", str(path)]) == 0
    out = capsys.readouterr().out
    assert "Zin =" in out
    assert "N = 41 segments" in out


def test_bench_v2_cards_pass(capsys):
    import pathlib

    card_dir = pathlib.Path(__file__).resolve().parents[1] / "benchmarks" / "cards"
    v2 = sorted(str(p) for p in card_dir.glob("*-v2.json"))
    # 001–003 Zin + 004/005 far-field + 006 loads + 007 taper
    # + 008 real ground + 009 Sommerfeld compose
    assert len(v2) == 9
    rc = cli.main(["bench", *v2])
    assert rc == 0
    out = capsys.readouterr().out
    assert out.count("[   PASS]") == 9
    assert "9/9 cards passed" in out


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
