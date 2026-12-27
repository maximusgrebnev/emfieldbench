"""M8a near-field CLI window gates (engine itself was gated at M2a).

CLI-level invariants: symmetric free-space samples must agree bitwise
(same code path, mirror geometry); ground-plane masking must be VISIBLE
as masked-invalid rows, never silent zeros; conductor penetration and
malformed windows are rc-2 refusals; the CSV writer gets exercised
through the real CLI path.
"""
from __future__ import annotations

import json
from pathlib import Path

from emfieldbench import cli

DECKS = Path("benchmarks/bakeoffs/decks")


def test_cli_negative_coordinate_tuples_use_equals_syntax():
    parser = cli.build_parser()
    box = parser.parse_args([
        "nearfield", "deck.emfb.json", "--box=-1,-1,0,1,1,2",
    ])
    points = parser.parse_args([
        "nearfield", "deck.emfb.json", "--points=-1,0,0",
    ])
    assert box.box == "-1,-1,0,1,1,2"
    assert points.points == "-1,0,0"


def test_cli_points_symmetric_free_samples_match(capsys):
    rc = cli.main([
        "nearfield", str(DECKS / "free_u41.emfb.json"), "--json",
        "--points", "0,0,0.5;0.5,0,0",
    ])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["kind"] == "nearfield"
    assert payload["units"] == {"e_xyz": "V/m", "h_xyz": "A/m"}
    assert payload["n_samples"] == 2 and payload["valid_samples"] == 2
    a, b = payload["samples"]
    # the y-directed dipole: both points sit in the equatorial plane at the
    # same distance -> dominant (Ey) components must agree BITWISE (same
    # solved currents, same per-segment distances); off-axis components are
    # pure ulp noise and must sit at the noise floor (pinned, not asserted
    # equal — evaluation order differs at rotated points)
    assert a["e_v_per_m"][1] == b["e_v_per_m"][1]
    for s in (a, b):
        for k in (0, 2):
            c = s["e_v_per_m"][k]
            assert abs(complex(c["re"], c["im"])) < 1e-12
    # sanity: nonzero complex fields, provenance carried through
    assert any(c["im"] != 0.0 for c in a["e_v_per_m"])
    assert payload["provenance"]["formulation"] == "AFB-EFIE-PULSE-1.0"


def test_cli_ground_masking_is_visible_not_silent(capsys):
    rc = cli.main([
        "nearfield", str(DECKS / "real_pec_h02.emfb.json"), "--json",
        "--box", "0,0,-0.3,0.5,0,0.8", "--samples", "2,1,4",
    ])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["n_samples"] == 8
    assert payload["valid_samples"] == 6  # the two z<0 samples masked
    masked = [s for s in payload["samples"] if not s["valid"]]
    assert all(s["point"][2] < 0.0 for s in masked)
    # masked entries are zero-filled in the arrays but MASKED, not reported
    # as fields: valid flag is the contract
    for s in masked:
        assert all(c["re"] == 0.0 and c["im"] == 0.0 for c in s["e_v_per_m"])


def test_cli_conductor_penetration_refused(capsys):
    rc = cli.main([
        "nearfield", str(DECKS / "free_u41.emfb.json"),
        "--points", "0,0.5,0",  # inside the wire (radius mm-scale)
    ])
    assert rc == 2
    assert "conductor" in capsys.readouterr().err.lower()


def test_cli_window_validation(capsys):
    deck = str(DECKS / "free_u41.emfb.json")
    assert cli.main(["nearfield", deck]) == 2  # no window given
    assert cli.main(["nearfield", deck, "--points", "0,0;1,1"]) == 2
    assert cli.main(["nearfield", deck, "--box", "0,0", "--samples", "5,5,5"]) == 2
    assert cli.main([
        "nearfield", deck, "--box", "0,0,0,1,1,1", "--samples", "100,100,100"
    ]) == 2  # > 100k samples


def test_cli_csv_output(capsys, tmp_path):
    out = tmp_path / "nf.csv"
    rc = cli.main([
        "nearfield", str(DECKS / "free_u41.emfb.json"),
        "--points", "0,0,0.5", "--out", str(out),
    ])
    assert rc == 0
    text = out.read_text()
    assert "columns: X,Y,Z,component" in text  # long format (FILE_FORMATS §4)
    for comp in ("E_x", "E_y", "E_z", "H_x", "H_y", "H_z"):
        assert f",{comp}," in text, comp  # M8a fixed a writer bug that
        # silently dropped ALL H rows (vstack-as-extra-samples); this
        # 6-label gate is the regression pin
    lines = [ln for ln in text.splitlines() if not ln.startswith("#")]
    assert len(lines) == 1 + 6  # header row + 6 components x 1 sample
    assert "near-field export" in text  # provenance header comment
