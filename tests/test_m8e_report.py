"""M8e report gates: the dossier is ONE payload — the JSON answer and
the PDF/figures render from exactly the numbers a direct gated solve
produces (no drift channel); artifacts are format-validated; the
language set is closed (unknown language is a refusal, not a silent
fallback)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from antfieldbench import cli
from antfieldbench.io.report import collect_report_data, write_pdf_report
from antfieldbench.model.document import AntennaDocument
from antfieldbench.solver import get_backend
from antfieldbench.solver.protocol import SolveProblem, SolverOptions

DECKS = Path("benchmarks/bakeoffs/decks")
FREQ = 14.05e6


def _deck():
    return AntennaDocument.from_dict(json.loads(
        (DECKS / "free_u41.afb.json").read_text()))


def test_payload_equals_direct_gated_solve():
    doc = _deck()
    p = collect_report_data(doc)
    sol = get_backend("reference_dense").solve(
        SolveProblem(document=doc, freq_hz=FREQ), SolverOptions())
    assert p["zin_re"] == sol.zin.real and p["zin_im"] == sol.zin.imag
    assert p["provenance"]["model_hash"] == sol.provenance.model_hash
    assert p["formulation"] == "AFB-EFIE-PULSE-1.0"
    assert len(p["sweep"]["freq_hz"]) == 7
    assert len(p["cuts"]["azimuth"]["gain_dbi"]) == 72


def test_pdf_artifacts_valid(tmp_path):
    p = collect_report_data(_deck(), backend="auto")
    out = write_pdf_report(p, tmp_path / "r_en.pdf", lang="en")
    raw = out.read_bytes()
    assert raw[:4] == b"%PDF" and raw[-6:].strip().endswith(b"%%EOF")
    assert out.stat().st_size > 10_000
    out_ru = write_pdf_report(p, tmp_path / "r_ru.pdf", lang="ru")
    assert out_ru.read_bytes()[:4] == b"%PDF"
    # the two languages are genuinely different documents
    assert out_ru.stat().st_size != out.stat().st_size


def test_unknown_language_refused(tmp_path):
    p = collect_report_data(_deck())
    with pytest.raises(ValueError, match="language"):
        write_pdf_report(p, tmp_path / "x.pdf", lang="deutsch")


def test_cli_report_json_and_files(tmp_path, capsys):
    out = tmp_path / "rep.pdf"
    figs = tmp_path / "fig"
    rc = cli.main([
        "report", str(DECKS / "free_u41.afb.json"),
        "--out", str(out), "--figs", str(figs), "--fig-format", "svg",
        "--json",
    ])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["kind"] == "report"
    assert payload["backend"] == "reference_dense"
    assert out.read_bytes()[:4] == b"%PDF"
    svg = (tmp_path / "fig_pattern.svg").read_text()
    assert "<svg" in svg
    assert "<svg" in (tmp_path / "fig_sweep.svg").read_text()


def test_cli_report_bad_band_refused(capsys):
    rc = cli.main([
        "report", str(DECKS / "free_u41.afb.json"),
        "--band", "15e6", "14e6",
    ])
    assert rc == 2
    assert "band" in capsys.readouterr().err
