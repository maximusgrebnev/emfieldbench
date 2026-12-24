"""M2e NEC-adapter gates: card dialect, punch parsing, refusals, live oracle.

Hermetic layers run everywhere; the live layer (``LIVE`` gate) drives a
real external nec2c engine when one is installed (``ANTFIELDBENCH_NEC2C``
or ``nec2c`` on PATH) — the recorded reproduction of momwire's nec2c
golden matrix (18/18, worst |dev| 1e-4 ohm, 2026-12-20) lives in
docs/M1_VALIDATION.md §12; docs/NEC_ADAPTER.md §2 documents the card
dialect every hermetic fixture below mirrors.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from antfieldbench.model.document import AntennaDocument
from antfieldbench.solver import get_backend
from antfieldbench.solver.nec2c import (
    ENV_VAR,
    Nec2cNotFound,
    Nec2cPunchError,
    find_engine,
    nec_card,
    parse_punch,
)
from antfieldbench.solver.protocol import SolveProblem, SolverOptions

ENGINE = find_engine()
LIVE = pytest.mark.skipif(
    ENGINE is None,
    reason="external nec2c engine not installed — set ANTFIELDBENCH_NEC2C or put "
    "'nec2c' on PATH (docs/NEC_ADAPTER.md); recorded reproduction: M1_VALIDATION §12",
)

C0 = 299_792_458.0
FREQ = 28.47e6
LAM = C0 / FREQ
Y = 2.545656014102564
H = 0.210602358974359  # 0.02 * LAM


def _doc(wires, sources, ground, gim="sommerfeld", unit_mode="m", loads=()):
    project = {
        "schema": "antfieldbench/project@0.1",
        "meta": {"name": "t", "unit_mode": unit_mode, "freq_hz": FREQ},
        "ground": ground,
        "setup": {"zref_ohm": 50.0, "ground_impedance_mode": gim},
        "antennas": [
            {
                "name": "A1",
                "wires": [
                    {
                        "id": w[0],
                        "p1": {"x": w[1][0], "y": w[1][1], "z": w[1][2]},
                        "p2": {"x": w[2][0], "y": w[2][1], "z": w[2][2]},
                        "radius_mm": w[3],
                        "seg": w[4],
                    }
                    for w in wires
                ],
                "sources": [
                    {"wire": s[0], "pulse": s[1], "voltage_v": 1.0, "phase_deg": 0.0}
                    for s in sources
                ],
                "loads": list(loads),
            }
        ],
    }
    return AntennaDocument.from_dict(project)


GOLDEN_GROUND = {"mode": "real", "layers": [{"eps": 10.0, "sigma_ms_per_m": 2.0}]}
FREE_GROUND = {"mode": "free", "layers": []}


def _fine_deck_doc():
    """momwire golden-deck dipole: collinear wires [21, 3, 21] + C0 on the
    fine centre wire — the exact segmentation that reproduces the nec2c
    gn-2 literals (M1_VALIDATION §12)."""
    return _doc(
        wires=[
            (1, (0.0, 0.05, H), (0.0, Y, H), 0.5, 21),
            (2, (0.0, -0.05, H), (0.0, 0.05, H), 0.5, 3),
            (3, (0.0, -Y, H), (0.0, -0.05, H), 0.5, 21),
        ],
        sources=[(2, "C0")],
        ground=GOLDEN_GROUND,
    )


# ---------------------------------------------------------------------------
# layer 1: card dialect (hermetic — mirrors docs/NEC_ADAPTER.md §2)
# ---------------------------------------------------------------------------

EXPECTED_FINE_CARD = f"""# AntFieldBench nec2c card — external NEC-2 engine adapter (M2e spike)
# dialect reference: src/antfieldbench/solver/nec2c/cardgen.py docstring
GW 1 21 0.0 0.05 {H!r} 0.0 {Y!r} {H!r} 0.0005
GW 2 3 0.0 -0.05 {H!r} 0.0 0.05 {H!r} 0.0005
GW 3 21 0.0 -{Y!r} {H!r} 0.0 -0.05 {H!r} 0.0005
GE
GN 2 0 0 0 10.0 0.002
EX 0 2 2 0 1.0 0.0
FR 0 1 0 0 28.47
RP 0 1 1 0 0 0 0 0
EN
"""


def test_card_dialect_golden():
    """The frozen nec2c dialect: '#' comments, GW without NDX, command
    cards after GE with 4-int slots filled, sigma mS/m -> S/m, minimal
    RP to force the punch, EN terminator."""
    assert nec_card(_fine_deck_doc()) == EXPECTED_FINE_CARD


def test_card_free_space_no_gn():
    doc = _doc(
        wires=[(1, (0.0, -1.0, 10.0), (0.0, 1.0, 10.0), 1.0, 21)],
        sources=[(1, "C0")],
        ground=FREE_GROUND,
    )
    card = nec_card(doc)
    assert "\nGN " not in card
    assert card.splitlines()[-2].startswith("RP ")
    assert card.splitlines()[-1] == "EN"


def test_card_perfect_via_pec_impedance_mode():
    """real ground + ground_impedance_mode 'pec' (MMANA semantics) maps to
    NEC-2 perfect conducting ground GN 1 (GN 0 is finite ground -> NaN!)."""
    doc = _doc(
        wires=[(1, (0.0, -1.0, 1.0), (0.0, 1.0, 1.0), 1.0, 21)],
        sources=[(1, "C0")],
        ground=GOLDEN_GROUND,
        gim="pec",
    )
    card = nec_card(doc)
    assert "GN 1\n" in card
    assert "GN 0\n" not in card
    assert "GN 2" not in card
    # Ground-contact monopole emits GE 1 + GN 1
    mono = _doc(
        wires=[(1, (0.0, 0.0, 0.0), (0.0, 0.0, 2.5), 1.0, 21)],
        sources=[(1, "B0")],
        ground={"mode": "perfect", "layers": []},
    )
    mcard = nec_card(mono)
    assert "GE 1\n" in mcard
    assert "GN 1\n" in mcard


def test_card_lambda_mode_converts_to_metres():
    lam = LAM
    doc = _doc(
        wires=[(1, (0.0, -0.1, 0.01), (0.0, 0.1, 0.01), 5.0e-5, 21)],
        sources=[(1, "C0")],
        ground=FREE_GROUND,
        unit_mode="lambda",
    )
    card = nec_card(doc)
    gw = next(line for line in card.splitlines() if line.startswith("GW"))
    toks = gw.split()  # GW n nseg x1 y1 z1 x2 y2 z2 rad  -> toks[4] = y1, toks[9] = rad
    assert math.isclose(float(toks[4]), -0.1 * lam, rel_tol=1e-12)
    # lambda mode: radius is in free-space wavelengths too (FILE_FORMATS §1)
    assert math.isclose(float(toks[9]), 5.0e-5 * lam, rel_tol=1e-12)


def test_card_pulse_offsets():
    # MMANA/AFB semantics (§5): B0 -> 1, B1 -> 2, C0 -> 11, C1 -> 12, E0 -> 21, E-1 -> 20
    cases = (("B0", 1), ("B1", 2), ("C0", 11), ("C1", 12), ("E0", 21), ("E-1", 20))
    for pulse, expected_idx in cases:
        doc = _doc(
            wires=[(1, (0.0, -1.0, 0.0), (0.0, 1.0, 0.0), 1.0, 21)],
            sources=[(1, pulse)],
            ground=FREE_GROUND,
        )
        card = nec_card(doc)
        ex = next(line for line in card.splitlines() if line.startswith("EX"))
        assert ex == f"EX 0 1 {expected_idx} 0 1.0 0.0", (pulse, ex)


def test_card_source_phase_is_real_imag_voltage():
    """Audit regression (2026-12-21): NEC-2 EX carries V_re V_im (real +
    imaginary parts), NOT magnitude+phase. A source at phase 90 deg must
    emit ~0 + 1j, i.e. EX ... 6.123e-17 1.0 — the old radians-in-phase-slot
    form (1.0 1.5708) would encode V = 1 + 1.57j (verified engine behaviour).
    """
    project = {
        "schema": "antfieldbench/project@0.1",
        "meta": {"name": "t", "unit_mode": "m", "freq_hz": FREQ},
        "ground": FREE_GROUND,
        "setup": {"zref_ohm": 50.0},
        "antennas": [
            {
                "name": "A1",
                "wires": [
                    {
                        "id": 1,
                        "p1": {"x": 0.0, "y": -1.0, "z": 0.0},
                        "p2": {"x": 0.0, "y": 1.0, "z": 0.0},
                        "radius_mm": 1.0,
                        "seg": 21,
                    }
                ],
                "sources": [
                    {"wire": 1, "pulse": "C0", "voltage_v": 1.0, "phase_deg": 90.0}
                ],
                "loads": [],
            }
        ],
    }
    from antfieldbench.model.document import AntennaDocument

    card = nec_card(AntennaDocument.from_dict(project))
    ex = next(line for line in card.splitlines() if line.startswith("EX"))
    toks = ex.split()
    assert abs(float(toks[5])) < 1e-15  # V_re = cos(90 deg)
    assert float(toks[6]) == pytest.approx(1.0)  # V_im = sin(90 deg)
# ---------------------------------------------------------------------------
# layer 2: honest refusals (spike envelope) + punch parsing
# ---------------------------------------------------------------------------


def test_refuse_taper_and_auto_segmentation():
    doc = _doc(
        wires=[(1, (0.0, -1.0, 0.0), (0.0, 1.0, 0.0), 1.0, -1)],
        sources=[(1, "C0")],
        ground=FREE_GROUND,
    )
    with pytest.raises(NotImplementedError, match="seg = -1"):
        nec_card(doc)


def test_refuse_insulated_link_radius():
    doc = _doc(
        wires=[(1, (0.0, -1.0, 0.0), (0.0, 1.0, 0.0), 0.0, 21)],
        sources=[(1, "C0")],
        ground=FREE_GROUND,
    )
    with pytest.raises(NotImplementedError, match="insulated link"):
        nec_card(doc)


def test_card_loads_and_multi_source():
    """Lumped loads map to NEC-2 LD 4 (R + jX) and multiple sources emit one
    EX card per source."""
    wires = [(1, (0.0, -1.0, 0.0), (0.0, 1.0, 0.0), 1.0, 21)]
    loads = [{"kind": "rjx", "wire": 1, "pulse": "B0",
              "params": {"r_ohm": 50.0, "x_ohm": 25.0}}]
    card_ld = nec_card(
        _doc(wires=wires, sources=[(1, "C0")], ground=FREE_GROUND, loads=loads)
    )
    assert "LD 4 1 1 1 50 25\n" in card_ld

    two = [(1, "C0"), (1, "B0")]
    card_2s = nec_card(_doc(wires=wires, sources=two, ground=FREE_GROUND))
    ex_lines = [ln for ln in card_2s.splitlines() if ln.startswith("EX ")]
    assert len(ex_lines) == 2
    assert ex_lines[0].startswith("EX 0 1 11 0 ")
    assert ex_lines[1].startswith("EX 0 1 1 0 ")


def test_refuse_multilayer_and_add_height():
    wires = [(1, (0.0, -1.0, 1.0), (0.0, 1.0, 1.0), 1.0, 21)]
    multi = {
        "mode": "real",
        "layers": [
            {"eps": 4.0, "sigma_ms_per_m": 1.0},
            {"eps": 13.0, "sigma_ms_per_m": 5.0},
        ],
    }
    with pytest.raises(NotImplementedError, match="ground layers"):
        nec_card(_doc(wires=wires, sources=[(1, "C0")], ground=multi))
    lifted = {"mode": "real", "layers": [{"eps": 10.0, "sigma_ms_per_m": 2.0}],
              "add_height_m": 2.0}
    with pytest.raises(NotImplementedError, match="add_height_m"):
        nec_card(_doc(wires=wires, sources=[(1, "C0")], ground=lifted))


def test_refuse_even_feed_grid_and_bad_wire_ref():
    wires = [(1, (0.0, -1.0, 0.0), (0.0, 1.0, 0.0), 1.0, 20)]
    with pytest.raises(NotImplementedError, match="even seg"):
        nec_card(_doc(wires=wires, sources=[(1, "C0")], ground=FREE_GROUND))
    from antfieldbench.model.document import ProjectFileError

    with pytest.raises(ProjectFileError, match="wire 7 does not exist"):
        _doc(
            wires=[(1, (0.0, -1.0, 0.0), (0.0, 1.0, 0.0), 1.0, 21)],
            sources=[(7, "C0")],
            ground=FREE_GROUND,
        )


PUNCH_SAMPLE = """\
                           --------- ANTENNA INPUT PARAMETERS ---------
  TAG   SEG       VOLTAGE (VOLTS)         CURRENT (AMPS)         IMPEDANCE (OHMS)
  No:   No:     REAL      IMAGINARY     REAL      IMAGINARY     REAL      IMAGINARY
    2    23  1.0000E+00  0.0000E+00  9.4224E-03 -3.2122E-03  9.5080E+01  3.2413E+01


                           -------- CURRENTS AND LOCATION --------
                                  DISTANCES IN WAVELENGTHS

   SEG  TAG    COORDINATES OF SEGM CENTER     SEGM    ------------- CURRENT (AMPS) -------------
   No:  No:       X         Y         Z      LENGTH     REAL      IMAGINARY    MAGN        PHASE
     1    1    0.0000    0.0104    0.0200   0.01129  9.4015E-03 -3.3032E-03  9.9649E-03  -19.359
     2    1    0.0000    0.0217    0.0200   0.01129  9.3312E-03 -3.3663E-03  9.9199E-03  -19.837
     3    1    0.0000    0.0330    0.0200   0.01129  9.2120E-03 -3.3984E-03  9.8189E-03  -20.249
"""


def test_parse_punch_sample():
    zin, currents = parse_punch(PUNCH_SAMPLE, expected_segments=3)
    assert zin == complex(95.080, 32.413)
    assert currents.shape == (3,)
    assert currents.dtype == np.complex128
    assert zin == pytest.approx(complex(95.080, 32.413))


def test_parse_punch_failures():
    with pytest.raises(Nec2cPunchError, match="no impedance row"):
        parse_punch("just noise\nand more noise\n")
    nan_punch = PUNCH_SAMPLE.replace("9.5080E+01  3.2413E+01", "NAN NAN")
    with pytest.raises(Nec2cPunchError, match="non-finite Zin"):
        parse_punch(nan_punch)
    with pytest.raises(Nec2cPunchError, match="card declared"):
        parse_punch(PUNCH_SAMPLE, expected_segments=45)


def test_backend_registered_and_refuses_without_engine(tmp_path, monkeypatch):
    backend = get_backend("nec2c")
    assert backend.name == "nec2c"
    monkeypatch.setenv(ENV_VAR, str(tmp_path / "definitely-missing"))
    problem = SolveProblem(document=_fine_deck_doc(), freq_hz=FREQ, outputs=("zin",))
    with pytest.raises(Nec2cNotFound):
        backend.solve(problem, SolverOptions(backend="nec2c"))


def test_backend_preflight_refusals(monkeypatch, tmp_path):
    monkeypatch.setenv(ENV_VAR, str(tmp_path / "definitely-missing"))
    backend = get_backend("nec2c")
    doc = _fine_deck_doc()
    with pytest.raises(NotImplementedError, match="outputs"):
        backend.solve(
            SolveProblem(document=doc, freq_hz=FREQ, outputs=("zin", "farfield")),
            SolverOptions(backend="nec2c"),
        )
    with pytest.raises(NotImplementedError, match="fp64"):
        backend.solve(
            SolveProblem(document=doc, freq_hz=FREQ, outputs=("zin",)),
            SolverOptions(backend="nec2c", precision="fp32"),
        )
# ---------------------------------------------------------------------------
# layer 3: live external engine (skipif when not installed)
# ---------------------------------------------------------------------------

#: momwire tests/golden_refl_coef_ground.py "finite" literals (= nec2c gn-2
#: CLI capture; geometry from tests/fixtures_refl_coef_geoms.py). Reproduced
#: bit-for-bit at punch precision by the local nec2c on 2026-12-20
#: (worst |dev| 1e-4 ohm = punch print ulp) — docs/M1_VALIDATION.md §12.
ORACLE_MATRIX = [
    (0.02, 10.0, 0.002, 95.080, 32.413),
    (0.02, 13.0, 0.005, 90.901, 29.764),
    (0.02, 3.0, 0.001, 93.061, 30.685),
    (0.05, 10.0, 0.002, 68.002, 1.5507),
    (0.05, 13.0, 0.005, 63.196, 1.3935),
    (0.05, 3.0, 0.001, 76.802, 5.8999),
    (0.10, 10.0, 0.002, 56.441, 2.5788),
    (0.10, 13.0, 0.005, 53.514, 4.6743),
    (0.10, 3.0, 0.001, 68.086, 0.50869),
    (0.20, 10.0, 0.002, 69.026, 10.815),
    (0.20, 13.0, 0.005, 69.484, 12.972),
    (0.20, 3.0, 0.001, 71.133, 1.983),
    (0.35, 10.0, 0.002, 81.360, -6.5091),
    (0.35, 13.0, 0.005, 82.581, -7.0222),
    (0.35, 3.0, 0.001, 75.445, -6.7459),
    (0.50, 10.0, 0.002, 66.015, -13.438),
    (0.50, 13.0, 0.005, 65.516, -14.224),
    (0.50, 3.0, 0.001, 66.854, -9.1696),
]


def _matrix_doc(frac, eps, sigma_ms):
    h = frac * LAM
    return _doc(
        wires=[
            (1, (0.0, 0.05, h), (0.0, Y, h), 0.5, 21),
            (2, (0.0, -0.05, h), (0.0, 0.05, h), 0.5, 3),
            (3, (0.0, -Y, h), (0.0, -0.05, h), 0.5, 21),
        ],
        sources=[(2, "C0")],
        ground={"mode": "real", "layers": [{"eps": eps, "sigma_ms_per_m": sigma_ms * 1e3}]},
    )


@LIVE
@pytest.mark.parametrize("frac,eps,sigma,gr,gi", ORACLE_MATRIX,
                         ids=[f"h{f}-e{e:g}" for f, e, s, _, _ in ORACLE_MATRIX])
def test_live_oracle_matrix(frac, eps, sigma, gr, gi):
    """AFB cardgen -> nec2c reproduces every momwire nec2c gn-2 literal to
    punch precision (gate 2e-3 ohm = punch ulp at 6 significant digits)."""
    solution = get_backend("nec2c").solve(
        SolveProblem(document=_matrix_doc(frac, eps, sigma), freq_hz=FREQ,
                     outputs=("zin", "currents")),
        SolverOptions(backend="nec2c"),
    )
    assert abs(solution.zin - complex(gr, gi)) < 2e-3
    assert solution.currents.size == 45
    assert np.all(np.isfinite(solution.currents))
    prov = solution.provenance
    assert prov.solver == "nec2c"
    assert prov.formulation == "EXTERNAL-NEC2 (nec2c)"
    assert prov.formulation != "AFB-EFIE-PULSE-1.0"
    assert prov.model_hash.startswith("sha256:")  # Provenance contract


@LIVE
def test_live_source_phase_semantics():
    """Engine-verified phase contract (audit 2026-12-21): a 90-degree source
    must rotate the currents by ~90 degrees leaving Zin invariant (Zin = V/I
    is phase-independent). Guards the EX real/imaginary mapping end to end."""
    import cmath

    from antfieldbench.model.document import AntennaDocument

    def doc_with_phase(ph: float):
        project = {
            "schema": "antfieldbench/project@0.1",
            "meta": {"name": "t", "unit_mode": "m", "freq_hz": FREQ},
            "ground": FREE_GROUND,
            "setup": {"zref_ohm": 50.0},
            "antennas": [
                {
                    "name": "A1",
                    "wires": [
                        {
                            "id": 1,
                            "p1": {"x": 0.0, "y": -Y, "z": 10.0},
                            "p2": {"x": 0.0, "y": Y, "z": 10.0},
                            "radius_mm": 0.5,
                            "seg": 21,
                        }
                    ],
                    "sources": [
                        {"wire": 1, "pulse": "C0", "voltage_v": 1.0, "phase_deg": ph}
                    ],
                    "loads": [],
                }
            ],
        }
        return AntennaDocument.from_dict(project)

    backend = get_backend("nec2c")
    sols = {
        ph: backend.solve(
            SolveProblem(document=doc_with_phase(ph), freq_hz=FREQ,
                         outputs=("zin", "currents")),
            SolverOptions(backend="nec2c"),
        )
        for ph in (0.0, 90.0)
    }
    assert abs(sols[90.0].zin - sols[0.0].zin) < 2e-3
    c0, c90 = sols[0.0].currents, sols[90.0].currents
    k = c90[np.argmax(np.abs(c0))] / c0[np.argmax(np.abs(c0))]
    assert abs(abs(k) - 1.0) < 1e-3
    assert abs(cmath.phase(k) - cmath.phase(1j)) < 0.02  # ~90 degrees
    """Comparison metadata gate (docs/NEC_ADAPTER.md §3): on the identical
    uniform-45 deck (bench-009 geometry), the AFB-minus-nec2c impedance
    offset over lossy ground stays within 3 ohm per component of the
    FREE-SPACE offset — the offset is a delta-gap/thin-kernel convention
    constant, not ground-physics disagreement. nec2c u45 values pinned at
    punch precision; AFB side is pinned by bench-009."""
    backend = get_backend("nec2c")
    ref = get_backend("reference_dense")

    def u45_doc(ground):
        return _doc(
            wires=[(1, (0.0, -Y, H), (0.0, Y, H), 0.5, 45)],
            sources=[(1, "C0")],
            ground=ground,
        )

    def solve_nec(doc):
        return backend.solve(
            SolveProblem(document=doc, freq_hz=FREQ, outputs=("zin",)),
            SolverOptions(backend="nec2c"),
        ).zin

    def solve_ref(doc):
        return ref.solve(
            SolveProblem(document=doc, freq_hz=FREQ, outputs=("zin",)),
            SolverOptions(backend="reference_dense"),
        ).zin

    nec_free = solve_nec(u45_doc(FREE_GROUND))
    nec_gn2 = solve_nec(u45_doc(GOLDEN_GROUND))
    # nec2c u45 pins (measured 2026-12-20, punch precision)
    assert abs(nec_free - complex(71.2850, -5.2004)) < 2e-3
    assert abs(nec_gn2 - complex(96.9260, 33.3080)) < 2e-3

    off_free = solve_ref(u45_doc(FREE_GROUND)) - nec_free
    off_gn2 = solve_ref(u45_doc(GOLDEN_GROUND)) - nec_gn2
    assert abs(off_gn2.real - off_free.real) < 3.0
    assert abs(off_gn2.imag - off_free.imag) < 3.0

