"""M2c numeric tests — MMANA tapering segmentation (AFB-EFIE-PULSE-1.0, §7).

Gate checklist for this increment:

1. frozen OK1M recipe geometry (docs/NUMERICAL_CONVENTIONS.md §7), checked
   against hand-computed cases:
   - canonical half-wave taper: N=14, ends [λ/200, λ/100, λ/50, λ/25] ×2,
     middle 6 × λ/17.14;
   - exact tiling identity: sum(lengths) == L, adjacent segments share end
     points exactly (``his[:-1] == los[1:]``), final end == p1 + L·t;
   - 2.5·s acceptance rule with the PER-END sum (the bookkeeping fix — the
     pre-fix variant double-counted and covered only 70% of the wire);
   - middle rule: n = floor(G / min(1.25·s_last, s_max)) rounded DOWN to
     even, n ≥ 2; s_last = s_min fallback when no end step fits;
   - one-sided tapers (SEG −2/−3): taper block at the named end only;
2. SEG dispatch + guards: manual uniform bit-identical to M1, auto uniform
   (seg 0), malformed seg < −3, seg_expr overrides/refusals, SC ≤ 1 refusal,
   negative radius = MMANA taper marker, radius 0 stays refused, Δ/a ≥ 8
   envelope guard on the SHORTEST taper segment;
3. solve-level behaviour: the feed pulse lands on the WHOLE centre segment
   (documented wide-gap delta-gap consequence), palindromic taper mirror
   feeds are identical, and the documented convergence-study anchors
   (taper series → gap-matched uniform, power balance closing).

Geometry: the canonical half-wave test dipole (same wire as the frozen
cards: λ/2 overall at 14.05 MHz, a = 1 mm, free space) plus short stubs.
"""
from __future__ import annotations

import numpy as np
import pytest

from antfieldbench.constants import C0
from antfieldbench.discretization.segment import (
    TAPER_PARAM_DEFAULTS,
    _taper_lengths,
    discretize_document,
)
from antfieldbench.fields.farfield import accepted_power, radiation_power_combined
from antfieldbench.model.document import AntennaDocument, ProjectFileError
from antfieldbench.model.errors import ModelGuardError
from antfieldbench.solver import get_backend
from antfieldbench.solver.protocol import SolveProblem, SolverOptions

FREQ = 14_050_000.0  # the frozen card frequency
LAM = C0 / FREQ
HALF = 5.334386  # half-length of the canonical lambda/2 dipole [m]
LENGTH = 2.0 * HALF  # full wire length [m]
BACKEND = get_backend("reference_dense")

#: canonical taper pin (bench-007): SEG -1, recipe defaults DM1=200/DM2=20/
#: SC=2/EC=1, feed B6 -> N=14
CANONICAL_PIN = complex(177.34284784231514, 594.1603054013754)
#: uniform C0 asymptote pin (bench-001): N=1281
UNIFORM_PIN = complex(79.7957168770348, 46.454192619155485)
#: convergence-study anchor: SEG -1, DM1=2400/DM2=960/SC=1.2, feed B242
ANCHOR_PIN = complex(80.71763415711553, 51.95805862168794)
#: coarse end of the same series: DM1=2400/DM2=120/SC=1.2, feed B40, N=82
COARSE_PIN = complex(110.084234, 228.416945)  # measured at print precision


def _doc(seg: int = -1, pulse: str = "B6", seg_expr: dict | None = None,
         radius_mm: float = 1.0, seg_defaults: dict | None = None) -> AntennaDocument:
    """The canonical dipole with a configurable SEG code / taper parameters."""
    wire: dict = {
        "id": 1,
        "p1": {"x": 0.0, "y": 0.0, "z": -HALF},
        "p2": {"x": 0.0, "y": 0.0, "z": HALF},
        "radius_mm": radius_mm,
        "seg": seg,
    }
    if seg_expr is not None:
        wire["seg_expr"] = seg_expr
    setup: dict = {"zref_ohm": 50.0}
    if seg_defaults is not None:
        setup["seg_defaults"] = seg_defaults
    return AntennaDocument.from_dict(
        {
            "schema": "antfieldbench/project@0.1",
            "meta": {"name": "taper", "unit_mode": "m", "freq_hz": FREQ},
            "ground": {"mode": "free"},
            "setup": setup,
            "antennas": [
                {
                    "name": "t",
                    "wires": [wire],
                    "sources": [
                        {"wire": 1, "pulse": pulse, "voltage_v": 1.0,
                         "phase_deg": 0.0}
                    ],
                    "loads": [],
                }
            ],
        }
    )


def _solve(doc: AntennaDocument):
    return BACKEND.solve(
        SolveProblem(document=doc, freq_hz=FREQ),
        SolverOptions(backend="reference_dense", precision="fp64"),
    )


def _centre_segment(doc: AntennaDocument) -> tuple[object, int]:
    """Model + index of the segment whose span ends at the wire centre.

    Same resolution the convergence matrix used: the taper feed sits on the
    segment containing the geometric centre (one-sided gap — the documented
    M2c wide-gap consequence of whole-segment delta-gaps).
    """
    m = discretize_document(doc, FREQ)
    w = m.wires[0]
    cum = np.concatenate(([0.0], np.cumsum(w.lengths)))
    c = w.length / 2.0
    i = int(np.searchsorted(cum, c, side="right") - 1)
    return m, i


# ---------------------------------------------------------------------------
# 1. Frozen recipe geometry — hand-computed oracles
# ---------------------------------------------------------------------------


class TestTaperRecipeGeometry:
    def test_canonical_dipole_n14_exact(self):
        """Canonical half-wave taper: N=14 with the documented step sequence.

        λ = 21.337541494661923, L = 10.668772, a = 1 mm, DM1=200/DM2=20/
        SC=2/EC=1 → s_min = λ/200, s_max = λ/20; candidates λ/200·2^k ≤
        s_max: [λ/200, λ/100, λ/50, λ/25] (λ/12.5 > s_max stops the series);
        all four pass the 2.5·s rule; G = L − 2·1.600316 = 7.468141;
        n = floor(G / min(1.25·λ/25, λ/20)) = floor(7.0) → 6 (even);
        middle = λ/17.14. N = 4 + 6 + 4 = 14.
        """
        lengths = _taper_lengths(LENGTH, 0.001, LAM, 200.0, 20.0, 2.0, 1, "both")
        assert len(lengths) == 14
        ends = [LAM / 200.0, LAM / 100.0, LAM / 50.0, LAM / 25.0]
        for got, want in zip(lengths[:4], ends, strict=True):
            assert got == pytest.approx(want, rel=1e-15)
        # palindrome: the p2-side block mirrors the p1-side block exactly
        assert list(lengths) == list(reversed(lengths))
        # exact tiling
        assert sum(lengths) == pytest.approx(LENGTH, rel=1e-15)
        # middle: G split into 6, each = λ/17.14...
        gap = LENGTH - 2.0 * sum(ends)
        assert gap == pytest.approx(7.468140775800711, rel=1e-12)
        middle = gap / 6.0
        for got in lengths[4:10]:
            assert got == pytest.approx(middle, rel=1e-15)
        assert middle == pytest.approx(LAM / 17.142857, rel=1e-4)

    def test_rule_rejection_and_per_end_bookkeeping(self):
        """Short wire: the 2.5·s rule rejects mid-series with the PER-END sum.

        L = 2.0, a = 1 mm, defaults: candidates [λ/200, λ/100, λ/50, λ/25].
        Step 1: L − 2·λ/200 = 1.7866 ≥ 2.5·λ/200 ✓; step 2: L − 2·(λ/200 +
        λ/100) = 1.3599 ≥ 2.5·λ/100 ✓; step 3: L − 2·(λ/200 + λ/100 + λ/50)
        = 0.5064 < 2.5·λ/50 = 1.0669 ✗ → ends = [λ/200, λ/100]. The pre-fix
        variant double-counted the per-end sum here and mis-shaped the wire.
        G = 2.0 − 2·(λ/200 + λ/100) = 1.3599; s_last = λ/100; n = floor(
        1.3599 / (1.25·λ/100)) = floor(5.10) = 5 → 4 (even); middle = 0.34.
        N = 2 + 4 + 2 = 8.
        """
        lengths = _taper_lengths(2.0, 0.001, LAM, 200.0, 20.0, 2.0, 1, "both")
        assert len(lengths) == 8
        assert lengths[0] == pytest.approx(LAM / 200.0, rel=1e-15)
        assert lengths[1] == pytest.approx(LAM / 100.0, rel=1e-15)
        assert lengths[-1] == pytest.approx(LAM / 200.0, rel=1e-15)
        assert lengths[-2] == pytest.approx(LAM / 100.0, rel=1e-15)
        # middle: 4 × 0.34 (G/4), NOT the double-counted variant
        gap = 2.0 - 2.0 * (LAM / 200.0 + LAM / 100.0)
        for got in lengths[2:6]:
            assert got == pytest.approx(gap / 4.0, rel=1e-15)
        # the rejected candidate would have violated the rule:
        s3 = LAM / 50.0
        assert 2.0 - 2.0 * (LAM / 200.0 + LAM / 100.0 + s3) < 2.5 * s3

    def test_fallback_s_min_when_nothing_fits(self):
        """No end step fits → s_last falls back to s_min, uniform middle.

        L = 0.4, a = 10 mm: s_min = max(λ/200, 2a) = λ/200 = 0.10669;
        step 1 needs L − 2·s_min = 0.1866 ≥ 2.5·s_min = 0.2667 ✗ → no ends.
        s_last = s_min; n = floor(0.4 / min(1.25·s_min, s_max)) = floor(
        0.4/0.13336) = floor(2.9994) = 2 (even); middle = 0.2.
        N = 2, both segments 0.2 m (Δ/a = 20 ≥ 8 ✓).
        """
        lengths = _taper_lengths(0.4, 0.01, LAM, 200.0, 20.0, 2.0, 1, "both")
        assert len(lengths) == 2
        assert lengths[0] == pytest.approx(0.2, rel=1e-15)
        assert lengths[1] == pytest.approx(0.2, rel=1e-15)

    def test_one_sided_tapers_n12(self):
        """SEG −2/−3: taper block at one end only, middle rule unchanged.

        Canonical wire, defaults: 4 end steps (same acceptance as both-ends —
        L is long), G = L − 1.600316 = 9.068456; n = floor(G / λ/20) =
        floor(8.5) = 8 (even); N = 4 + 8 = 12.
        """
        both = _taper_lengths(LENGTH, 0.001, LAM, 200.0, 20.0, 2.0, 1, "both")
        start = _taper_lengths(LENGTH, 0.001, LAM, 200.0, 20.0, 2.0, 1, "start")
        end = _taper_lengths(LENGTH, 0.001, LAM, 200.0, 20.0, 2.0, 1, "end")
        assert len(start) == 12 and len(end) == 12
        # start taper: s_min at p1, growing inward, then uniform middle
        assert start[0] == pytest.approx(LAM / 200.0, rel=1e-15)
        assert start[3] == pytest.approx(LAM / 25.0, rel=1e-15)
        assert all(v == pytest.approx(start[4], rel=1e-15) for v in start[4:])
        # end taper: mirror image
        assert list(end) == list(reversed(start))
        assert sum(start) == pytest.approx(LENGTH, rel=1e-15)
        assert sum(end) == pytest.approx(LENGTH, rel=1e-15)
        assert len(both) == 14  # both-ends consumed 2× the end length

    def test_tiling_and_continuity_via_discretize(self):
        """ΣΔ == L, exact junction sharing, final end == p1 + L·t (all sides)."""
        for seg in (-1, -2, -3):
            m = discretize_document(_doc(seg=seg, pulse="B0"), FREQ)
            w = m.wires[0]
            assert sum(w.lengths) == pytest.approx(LENGTH, rel=1e-15)
            # adjacent segments share end points EXACTLY (cumulative tiling)
            assert np.array_equal(w.his[:-1], w.los[1:])
            # endpoints: p1 = (0, 0, -HALF), tangent +z, final end at +HALF
            assert w.los[0][2] == pytest.approx(-HALF, rel=1e-15)
            assert w.his[-1][2] == pytest.approx(HALF, rel=1e-12)
            # per-segment lengths consistent with each segment's own endpoints
            assert np.allclose(w.his[:, 2] - w.los[:, 2], w.lengths, rtol=0, atol=1e-12)

    def test_middle_n_even_and_monotone(self):
        """Middle count even ≥ 2; sequence rises to the middle then mirrors."""
        lengths = _taper_lengths(LENGTH, 0.001, LAM, 200.0, 20.0, 2.0, 1, "both")
        n_ends = 4  # hand-derived above
        n_mid = len(lengths) - 2 * n_ends
        assert n_mid >= 2 and n_mid % 2 == 0
        half = len(lengths) // 2
        for i in range(half - 1):
            assert lengths[i] <= lengths[i + 1] + 1e-15

    def test_sc_le_1_refused(self):
        """SC ≤ 1 would run the geometric sequence forever — honest refusal."""
        with pytest.raises(ModelGuardError, match="SC"):
            _taper_lengths(LENGTH, 0.001, LAM, 200.0, 20.0, 1.0, 1, "both")
        with pytest.raises(ModelGuardError, match="SC"):
            _taper_lengths(LENGTH, 0.001, LAM, 200.0, 20.0, 0.5, 1, "both")

    def test_thick_wire_s_min_seed_is_tube_diameter(self):
        """s_min = max(λ/DM1, 2a): for a > λ/400 the tube diameter dominates.

        a = 60 mm > λ/400 = 53.3 mm → s_min = 2a = 0.12 m → Δ/a = 2 < 8,
        so the document-level Δ/a guard refuses this wire (tested below);
        here we only pin the recipe seed.
        """
        lengths = _taper_lengths(LENGTH, 0.06, LAM, 200.0, 20.0, 2.0, 1, "both")
        assert lengths.min() == pytest.approx(0.12, rel=1e-15)  # = 2a


# ---------------------------------------------------------------------------
# 2. SEG dispatch + schema/guard refusals
# ---------------------------------------------------------------------------


class TestSegDispatch:
    def test_manual_uniform_bit_identical_to_m1(self):
        """seg > 0 keeps the frozen arange formulation (cards stay valid)."""
        m = discretize_document(_doc(seg=1281, pulse="C0"), FREQ)
        assert m.n_segments == 1281
        w = m.wires[0]
        assert np.all(w.lengths == pytest.approx(LENGTH / 1281.0, rel=1e-15))
        # frozen arange geometry: los[i] = p1 + i·Δ·t exactly
        assert w.los[1][2] == pytest.approx(-HALF + LENGTH / 1281.0, rel=1e-15)

    def test_manual_uniform_with_seg_expr_refused(self):
        with pytest.raises(ModelGuardError, match="seg_expr"):
            discretize_document(_doc(seg=41, pulse="C0", seg_expr={"dm1": 400}), FREQ)

    def test_auto_uniform_seg_zero(self):
        """seg = 0 → n = max(1, ceil(L / (λ/DM2))) = ceil(10.0000012) = 11."""
        m = discretize_document(_doc(seg=0, pulse="C0"), FREQ)
        assert m.n_segments == 11
        w = m.wires[0]
        assert np.all(w.lengths == pytest.approx(LENGTH / 11.0, rel=1e-15))

    def test_seg_below_minus3_malformed(self):
        with pytest.raises(ModelGuardError, match="malformed"):
            discretize_document(_doc(seg=-4, pulse="B0"), FREQ)

    def test_seg_expr_overrides_project_defaults(self):
        """Wire seg_expr wins over setup.seg_defaults; missing keys fall back."""
        # wire override: dm1 = 400 → s_min = λ/400 (defaults say 200)
        m = discretize_document(
            _doc(seg=-1, pulse="B0", seg_expr={"dm1": 400.0},
                 seg_defaults={"dm1": 200.0}),
            FREQ,
        )
        assert m.wires[0].lengths[0] == pytest.approx(LAM / 400.0, rel=1e-12)
        # project defaults apply when the wire carries no seg_expr
        m2 = discretize_document(
            _doc(seg=-1, pulse="B0", seg_defaults={"dm1": 300.0}), FREQ
        )
        assert m2.wires[0].lengths[0] == pytest.approx(LAM / 300.0, rel=1e-12)
        # TAPER_PARAM_DEFAULTS fallback when neither is set (canonical N=14)
        m3 = discretize_document(_doc(seg=-1, pulse="B6"), FREQ)
        assert m3.n_segments == 14
        assert TAPER_PARAM_DEFAULTS["dm1"] == 200.0

    def test_dm1_400_gives_n16(self):
        """Hand-derived: dm1=400, defaults otherwise → 5 end steps + 6 middle.

        s_min = λ/400; candidates ≤ s_max = λ/20: λ/400·2^k, k ≤ 5 →
        [λ/400, λ/200, λ/100, λ/50, λ/25] (λ/12.5 > λ/20 stops); all pass
        the 2.5·s rule; G = L − 2·1.653660 = 7.361453; n = floor(G / λ/20)
        = floor(6.90) = 6 (even); N = 5 + 6 + 5 = 16.
        """
        m = discretize_document(
            _doc(seg=-1, pulse="B0", seg_expr={"dm1": 400.0}), FREQ
        )
        assert m.n_segments == 16
        assert m.wires[0].lengths[0] == pytest.approx(LAM / 400.0, rel=1e-12)
        assert m.wires[0].lengths[4] == pytest.approx(LAM / 25.0, rel=1e-12)

    def test_schema_rejects_bad_seg_expr(self):
        with pytest.raises(ProjectFileError, match="seg_expr"):
            _doc(seg=-1, seg_expr={"dm3": 1.0})  # unknown key
        with pytest.raises(ProjectFileError, match="> 0"):
            _doc(seg=-1, seg_expr={"sc": 0.0})  # non-positive (schema floor)

    def test_sc_1_refused_at_engine(self):
        """SC = 1.0 passes the schema (> 0) but the engine refuses it."""
        with pytest.raises(ModelGuardError, match="SC"):
            discretize_document(_doc(seg=-1, pulse="B0", seg_expr={"sc": 1.0}), FREQ)

    def test_radius_negative_is_taper_marker(self):
        """MMANA taper marker: radius −r behaves exactly like +r (bit-identical)."""
        pos = discretize_document(_doc(seg=-1, pulse="B6", radius_mm=1.0), FREQ)
        neg = discretize_document(_doc(seg=-1, pulse="B6", radius_mm=-1.0), FREQ)
        assert pos.n_segments == neg.n_segments
        assert np.array_equal(pos.wires[0].los, neg.wires[0].los)
        assert np.array_equal(pos.wires[0].his, neg.wires[0].his)
        assert np.array_equal(pos.wires[0].lengths, neg.wires[0].lengths)

    def test_radius_zero_still_refused(self):
        """Insulated link (radius 0) stays an honest named refusal (M2+)."""
        with pytest.raises(NotImplementedError, match="insulated"):
            discretize_document(_doc(seg=-1, pulse="B6", radius_mm=0.0), FREQ)

    def test_delta_over_a_guard_on_taper(self):
        """Δ/a ≥ 8 guard fires on the SHORTEST taper segment.

        a = 60 mm > λ/400 = 53.3 mm → s_min = 2a = 0.12 m → Δ/a = 2 < 8.
        """
        with pytest.raises(ModelGuardError, match="validity envelope"):
            discretize_document(_doc(seg=-1, pulse="B0", radius_mm=60.0), FREQ)

    def test_c0_refused_on_even_n_taper(self):
        """SEG −1 always yields even N → C0 centre feeds are refused (§5)."""
        with pytest.raises(ModelGuardError, match="odd per-wire"):
            discretize_document(_doc(seg=-1, pulse="C0"), FREQ)

    def test_fine_and_coarse_warnings(self):
        fine = discretize_document(
            _doc(seg=-1, pulse="B0", seg_expr={"dm1": 2400.0}), FREQ
        )
        assert any("fine segmentation" in w for w in fine.warnings)
        coarse = discretize_document(
            _doc(seg=0, pulse="C0", seg_expr={"dm2": 1.0}), FREQ
        )
        assert any("coarse segmentation" in w for w in coarse.warnings)
        # canonical defaults: neither warning fires
        canon = discretize_document(_doc(seg=-1, pulse="B6"), FREQ)
        assert canon.warnings == []


# ---------------------------------------------------------------------------
# 3. Solve-level behaviour + convergence-study anchors
# ---------------------------------------------------------------------------


class TestTaperSolves:
    def test_canonical_pin_and_feed_on_whole_middle_segment(self):
        """bench-007 oracle: N=14, B6 lands on one WHOLE λ/17.1 middle segment.

        Documented wide-gap delta-gap consequence: the feed gap is the full
        middle segment (centred 0.62 m off the wire centre), not a point —
        the pinned value is a recipe oracle, not a physical feed impedance.
        """
        sol = _solve(_doc(seg=-1, pulse="B6"))
        assert sol.diagnostics["n_segments"] == 14
        assert sol.zin == pytest.approx(CANONICAL_PIN, rel=1e-9)
        assert sol.diagnostics["feed_segments"] == [6]
        # the feed segment spans one whole middle segment (λ/17.14 wide)
        m = discretize_document(_doc(seg=-1, pulse="B6"), FREQ)
        w = m.wires[0]
        span = w.his[7][2] - w.his[6][2]
        assert span == pytest.approx(w.lengths[6], rel=1e-12)
        assert span == pytest.approx(w.lengths[4], rel=1e-12)  # == every middle
        assert span == pytest.approx(LAM / 17.142857, rel=1e-4)
        # health diagnostics (measured ~1e-13 residual, ~5e-17 Z symmetry)
        assert sol.diagnostics["solve_residual_rel"] < 1e-8
        assert sol.diagnostics["z_symmetry_rel"] < 1e-12

    def test_mirror_feeds_identical(self):
        """Palindromic taper: B6 and B7 are exact mirrors → identical Zin."""
        z6 = _solve(_doc(seg=-1, pulse="B6")).zin
        z7 = _solve(_doc(seg=-1, pulse="B7")).zin
        assert abs(z7 - z6) / abs(z6) < 1e-12  # measured 2.6e-16

    def test_convergence_anchor_dm2_960(self):
        """Convergence study anchor (docs/M1_VALIDATION.md): SEG −1,
        DM1=2400/DM2=960/SC=1.2, centre feed B242, N=484.

        Checks: the pinned Zin; mirror feed B241 identical (the centre sits
        exactly on the cum[242] boundary); the gap-matched uniform C0 series
        (N=481) within 5% (measured 4.3% — wide-gap sensitivity, converging);
        and the power balance closing to < 1e-5 (measured 1.5e-06).
        """
        kw = {"dm1": 2400.0, "dm2": 960.0, "sc": 1.2, "ec": 1}
        m, i = _centre_segment(_doc(seg=-1, pulse="B0", seg_expr=kw))
        assert m.n_segments == 484
        assert i == 242  # centre lands exactly on the cum[242] boundary
        sol = _solve(_doc(seg=-1, pulse=f"B{i}", seg_expr=kw))
        assert sol.zin == pytest.approx(ANCHOR_PIN, rel=1e-12)
        # mirror feed: B241 is the true mirror of B242 (|dZ| measured 1.5e-12)
        sol_m = _solve(_doc(seg=-1, pulse=f"B{i - 1}", seg_expr=kw))
        assert abs(sol_m.zin - sol.zin) < 1e-9
        # gap-matched uniform: nu = round(L / gap) → 480 → odd 481, C0 feed
        gap = float(m.wires[0].lengths[i])
        nu = int(round(LENGTH / gap))
        if nu % 2 == 0:
            nu += 1
        assert nu == 481
        zu = _solve(_doc(seg=nu, pulse="C0")).zin
        rel = abs(sol.zin - zu) / abs(zu)
        assert rel < 0.05  # measured 0.0426 — converging to the uniform series
        # power balance: p_rad vs p_acc on the taper currents
        cur = sol.currents.ravel()
        p_rad = radiation_power_combined(m, cur)
        p_acc = accepted_power(sol.zin, cur, i)
        assert abs(p_rad - p_acc) / p_acc < 1e-5  # measured 1.46e-06

    def test_convergence_direction_coarse_to_fine(self):
        """Coarse taper (DM2=120, N=82) is far from the uniform asymptote;
        the fine anchor (DM2=960) is close — monotone approach documented
        in docs/M1_VALIDATION.md (rel diffs 1.507 → 0.00249 over the series).
        """
        kw = {"dm1": 2400.0, "dm2": 120.0, "sc": 1.2, "ec": 1}
        m, i = _centre_segment(_doc(seg=-1, pulse="B0", seg_expr=kw))
        assert m.n_segments == 82
        assert i == 40
        zc = _solve(_doc(seg=-1, pulse=f"B{i}", seg_expr=kw)).zin
        assert zc == pytest.approx(COARSE_PIN, abs=1e-5)  # measured print precision
        assert abs(zc - UNIFORM_PIN) > abs(ANCHOR_PIN - UNIFORM_PIN)
