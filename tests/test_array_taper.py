from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest

from emfieldbench.analysis import array_taper
from emfieldbench.analysis.array_taper import (
    chebyshev_weights,
    circular_taylor_weights,
    cosine_pedestal_weights,
    estimate_aesa_footprint,
    generate_array_lattice,
    grating_lobe_limit_m,
    steering_weights,
    synthesize_aperture_weights,
    taylor_line_weights,
)
from emfieldbench.constants import C0
from emfieldbench.formulation import rwg_airborne
from emfieldbench.formulation.rwg_meshes import build_surface_mesh_from_spec
from emfieldbench.model.builders import build_custom_aesa

FREQ = 11.7e9
LAM = C0 / FREQ


def _array_factor(positions, weights, freq_hz, theta_deg, phi_deg):
    pos = np.asarray(positions, dtype=np.float64)
    th = math.radians(theta_deg)
    ph = math.radians(phi_deg)
    u = np.array(
        [math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)]
    )[: pos.shape[1]]
    k0 = 2.0 * math.pi * freq_hz / C0
    return complex(np.sum(np.asarray(weights) * np.exp(1j * k0 * (pos @ u))))


def _first_sidelobe_db(positions, weights, freq_hz, phi_deg):
    thetas = np.arange(0.0, 90.0 + 1e-9, 0.25)
    vals = np.array(
        [abs(_array_factor(positions, weights, freq_hz, t, phi_deg)) for t in thetas]
    )
    db = 20.0 * np.log10(np.maximum(vals, 1e-300) / vals[0])
    # First null: first local minimum below -15 dB after the peak.
    null_idx = None
    for i in range(1, len(db) - 1):
        if db[i] < -15.0 and db[i] <= db[i - 1] and db[i] <= db[i + 1]:
            null_idx = i
            break
    if null_idx is None:
        return float(np.max(db[1:]))
    return float(np.max(db[null_idx + 1 :]))


def _hex_weights(rings, sll_db=-28.0, n_bar=4):
    pitch = 0.55 * LAM
    centers = generate_array_lattice("hex", rings, pitch_m=pitch)
    pos = np.array(centers, dtype=np.float64)
    radii = np.linalg.norm(pos, axis=1)
    # Physical aperture radius extends ~0.5 * pitch beyond outermost element center.
    r_max = (float(np.max(radii)) + 0.5 * pitch) if radii.size else 1.0
    weights = circular_taylor_weights(radii, r_max, sll_db=sll_db, n_bar=n_bar)
    return pos, weights


def test_circular_taylor_symmetry_and_normalization():
    radii = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    w = circular_taylor_weights(radii, 1.0, sll_db=-28.0, n_bar=5)
    assert w.shape == radii.shape
    assert np.all(np.isfinite(w)) and np.all(w > 0.0)
    assert np.max(w) == pytest.approx(1.0)
    assert w[0] == pytest.approx(1.0)
    assert np.all(w[1:] < w[0])
    # Monotonic radial decay for monotonic (SLL, n_bar) regimes (e.g. 35 dB, n_bar=4).
    w_mono = circular_taylor_weights(radii, 1.0, sll_db=-35.0, n_bar=4)
    assert np.all(np.diff(w_mono) <= 1e-12)
    # Equal radii give equal weights (radial symmetry).
    dup = circular_taylor_weights(np.array([0.5, 0.5, 0.0, 0.0]), 1.0, sll_db=28.0, n_bar=5)
    assert dup[0] == dup[1] and dup[2] == dup[3] == pytest.approx(1.0)
    # Edge weight well below centre for SLL=28 dB.
    assert w[-1] < 0.5


def test_circular_taylor_parity_with_legacy_rwg_airborne():
    rng = np.random.default_rng(42)
    radii = np.sort(rng.uniform(0.0, 1.0, size=37))
    for sll, n_bar in [(-28.0, 4), (28.0, 5), (-32.0, 5), (25.0, 3)]:
        a = circular_taylor_weights(radii, 1.0, sll_db=sll, n_bar=n_bar)
        b = rwg_airborne.circular_taylor_weights(radii, 1.0, sll_db=sll, n_bar=n_bar)
        assert np.allclose(a, b, rtol=0, atol=1e-12)


def test_sll_sign_convention_equivalence():
    radii = np.linspace(0.0, 1.0, 21)
    assert np.allclose(
        circular_taylor_weights(radii, 1.0, sll_db=-28.0, n_bar=4),
        circular_taylor_weights(radii, 1.0, sll_db=28.0, n_bar=4),
        rtol=0,
        atol=1e-12,
    )
    assert np.allclose(
        taylor_line_weights(21, sll_db=-28.0, n_bar=4),
        taylor_line_weights(21, sll_db=28.0, n_bar=4),
        rtol=0,
        atol=1e-12,
    )
    assert np.allclose(
        chebyshev_weights(21, sll_db=-28.0),
        chebyshev_weights(21, sll_db=28.0),
        rtol=0,
        atol=1e-12,
    )
    assert np.allclose(
        chebyshev_weights(radii, r_max=1.0, sll_db=-28.0),
        chebyshev_weights(radii, r_max=1.0, sll_db=28.0),
        rtol=0,
        atol=1e-12,
    )
    for kind in ("taylor", "chebyshev", "cosine_pedestal"):
        assert np.allclose(
            synthesize_aperture_weights(radii, 1.0, taper_type=kind, sll_db=-28.0),
            synthesize_aperture_weights(radii, 1.0, taper_type=kind, sll_db=28.0),
            rtol=0,
            atol=1e-12,
        )


def test_taylor_37el_hex_array_factor_sidelobe_suppression():
    pos, weights = _hex_weights(3)
    assert len(pos) == 37
    # Peak at boresight for both azimuth cuts.
    for phi in (0.0, 30.0):
        assert abs(_array_factor(pos, weights, FREQ, 0.0, phi)) == pytest.approx(
            np.sum(weights), rel=1e-9
        )
        thetas = np.arange(0.0, 90.0 + 1e-9, 0.5)
        vals = [abs(_array_factor(pos, weights, FREQ, t, phi)) for t in thetas]
        assert int(np.argmax(vals)) == 0
    uniform = np.ones(len(pos))
    for phi in (0.0, 30.0):
        uni_sll = _first_sidelobe_db(pos, uniform, FREQ, phi)
        tay_sll = _first_sidelobe_db(pos, weights, FREQ, phi)
        assert -19.5 < uni_sll < -14.5, uni_sll
        assert tay_sll <= -22.0, tay_sll
        assert tay_sll < uni_sll - 5.0
    # Continuous circular-aperture Hankel transform matches target SLL within ±0.5 dB.
    from scipy.special import j0

    p_grid = np.linspace(0.0, 1.0, 1001)
    g_cont = circular_taylor_weights(p_grid, 1.0, sll_db=-28.0, n_bar=6)
    u_grid = np.linspace(0.0, 8.0, 1601)
    hf = np.array(
        [np.trapezoid(g_cont * j0(math.pi * u * p_grid) * p_grid, p_grid) for u in u_grid]
    )
    hf_db = 20.0 * np.log10(np.maximum(np.abs(hf), 1e-300) / abs(hf[0]))
    null_i = next(
        i
        for i in range(1, len(hf_db) - 1)
        if hf_db[i] < -20.0 and hf_db[i] <= hf_db[i - 1] and hf_db[i] <= hf_db[i + 1]
    )
    sll_cont = float(np.max(hf_db[null_i + 1 :]))
    assert -28.5 <= sll_cont <= -27.5, sll_cont


def test_chebyshev_and_cosine_pedestal_properties():
    for n in (1, 2, 3, 4, 5, 11, 12, 21):
        w = chebyshev_weights(n, sll_db=-28.0)
        assert w.shape == (n,)
        assert np.all(w > 0.0) and np.all(np.isfinite(w))
        assert np.max(w) == pytest.approx(1.0)
        assert np.allclose(w, w[::-1], rtol=0, atol=1e-12)
        if n >= 3:
            centre = n // 2
            assert w[centre] == pytest.approx(1.0)
            # Interior elements decay monotonically away from centre (Dolph-Chebyshev
            # end elements can carry the classic boundary impulse at large N / moderate SLL).
            assert np.all(np.diff(w[1 : centre + 1]) >= -1e-12)
            assert np.all(np.diff(w[centre : n - 1]) <= 1e-12)
    # Radial form.
    radii = np.linspace(0.0, 1.0, 11)
    wr = chebyshev_weights(radii, r_max=1.0, sll_db=28.0)
    assert wr[0] == pytest.approx(1.0) and np.all(np.diff(wr) <= 1e-12)
    # Cosine-on-pedestal.
    for edge_db in (6.0, 12.0, 20.0):
        w = cosine_pedestal_weights(radii, 1.0, edge_db=edge_db)
        assert w[0] == pytest.approx(1.0)
        assert w[-1] == pytest.approx(10.0 ** (-edge_db / 20.0), rel=1e-9)
        assert np.all(np.diff(w) <= 1e-12)


def test_steering_weights_and_cp_sense():
    centers = generate_array_lattice("hex", 2, pitch_m=0.55 * LAM)
    pos = np.array(centers, dtype=np.float64)
    w1, w2 = steering_weights(
        pos, FREQ, scan_theta_deg=30.0, scan_phi_deg=45.0, pol_sense=1
    )
    assert w1.shape == (len(pos),) and w2 is not None
    assert np.allclose(np.abs(w1), 1.0)
    peak = abs(_array_factor(pos, w1, FREQ, 30.0, 45.0))
    assert peak == pytest.approx(len(pos), rel=1e-9)
    # Off-steer directions are weaker.
    assert abs(_array_factor(pos, w1, FREQ, 0.0, 45.0)) < peak
    assert abs(_array_factor(pos, w1, FREQ, 30.0, 135.0)) < peak
    # RHCP (pol_sense>0): w2 lags w1 by -pi/2; LHCP leads by +pi/2.
    ratio_rh = w2 / w1
    assert np.allclose(ratio_rh, np.exp(-1j * np.pi / 2), atol=1e-12)
    _, w2_lh = steering_weights(
        pos, FREQ, scan_theta_deg=30.0, scan_phi_deg=45.0, pol_sense=-1
    )
    assert np.allclose(w2_lh / w1, np.exp(1j * np.pi / 2), atol=1e-12)
    # Linear pol: no second feed.
    w_lin, w2_lin = steering_weights(pos, FREQ, pol_sense=0)
    assert w2_lin is None and np.allclose(np.abs(w_lin), 1.0)
    # Amplitudes scale both feeds.
    amps = np.linspace(0.5, 1.0, len(pos))
    wa, w2a = steering_weights(pos, FREQ, amplitudes=amps, pol_sense=1)
    assert np.allclose(np.abs(wa), amps) and np.allclose(np.abs(w2a), amps)


def test_generate_array_lattice_and_footprint():
    for rings in range(1, 13):
        hex_pts = generate_array_lattice("hex", rings, pitch_m=0.01)
        assert len(hex_pts) == 1 + 3 * rings * (rings + 1)
        assert hex_pts[0] == (0.0, 0.0)
        rect_pts = generate_array_lattice("rect", rings, pitch_m=0.01)
        assert len(rect_pts) == (2 * rings + 1) ** 2
        circ_pts = generate_array_lattice("circular_rings", rings, pitch_m=0.01)
        assert len(circ_pts) == 1 + 3 * rings * (rings + 1)
    assert [len(generate_array_lattice("hex", r, 0.01)) for r in range(1, 7)] == [
        7,
        19,
        37,
        61,
        91,
        127,
    ]
    with pytest.raises(ValueError):
        generate_array_lattice("bogus", 2, 0.01)
    # Grating-lobe limit: rect/circular use lam/(1+sin|theta|); hex scaled.
    for theta in (0.0, 30.0, -30.0, 60.0):
        expected = LAM / (1.0 + math.sin(math.radians(abs(theta))))
        assert grating_lobe_limit_m(FREQ, theta, lattice="rect") == pytest.approx(
            expected
        )
        assert grating_lobe_limit_m(FREQ, theta, lattice="circular_rings") == pytest.approx(
            expected
        )
        assert grating_lobe_limit_m(FREQ, theta, lattice="hex") == pytest.approx(
            expected * 2.0 / math.sqrt(3.0)
        )
    # Footprint warning flips across the bound.
    limit = grating_lobe_limit_m(FREQ, 30.0, lattice="hex")
    below = estimate_aesa_footprint(
        lattice="hex", rings=2, pitch_m=0.9 * limit, freq_hz=FREQ, scan_theta_deg=30.0
    )
    above = estimate_aesa_footprint(
        lattice="hex", rings=2, pitch_m=1.1 * limit, freq_hz=FREQ, scan_theta_deg=30.0
    )
    assert below["grating_lobe_warning"] is False
    assert above["grating_lobe_warning"] is True
    assert below["grating_lobe_limit_m"] == pytest.approx(limit)
    assert below["n_elements"] == 19
    assert below["est_ram_bytes"] == 16 * below["est_rwg_edges"] ** 2


def test_build_custom_aesa_all_modes_and_validation():
    for lattice in ("hex", "rect", "circular_rings"):
        doc = build_custom_aesa(FREQ, lattice=lattice, rings=2, mesh_subdiv=1)
        assert doc.primary_surface is not None
        assert doc.primary_surface.template == "hex_patch_aesa"
        assert doc.primary_surface.params["n_rings"] == pytest.approx(2.0)
    for taper in ("uniform", "taylor", "chebyshev", "cosine_pedestal"):
        doc = build_custom_aesa(FREQ, rings=1, taper_type=taper, mesh_subdiv=1)
        assert doc.primary_surface is not None
    for element in ("dual_feed_patch", "truncated_patch", "stacked_patch"):
        doc = build_custom_aesa(FREQ, rings=1, element_type=element, mesh_subdiv=1)
        assert doc.primary_surface is not None
    # Mesh builds and multiport mode yields multiple feeds.
    doc = build_custom_aesa(
        FREQ, rings=2, port_mode="multiport_per_element", mesh_subdiv=1
    )
    verts, tris, edges, feeds, meta = build_surface_mesh_from_spec(
        doc.primary_surface, FREQ
    )
    assert verts.ndim == 2 and verts.shape[1] == 3 and len(verts) > 0
    assert tris.ndim == 2 and tris.shape[1] == 3 and len(tris) > 0
    assert np.all(tris >= 0) and np.all(tris < len(verts))
    assert len(edges) > 0 and len(feeds) > 1
    assert meta["n_elements"] == 19
    assert meta["port_mode"] == "multiport_per_element"
    doc_single = build_custom_aesa(
        FREQ, rings=2, port_mode="superposed_single", mesh_subdiv=1
    )
    _, _, _, feeds_single, meta_single = build_surface_mesh_from_spec(
        doc_single.primary_surface, FREQ
    )
    assert len(feeds_single) > 0
    assert meta_single["port_mode"] == "superposed_single"
    # Validation.
    with pytest.raises(ValueError):
        build_custom_aesa(FREQ, rings=0)
    with pytest.raises(ValueError):
        build_custom_aesa(FREQ, rings=13)
    with pytest.raises(ValueError):
        build_custom_aesa(FREQ, lattice="bogus")
    with pytest.raises(ValueError):
        build_custom_aesa(FREQ, taper_type="bogus")
    with pytest.raises(ValueError):
        build_custom_aesa(FREQ, element_type="bogus")
    with pytest.raises(ValueError):
        build_custom_aesa(FREQ, port_mode="bogus")


def test_array_taper_headless_purity():
    path = Path(__file__).resolve().parents[1] / "src/emfieldbench/analysis/array_taper.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    banned = ("PySide6", "pyvista", "vtk", "matplotlib", "emfieldbench.ui")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not any(alias.name.startswith(b) for b in banned), alias.name
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not any(mod.startswith(b) for b in banned), mod
    assert array_taper.__all__
