"""Corporate feed network & power-divider S-parameter cascade engine (pure headless).

Synthesizes physically accurate corporate feed networks (isolated Wilkinson
divider tree, lossless reactive T-junction divider, and optional per-port
quarter-wave impedance transformers with Hammerstad–Jensen microstrip
dimensions) and cascades them with any multi-port antenna's full-wave
``[S_ant]`` matrix using exact Redheffer scattering-matrix equations.

Pure NumPy/SciPy module: zero GUI / VTK / PySide6 imports.
"""
from __future__ import annotations

import cmath
import math
from typing import Any

import numpy as np

from ..constants import C0
from ..model.document import AntennaDocument
from ..model.errors import ModelGuardError
from .array_taper import (
    chebyshev_weights,
    cosine_pedestal_weights,
    taylor_line_weights,
)
from .derived import swr_from_zin
from .multiport import (
    compute_s_params,
    count_document_ports,
    parse_weights_string,
)

VALID_CORPORATE_TOPOLOGIES: tuple[str, ...] = (
    "wilkinson",
    "t_junction",
    "reactive_qwt",
)

VALID_CORPORATE_TAPERS: tuple[str, ...] = (
    "uniform",
    "taylor",
    "chebyshev",
    "cosine_pedestal",
)

__all__ = [
    "VALID_CORPORATE_TAPERS",
    "VALID_CORPORATE_TOPOLOGIES",
    "hammerstad_microstrip_z0",
    "qwt_two_port_s",
    "synthesize_corporate_feed",
    "synthesize_microstrip_line",
]


def _jfloat(v: float | None) -> float | None:
    if v is None:
        return None
    fv = float(v)
    return fv if math.isfinite(fv) else None


def _jcomplex(z: complex) -> dict[str, float | None]:
    return {"re": _jfloat(z.real), "im": _jfloat(z.imag)}


def _zin_from_gamma(gamma: complex, z0: float) -> complex:
    denom = 1.0 - gamma
    if abs(denom) < 1e-12:
        return complex(1e9, 0.0)
    return z0 * (1.0 + gamma) / denom


def hammerstad_microstrip_z0(w_over_h: float, eps_r: float) -> tuple[float, float]:
    """Hammerstad–Jensen (1980) microstrip impedance Z0 [Ω] and effective ε_eff.

    Valid for ``w/h > 0`` and ``eps_r >= 1.0`` (air microstrip ``eps_r = 1.0``
    returns ``eps_eff = 1.0`` exactly).
    """
    u = max(1e-5, float(w_over_h))
    er = max(1.0, float(eps_r))
    if er <= 1.0 + 1e-12:
        eps_eff = 1.0
    else:
        a = (
            1.0
            + (1.0 / 49.0) * math.log((u**4 + (u / 52.0) ** 2) / (u**4 + 0.432))
            + (1.0 / 18.7) * math.log(1.0 + (u / 18.1) ** 3)
        )
        b = 0.564 * ((er - 0.9) / (er + 3.0)) ** 0.053
        eps_eff = 0.5 * (er + 1.0) + 0.5 * (er - 1.0) * (1.0 + 10.0 / u) ** (-a * b)

    f_u = 6.0 + (2.0 * math.pi - 6.0) * math.exp(-((30.666 / u) ** 0.7528))
    z0_air = (376.730313668 / (2.0 * math.pi)) * math.log(
        f_u / u + math.sqrt(1.0 + (2.0 / u) ** 2)
    )
    return z0_air / math.sqrt(eps_eff), eps_eff


def synthesize_microstrip_line(
    z_target_ohm: float,
    freq_hz: float,
    *,
    eps_r: float = 3.55,
    substrate_h_mm: float = 0.508,
    electrical_length_deg: float = 90.0,
) -> dict[str, Any]:
    """Invert Hammerstad–Jensen by bisection to synthesize microstrip W & L [mm]."""
    zt = max(5.0, min(250.0, float(z_target_ohm)))
    er = max(1.0, float(eps_r))
    h_mm = max(0.02, float(substrate_h_mm))

    # Z0(u) is strictly monotonically decreasing with u = W/h.
    lo_u, hi_u = 1e-3, 80.0
    for _ in range(64):
        mid = math.sqrt(lo_u * hi_u)
        z_mid, _ = hammerstad_microstrip_z0(mid, er)
        if z_mid > zt:
            lo_u = mid
        else:
            hi_u = mid
    u_opt = math.sqrt(lo_u * hi_u)
    z_actual, eps_eff = hammerstad_microstrip_z0(u_opt, er)
    lam_g_mm = (C0 / float(freq_hz)) * 1000.0 / math.sqrt(eps_eff)
    length_mm = lam_g_mm * (float(electrical_length_deg) / 360.0)
    return {
        "z_target_ohm": round(zt, 2),
        "z_achieved_ohm": round(z_actual, 2),
        "eps_r": round(er, 3),
        "eps_eff": round(eps_eff, 4),
        "substrate_h_mm": round(h_mm, 3),
        "width_mm": round(u_opt * h_mm, 3),
        "w_over_h": round(u_opt, 4),
        "electrical_length_deg": round(float(electrical_length_deg), 2),
        "length_mm": round(length_mm, 3),
        "guided_wavelength_mm": round(lam_g_mm, 3),
    }


def qwt_two_port_s(
    z_line_ohm: float,
    zref_ohm: float,
    *,
    electrical_length_deg: float = 90.0,
    loss_db: float = 0.0,
) -> tuple[complex, complex, complex, complex]:
    """Exact 2-port S-parameters (s11, s12, s21, s22) of a transmission-line section.

    Converted from the exact ABCD matrix ``[[cosh(γl), Z_c sinh(γl)],
    [sinh(γl)/Z_c, cosh(γl)]]`` referenced to ``zref_ohm``.
    """
    zc = float(z_line_ohm)
    z0 = float(zref_ohm)
    if zc <= 0.0 or z0 <= 0.0:
        raise ModelGuardError("line impedance and zref must be > 0 Ω")
    alpha_l = max(0.0, float(loss_db)) * (math.log(10.0) / 20.0)
    beta_l = math.radians(float(electrical_length_deg))
    gl = complex(alpha_l, beta_l)
    ch = cmath.cosh(gl)
    sh = cmath.sinh(gl)
    a_m = ch
    b_m = zc * sh
    c_m = sh / zc
    d_m = ch
    denom = a_m + b_m / z0 + c_m * z0 + d_m
    s11 = (a_m + b_m / z0 - c_m * z0 - d_m) / denom
    s21 = 2.0 / denom
    return s11, s21, s21, s11


def _build_taper_weights(
    n_ports: int,
    *,
    weights_spec: str | None = None,
    taper: str = "uniform",
    sll_db: float = 25.0,
    phase_step_deg: float = 0.0,
) -> np.ndarray:
    """Return complex unit-norm corporate excitation vector ``w`` (``||w||_2 = 1``)."""
    if weights_spec is not None and str(weights_spec).strip():
        raw = parse_weights_string(str(weights_spec), n_ports)
        vec = np.asarray(raw, dtype=np.complex128)
    else:
        t_key = str(taper or "uniform").strip().lower()
        if t_key not in VALID_CORPORATE_TAPERS:
            raise ModelGuardError(
                f"unknown taper {taper!r}; expected one of {VALID_CORPORATE_TAPERS}"
            )
        if t_key == "uniform":
            amps = np.ones(n_ports, dtype=np.float64)
        elif t_key == "taylor":
            amps = taylor_line_weights(n_ports, sll_db=float(sll_db))
        elif t_key == "chebyshev":
            amps = chebyshev_weights(n_ports, sll_db=float(sll_db))
        else:
            amps = cosine_pedestal_weights(n_ports, pedestal=0.35)
        phases = np.radians(float(phase_step_deg) * np.arange(n_ports, dtype=np.float64))
        vec = amps * np.exp(1j * phases)

    norm = float(np.linalg.norm(vec))
    if not math.isfinite(norm) or norm <= 0.0:
        raise ModelGuardError("corporate feed weights must have non-zero norm")
    return vec / norm


def _apply_excitations_to_doc(
    doc: AntennaDocument,
    port_voltages: np.ndarray,
) -> AntennaDocument:
    """Return a copy of ``doc`` with coupled terminal voltages/phases applied."""
    dd = doc.to_dict()
    mag_max = float(np.max(np.abs(port_voltages)))
    scale = (1.0 / mag_max) if mag_max > 0.0 else 1.0
    v_norm = port_voltages * scale

    if doc.has_surface:
        surf = dd["antennas"][0]["surface"]
        if surf.get("template") == "imported_mesh":
            old_feeds = list(surf.get("feeds") or [])
            if len(old_feeds) != len(v_norm):
                raise ModelGuardError(
                    f"feed count mismatch: document has {len(old_feeds)}, got {len(v_norm)}"
                )
            new_feeds: list[dict[str, Any]] = []
            for fspec, vk in zip(old_feeds, v_norm, strict=True):
                amp = float(abs(vk))
                if amp <= 1e-9:
                    continue
                new_feeds.append(
                    {
                        "edge_idx": int(fspec["edge_idx"]),
                        "voltage_v": round(amp, 6),
                        "phase_deg": round(float(math.degrees(cmath.phase(vk))), 4),
                    }
                )
            if not new_feeds:
                raise ModelGuardError("at least one corporate-fed port must remain active")
            surf["feeds"] = new_feeds
            return AntennaDocument.from_dict(dd)
        raise ModelGuardError(
            "apply_out_path on parametric 3D surface templates requires an imported_mesh "
            "or wire array (parametric templates compute port phases from their template "
            "parameters); use the returned coupled voltages/S-matrix summary directly"
        )

    idx = 0
    for ant in dd["antennas"]:
        for src in ant.get("sources") or []:
            vk = v_norm[idx]
            src["voltage_v"] = round(float(abs(vk)), 6)
            src["phase_deg"] = round(float(math.degrees(cmath.phase(vk))), 4)
            idx += 1
    if idx != len(v_norm):
        raise ModelGuardError(
            f"source count mismatch: document has {idx}, got {len(v_norm)}"
        )
    return AntennaDocument.from_dict(dd)


def synthesize_corporate_feed(
    doc: AntennaDocument,
    freq_hz: float,
    *,
    topology: str = "wilkinson",
    zref_ohm: float | None = None,
    weights: str | None = None,
    taper: str = "uniform",
    sll_db: float = 25.0,
    phase_step_deg: float = 0.0,
    branch_qwt_z_ohm: float | str | None = None,
    qwt_design_freq_hz: float | None = None,
    feedline_loss_db: float = 0.0,
    eps_r: float = 3.55,
    substrate_h_mm: float = 0.508,
    backend: str = "auto",
) -> tuple[dict[str, Any], AntennaDocument | None]:
    """Cascade a corporate feed network with ``doc``'s full-wave ``[S_ant]`` matrix.

    Parameters
    ----------
    doc
        Multi-port antenna document (``N >= 2`` ports: wire array, parametric
        multi-port surface array, or imported CAD mesh).
    freq_hz
        Analysis frequency [Hz].
    topology
        ``"wilkinson"`` (isolated matched binary/N-way Wilkinson divider tree),
        ``"t_junction"`` (lossless/low-loss reactive corporate T-junction,
        re-scatters unbalanced reflections), or ``"reactive_qwt"`` (reactive
        T-junction + automatic per-branch quarter-wave impedance transformer).
    zref_ohm
        Common-port system impedance [Ω] (defaults to ``doc.setup.zref_ohm``).
    weights
        Optional explicit per-port complex weight string ``"1@0deg,..."``.
    taper
        Amplitude taper preset when ``weights`` is omitted: ``uniform``,
        ``taylor``, ``chebyshev``, or ``cosine_pedestal``.
    sll_db
        Target sidelobe level [dB] for ``taylor`` / ``chebyshev`` tapers.
    phase_step_deg
        Progressive inter-port phase increment [deg] when ``weights`` is omitted.
    branch_qwt_z_ohm
        Optional per-branch quarter-wave transformer impedance [Ω], or
        ``"auto"`` to synthesize ``Z_qwt = sqrt(Z0 * mean(Re(Z_active)))``.
    qwt_design_freq_hz
        Center frequency [Hz] at which the quarter-wave transformers are 90°
        (defaults to ``freq_hz``; set differently to evaluate off-band dispersion).
    feedline_loss_db
        One-way insertion loss [dB] of the corporate microstrip / coax tree.
    eps_r, substrate_h_mm
        Substrate dielectric constant and thickness [mm] for Hammerstad–Jensen
        physical microstrip synthesis dimensions.
    backend
        Solver backend (``"auto"`` selects ``rwg_surface`` for surface docs and
        ``galerkin_pws`` for wire docs).

    Returns
    -------
    (report_dict, applied_doc_or_None)
        Full engineering report plus an updated :class:`AntennaDocument` with
        coupled terminal voltages applied (when the document allows direct
        per-port voltage editing, i.e., wire arrays and ``imported_mesh`` CAD).
    """
    topo = str(topology or "wilkinson").strip().lower()
    if topo not in VALID_CORPORATE_TOPOLOGIES:
        raise ModelGuardError(
            f"unknown corporate feed topology {topology!r}; "
            f"expected one of {VALID_CORPORATE_TOPOLOGIES}"
        )
    f_hz = float(freq_hz)
    if not math.isfinite(f_hz) or f_hz <= 0.0:
        raise ModelGuardError("freq_hz must be finite and > 0")
    z0 = float(zref_ohm) if zref_ohm is not None else float(doc.setup.zref_ohm)
    if not math.isfinite(z0) or z0 <= 0.0:
        raise ModelGuardError("zref_ohm must be finite and > 0")

    n_ports = count_document_ports(doc)
    if n_ports < 2:
        raise ModelGuardError(
            f"corporate feed synthesis requires a multi-port antenna (>= 2 ports), "
            f"got {n_ports}"
        )

    bname = str(backend or "auto").strip().lower()
    if bname == "auto":
        bname = "rwg_surface" if doc.has_surface else "galerkin_pws"

    loss_db = max(0.0, float(feedline_loss_db))
    t_feed = 10.0 ** (-loss_db / 20.0)

    # 1. Full-wave N-port S-parameter matrix of the coupled antenna array
    w_vec = _build_taper_weights(
        n_ports,
        weights_spec=weights,
        taper=taper,
        sll_db=sll_db,
        phase_step_deg=phase_step_deg,
    )
    sp = compute_s_params(
        doc,
        f_hz,
        backend_name=bname,
        weights=w_vec.tolist(),
    )
    z_ant = np.asarray(sp.z_port, dtype=np.complex128)
    if abs(z0 - float(sp.zref_ohm)) < 1e-12:
        s_ant = np.asarray(sp.s_params, dtype=np.complex128)
    else:
        eye_z = z0 * np.eye(n_ports, dtype=np.complex128)
        s_ant = np.linalg.solve(z_ant + eye_z, z_ant - eye_z)

    # Baseline active impedance at the target weights before matching
    gamma_act_base = s_ant @ w_vec
    z_act_base = np.array(
        [
            _zin_from_gamma(complex(g / wk), z0) if abs(wk) > 1e-12 else complex(z_ant[i, i])
            for i, (g, wk) in enumerate(zip(gamma_act_base, w_vec, strict=True))
        ],
        dtype=np.complex128,
    )

    # 2. Optional per-branch quarter-wave impedance transformer cascade
    use_qwt = False
    z_qwt: float | None = None
    qwt_mode = "none"
    if topo == "reactive_qwt" and branch_qwt_z_ohm is None:
        branch_qwt_z_ohm = "auto"

    if isinstance(branch_qwt_z_ohm, str):
        tok = branch_qwt_z_ohm.strip().lower()
        if tok in ("auto", "optimal"):
            active_rs = [
                float(z_act_base[i].real)
                for i in range(n_ports)
                if abs(w_vec[i]) > 1e-9
                and math.isfinite(z_act_base[i].real)
                and z_act_base[i].real > 1.0
            ]
            r_ref = float(np.mean(active_rs)) if active_rs else z0
            z_qwt = max(15.0, min(160.0, math.sqrt(z0 * r_ref)))
            use_qwt = True
            qwt_mode = "auto"
        elif tok in ("", "none", "off"):
            use_qwt = False
        else:
            z_qwt = float(tok)
            use_qwt = z_qwt > 0.0
            qwt_mode = "manual"
    elif branch_qwt_z_ohm is not None and float(branch_qwt_z_ohm) > 0.0:
        z_qwt = float(branch_qwt_z_ohm)
        use_qwt = True
        qwt_mode = "manual"

    f_qwt = float(qwt_design_freq_hz) if qwt_design_freq_hz is not None else f_hz
    qwt_theta_deg = 90.0 * (f_hz / max(1.0, f_qwt))

    eye_n = np.eye(n_ports, dtype=np.complex128)
    if use_qwt and z_qwt is not None:
        s11_q, s12_q, s21_q, s22_q = qwt_two_port_s(
            z_qwt, z0, electrical_length_deg=qwt_theta_deg, loss_db=0.0
        )
        s_aa = s11_q * eye_n
        s_ab = s12_q * eye_n
        s_ba = s21_q * eye_n
        s_bb = s22_q * eye_n
        inv_q = np.linalg.solve(eye_n - s_bb @ s_ant, eye_n)
        s_eff = s_aa + s_ab @ s_ant @ inv_q @ s_ba
    else:
        s_ba = eye_n
        s_bb = np.zeros((n_ports, n_ports), dtype=np.complex128)
        inv_q = eye_n
        s_eff = s_ant

    # 3. Corporate divider scattering matrix [S_net] cascaded with [S_eff]
    #    Common input port 0 -> N divider output branches.
    u_mag = np.abs(w_vec)
    d_phase = np.diag(np.where(u_mag > 1e-12, w_vec / np.where(u_mag > 1e-12, u_mag, 1.0), 1.0))

    s_00 = 0.0 + 0.0j
    s_21 = t_feed * w_vec  # shape (N,)
    s_12 = t_feed * w_vec  # reciprocal: S_0k = S_k0

    if topo == "wilkinson":
        # Ideal isolated matched N-way Wilkinson corporate tree: S_22^net = 0
        s_22 = np.zeros((n_ports, n_ports), dtype=np.complex128)
    else:
        # Unitary reactive corporate T-junction divider (Pozar §7.2):
        # S_22^net = t_feed^2 * D * (u u^T - I) * D
        s_22 = (t_feed**2) * (d_phase @ (np.outer(u_mag, u_mag) - eye_n) @ d_phase)

    # Exact Redheffer solution for incident/reflected waves at divider branches
    a_branch = np.linalg.solve(eye_n - s_22 @ s_eff, s_21)
    b_branch = s_eff @ a_branch
    b_0 = complex(s_00 + np.dot(s_12, b_branch))

    # Back-project waves through per-branch quarter-wave transformers to antenna ports
    a_ant = inv_q @ (s_ba @ a_branch)
    b_ant = s_ant @ a_ant
    v_ant = math.sqrt(z0) * (a_ant + b_ant)

    # 4. Exact common-port metrics & power conservation accounting
    z_in_common = _zin_from_gamma(b_0, z0)
    swr_common = swr_from_zin(z_in_common, z0)
    s11_common_db = 20.0 * math.log10(max(1e-15, abs(b_0)))

    p_refl_common = float(abs(b_0) ** 2)
    p_del_ant = float(
        np.real(np.vdot(a_ant, a_ant) - np.vdot(b_ant, b_ant))
    )
    p_del_ant = max(0.0, p_del_ant)

    if topo == "wilkinson":
        # Reflected power entering divider outputs that does NOT exit port 0
        # is dissipated in the Wilkinson isolation resistors (after reverse line loss).
        p_ret_at_div = float(np.real(np.vdot(b_branch, b_branch)))
        p_coherent_before_rev_loss = float(abs(np.dot(w_vec, b_branch)) ** 2)
        p_iso = max(0.0, p_ret_at_div - p_coherent_before_rev_loss)
    else:
        p_iso = 0.0

    p_feedline_loss = max(0.0, 1.0 - p_refl_common - p_del_ant - p_iso)
    comb_eff_pct = (
        100.0 * p_del_ant / max(1e-15, 1.0 - p_refl_common)
        if p_refl_common < 1.0 - 1e-12
        else 0.0
    )
    total_eff_pct = 100.0 * p_del_ant
    iso_loss_db = (
        -10.0 * math.log10(max(1e-15, 1.0 - p_iso))
        if p_iso < 1.0 - 1e-12
        else 99.0
    )

    # 5. Per-port breakdown
    per_port: list[dict[str, Any]] = []
    for i in range(n_ports):
        p_i = float(abs(a_ant[i]) ** 2 - abs(b_ant[i]) ** 2)
        g_i = complex(b_ant[i] / a_ant[i]) if abs(a_ant[i]) > 1e-15 else 0.0j
        z_i = _zin_from_gamma(g_i, z0)
        per_port.append(
            {
                "port": i + 1,
                "target_weight_mag": round(float(abs(w_vec[i])), 4),
                "target_weight_phase_deg": round(float(math.degrees(cmath.phase(w_vec[i]))), 2),
                "coupled_voltage_mag": round(float(abs(v_ant[i])), 5),
                "coupled_voltage_phase_deg": round(float(math.degrees(cmath.phase(v_ant[i]))), 2),
                "delivered_power_frac": round(p_i, 5),
                "active_swr": _jfloat(swr_from_zin(z_i, z0)),
                "active_zin_ohm": _jcomplex(z_i),
            }
        )

    # 6. Physical microstrip synthesis table (Hammerstad–Jensen)
    n_stages = max(1, int(math.ceil(math.log2(n_ports))))
    z_split_qwt = math.sqrt(2.0) * z0  # 70.71 Ω for 2-way binary stage
    microstrip_synth: dict[str, Any] = {
        "substrate_eps_r": round(float(eps_r), 3),
        "substrate_h_mm": round(float(substrate_h_mm), 3),
        "binary_stages": n_stages,
        "trunk_50_line": synthesize_microstrip_line(
            z0, f_hz, eps_r=eps_r, substrate_h_mm=substrate_h_mm, electrical_length_deg=90.0
        ),
        "stage_qwt_branch": synthesize_microstrip_line(
            z_split_qwt,
            f_hz,
            eps_r=eps_r,
            substrate_h_mm=substrate_h_mm,
            electrical_length_deg=90.0,
        ),
    }
    if topo == "wilkinson":
        microstrip_synth["wilkinson_r_iso_ohm"] = round(2.0 * z0, 2)
    else:
        microstrip_synth["t_junction_branch_z_ohm"] = round(2.0 * z0, 2)
        microstrip_synth["t_junction_branch_line"] = synthesize_microstrip_line(
            2.0 * z0, f_hz, eps_r=eps_r, substrate_h_mm=substrate_h_mm, electrical_length_deg=90.0
        )
    if use_qwt and z_qwt is not None:
        microstrip_synth["port_qwt_transformer"] = synthesize_microstrip_line(
            z_qwt, f_qwt, eps_r=eps_r, substrate_h_mm=substrate_h_mm, electrical_length_deg=90.0
        )

    # 7. Optional applied document with coupled terminal voltages
    applied_doc: AntennaDocument | None = None
    try:
        applied_doc = _apply_excitations_to_doc(doc, v_ant)
    except ModelGuardError:
        applied_doc = None

    # Worst mutual coupling from the underlying full-wave S-matrix
    off_diag = [
        20.0 * math.log10(max(1e-15, abs(s_ant[i, j])))
        for i in range(n_ports)
        for j in range(n_ports)
        if i != j
    ]
    max_sij_db = max(off_diag) if off_diag else None

    tarc_base = float(np.linalg.norm(s_ant @ w_vec))
    report: dict[str, Any] = {
        "ok": True,
        "freq_hz": f_hz,
        "topology": topo,
        "n_ports": n_ports,
        "zref_ohm": z0,
        "branch_qwt": {
            "enabled": use_qwt,
            "mode": qwt_mode,
            "z_qwt_ohm": round(z_qwt, 3) if z_qwt is not None else None,
            "design_freq_hz": f_qwt if use_qwt else None,
            "electrical_length_deg": round(qwt_theta_deg, 2) if use_qwt else None,
        },
        "common_port": {
            "zin_ohm": _jcomplex(z_in_common),
            "s11_db": _jfloat(s11_common_db),
            "gamma_mag": _jfloat(abs(b_0)),
            "swr": _jfloat(swr_common),
        },
        "power_budget": {
            "p_incident": 1.0,
            "p_reflected_common": round(p_refl_common, 6),
            "p_delivered_to_antennas": round(p_del_ant, 6),
            "p_dissipated_isolation_resistors": round(p_iso, 6),
            "p_dissipated_feedline_loss": round(p_feedline_loss, 6),
            "combiner_efficiency_pct": round(comb_eff_pct, 2),
            "total_efficiency_pct": round(total_eff_pct, 2),
            "isolation_loss_db": round(iso_loss_db, 3),
            "feedline_loss_db": round(loss_db, 3),
            "conservation_residual": abs(
                1.0 - (p_refl_common + p_del_ant + p_iso + p_feedline_loss)
            ),
        },
        "antenna_s_summary": {
            "max_mutual_coupling_db": _jfloat(max_sij_db),
            "tarc_base_db": _jfloat(20.0 * math.log10(max(1e-15, tarc_base))),
            "mean_base_active_r_ohm": _jfloat(
                float(np.mean([z.real for z in z_act_base]))
            ),
            "mean_base_active_x_ohm": _jfloat(
                float(np.mean([z.imag for z in z_act_base]))
            ),
        },
        "per_port": per_port,
        "microstrip_synthesis": microstrip_synth,
        "backend": bname,
    }
    return report, applied_doc
