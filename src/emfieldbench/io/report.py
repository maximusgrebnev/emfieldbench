"""M8 vector PDF dossier + PNG/SVG figures.

Bilingual (EN/RU) engineering report: model tables, fresh gated solve
results with full provenance, sweep curves, pattern cuts. The
"executive-summary page + vector plots via matplotlib PdfPages +
label-table localization" approach follows the FilterBench pdf_report
*pattern* (Apache-2.0, © FilterBench authors) — independent
implementation for antenna data, no code copied.

Self-verifying by construction: the PDF and figures are rendered from
ONE payload that ``collect_report_data`` computes with real gated
solves; ``--json`` prints that same payload, so the printed dossier and
the machine-readable answer can never drift apart.
"""
from __future__ import annotations

import datetime
import math
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from ..model.document import SCHEMA_ID, AntennaDocument
from ..model.hashing import document_model_hash

__all__ = ["collect_report_data", "write_pdf_report", "write_figures"]

_LANGS: dict[str, dict[str, str]] = {
    "en": {
        "banner": "EMFieldBench engineering report",
        "project": "Project", "freq": "Design frequency", "zref": "Zref",
        "ground": "Ground", "segments": "Segments (solve)",
        "model_hash": "Model hash", "formulation": "Formulation",
        "backend": "Backend", "generated": "Generated", "schema": "schema",
        "repro": "Reproduce with:",
        "wires": "Wires", "wl": "wire", "radius_mm": "r [mm]",
        "sources": "Sources", "loads": "Loads",
        "results": "Solve results (fresh gated solve, own provenance)",
        "zin": "Zin [ohm]", "swr": "SWR", "gain": "max gain [dBi]",
        "gain_dir": "max-gain direction (zen/az) [deg]", "fb": "F/B [dB]",
        "pwr": "P_rad / P_acc [W]", "balance": "power balance (rel)",
        "sweep": "Frequency sweep (Z, SWR)", "pattern": "Gain cuts [dBi]",
        "azcut": "azimuth cut, el = 0 deg", "elcut": "elevation cut, az = 0 deg",
        "unit_hz": "Hz", "unit_ohm": "ohm", "unit_v": "V", "unit_deg": "deg",
        "ax_freq": "f [MHz]", "ax_z": "Z [ohm]", "ax_swr": "SWR",
        "ax_gain": "gain [dBi]",
        "trust_hdr": "Engineering trust & validity envelope",
        "trust_badge": "Validity status",
        "conv_hdr": "Mesh convergence verification",
        "deferred": "3D pattern views: interactive in desktop GUI (docs/FEATURE_PARITY.md)",
    },
    "ru": {
        "banner": "Инженерный отчёт EMFieldBench",
        "project": "Проект", "freq": "Расчётная частота", "zref": "Zref",
        "ground": "Грунт", "segments": "Сегментов (решение)",
        "model_hash": "Хэш модели", "formulation": "Формулировка",
        "backend": "Метод", "generated": "Сформирован", "schema": "схема",
        "repro": "Повторить командой:",
        "wires": "Провода", "wl": "пров.", "radius_mm": "r [мм]",
        "sources": "Генераторы", "loads": "Нагрузки",
        "results": "Результаты (свежее контрольное решение)",
        "zin": "Zin [Ом]", "swr": "КСВ", "gain": "max усиление [dBi]",
        "gain_dir": "направление max (зен/аз) [град]", "fb": "F/B [дБ]",
        "pwr": "P_rad / P_acc [Вт]", "balance": "баланс мощности (отн.)",
        "sweep": "Частотная зависимость (Z, КСВ)",
        "pattern": "Диаграммы усиления [dBi]",
        "azcut": "срез азимут, el = 0 град", "elcut": "срез место, az = 0 град",
        "unit_hz": "Гц", "unit_ohm": "Ом", "unit_v": "В", "unit_deg": "град",
        "ax_freq": "f [МГц]", "ax_z": "Z [Ом]", "ax_swr": "КСВ",
        "ax_gain": "усиление [dBi]",
        "trust_hdr": "Достоверность расчёта и область применимости",
        "trust_badge": "Статус проверки",
        "conv_hdr": "Проверка сходимости сетки",
        "deferred": "3D-просмотры ДН: интерактивно в GUI (docs/FEATURE_PARITY.md)",
    },
}


def _norm_lang(lang: str | None) -> str:
    s = str(lang or "en").strip().lower()
    if s.startswith("ru"):
        return "ru"
    if s == "en":
        return "en"
    raise ValueError(f"unsupported report language {lang!r} (en | ru)")


def collect_report_data(
    doc: AntennaDocument,
    *,
    freq_hz: float | None = None,
    backend: str = "reference_dense",
    sweep_band: tuple[float, float] | None = None,
    sweep_points: int = 7,
    include_convergence: bool = False,
    convergence_factor: float = 1.4,
    precomputed_convergence: dict | None = None,
) -> dict:
    """Compute every number the dossier shows — one gated pass."""
    from ..analysis.convergence import verify_mesh_convergence
    from ..analysis.derived import gain_dbi, swr_from_zin
    from ..analysis.sweep import sweep_frequencies
    from ..analysis.trust import audit_validity_envelope
    from ..constants import ETA0
    from ..discretization.segment import discretize_document
    from ..fields.farfield import (
        _HORIZON_TOL_DEG,
        _directions,
        _spherical_bases_angles,
        compute_far_field,
        compute_surface_far_field,
        pattern_vector,
    )
    from ..solver import get_backend
    from ..solver.protocol import SolveProblem, SolverOptions

    freq = float(doc.meta.freq_hz if freq_hz is None else freq_hz)
    if not math.isfinite(freq) or freq <= 0.0:
        raise ValueError(f"report frequency must be finite and > 0, got {freq!r}")
    n_pts = int(sweep_points)
    if isinstance(sweep_points, bool) or n_pts < 1:
        raise ValueError(f"sweep_points must be an integer >= 1, got {sweep_points!r}")
    zref = float(doc.setup.zref_ohm)
    sol = get_backend(backend).solve(
        SolveProblem(document=doc, freq_hz=freq),
        SolverOptions(backend=backend, precision="fp64"))
    prov = sol.provenance
    assert prov is not None

    band = sweep_band if sweep_band is not None else (freq * 0.99, freq * 1.01)
    if (
        len(band) != 2
        or not (math.isfinite(band[0]) and math.isfinite(band[1]))
        or not (0.0 < band[0] < band[1])
    ):
        raise ValueError(f"sweep_band must be finite (f1, f2) with 0 < f1 < f2, got {band!r}")
    ds_sw = sweep_frequencies(
        doc, np.linspace(band[0], band[1], n_pts),
        backend_name=backend)

    eff_cur = sol.effective_currents()
    if doc.has_surface and not any(a.wires for a in doc.antennas):
        full_ff = compute_surface_far_field(
            doc,
            eff_cur,
            prov,
            freq_hz=freq,
            p_acc_w=float(sol.diagnostics.get("p_acc_w", 0.0)),
            rear_sector_deg=float(doc.setup.fb_rear_sector_deg),
        )
        p_acc = float(full_ff.extras["p_acc_w"])
        full_gain = gain_dbi(full_ff.e_theta, full_ff.e_phi, p_acc)
        full_gain_masked = np.where(np.asarray(full_ff.valid), full_gain, np.nan)
        az_mask = np.isclose(np.asarray(full_ff.zenith_deg), 90.0, atol=1e-9)
        az_angles = np.asarray(full_ff.azimuth_deg)[az_mask]
        az_gains = full_gain_masked[az_mask]
        el_zen = np.linspace(0.0, 180.0, 73)
        el_az = np.zeros(73)
        el_ff = compute_surface_far_field(
            doc,
            eff_cur,
            prov,
            freq_hz=freq,
            p_acc_w=p_acc,
            zenith_deg=el_zen,
            azimuth_deg=el_az,
            rear_sector_deg=float(doc.setup.fb_rear_sector_deg),
            precomputed_p_rad=(
                float(full_ff.extras["p_rad_w"]),
                full_ff.extras.get("p_rad_combined_w"),
            ),
        )
        el_gains = np.where(
            np.asarray(el_ff.valid),
            gain_dbi(el_ff.e_theta, el_ff.e_phi, p_acc),
            np.nan,
        )
    else:
        model = discretize_document(doc, freq)
        common = dict(zin=sol.zin, feed_segment=int(model.feeds[0].segment),
                      rear_sector_deg=float(doc.setup.fb_rear_sector_deg))
        # Full 5x5 deg sphere/upper-hemisphere grid for true global max gain,
        # direction, and F/B (a horizon-only cut reads nulls over ground planes).
        full_ff = compute_far_field(model, eff_cur, prov, **common)
        p_acc = float(full_ff.extras["p_acc_w"])
        full_gain = gain_dbi(full_ff.e_theta, full_ff.e_phi, p_acc)
        full_gain_masked = np.where(np.asarray(full_ff.valid), full_gain, np.nan)

        # Azimuth cut (el = 0 deg -> zenith = 90 deg) extracted directly from full_ff
        az_mask = np.isclose(np.asarray(full_ff.zenith_deg), 90.0, atol=1e-9)
        az_angles = np.asarray(full_ff.azimuth_deg)[az_mask]
        az_gains = full_gain_masked[az_mask]

        # Elevation cut (az = 0 deg, zenith = 0..180 deg at 2.5 deg) — no duplicate P_rad integral
        el_zen = np.linspace(0.0, 180.0, 73)
        el_az = np.zeros(73)
        el_rh = _directions(el_zen, el_az)
        el_nvec = pattern_vector(model, eff_cur, el_rh)
        el_th, el_ph = _spherical_bases_angles(el_zen, el_az)
        pref = -1j * model.k * ETA0 / (4.0 * math.pi)
        el_ft = pref * np.sum(el_nvec * el_th, axis=1)
        el_fp = pref * np.sum(el_nvec * el_ph, axis=1)
        el_valid = (
            el_zen <= 90.0 + _HORIZON_TOL_DEG
            if model.ground_mode in ("perfect", "real")
            else np.ones(73, dtype=bool)
        )
        el_gains = np.where(el_valid, gain_dbi(el_ft, el_fp, p_acc), np.nan)

    mg = full_ff.extras["max_gain_dbi"]
    validity = audit_validity_envelope(
        doc, freq, solution=sol, farfield_extras=dict(full_ff.extras)
    )
    conv_dict: dict | None = None
    if precomputed_convergence is not None:
        conv_dict = dict(precomputed_convergence)
    elif include_convergence:
        conv_rep = verify_mesh_convergence(
            doc,
            freq,
            backend=backend,
            factor=float(convergence_factor),
        )
        conv_dict = conv_rep.to_dict()

    out_payload = {
        "kind": "report",
        "generated_utc": datetime.datetime.now(
            datetime.UTC).isoformat(timespec="seconds"),
        "project": doc.meta.name,
        "schema": SCHEMA_ID,
        "model_hash": document_model_hash(doc),
        "formulation": prov.formulation,
        "backend": prov.backend,
        "freq_hz": freq,
        "zref_ohm": zref,
        "ground_mode": doc.ground.mode,
        "n_segments": int(sol.diagnostics.get("n_segments", 0)),
        "wires": [
            {"id": w.id,
             "p1": [w.p1.x, w.p1.y, w.p1.z],
             "p2": [w.p2.x, w.p2.y, w.p2.z],
             "radius_mm": w.radius_mm, "seg": int(w.seg)}
            for a in doc.antennas for w in a.wires],
        "sources": [
            {"wire": s.wire, "pulse": s.pulse, "v": s.voltage_v,
             "phase_deg": s.phase_deg}
            for a in doc.antennas for s in a.sources],
        "loads": [
            {"kind": ld.kind, "wire": ld.wire, "pulse": ld.pulse,
             "params": dict(ld.params)}
            for a in doc.antennas for ld in a.loads],
        "zin_re": sol.zin.real, "zin_im": sol.zin.imag,
        "swr": swr_from_zin(sol.zin, zref),
        "max_gain_dbi": mg,
        "max_gain_dir_deg": [full_ff.extras["max_gain_direction_zenith_deg"],
                             full_ff.extras["max_gain_direction_azimuth_deg"]],
        "fb_db": full_ff.extras["fb_db"],
        "p_rad_w": full_ff.extras["p_rad_w"],
        "p_acc_w": full_ff.extras["p_acc_w"],
        "power_balance_rel": full_ff.extras["power_balance_rel"],
        "validity_audit": validity.to_dict(),
        "mesh_convergence": conv_dict,
        "sweep": {"freq_hz": [p.freq_hz for p in ds_sw.points],
                  "r_ohm": [p.zin_ohm.real for p in ds_sw.points],
                  "x_ohm": [p.zin_ohm.imag for p in ds_sw.points],
                  "swr": [p.swr for p in ds_sw.points]},
        "cuts": {
            "azimuth": {"angle_deg": [float(a) for a in az_angles],
                        "gain_dbi": az_gains.tolist()},
            "elevation": {"angle_deg": [float(a) for a in el_zen],
                          "gain_dbi": el_gains.tolist()},
        },
        "provenance": {"solver": prov.solver, "precision": prov.precision,
                       "backend": prov.backend, "formulation": prov.formulation,
                       "model_hash": prov.model_hash,
                       "emfieldbench_version": prov.emfieldbench_version},
    }
    return out_payload


def _fig_sweep(payload: dict, lang: str):
    t = _LANGS[lang]
    fig = Figure(figsize=(8.27, 5.0))
    ax = fig.add_subplot(111)
    f = np.asarray(payload["sweep"]["freq_hz"]) / 1e6
    ax.plot(f, payload["sweep"]["r_ohm"], "o-", label="R")
    ax.plot(f, payload["sweep"]["x_ohm"], "s-", label="jX")
    ax.set_xlabel(t["ax_freq"])
    ax.set_ylabel(t["ax_z"])
    ax2 = ax.twinx()
    ax2.plot(f, payload["sweep"]["swr"], "^--", color="crimson",
             label=t["ax_swr"])
    ax2.set_ylabel(t["ax_swr"])
    ax.grid(True, alpha=0.3)
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [ln.get_label() for ln in lines], loc="best")
    ax.set_title(t["sweep"])
    return fig


def _fig_cuts(payload: dict, lang: str):
    t = _LANGS[lang]
    fig = Figure(figsize=(8.27, 5.0))
    for col, (key, lbl) in enumerate((("azimuth", t["azcut"]),
                                      ("elevation", t["elcut"]))):
        ax = fig.add_subplot(1, 2, col + 1)
        ax.plot(payload["cuts"][key]["angle_deg"],
                payload["cuts"][key]["gain_dbi"], "-")
        ax.set_xlabel(lbl)
        ax.set_ylabel(t["ax_gain"])
        ax.grid(True, alpha=0.3)
    fig.suptitle(t["pattern"])
    fig.tight_layout()
    return fig


def write_pdf_report(payload: dict, path: str | Path, *,
                     lang: str = "en") -> Path:
    """Render the dossier to vector PDF; returns the written path."""
    from matplotlib.backends.backend_pdf import PdfPages

    lang = _norm_lang(lang)
    t = _LANGS[lang]
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig1 = Figure(figsize=(8.27, 11.69))
    ax = fig1.add_subplot(111)
    ax.axis("off")

    state = {"y": 0.96}

    def line(s: str, size: float = 10, bold: bool = False,
             step: float | None = None) -> None:
        ax.text(0.05, state["y"], s, fontsize=size,
                fontweight="bold" if bold else "normal")
        state["y"] -= step if step is not None else size * 0.0012 + 0.006

    line(f"{t['banner']} — {payload['project']}", 15, True, step=0.030)
    line(f"{t['generated']}: {payload['generated_utc']}  ·  "
         f"{t['schema']} {payload['schema']}", step=0.020)
    line(f"{t['freq']}: {payload['freq_hz']:.6g} {t['unit_hz']}   "
         f"{t['zref']}: {payload['zref_ohm']:g} {t['unit_ohm']}   "
         f"{t['ground']}: {payload['ground_mode']}   "
         f"{t['segments']}: {payload['n_segments']}", step=0.020)
    line(f"{t['formulation']}: {payload['formulation']}   "
         f"{t['backend']}: {payload['backend']}", step=0.012)
    line(f"{t['model_hash']}: {payload['model_hash']}", 8, step=0.022)

    line(t["results"], 12, True, step=0.018)
    line(f"{t['zin']}: {payload['zin_re']:+.4f}{payload['zin_im']:+.4f}j"
         f"    {t['swr']}: {payload['swr']:.4f}", step=0.014)
    g = payload["max_gain_dbi"]
    gd = payload["max_gain_dir_deg"]
    fb = payload["fb_db"]
    line(f"{t['gain']}: {g if g is None else f'{g:.3f}'}   "
         f"{t['gain_dir']}: {gd[0]} / {gd[1]}   "
         f"{t['fb']}: {fb if fb is None else f'{fb:.2f}'}", step=0.014)
    line(f"{t['pwr']}: {payload['p_rad_w']:.6e} / "
         f"{payload['p_acc_w']:.6e}   "
         f"{t['balance']}: {payload['power_balance_rel']:.3e}", step=0.020)

    va = payload.get("validity_audit")
    if isinstance(va, dict):
        line(t["trust_hdr"], 11, True, step=0.015)
        badge = va.get("badge_label", "TRUSTED")
        line(
            f"  {t['trust_badge']}: {badge}  "
            f"(fail={va.get('n_fail', 0)}, warn={va.get('n_warn', 0)}, "
            f"info={va.get('n_info', 0)})",
            9,
            step=0.012,
        )
        tkey = "title_ru" if lang == "ru" else "title_en"
        for fitem in (va.get("findings") or [])[:4]:
            if state["y"] < 0.08:
                break
            sev = str(fitem.get("severity", "info")).upper()
            line(f"  [{sev}] {fitem.get(tkey, fitem.get('code', ''))}", 8.5, step=0.011)
        state["y"] -= 0.006

    mc = payload.get("mesh_convergence")
    if isinstance(mc, dict) and state["y"] >= 0.10:
        line(t["conv_hdr"], 11, True, step=0.015)
        deltas = mc.get("deltas") or {}
        base_m = mc.get("baseline") or {}
        ref_m = mc.get("refined") or {}
        verdict = str(mc.get("verdict", "")).upper()
        dg = deltas.get("delta_gain_db")
        dar = deltas.get("delta_ar_db")
        pb_r = ref_m.get("power_balance_rel")
        bits = [
            f"{verdict}",
            f"{base_m.get('unknowns', '?')}->{ref_m.get('unknowns', '?')}",
            f"d|S11|={float(deltas.get('delta_s11_db', 0.0)):.2f} dB",
            f"dZin={float(deltas.get('delta_zin_rel', 0.0)) * 100:.1f}%",
        ]
        if dg is not None:
            bits.append(f"dGain={float(dg):.2f} dB")
        if dar is not None:
            bits.append(f"dAR={float(dar):.2f} dB")
        if pb_r is not None:
            bits.append(f"PB={float(pb_r) * 100:.2f}%")
        line("  " + "  |  ".join(bits), 8.5, step=0.016)

    line(t["wires"], 12, True, step=0.014)
    for w in payload["wires"]:
        p1 = ", ".join(f"{v:g}" for v in w["p1"])
        p2 = ", ".join(f"{v:g}" for v in w["p2"])
        if state["y"] < 0.05:
            break
        line(f"  {t['wl']} {w['id']}: ({p1}) -> ({p2})   "
             f"{t['radius_mm']}: {w['radius_mm']:g}   seg: {w['seg']}", 9,
             step=0.011)
    state["y"] -= 0.008
    if payload["sources"]:
        line(t["sources"], 12, True, step=0.014)
        for s in payload["sources"]:
            line(f"  w{s['wire']} {s['pulse']}: {s['v']:g} {t['unit_v']}, "
                 f"{s['phase_deg']:g} {t['unit_deg']}", 9, step=0.011)
    if payload["loads"]:
        line(t["loads"], 12, True, step=0.014)
        for ld in payload["loads"]:
            line(f"  w{ld['wire']} {ld['pulse']}: {ld['kind']} "
                 f"{ld['params']}", 9, step=0.011)
    state["y"] -= 0.010
    line(f"{t['repro']} emfieldbench report <project> "
         f"--backend {payload['backend']}", 9)
    ax.text(0.05, state["y"] - 0.012, t["deferred"], fontsize=8)

    meta = {
        "Title": f"{t['banner']} — {payload['project']}",
        "Author": "EMFieldBench",
        "CreationDate": datetime.datetime.now(datetime.UTC),
    }
    with PdfPages(out, metadata=meta) as pdf:
        pdf.savefig(fig1)
        pdf.savefig(_fig_sweep(payload, lang))
        pdf.savefig(_fig_cuts(payload, lang))
    return out


def write_figures(payload: dict, stem: str | Path, *,
                  fmt: str = "png", lang: str = "en") -> list[Path]:
    """Sweep + pattern-cut figures (png or svg — vector when svg)."""
    fmt = fmt.lower()
    if fmt not in ("png", "svg"):
        raise ValueError(f"fig format must be png or svg, got {fmt!r}")
    norm_lang = _norm_lang(lang)
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    written = []
    for name, fig in (("sweep", _fig_sweep(payload, norm_lang)),
                      ("pattern", _fig_cuts(payload, norm_lang))):
        out = stem.with_name(f"{stem.name}_{name}.{fmt}")
        fig.savefig(out, format=fmt)
        written.append(out)
    return written
