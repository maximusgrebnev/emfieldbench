"""Core 11 AFB-10 headless AI/MCP tools (pure NumPy/stdlib).

Every tool enforces EMFieldBench's guarded core, persists mutations
atomically via :func:`save_project`, and returns a JSON-serializable
envelope ``{"ok": True, ...}`` or ``{"ok": False, "error": ...,
"error_type": ...}`` — never raising through an MCP server or Copilot loop.
"""
from __future__ import annotations

import contextlib
import inspect
import math
from collections import Counter
from typing import Any

import numpy as np

from ..analysis.derived import (
    canonical_peak_index,
    fb_ratio_db,
    gain_dbi,
    polarization_summary_at,
    swr_from_zin,
)
from ..analysis.limits import evaluate_limits, parse_limits
from ..analysis.matching import match_series_ladder, match_series_reactance, pad_match
from ..analysis.optimizer import (
    SurfaceOptParam,
    WireCoordParam,
    optimize_surface,
    optimize_swr,
)
from ..analysis.sweep import sweep_frequencies
from ..core.revisions import commit_revision, create_branch
from ..discretization.segment import discretize_document
from ..fields.farfield import compute_far_field, compute_surface_far_field
from ..formulation.rwg import get_max_surface_rwg_edges
from ..formulation.rwg_meshes import SURFACE_PARAM_SPECS, build_surface_mesh_from_spec
from ..io.project import load_project, save_project
from ..model import builders
from ..model.document import SURFACE_TEMPLATES, AntennaDocument, ProjectFileError
from ..model.errors import ModelGuardError
from ..model.hashing import document_model_hash
from ..presets import all_presets, find_preset, preset_document
from ..solver import get_backend
from ..solver.protocol import SolveProblem, SolverOptions

__all__ = [
    "TEMPLATE_BUILDERS",
    "_err",
    "_jfloat",
    "_resolve_backend",
    "em_build_template",
    "em_check_limits",
    "em_inspect_project",
    "em_load_preset",
    "em_match",
    "em_optimize",
    "em_rev_branch",
    "em_rev_commit",
    "em_solve",
    "em_sweep",
    "em_update_geometry",
]


def _jfloat(value: Any) -> float | None:
    if value is None:
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _err(exc: BaseException, **extra: Any) -> dict[str, Any]:
    out: dict[str, Any] = {
        "ok": False,
        "error": str(exc),
        "error_type": type(exc).__name__,
    }
    out.update(extra)
    return out


def _is_native_surface(doc: AntennaDocument) -> bool:
    return bool(doc.has_surface and not any(a.wires for a in doc.antennas))


def _resolve_backend(doc: AntennaDocument, backend: str | None) -> str:
    b = str(backend or "galerkin_pws").strip() or "galerkin_pws"
    if _is_native_surface(doc):
        spec = doc.primary_surface
        sub = spec.substrate if spec is not None else None
        is_pmchwt = spec is not None and (
            spec.template == "dielectric_dra"
            or (sub is not None and sub.model == "pmchwt_3d")
        )
        is_25d = sub is not None and sub.model == "multilayer_25d"
        if is_pmchwt and b in ("galerkin_pws", "auto", "rwg_surface", ""):
            return "pmchwt_rwg"
        if is_25d and b in ("galerkin_pws", "auto", "rwg_surface", ""):
            return "multilayer_25d_mom"
        if b in ("galerkin_pws", "auto", ""):
            return "rwg_surface"
    return b


def _extract_surface_clamp_warnings(
    doc: AntennaDocument,
    meta: dict[str, Any] | None,
) -> tuple[list[str], dict[str, float]]:
    """Detect surface template parameters that were clamped or auto-adjusted when meshed."""
    if not isinstance(meta, dict):
        return [], {}
    spec = doc.primary_surface
    if spec is None or str(spec.template or "").strip().lower() == "imported_mesh":
        return [], {}

    warnings_out: list[str] = []
    effective: dict[str, float] = {}
    seen: set[str] = set()

    clamped_meta = meta.get("clamped_params")
    if isinstance(clamped_meta, dict):
        for pname, info in clamped_meta.items():
            if not isinstance(info, dict):
                continue
            req = info.get("requested")
            eff = info.get("effective")
            reason = str(info.get("reason") or "").strip()
            if eff is not None:
                with contextlib.suppress(TypeError, ValueError):
                    effective[str(pname)] = float(eff)
            msg = f"surface param '{pname}' adjusted ({req} -> {eff})"
            if reason:
                msg += f": {reason}"
            warnings_out.append(msg)
            seen.add(str(pname))

    req_params = dict(spec.params or {})
    for pname, raw_req in req_params.items():
        if pname in seen or pname not in meta:
            continue
        raw_eff = meta.get(pname)
        if isinstance(raw_req, bool) or isinstance(raw_eff, bool):
            continue
        try:
            f_req = float(raw_req)
            f_eff = float(raw_eff)
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(f_req) and math.isfinite(f_eff)):
            continue
        if abs(f_eff - f_req) > max(1e-6, 1e-3 * abs(f_req)):
            effective[str(pname)] = f_eff
            warnings_out.append(
                f"surface param '{pname}' was clamped/adjusted during meshing "
                f"(requested {f_req:.6g}, effective {f_eff:.6g})"
            )
    return warnings_out, effective


def _validate_doc_guards(doc: AntennaDocument) -> list[str]:
    audit_res = doc.audit()
    errors = audit_res[0] if isinstance(audit_res, tuple) else audit_res.errors
    if errors:
        raise ModelGuardError("; ".join(str(e) for e in errors))
    if _is_native_surface(doc):
        spec = doc.primary_surface
        if spec is None:
            raise ModelGuardError("surface document missing primary_surface")
        _v, _t, _e, _f, meta = build_surface_mesh_from_spec(spec, float(doc.meta.freq_hz))
        clamp_warnings, _eff = _extract_surface_clamp_warnings(doc, meta)
        return clamp_warnings
    discretize_document(doc, float(doc.meta.freq_hz))
    return []


TEMPLATE_BUILDERS: dict[str, Any] = {
    "dipole": builders.build_dipole,
    "loop": builders.build_loop,
    "vertical": builders.build_vertical,
    "yagi": builders.build_yagi,
    "vquad": builders.build_vquad,
    "triangle": builders.build_triangle,
    "fan": builders.build_fan,
    "gp": builders.build_gp,
    "inverted_v": builders.build_inverted_v,
    "inverted_l": builders.build_inverted_l,
    "moxon": builders.build_moxon,
    "quad": builders.build_quad,
    "biquad": builders.build_biquad,
    "corner_reflector": builders.build_corner_reflector,
    "circle": builders.build_circle,
    "ellipse": builders.build_ellipse,
    "star": builders.build_star,
    "spiral": builders.build_spiral,
    "parabolic": builders.build_parabolic,
    "conical": builders.build_conical,
    "spherical": builders.build_spherical,
    "vbeam": builders.build_vbeam,
    "rhombic": builders.build_rhombic,
    "collinear": builders.build_collinear,
    "jpole": builders.build_jpole,
    "folded_dipole": builders.build_folded_dipole,
    "ocfd": builders.build_ocfd,
    "lpda": builders.build_lpda,
    "qfh": builders.build_qfh,
    "cloverleaf": builders.build_cloverleaf,
    "phased_array": builders.build_phased_array,
    "reflectarray": builders.build_reflectarray,
    "surface": builders.build_surface,
}


def _bw_at_swr_hz(
    freqs_hz: np.ndarray, swr: np.ndarray, swr_limit: float = 2.0
) -> float:
    """Exact contiguous SWR-threshold bandwidth [Hz] containing the min-SWR point."""
    f = np.asarray(freqs_hz, dtype=float)
    s = np.asarray(swr, dtype=float)
    lim = float(swr_limit)
    if f.size < 2 or not (math.isfinite(lim) and lim >= 1.0):
        return 0.0
    s_clean = np.where(np.isfinite(s), s, np.inf)
    idx_min = int(np.argmin(s_clean))
    if not math.isfinite(float(s_clean[idx_min])) or float(s_clean[idx_min]) > lim:
        return 0.0

    # Walk left from idx_min while <= lim
    li = idx_min
    while li > 0 and float(s_clean[li - 1]) <= lim:
        li -= 1
    if li > 0 and math.isfinite(float(s_clean[li - 1])):
        s_out, s_in = float(s_clean[li - 1]), float(s_clean[li])
        frac = (lim - s_in) / max(s_out - s_in, 1e-12)
        f_lo = float(f[li]) - frac * (float(f[li]) - float(f[li - 1]))
    else:
        f_lo = float(f[li])

    # Walk right from idx_min while <= lim
    ri = idx_min
    while ri < f.size - 1 and float(s_clean[ri + 1]) <= lim:
        ri += 1
    if ri < f.size - 1 and math.isfinite(float(s_clean[ri + 1])):
        s_in, s_out = float(s_clean[ri]), float(s_clean[ri + 1])
        frac = (lim - s_in) / max(s_out - s_in, 1e-12)
        f_hi = float(f[ri]) + frac * (float(f[ri + 1]) - float(f[ri]))
    else:
        f_hi = float(f[ri])
    return max(0.0, f_hi - f_lo)


def _bw_2to1_hz(freqs_hz: np.ndarray, swr: np.ndarray) -> float:
    """Exact contiguous 2:1-SWR bandwidth [Hz] containing the min-SWR point."""
    return _bw_at_swr_hz(freqs_hz, swr, swr_limit=2.0)


def _document_extent_mm(
    doc: AntennaDocument,
    freq_hz: float,
    *,
    prebuilt_verts: np.ndarray | None = None,
) -> dict[str, list[float]] | None:
    """Compute physical 3D bounding box & extent [mm] for wires, surfaces, or CAD meshes."""
    try:
        pts: np.ndarray | None = None
        if prebuilt_verts is not None and len(prebuilt_verts) > 0:
            pts = np.asarray(prebuilt_verts, dtype=float)
        elif _is_native_surface(doc) and doc.primary_surface is not None:
            spec = doc.primary_surface
            if (
                str(spec.template or "").strip().lower() == "imported_mesh"
                and spec.vertices_m
            ):
                pts = np.asarray(spec.vertices_m, dtype=float)
            else:
                v_m, _t, _e, _f, _meta = build_surface_mesh_from_spec(
                    spec, float(doc.meta.freq_hz)
                )
                if len(v_m) > 0:
                    pts = np.asarray(v_m, dtype=float)
        else:
            scale = (
                299_792_458.0 / max(float(freq_hz), 1.0)
                if str(getattr(doc.meta, "unit_mode", "m")).strip().lower() == "lambda"
                else 1.0
            )
            coords: list[list[float]] = []
            for ant in doc.antennas:
                for w in ant.wires:
                    coords.append(
                        [
                            float(w.p1.x) * scale,
                            float(w.p1.y) * scale,
                            float(w.p1.z) * scale,
                        ]
                    )
                    coords.append(
                        [
                            float(w.p2.x) * scale,
                            float(w.p2.y) * scale,
                            float(w.p2.z) * scale,
                        ]
                    )
            if coords:
                pts = np.asarray(coords, dtype=float)
        if pts is None or pts.ndim != 2 or pts.shape[0] == 0 or pts.shape[1] < 3:
            return None
        vmin = pts[:, :3].min(axis=0) * 1000.0
        vmax = pts[:, :3].max(axis=0) * 1000.0
        ext = vmax - vmin
        return {
            "bbox_min_mm": [round(float(x), 3) for x in vmin],
            "bbox_max_mm": [round(float(x), 3) for x in vmax],
            "extent_mm": [round(float(x), 3) for x in ext],
        }
    except Exception:  # noqa: BLE001
        return None


def _solve_single_point(
    doc: AntennaDocument,
    *,
    freq_hz: float | None = None,
    backend: str = "galerkin_pws",
    include_farfield: bool = True,
) -> dict[str, Any]:
    freq = float(doc.meta.freq_hz if freq_hz is None else freq_hz)
    if not (math.isfinite(freq) and freq > 0.0):
        raise ValueError(f"freq_hz must be finite and > 0, got {freq_hz!r}")
    eff_backend = _resolve_backend(doc, backend)
    b = get_backend(eff_backend)
    sol = b.solve(
        SolveProblem(document=doc, freq_hz=freq),
        SolverOptions(backend=eff_backend, precision="fp64"),
    )
    zin = complex(sol.zin)
    zref = float(doc.setup.zref_ohm)
    swr = float(swr_from_zin(zin, zref))

    max_gain: float | None = None
    max_dir: dict[str, float] | None = None
    fb_val: float | None = None
    p_bal: float | None = None
    pol_info: dict[str, Any] | None = None

    if include_farfield:
        upper = doc.ground.mode in ("perfect", "real")
        zen_axis = np.arange(0.0, (90.0 if upper else 180.0) + 1e-9, 5.0)
        az_axis = np.arange(0.0, 360.0, 5.0)
        zz, aa = np.meshgrid(zen_axis, az_axis, indexing="ij")
        zen_flat = zz.ravel()
        az_flat = aa.ravel()

        if _is_native_surface(doc):
            ds = compute_surface_far_field(
                doc,
                sol.effective_currents(),
                sol.provenance,
                freq_hz=freq,
                p_acc_w=float(sol.diagnostics.get("p_acc_w", 0.0)),
                zenith_deg=zen_flat,
                azimuth_deg=az_flat,
                rear_sector_deg=float(doc.setup.fb_rear_sector_deg),
            )
        else:
            model = discretize_document(doc, freq)
            ds = compute_far_field(
                model,
                sol.effective_currents(),
                sol.provenance,
                zin=sol.zin,
                feed_segment=int(model.feeds[0].segment),
                zenith_deg=zen_flat,
                azimuth_deg=az_flat,
                rear_sector_deg=float(doc.setup.fb_rear_sector_deg),
            )
        p_acc = float(ds.extras.get("p_acc_w", 0.0) or 0.0)
        if p_acc > 0.0:
            ga = gain_dbi(ds.e_theta, ds.e_phi, p_acc)
            fin = np.isfinite(ga)
            if np.any(fin):
                _g_pk, idx = canonical_peak_index(ga, fin, zen_flat, az_flat)
                idx = int(idx)
                max_gain = _jfloat(ga[idx])
                max_dir = {
                    "zenith": float(zen_flat[idx]),
                    "azimuth": float(az_flat[idx]),
                }
                if "fb_db" in ds.extras:
                    fb_raw = ds.extras.get("fb_db")
                else:
                    th_r = np.deg2rad(zen_flat)
                    ph_r = np.deg2rad(az_flat)
                    rhats = np.column_stack(
                        (
                            np.sin(th_r) * np.cos(ph_r),
                            np.sin(th_r) * np.sin(ph_r),
                            np.cos(th_r),
                        )
                    )
                    fb_raw = fb_ratio_db(
                        ga,
                        fin,
                        rhats,
                        rear_sector_deg=float(doc.setup.fb_rear_sector_deg),
                        forward_index=idx,
                    )
                fb_val = _jfloat(fb_raw)
                ps = polarization_summary_at(ds.e_theta, ds.e_phi, p_acc, idx)
                pol_info = {
                    "sense": str(ps.get("sense") or ""),
                    "ar_db": _jfloat(ps.get("ar_db")),
                    "g_rhcp_dbic": _jfloat(ps.get("g_rhcp_dbic")),
                    "g_lhcp_dbic": _jfloat(ps.get("g_lhcp_dbic")),
                    "g_v_dbi": _jfloat(ps.get("g_v_dbi")),
                    "g_h_dbi": _jfloat(ps.get("g_h_dbi")),
                    "xpd_cp_db": _jfloat(ps.get("xpd_cp_db")),
                }
        p_bal = _jfloat(ds.extras.get("power_balance_rel"))

    diag = sol.diagnostics or {}
    is_surf_sol = bool(diag.get("is_surface", _is_native_surface(doc)))
    if is_surf_sol:
        n_edges = int(diag.get("n_edges", diag.get("n_segments", 0)) or 0)
        n_ports = int(diag.get("n_sources", 1) or 1)
        n_feed_edges = sum(
            len(ant.surface.feeds or ())
            for ant in doc.antennas
            if ant.surface is not None
        )
        mesh_info: dict[str, Any] = {
            "is_surface": True,
            "surface_template": str(diag.get("surface_template") or ""),
            "n_triangles": int(diag.get("n_triangles", 0) or 0),
            "n_rwg_edges": n_edges,
            "max_rwg_edges": int(get_max_surface_rwg_edges()),
            "n_sources": n_ports,
            "n_ports": n_ports,
            "solve_residual_rel": _jfloat(diag.get("solve_residual_rel")),
        }
        if n_feed_edges > n_ports:
            mesh_info["n_feed_edges"] = int(n_feed_edges)
    else:
        mesh_info = {
            "is_surface": False,
            "n_wires": int(diag.get("n_wires", 0) or 0),
            "n_segments": int(diag.get("n_segments", 0) or 0),
            "n_sources": int(diag.get("n_sources", 1) or 1),
            "solve_residual_rel": _jfloat(diag.get("solve_residual_rel")),
        }

    prov = {
        "backend": getattr(sol.provenance, "backend", eff_backend),
        "formulation": getattr(sol.provenance, "formulation", ""),
        "precision": getattr(sol.provenance, "precision", "fp64"),
        "model_hash": document_model_hash(doc),
    }
    mismatch_loss_db: float | None = None
    realized_gain_dbi: float | None = None
    if math.isfinite(swr) and swr >= 1.0:
        gamma = (swr - 1.0) / (swr + 1.0)
        m_eff = max(1e-12, 1.0 - gamma * gamma)
        mismatch_loss_db = _jfloat(10.0 * math.log10(m_eff))
        if max_gain is not None and mismatch_loss_db is not None:
            realized_gain_dbi = _jfloat(max_gain + mismatch_loss_db)
    ext_info = _document_extent_mm(doc, freq)
    out_sol: dict[str, Any] = {
        "ok": True,
        "freq_hz": freq,
        "zref_ohm": zref,
        "zin_ohm": {"re": _jfloat(zin.real), "im": _jfloat(zin.imag)},
        "swr": _jfloat(swr),
        "mismatch_loss_db": mismatch_loss_db,
        "max_gain_dbi": max_gain,
        "realized_gain_dbi": realized_gain_dbi,
        "max_gain_dir_deg": max_dir,
        "fb_db": fb_val,
        "polarization": pol_info,
        "power_balance_rel": p_bal,
        "mesh": mesh_info,
        "provenance": prov,
    }
    if ext_info is not None:
        out_sol["extent_mm"] = ext_info["extent_mm"]
    if (
        is_surf_sol
        and doc.primary_surface is not None
        and doc.primary_surface.substrate is not None
    ):
        sub_s = doc.primary_surface.substrate
        sub_summary: dict[str, Any] = {
            "model": str(sub_s.model),
            "material": str(sub_s.material or ""),
            "n_layers": len(sub_s.layers),
        }
        if sub_s.layers:
            l0 = sub_s.layers[0]
            sub_summary["eps_r"] = _jfloat(l0.get("eps_r"))
            sub_summary["tan_delta"] = _jfloat(l0.get("tan_delta"))
            th_m = _jfloat(l0.get("thickness_m"))
            if th_m is not None:
                sub_summary["thickness_mm"] = round(th_m * 1e3, 4)
            if len(sub_s.layers) > 1:
                tot_mm = sum(float(ld.get("thickness_m", 0.0)) * 1e3 for ld in sub_s.layers)
                sub_summary["total_thickness_mm"] = round(tot_mm, 4)
                sub_summary["layers"] = [
                    {
                        **({"name": str(ld["name"])} if ld.get("name") else {}),
                        "thickness_mm": round(float(ld.get("thickness_m", 0.0)) * 1e3, 4),
                        "eps_r": _jfloat(ld.get("eps_r")),
                        "tan_delta": _jfloat(ld.get("tan_delta", 0.0)),
                    }
                    for ld in sub_s.layers
                ]
        out_sol["substrate"] = sub_summary
    rad_eff = _jfloat(diag.get("radiation_efficiency"))
    if rad_eff is not None:
        out_sol["radiation_efficiency"] = rad_eff
    try:
        from ..analysis.trust import audit_validity_envelope

        va = audit_validity_envelope(
            doc,
            freq,
            solution=sol,
            farfield_extras={"power_balance_rel": p_bal} if p_bal is not None else None,
        )
        out_sol["validity_status"] = va.status
        out_sol["validity_counts"] = {
            "fail": int(va.n_fail),
            "warn": int(va.n_warn),
            "info": int(va.n_info),
        }
        out_sol["validity_warnings"] = [
            f"[{fitem.severity}] {fitem.title_en}"
            for fitem in va.findings
            if fitem.severity in ("warn", "fail")
        ][:5]
    except Exception:  # noqa: BLE001
        pass
    return out_sol


_BUILD_SURFACE_KWARGS = frozenset({
    "ground_mode",
    "zref_ohm",
    "wire_conductivity_s_per_m",
    "offset_m",
    "rotation_deg",
    "limits",
    "substrate",
})

_SUBSTRATE_SHORTHAND_KEYS = frozenset({
    "substrate_material",
    "substrate_h_mm",
    "substrate_thickness_m",
    "substrate_eps_r",
    "substrate_tan_delta",
    "substrate_mu_r",
    "substrate_model",
})


def _resolve_substrate_dict(
    *,
    kind: str,
    raw_sub: dict[str, Any] | None = None,
    shorthand: dict[str, Any] | None = None,
    surf_params: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Build a normalized ``SurfaceSpec.substrate`` dict from explicit dict or shorthand options."""
    from ..formulation.materials import find_material

    sh = dict(shorthand or {})
    if isinstance(raw_sub, dict):
        sub_out = dict(raw_sub)
        if not sub_out.get("layers") and (
            sub_out.get("material")
            or sub_out.get("eps_r") is not None
            or sub_out.get("thickness_m") is not None
            or sub_out.get("thickness_mm") is not None
        ):
            # Allow convenient single-layer flat dict inside substrate={...}
            sh.setdefault("substrate_material", sub_out.get("material"))
            if sub_out.get("eps_r") is not None:
                sh.setdefault("substrate_eps_r", sub_out.get("eps_r"))
            if sub_out.get("tan_delta") is not None:
                sh.setdefault("substrate_tan_delta", sub_out.get("tan_delta"))
            if sub_out.get("mu_r") is not None:
                sh.setdefault("substrate_mu_r", sub_out.get("mu_r"))
            if sub_out.get("thickness_m") is not None:
                sh.setdefault("substrate_thickness_m", sub_out.get("thickness_m"))
            elif sub_out.get("thickness_mm") is not None:
                sh.setdefault("substrate_h_mm", sub_out.get("thickness_mm"))
            if sub_out.get("model"):
                sh.setdefault("substrate_model", sub_out.get("model"))
        else:
            raw_layers = sub_out.get("layers")
            if isinstance(raw_layers, list) and raw_layers:
                norm_layers: list[dict[str, Any]] = []
                for ld in raw_layers:
                    if not isinstance(ld, dict):
                        continue
                    lm_key = str(ld.get("material") or ld.get("name") or "").strip()
                    lm_entry = find_material(lm_key) if lm_key else None
                    if ld.get("thickness_m") is not None:
                        th_l = float(ld["thickness_m"])
                    elif ld.get("thickness_mm") is not None:
                        th_l = round(float(ld["thickness_mm"]) * 1.0e-3, 9)
                    elif ld.get("h_mm") is not None:
                        th_l = round(float(ld["h_mm"]) * 1.0e-3, 9)
                    elif lm_entry is not None:
                        th_l = round(float(lm_entry.default_thickness_mm) * 1.0e-3, 9)
                    else:
                        th_l = 0.001575
                    eps_l = (
                        float(ld["eps_r"])
                        if ld.get("eps_r") is not None
                        else (float(lm_entry.eps_r) if lm_entry is not None else 2.2)
                    )
                    td_l = (
                        float(ld["tan_delta"])
                        if ld.get("tan_delta") is not None
                        else (float(lm_entry.tan_delta) if lm_entry is not None else 0.0)
                    )
                    mu_l = (
                        float(ld["mu_r"])
                        if ld.get("mu_r") is not None
                        else (float(lm_entry.mu_r) if lm_entry is not None else 1.0)
                    )
                    entry_l: dict[str, Any] = {
                        "thickness_m": round(th_l, 9),
                        "eps_r": eps_l,
                        "tan_delta": td_l,
                        "mu_r": mu_l,
                    }
                    name_val = lm_entry.key if lm_entry is not None else lm_key
                    if name_val:
                        entry_l["name"] = name_val
                    norm_layers.append(entry_l)
                if norm_layers:
                    sub_model = str(
                        sub_out.get("model")
                        or sh.get("substrate_model")
                        or ("pmchwt_3d" if kind == "dielectric_dra" else "multilayer_25d")
                    ).strip().lower()
                    top_mat = str(
                        sub_out.get("material")
                        or sh.get("substrate_material")
                        or norm_layers[0].get("name")
                        or "custom"
                    )
                    m_top = find_material(top_mat)
                    return {
                        "model": sub_model,
                        "material": m_top.key if m_top is not None else top_mat,
                        "layers": norm_layers,
                    }
            return sub_out

    if not any(v is not None and v != "" for v in sh.values()):
        return None

    mat_key = str(sh.get("substrate_material") or "").strip().lower()
    if mat_key in ("air", "none", "free", "vacuum"):
        return None
    mat_entry = find_material(mat_key) if mat_key else None
    if mat_key and mat_entry is None and sh.get("substrate_eps_r") is None:
        raise ValueError(
            f"unknown dielectric material {mat_key!r}; call em_list_materials() for valid keys "
            "or pass substrate_eps_r / substrate_tan_delta explicitly"
        )
    eps_r_v = (
        float(sh["substrate_eps_r"])
        if sh.get("substrate_eps_r") is not None
        else (float(mat_entry.eps_r) if mat_entry is not None else 2.2)
    )
    td_v = (
        float(sh["substrate_tan_delta"])
        if sh.get("substrate_tan_delta") is not None
        else (float(mat_entry.tan_delta) if mat_entry is not None else 0.0)
    )
    mu_r_v = (
        float(sh["substrate_mu_r"])
        if sh.get("substrate_mu_r") is not None
        else (float(mat_entry.mu_r) if mat_entry is not None else 1.0)
    )
    sp = surf_params or {}
    if sh.get("substrate_thickness_m") is not None:
        th_m = float(sh["substrate_thickness_m"])
    elif sh.get("substrate_h_mm") is not None:
        th_m = round(float(sh["substrate_h_mm"]) * 1.0e-3, 9)
    elif kind == "dielectric_dra" and sp.get("dra_height_m"):
        th_m = float(sp["dra_height_m"])
    elif sp.get("height_m"):
        th_m = float(sp["height_m"])
    elif mat_entry is not None:
        th_m = round(float(mat_entry.default_thickness_mm) * 1.0e-3, 9)
    else:
        th_m = 0.001575
    sub_model = str(
        sh.get("substrate_model")
        or ("pmchwt_3d" if kind == "dielectric_dra" else "multilayer_25d")
    ).strip().lower()
    return {
        "model": sub_model,
        "material": mat_entry.key if mat_entry is not None else (mat_key or "custom"),
        "layers": [
            {
                "thickness_m": round(th_m, 9),
                "eps_r": eps_r_v,
                "tan_delta": td_v,
                "mu_r": mu_r_v,
            }
        ],
    }


def _build_surface_from_options(
    f_hz: float, kind: str, opts: dict[str, Any]
) -> AntennaDocument:
    raw = dict(opts)
    raw.pop("template", None)
    raw.pop("kind", None)
    kwargs: dict[str, Any] = {}
    surf_params: dict[str, Any] = {}
    sub_shorthand: dict[str, Any] = {}
    nested_params = raw.pop("params", None)
    if isinstance(nested_params, dict):
        surf_params.update(nested_params)
    for k, v in raw.items():
        if k in _BUILD_SURFACE_KWARGS:
            if k in ("offset_m", "rotation_deg") and isinstance(v, (list, tuple)) and len(v) == 3:
                kwargs[k] = (float(v[0]), float(v[1]), float(v[2]))
            else:
                kwargs[k] = v
        elif k in _SUBSTRATE_SHORTHAND_KEYS:
            sub_shorthand[k] = v
        else:
            surf_params[str(k)] = v
    raw_sub = kwargs.pop("substrate", None)
    sub_dict = _resolve_substrate_dict(
        kind=kind,
        raw_sub=raw_sub if isinstance(raw_sub, dict) else None,
        shorthand=sub_shorthand,
        surf_params=surf_params,
    )
    if sub_dict is not None:
        kwargs["substrate"] = sub_dict
        layers = sub_dict.get("layers") or []
        if layers and isinstance(layers[0], dict) and layers[0].get("thickness_m"):
            th_m = float(layers[0]["thickness_m"])
            if kind == "dielectric_dra":
                surf_params.setdefault("dra_height_m", th_m)
            elif kind in (
                "patch_inset_substrate",
                "patch_stacked_substrate",
                "patch_ground",
                "patch_eshaped",
                "patch_truncated_cp",
                "patch_seq_rot_array",
                "sotm_phased_array",
                "hex_patch_aesa",
            ):
                surf_params.setdefault("height_m", th_m)
                if (
                    kind == "patch_stacked_substrate"
                    and len(layers) >= 2
                    and isinstance(layers[1], dict)
                    and layers[1].get("thickness_m")
                ):
                    surf_params.setdefault("spacer_h_m", float(layers[1]["thickness_m"]))
            elif kind == "stacked_patch_array":
                surf_params.setdefault("h_lower_m", th_m)
                if (
                    len(layers) >= 2
                    and isinstance(layers[1], dict)
                    and layers[1].get("thickness_m")
                ):
                    surf_params.setdefault(
                        "h_upper_m", round(th_m + float(layers[1]["thickness_m"]), 9)
                    )
        if sub_dict.get("model") == "multilayer_25d" and "ground_mode" not in kwargs:
            kwargs["ground_mode"] = "perfect"
    if surf_params:
        kwargs["params"] = surf_params
    return builders.build_surface(f_hz, kind=kind, **kwargs)


def _describe_template_options(key: str) -> list[str]:
    if key in SURFACE_PARAM_SPECS:
        out_s: list[str] = []
        for spec in SURFACE_PARAM_SPECS[key]:
            pname, _lbl, unit, lo, hi = spec[0], spec[1], spec[2], spec[3], spec[4]
            if unit == "mm":
                out_s.append(f"{pname} (m; {lo:g}..{hi:g} mm)")
            else:
                out_s.append(f"{pname} [{lo:g}, {hi:g}]")
        return out_s
    fn = TEMPLATE_BUILDERS.get(key)
    if fn is None:
        return []
    out: list[str] = []
    for pname, param in inspect.signature(fn).parameters.items():
        if pname == "freq_hz":
            continue
        if param.default is inspect.Parameter.empty:
            out.append(pname)
        else:
            out.append(f"{pname}={param.default!r}")
    return out


def em_build_template(
    template: str,
    out_path: str,
    freq_hz: float,
    options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a guard-valid parametric wire or 3D surface template (e.g. dipole, yagi,
    patch_ground, sotm_phased_array, hex_patch_aesa) and save it to out_path."""
    key = str(template or "").strip().lower()
    try:
        opts = dict(options or {})
        f_hz = float(freq_hz)
        if key == "surface":
            raw_kind = opts.get("kind") or opts.get("template") or "patch_ground"
            surf_kind = str(raw_kind).strip().lower()
            doc = _build_surface_from_options(f_hz, surf_kind, opts)
            key = surf_kind
        elif key in TEMPLATE_BUILDERS and key in SURFACE_TEMPLATES:
            # Disambiguate dual wire/3D-surface template names (e.g. corner_reflector):
            # prefer the 3D surface builder unless wire-specific options are provided.
            fn = TEMPLATE_BUILDERS[key]
            sig_params = inspect.signature(fn).parameters
            wire_only_keys = set(sig_params) - {"freq_hz", "zref_ohm"}
            surf_keys = {s[0] for s in SURFACE_PARAM_SPECS.get(key, ())} | {
                "params",
                "ground_mode",
                "offset_m",
                "rotation_deg",
            }
            opt_keys = set(opts)
            if opt_keys & (wire_only_keys - surf_keys):
                if (
                    "radius_mm" in sig_params
                    and "radius_mm" not in opts
                    and math.isfinite(f_hz)
                    and f_hz > 1.0e9
                ):
                    lam_mm = (299_792_458.0 / f_hz) * 1000.0
                    opts["radius_mm"] = max(0.005, round(min(1.0, lam_mm * 0.002), 4))
                doc = fn(f_hz, **opts)
            else:
                doc = _build_surface_from_options(f_hz, key, opts)
        elif key in TEMPLATE_BUILDERS:
            fn = TEMPLATE_BUILDERS[key]
            sig_params = inspect.signature(fn).parameters
            if (
                "radius_mm" in sig_params
                and "radius_mm" not in opts
                and math.isfinite(f_hz)
                and f_hz > 1.0e9
            ):
                lam_mm = (299_792_458.0 / f_hz) * 1000.0
                opts["radius_mm"] = max(0.005, round(min(1.0, lam_mm * 0.002), 4))
            doc = fn(f_hz, **opts)
        elif key in SURFACE_TEMPLATES:
            doc = _build_surface_from_options(f_hz, key, opts)
        else:
            valid = sorted(set(TEMPLATE_BUILDERS) | set(SURFACE_TEMPLATES))
            return _err(
                ValueError(
                    f"unknown template {template!r}; valid templates: {', '.join(valid)}"
                ),
                valid_templates=valid,
            )
        clamp_warnings = _validate_doc_guards(doc)
        saved = save_project(doc, out_path)
        out: dict[str, Any] = {
            "ok": True,
            "path": str(saved),
            "template": key,
            "freq_hz": float(doc.meta.freq_hz),
            "model_hash": document_model_hash(doc),
            "summary": doc.stats(),
        }
        if clamp_warnings:
            out["warnings"] = clamp_warnings
        return out
    except TypeError as exc:
        return _err(exc, accepted_options=_describe_template_options(key))
    except ModelGuardError as exc:
        extra: dict[str, Any] = {}
        if key in SURFACE_PARAM_SPECS:
            extra["accepted_options"] = _describe_template_options(key)
        if "segment / radius" in str(exc):
            with_f = float(freq_hz) if freq_hz else 0.0
            if with_f > 0.0:
                rec_r = max(0.005, round((299_792_458.0 / with_f) * 1000.0 * 0.002, 4))
                extra["hint"] = (
                    f"For {with_f / 1e9:.3g} GHz wires, pass "
                    f"options={{'radius_mm': {rec_r}}} to stay inside Δ/a >= 8."
                )
        return _err(exc, **extra)
    except ValueError as exc:
        extra_v: dict[str, Any] = {}
        if key in SURFACE_PARAM_SPECS:
            extra_v["accepted_options"] = _describe_template_options(key)
        return _err(exc, **extra_v)
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


def em_load_preset(preset_key: str, out_path: str) -> dict[str, Any]:
    """Load a built-in EMFieldBench preset by key and save it to out_path."""
    try:
        entry = find_preset(str(preset_key or "").strip())
        if entry is None:
            sample = [str(p["key"]) for p in all_presets()[:15]]
            return _err(
                ValueError(
                    f"unknown preset {preset_key!r}; call em_list_catalog('presets') "
                    f"to discover all built-in presets (e.g. {', '.join(sample[:6])})"
                ),
                sample_presets=sample,
            )
        doc = preset_document(entry)
        saved = save_project(doc, out_path)
        return {
            "ok": True,
            "path": str(saved),
            "preset_key": str(entry["key"]),
            "title": str(entry.get("title", "")),
            "group": str(entry.get("group", "")),
            "freq_hz": float(doc.meta.freq_hz),
            "model_hash": document_model_hash(doc),
            "summary": doc.stats(),
        }
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


def _mesh_boundary_vertices(tris: np.ndarray) -> set[int]:
    """Return vertex indices lying on open boundary edges (incident to 1 triangle)."""
    ec: Counter[tuple[int, int]] = Counter()
    for tri in tris:
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        ec[(a, b) if a < b else (b, a)] += 1
        ec[(b, c) if b < c else (c, b)] += 1
        ec[(c, a) if c < a else (a, c)] += 1
    bverts: set[int] = set()
    for (u, v), cnt in ec.items():
        if cnt == 1:
            bverts.add(u)
            bverts.add(v)
    return bverts


def _describe_rwg_edge(
    verts: np.ndarray,
    edges: list[Any],
    ei: int,
    bverts: set[int],
) -> dict[str, Any]:
    """Return compact geometric descriptor for RWG edge ``ei`` (all lengths in metres)."""
    e = edges[ei]
    p1 = verts[int(e.u)]
    p2 = verts[int(e.v)]
    mid = 0.5 * (p1 + p2)
    dv = p2 - p1
    elen = float(np.linalg.norm(dv))
    du = dv / max(elen, 1e-12)
    op = verts[int(e.opp_plus)] - p1
    om = verts[int(e.opp_minus)] - p1
    span = float(
        np.linalg.norm(op - float(np.dot(op, du)) * du)
        + np.linalg.norm(om - float(np.dot(om, du)) * du)
    )
    nb = int(int(e.u) in bverts) + int(int(e.v) in bverts)
    return {
        "edge_idx": int(ei),
        "mid_m": [round(float(x), 6) for x in mid],
        "length_m": round(elen, 6),
        "span_m": round(span, 6),
        "dir_unit": [round(float(x), 3) for x in du],
        "boundary_endpoints": nb,
    }


def _query_surface_edges(
    doc: AntennaDocument,
    query: dict[str, Any],
) -> tuple[list[dict[str, Any]], int]:
    """Filter and rank RWG surface edges by position, axis, length, or open-gap bridge."""
    spec = doc.primary_surface
    if spec is None:
        raise ValueError("find_edges requires a 3D surface document")
    verts, tris, edges, _feeds, _meta = build_surface_mesh_from_spec(
        spec, float(doc.meta.freq_hz)
    )
    bverts = _mesh_boundary_vertices(tris)
    near_raw = query.get("near_xyz_m")
    near_pt: np.ndarray | None = None
    if isinstance(near_raw, (list, tuple)) and len(near_raw) == 3:
        near_pt = np.array([float(x) for x in near_raw], dtype=np.float64)

    def _rng(key: str) -> tuple[float, float] | None:
        raw = query.get(key)
        if isinstance(raw, (list, tuple)) and len(raw) == 2:
            lo, hi = float(raw[0]), float(raw[1])
            return (min(lo, hi), max(lo, hi))
        return None

    xr = _rng("x_range_m")
    yr = _rng("y_range_m")
    zr = _rng("z_range_m")
    min_len = float(query["min_len_m"]) if query.get("min_len_m") is not None else None
    max_len = float(query["max_len_m"]) if query.get("max_len_m") is not None else None
    bridge_only = bool(query.get("bridge_only", False))
    axis_raw = str(query.get("axis") or "").strip().lower()
    axis_idx = {"x": 0, "y": 1, "z": 2}.get(axis_raw)
    top_k = max(1, min(40, int(query.get("top_k", 16))))

    scored: list[tuple[tuple[float, float, int], dict[str, Any]]] = []
    for ei in range(len(edges)):
        desc = _describe_rwg_edge(verts, edges, ei, bverts)
        if bridge_only and desc["boundary_endpoints"] < 2:
            continue
        mx, my, mz = desc["mid_m"]
        if xr is not None and not (xr[0] <= mx <= xr[1]):
            continue
        if yr is not None and not (yr[0] <= my <= yr[1]):
            continue
        if zr is not None and not (zr[0] <= mz <= zr[1]):
            continue
        if min_len is not None and desc["length_m"] < min_len:
            continue
        if max_len is not None and desc["length_m"] > max_len:
            continue
        if axis_idx is not None and abs(desc["dir_unit"][axis_idx]) < 0.85:
            continue
        if near_pt is not None:
            dist = float(np.linalg.norm(np.asarray(desc["mid_m"]) - near_pt))
            desc["dist_m"] = round(dist, 6)
            key_t = (dist, desc["span_m"], ei)
        elif bridge_only:
            key_t = (desc["span_m"], desc["length_m"], ei)
        else:
            key_t = (desc["length_m"], desc["span_m"], ei)
        scored.append((key_t, desc))

    scored.sort(key=lambda item: item[0])
    return [row for _, row in scored[:top_k]], len(edges)


def _count_contiguous_feed_ports(edges: list[Any], feed_edge_indices: list[int]) -> int:
    """Count integral ports formed by vertex-sharing contiguous RWG feed edges."""
    if not feed_edge_indices:
        return 0
    parent = list(range(len(feed_edge_indices)))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    v_owner: dict[int, int] = {}
    for fi, ei in enumerate(feed_edge_indices):
        e_obj = edges[ei]
        for vid in (int(e_obj.u), int(e_obj.v)):
            if vid in v_owner:
                ra, rb = _find(v_owner[vid]), _find(fi)
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
            else:
                v_owner[vid] = fi
    return len({_find(i) for i in range(len(feed_edge_indices))})


def _compact_imported_mesh_dict(
    doc: AntennaDocument,
    errors: list[str],
    warnings: list[str],
) -> dict[str, Any]:
    """Return ``doc.to_dict()`` with bulky ``imported_mesh`` vertex/triangle blobs summarized."""
    from ..io.cad_mesh import decode_mesh_arrays_b64, mesh_edge_bounds, validate_rwg_mesh

    dd = doc.to_dict()
    freq_hz = float(doc.meta.freq_hz)
    for ant_d, ant_obj in zip(dd.get("antennas") or [], doc.antennas, strict=False):
        surf_d = ant_d.get("surface")
        spec = ant_obj.surface
        if not isinstance(surf_d, dict) or spec is None:
            continue
        has_raw = any(
            k in surf_d
            for k in ("vertices_m", "triangles", "vertices_b64", "triangles_b64")
        )
        if surf_d.get("template") != "imported_mesh" and not has_raw:
            continue

        verts: np.ndarray | None = None
        tris: np.ndarray | None = None
        if spec.vertices_b64 is not None and spec.triangles_b64 is not None:
            try:
                verts, tris = decode_mesh_arrays_b64(spec.vertices_b64, spec.triangles_b64)
            except Exception as exc:  # noqa: BLE001
                errors.append(str(exc))
        elif spec.vertices_m is not None and spec.triangles is not None:
            verts = np.asarray(spec.vertices_m, dtype=np.float64)
            tris = np.asarray(spec.triangles, dtype=np.int64)

        for raw_key in ("vertices_m", "triangles", "vertices_b64", "triangles_b64"):
            surf_d.pop(raw_key, None)

        n_feed_edges = len(spec.feeds or ())
        summary: dict[str, Any] = {
            "raw_mesh_omitted": True,
            "n_feeds": n_feed_edges,
            "n_feed_edges": n_feed_edges,
            "note": (
                "Fixed CAD triangle mesh (raw vertices/triangles omitted to save context). "
                "Use em_edit_antenna('scale'|'translate'|'rotate'|'set_ground'|'set_zref') "
                "or update freq_hz/feeds."
            ),
        }
        if verts is not None and tris is not None and len(verts) > 0 and len(tris) > 0:
            vmin = verts.min(axis=0) * 1000.0
            vmax = verts.max(axis=0) * 1000.0
            min_e, max_e, _ext = mesh_edge_bounds(verts, tris)
            summary["n_vertices"] = int(len(verts))
            summary["n_triangles"] = int(len(tris))
            summary["bbox_min_mm"] = [round(float(x), 3) for x in vmin]
            summary["bbox_max_mm"] = [round(float(x), 3) for x in vmax]
            summary["extent_mm"] = [round(float(x), 3) for x in (vmax - vmin)]
            summary["min_edge_mm"] = round(min_e * 1000.0, 4)
            summary["max_edge_mm"] = round(max_e * 1000.0, 4)
            try:
                _edges, rep = validate_rwg_mesh(verts, tris, freq_hz=freq_hz)
                summary["n_rwg_edges"] = int(rep.n_rwg_edges)
                summary["min_angle_deg"] = round(float(rep.min_angle_deg), 2)
                summary["matrix_mb"] = round(float(rep.matrix_mb), 3)
                # Count integral ports by grouping vertex-sharing feed edges
                # (matches build_surface_mesh_from_spec port_edge_groups).
                if spec.feeds:
                    bverts = _mesh_boundary_vertices(tris)
                    valid_e = []
                    active_feeds_info: list[dict[str, Any]] = []
                    max_listed = 6 if len(spec.feeds) <= 6 else 4
                    for f in spec.feeds:
                        ei_raw = f["edge_idx"] if isinstance(f, dict) else f.edge_idx
                        ei = int(ei_raw)
                        if 0 <= ei < len(_edges):
                            valid_e.append(ei)
                            if len(active_feeds_info) < max_listed:
                                info = _describe_rwg_edge(verts, _edges, ei, bverts)
                                if isinstance(f, dict):
                                    info["voltage_v"] = _jfloat(f.get("voltage_v", 1.0))
                                    info["phase_deg"] = _jfloat(f.get("phase_deg", 0.0))
                                active_feeds_info.append(info)
                    n_ports = _count_contiguous_feed_ports(_edges, valid_e)
                    summary["n_ports"] = int(n_ports)
                    summary["active_feeds"] = active_feeds_info
                    if len(valid_e) > len(active_feeds_info):
                        summary["active_feeds_truncated"] = len(valid_e) - len(
                            active_feeds_info
                        )
                    if len(valid_e) > n_ports:
                        summary["port_grouping"] = (
                            f"{len(valid_e)} contiguous feed edges sharing vertices are "
                            f"driven in parallel as {n_ports} integral port(s) "
                            "(disjoint feed edges form independent multi-ports; "
                            "em_s_params requires >= 2 ports)."
                        )
                if rep.warnings:
                    summary["warnings"] = list(rep.warnings)
                    for w_msg in rep.warnings:
                        if w_msg not in warnings:
                            warnings.append(w_msg)
            except Exception as exc:  # noqa: BLE001
                err_s = str(exc)
                summary["validation_error"] = err_s
                if err_s not in errors:
                    errors.append(err_s)
        surf_d["mesh_summary"] = summary

    # Strip full embedded model snapshots from revision history so em_inspect_project
    # never dumps tens of KB of duplicated mesh/wire JSON per commit.
    revs = dd.get("revisions")
    if isinstance(revs, dict) and revs:
        compact_revs: dict[str, Any] = {}
        for rk, rv in revs.items():
            if isinstance(rv, dict):
                entry = {k: v for k, v in rv.items() if k != "model_snapshot"}
                if "model_snapshot" in rv:
                    entry["snapshot_omitted"] = True
                compact_revs[rk] = entry
            else:
                compact_revs[rk] = rv
        dd["revisions"] = compact_revs
    return dd


def em_inspect_project(
    project_path: str,
    find_edges: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Inspect a project: document JSON (compact for imported CAD meshes), audit, stats, Δ/a.

    Optional ``find_edges`` queries RWG edges on 3D surfaces / imported CAD meshes to locate
    slot throats or feed necks: ``{"bridge_only": true, "near_xyz_m": [x, y, z],
    "x_range_m": [lo, hi], "y_range_m": [lo, hi], "z_range_m": [lo, hi],
    "axis": "x"|"y"|"z", "min_len_m": ..., "max_len_m": ..., "top_k": 16}``.
    """
    try:
        doc = load_project(project_path)
        audit_res = doc.audit()
        if isinstance(audit_res, tuple):
            errors = [str(e) for e in audit_res[0]]
            warnings = [str(w) for w in audit_res[1]]
        else:
            errors = [str(e) for e in audit_res.errors]
            warnings = [str(w) for w in audit_res.warnings]
        min_da: float | None = None
        effective_surface_params: dict[str, float] = {}
        prebuilt_verts: np.ndarray | None = None
        if not _is_native_surface(doc):
            try:
                model = discretize_document(doc, float(doc.meta.freq_hz))
                if model.n_segments > 0:
                    ratios = model.lengths / np.maximum(model.radii, 1e-12)
                    min_da = _jfloat(np.min(ratios))
            except ModelGuardError as exc:
                errors.append(str(exc))
        elif doc.primary_surface is not None and (
            str(doc.primary_surface.template or "").strip().lower() != "imported_mesh"
        ):
            try:
                v_m, _t, _e, _f, s_meta = build_surface_mesh_from_spec(
                    doc.primary_surface, float(doc.meta.freq_hz)
                )
                prebuilt_verts = v_m
                c_warns, effective_surface_params = _extract_surface_clamp_warnings(
                    doc, s_meta
                )
                for cw in c_warns:
                    if cw not in warnings:
                        warnings.append(cw)
            except ModelGuardError as exc:
                errors.append(str(exc))
        doc_payload = _compact_imported_mesh_dict(doc, errors, warnings)
        if effective_surface_params and doc_payload.get("antennas"):
            surf_d = doc_payload["antennas"][0].get("surface")
            if isinstance(surf_d, dict):
                surf_d["effective_params"] = effective_surface_params
        ext_info = _document_extent_mm(
            doc, float(doc.meta.freq_hz), prebuilt_verts=prebuilt_verts
        )
        out_insp: dict[str, Any] = {
            "ok": True,
            "path": str(project_path),
            "model_hash": document_model_hash(doc),
            "document": doc_payload,
            "check": {
                "errors": errors,
                "warnings": warnings,
                "stats": doc.stats(),
            },
            "min_delta_over_a": min_da,
        }
        if ext_info is not None:
            out_insp["extent_mm"] = ext_info["extent_mm"]
            out_insp["bbox_mm"] = {
                "min": ext_info["bbox_min_mm"],
                "max": ext_info["bbox_max_mm"],
            }
        if isinstance(find_edges, dict):
            matched, n_tot = _query_surface_edges(doc, find_edges)
            out_insp["matched_edges"] = matched
            out_insp["n_total_rwg_edges"] = n_tot
        return out_insp
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


def em_update_geometry(
    project_path: str,
    wires: list[dict[str, Any]] | None = None,
    sources: list[dict[str, Any]] | None = None,
    loads: list[dict[str, Any]] | None = None,
    ground: dict[str, Any] | None = None,
    freq_hz: float | None = None,
    surface: dict[str, Any] | None = None,
    zref_ohm: float | None = None,
) -> dict[str, Any]:
    """Update wires, sources, loads, ground, frequency, 3D surface, or Zref with guard checks."""
    try:
        doc = load_project(project_path)
        dd = doc.to_dict()
        changed: list[str] = []
        if not dd.get("antennas"):
            raise ProjectFileError("project has no antenna block")
        ant = dd["antennas"][0]

        if wires is not None:
            ant["wires"] = list(wires)
            changed.append("wires")
        if sources is not None:
            ant["sources"] = list(sources)
            changed.append("sources")
        if loads is not None:
            ant["loads"] = list(loads)
            changed.append("loads")
        if surface is not None:
            surf_in = dict(surface)
            surf_in.pop("mesh_summary", None)
            surf_in.pop("raw_mesh_omitted", None)
            if isinstance(surf_in.get("feeds"), list):
                norm_feeds: list[Any] = []
                for item in surf_in["feeds"]:
                    if isinstance(item, dict) and ("v_re" in item or "v_im" in item):
                        fi_d = {
                            k: v
                            for k, v in item.items()
                            if k not in ("v_re", "v_im")
                        }
                        v_re = float(item.get("v_re", 1.0))
                        v_im = float(item.get("v_im", 0.0))
                        fi_d.setdefault("voltage_v", math.hypot(v_re, v_im))
                        fi_d.setdefault(
                            "phase_deg", math.degrees(math.atan2(v_im, v_re))
                        )
                        norm_feeds.append(fi_d)
                    else:
                        norm_feeds.append(item)
                surf_in["feeds"] = norm_feeds
            existing = ant.get("surface")
            same_imported = (
                isinstance(existing, dict)
                and existing.get("template") == "imported_mesh"
                and surf_in.get("template") in (None, "imported_mesh")
            )
            if isinstance(existing, dict) and ("template" not in surf_in or same_imported):
                merged_s = dict(existing)
                if isinstance(surf_in.get("params"), dict):
                    mp = dict(merged_s.get("params") or {})
                    mp.update(surf_in["params"])
                    merged_s["params"] = mp
                    sub_m = merged_s.get("substrate")
                    if isinstance(sub_m, dict):
                        lyrs = sub_m.get("layers")
                        if isinstance(lyrs, list) and lyrs and isinstance(lyrs[0], dict):
                            if "dra_height_m" in surf_in["params"]:
                                lyrs[0]["thickness_m"] = round(
                                    float(surf_in["params"]["dra_height_m"]), 9
                                )
                            elif "height_m" in surf_in["params"]:
                                lyrs[0]["thickness_m"] = round(
                                    float(surf_in["params"]["height_m"]), 9
                                )
                            elif "h_lower_m" in surf_in["params"]:
                                lyrs[0]["thickness_m"] = round(
                                    float(surf_in["params"]["h_lower_m"]), 9
                                )
                            if (
                                str(merged_s.get("template") or "") == "patch_stacked_substrate"
                                and len(lyrs) >= 2
                                and isinstance(lyrs[1], dict)
                                and "spacer_h_m" in surf_in["params"]
                            ):
                                lyrs[1]["thickness_m"] = round(
                                    float(surf_in["params"]["spacer_h_m"]), 9
                                )
                            elif (
                                str(merged_s.get("template") or "") == "stacked_patch_array"
                                and len(lyrs) >= 2
                                and isinstance(lyrs[1], dict)
                                and (
                                    "h_lower_m" in surf_in["params"]
                                    or "h_upper_m" in surf_in["params"]
                                )
                            ):
                                h1_m = float(mp.get("h_lower_m", lyrs[0]["thickness_m"]))
                                h2_m = float(mp.get("h_upper_m", h1_m + lyrs[1]["thickness_m"]))
                                if h2_m > h1_m + 1e-5:
                                    lyrs[1]["thickness_m"] = round(h2_m - h1_m, 9)
                for k_s, v_s in surf_in.items():
                    if k_s == "params":
                        continue
                    if same_imported and k_s in (
                        "vertices_m",
                        "triangles",
                        "vertices_b64",
                        "triangles_b64",
                    ) and v_s is None:
                        continue
                    merged_s[k_s] = v_s
                ant["surface"] = merged_s
            else:
                ant["surface"] = surf_in
            changed.append("surface")
        if ground is not None:
            dd["ground"] = dict(ground)
            changed.append("ground")
        if freq_hz is not None:
            f = float(freq_hz)
            if not (math.isfinite(f) and f > 0.0):
                raise ValueError(f"freq_hz must be finite and > 0, got {freq_hz!r}")
            dd["meta"]["freq_hz"] = f
            changed.append("freq_hz")
        if zref_ohm is not None:
            z = float(zref_ohm)
            if not (math.isfinite(z) and 1.0 <= z <= 1e5):
                raise ValueError(f"zref_ohm must be in [1, 1e5] Ohm, got {zref_ohm!r}")
            dd.setdefault("setup", {})["zref_ohm"] = z
            changed.append("zref_ohm")

        new_doc = AntennaDocument.from_dict(dd)
        clamp_warnings = _validate_doc_guards(new_doc)
        saved = save_project(new_doc, project_path)
        out_upd: dict[str, Any] = {
            "ok": True,
            "path": str(saved),
            "model_hash": document_model_hash(new_doc),
            "changed_sections": changed,
            "summary": new_doc.stats(),
        }
        if clamp_warnings:
            out_upd["warnings"] = clamp_warnings
        return out_upd
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


def em_solve(
    project_path: str,
    freq_hz: float | None = None,
    backend: str = "galerkin_pws",
    include_farfield: bool = True,
) -> dict[str, Any]:
    """Solve an antenna project and return Zin, SWR, mesh counts, and optional 3D far-field/AR."""
    try:
        doc = load_project(project_path)
        _validate_doc_guards(doc)
        return _solve_single_point(
            doc,
            freq_hz=freq_hz,
            backend=backend,
            include_farfield=include_farfield,
        )
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


def em_sweep(
    project_path: str,
    f_start_hz: float,
    f_stop_hz: float,
    n_points: int = 11,
    backend: str = "galerkin_pws",
) -> dict[str, Any]:
    """Run a linear frequency sweep returning Zin/SWR points, min-SWR freq, and 1.5:1 / 2:1 BW."""
    try:
        doc = load_project(project_path)
        _validate_doc_guards(doc)
        f1 = float(f_start_hz)
        f2 = float(f_stop_hz)
        n = int(n_points)
        if not (math.isfinite(f1) and math.isfinite(f2) and f1 > 0.0 and f2 > f1):
            raise ValueError(f"invalid sweep range [{f1}, {f2}] Hz")
        if n < 2 or n > 201:
            raise ValueError(f"n_points must be in [2, 201], got {n}")
        eff_backend = _resolve_backend(doc, backend)
        freqs = np.linspace(f1, f2, n)
        ds = sweep_frequencies(doc, freqs, backend_name=eff_backend)
        rows = []
        f_arr = np.array([float(p.freq_hz) for p in ds.points], dtype=float)
        s_arr = np.array([float(p.swr) for p in ds.points], dtype=float)
        for pt in ds.points:
            r_v = _jfloat(pt.zin_ohm.real)
            x_v = _jfloat(pt.zin_ohm.imag)
            s_v = _jfloat(pt.swr)
            rows.append(
                {
                    "freq_hz": float(pt.freq_hz),
                    "r_ohm": round(r_v, 4) if r_v is not None else None,
                    "x_ohm": round(x_v, 4) if x_v is not None else None,
                    "swr": round(s_v, 4) if s_v is not None else None,
                }
            )
        s_clean = np.where(np.isfinite(s_arr), s_arr, np.inf)
        best_i = int(np.argmin(s_clean))
        return {
            "ok": True,
            "zref_ohm": float(ds.zref_ohm),
            "backend": eff_backend,
            "points": rows,
            "min_swr_freq_hz": float(f_arr[best_i]),
            "min_swr": _jfloat(s_arr[best_i]),
            "bw_1p5_hz": _jfloat(_bw_at_swr_hz(f_arr, s_arr, swr_limit=1.5)),
            "bw_2to1_hz": _jfloat(_bw_2to1_hz(f_arr, s_arr)),
        }
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


def em_match(
    project_path: str,
    mode: str = "series",
    apply_out_path: str | None = None,
    target_z: dict[str, float] | None = None,
    ladder_pulses: int | None = None,
    backend: str = "galerkin_pws",
) -> dict[str, Any]:
    """Synthesize a series-reactance, ladder, or resistive-pad feedpoint match (wire models)."""
    try:
        doc = load_project(project_path)
        if _is_native_surface(doc):
            raise ModelGuardError(
                "lumped-element feed matching applies to wire models only "
                "(3D solid surfaces do not carry wire lumped loads)"
            )
        freq = float(doc.meta.freq_hz)
        zref = float(doc.setup.zref_ohm)
        m = str(mode or "series").strip().lower()
        b = str(backend or "galerkin_pws").strip() or "galerkin_pws"

        if m == "series":
            new_doc, report = match_series_reactance(
                doc, freq, backend=b, zref_ohm=zref
            )
        elif m == "pad":
            new_doc, report = pad_match(doc, freq, zref_ohm=zref, backend=b)
        elif m == "ladder":
            tz = (
                complex(float(target_z.get("re", zref)), float(target_z.get("im", 0.0)))
                if isinstance(target_z, dict)
                else complex(zref, 0.0)
            )
            src = doc.antennas[0].sources[0]
            w_id = int(src.wire)
            n_pos = max(2, int(ladder_pulses or 2))
            positions = [(w_id, src.pulse)] + [
                (w_id, f"c{k}") for k in range(1, n_pos)
            ]
            new_doc, report = match_series_ladder(
                doc, freq, tz, positions, backend=b
            )
        else:
            raise ValueError(f"mode must be 'series', 'ladder', or 'pad', got {mode!r}")

        saved_path: str | None = None
        if apply_out_path:
            saved_path = str(save_project(new_doc, apply_out_path))

        def _to_complex(z_val: Any) -> complex | None:
            if z_val is None:
                return None
            if isinstance(z_val, dict):
                re = z_val.get("re", z_val.get("r_ohm", z_val.get("r", 0.0)))
                im = z_val.get("im", z_val.get("x_ohm", z_val.get("x", 0.0)))
                return complex(float(re), float(im))
            return complex(z_val)

        def _fmt_z(z_val: Any) -> dict[str, float | None] | None:
            c = _to_complex(z_val)
            return None if c is None else {"re": _jfloat(c.real), "im": _jfloat(c.imag)}

        z_before = report.get("zin_before") or report.get("z_before")
        z_after = report.get("zin_after") or report.get("z_after")
        zb_c = _to_complex(z_before)
        za_c = _to_complex(z_after)
        swr_before = (
            _jfloat(swr_from_zin(zb_c, zref))
            if zb_c is not None
            else _jfloat(report.get("swr_before"))
        )
        swr_after = (
            _jfloat(swr_from_zin(za_c, zref))
            if za_c is not None
            else _jfloat(report.get("swr_after"))
        )
        clean_rep: dict[str, Any] = {}
        for rk, rv in report.items():
            if isinstance(rv, complex):
                clean_rep[rk] = {"re": _jfloat(rv.real), "im": _jfloat(rv.imag)}
            elif isinstance(rv, (int, float)):
                clean_rep[rk] = _jfloat(rv)
            elif isinstance(rv, (str, bool)) or rv is None:
                clean_rep[rk] = rv
        return {
            "ok": True,
            "mode": m,
            "freq_hz": freq,
            "zin_before": _fmt_z(z_before),
            "zin_after": _fmt_z(z_after),
            "swr_before": swr_before,
            "swr_after": swr_after,
            "efficiency": _jfloat(report.get("efficiency")),
            "verified": bool(report.get("verified", True)),
            "elements": clean_rep,
            "model_hash": document_model_hash(new_doc),
            "applied_path": saved_path,
        }
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


def _parse_opt_param(item: Any) -> WireCoordParam:
    if isinstance(item, str):
        parts = [p.strip() for p in item.split(":")]
        if len(parts) != 5:
            raise ValueError(
                f"expected 'WIRE:ENDPOINT:AXIS:LO:HI', got {item!r}"
            )
        return WireCoordParam(
            wire_id=int(parts[0]),
            endpoint=parts[1].lower(),
            axis=parts[2].lower(),
            bounds=(float(parts[3]), float(parts[4])),
        )
    if isinstance(item, dict):
        bounds = item.get("bounds")
        if isinstance(bounds, (list, tuple)) and len(bounds) == 2:
            lo, hi = float(bounds[0]), float(bounds[1])
        else:
            lo = float(item.get("lo", item.get("min_val", item.get("min"))))
            hi = float(item.get("hi", item.get("max_val", item.get("max"))))
        return WireCoordParam(
            wire_id=int(item["wire_id"]),
            endpoint=str(item["endpoint"]).lower(),
            axis=str(item["axis"]).lower(),
            bounds=(lo, hi),
        )
    raise ValueError(f"unsupported param spec {item!r}")


def _parse_surface_opt_param(item: Any) -> SurfaceOptParam:
    if isinstance(item, str):
        parts = [p.strip() for p in item.split(":")]
        if len(parts) != 3:
            raise ValueError(f"expected 'NAME:LO:HI', got {item!r}")
        return SurfaceOptParam(
            name=parts[0],
            bounds=(float(parts[1]), float(parts[2])),
        )
    if isinstance(item, dict):
        name = str(item.get("name") or item.get("param") or item.get("key") or "").strip()
        if not name:
            raise ValueError(f"surface opt param requires 'name', got {item!r}")
        bounds = item.get("bounds")
        if isinstance(bounds, (list, tuple)) and len(bounds) == 2:
            lo, hi = float(bounds[0]), float(bounds[1])
        else:
            lo = float(item.get("lo", item.get("min_val", item.get("min"))))
            hi = float(item.get("hi", item.get("max_val", item.get("max"))))
        init_raw = item.get("initial")
        init_v = float(init_raw) if init_raw is not None else None
        return SurfaceOptParam(name=name, bounds=(lo, hi), initial=init_v)
    raise ValueError(f"unsupported surface param spec {item!r}")


def em_optimize(
    project_path: str,
    params: list[Any],
    out_path: str,
    freq_hz: float | None = None,
    max_evals: int = 60,
    backend: str = "galerkin_pws",
    objective: str = "swr_gain",
    target_zenith_deg: float | None = None,
    max_swr: float = 2.0,
    respect_limits: bool = True,
) -> dict[str, Any]:
    """Global -> Local geometry optimizer for wires, parametric 3D surfaces, and CAD meshes.

    - **Wires**: pass ``WireCoordParam`` items ``{wire_id, endpoint, axis, lo, hi}`` to
      minimize SWR at ``freq_hz``.
    - **3D surfaces & imported CAD meshes**: pass ``{name, lo, hi}`` items (for
      ``imported_mesh``: ``scale_x``, ``scale_y``, ``scale_z``, ``scale_xy``,
      ``scale_uniform``, ``altitude_m`` — NOTE: ``scale_*`` values are relative
      multipliers applied to ``project_path``, so bracket around ``1.0`` when
      refining an already-scaled file or pass the unscaled baseline; for parametric
      templates: any float template parameter like ``patch_l_m``,
      ``feed_offset_frac``, ``chamfer_m``, ``height_m``).
      Runs Global Halton exploration + multi-start Nelder-Mead polish for
      ``objective`` in ``swr | swr_gain | gain | cp | limits``, respecting
      ``setup.limits`` (including band edges), and returns ``top_candidates`` across
      distinct resonance basins plus ``resonance_branch`` (``dX/df`` sign).
    """
    try:
        doc = load_project(project_path)
        f = float(doc.meta.freq_hz if freq_hz is None else freq_hz)
        if _is_native_surface(doc):
            surf_specs = [_parse_surface_opt_param(p) for p in params]
            if not surf_specs:
                raise ValueError("params must contain at least one surface parameter spec")
            eff_be = _resolve_backend(doc, backend)
            sres = optimize_surface(
                doc,
                surf_specs,
                freq_hz=f,
                objective=objective,
                max_evals=max(8, min(200, int(max_evals))),
                backend=eff_be,
                target_zenith_deg=target_zenith_deg,
                max_swr=float(max_swr),
                respect_limits=bool(respect_limits),
            )
            assert sres.best_document is not None
            clamp_warnings = _validate_doc_guards(sres.best_document)
            saved = save_project(sres.best_document, out_path)
            lim_summary: dict[str, Any] | None = None
            if sres.best_document.setup.limits:
                lim_chk = em_check_limits(str(saved), freq_hz=f, backend=eff_be)
                if lim_chk.get("ok"):
                    lim_summary = {
                        "passed": bool(lim_chk.get("passed")),
                        "n_rules": int(lim_chk.get("n_rules", 0)),
                        "worst_margin": lim_chk.get("worst_margin"),
                    }
            swr_f = _jfloat(sres.swr)
            max_g_f = _jfloat(sres.max_gain_dbi)
            ml_f: float | None = None
            real_g_f: float | None = None
            if swr_f is not None and swr_f >= 1.0:
                gm = (swr_f - 1.0) / (swr_f + 1.0)
                ml_f = _jfloat(10.0 * math.log10(max(1e-12, 1.0 - gm * gm)))
                if max_g_f is not None and ml_f is not None:
                    real_g_f = _jfloat(max_g_f + ml_f)
            ext_opt = _document_extent_mm(sres.best_document, f)
            opt_out: dict[str, Any] = {
                "ok": True,
                "path": str(saved),
                "freq_hz": f,
                "backend": eff_be,
                "objective": str(objective).strip().lower(),
                "model_hash": document_model_hash(sres.best_document),
                "final_swr": swr_f,
                "mismatch_loss_db": ml_f,
                "zin_ohm": {
                    "re": _jfloat(sres.zin_ohm.real),
                    "im": _jfloat(sres.zin_ohm.imag),
                },
                "max_gain_dbi": max_g_f,
                "realized_gain_dbi": real_g_f,
                "max_gain_dir_deg": sres.max_gain_dir_deg,
                "polarization": {
                    "sense": sres.pol_sense,
                    "ar_db": _jfloat(sres.ar_db),
                },
                "resonance_branch": sres.resonance_branch,
                "dx_df_ohm_per_ghz": _jfloat(sres.dx_df_ohm_per_ghz),
                "evals": int(sres.evals),
                "converged": bool(sres.converged),
                "final_values": [
                    {"name": sp.name, "value": _jfloat(sres.best_params[sp.name])}
                    for sp in surf_specs
                ],
                "top_candidates": sres.top_candidates,
                "limits": lim_summary,
            }
            if ext_opt is not None:
                opt_out["extent_mm"] = ext_opt["extent_mm"]
            if clamp_warnings:
                opt_out["warnings"] = clamp_warnings
            return opt_out

        specs = [_parse_opt_param(p) for p in params]
        if not specs:
            raise ValueError("params must contain at least one WireCoordParam")
        b = str(backend or "galerkin_pws").strip() or "galerkin_pws"
        res = optimize_swr(
            doc,
            specs,
            freq_hz=f,
            max_evals=max(10, min(500, int(max_evals))),
            backend=b,
        )
        saved = save_project(res.best_document, out_path)
        final_vals = [
            {
                "wire_id": sp.wire_id,
                "endpoint": sp.endpoint,
                "axis": sp.axis,
                "value": _jfloat(val),
            }
            for sp, val in zip(specs, res.best_params, strict=False)
        ]
        return {
            "ok": True,
            "path": str(saved),
            "freq_hz": f,
            "model_hash": document_model_hash(res.best_document),
            "final_swr": _jfloat(res.swr),
            "zin_ohm": {
                "re": _jfloat(res.zin_ohm.real),
                "im": _jfloat(res.zin_ohm.imag),
            },
            "evals": int(res.evals),
            "final_values": final_vals,
        }
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


def em_check_limits(
    project_path: str,
    freq_hz: float | None = None,
    backend: str = "galerkin_pws",
) -> dict[str, Any]:
    """Solve the project (and any rule frequency bands) and evaluate setup.limits pass/fail."""
    try:
        doc = load_project(project_path)
        _validate_doc_guards(doc)
        res = _solve_single_point(
            doc, freq_hz=freq_hz, backend=backend, include_farfield=True
        )
        f0 = float(res["freq_hz"])
        pts_by_f: dict[int, dict[str, Any]] = {
            round(f0): {
                "freq_hz": f0,
                "r_ohm": res["zin_ohm"]["re"],
                "x_ohm": res["zin_ohm"]["im"],
                "swr": res["swr"] if res["swr"] is not None else float("inf"),
                "gain_dbi": res["max_gain_dbi"],
                "max_gain_dbi": res["max_gain_dbi"],
                "fb_db": res["fb_db"],
            }
        }

        parsed_rules = parse_limits(doc.setup.limits)
        band_ranges: list[tuple[float, float]] = []
        pin_freqs: list[float] = []
        need_band_ff = False
        for rule in parsed_rules:
            lo = rule.f_min_hz
            hi = rule.f_max_hz
            if lo is not None and hi is not None:
                if hi > lo:
                    band_ranges.append((float(lo), float(hi)))
                    if rule.metric in ("gain_dbi", "fb_db"):
                        need_band_ff = True
                else:
                    # Single-frequency pin rule (f_min_hz == f_max_hz)
                    pin_freqs.append(float(lo))
                    if rule.metric in ("gain_dbi", "fb_db") and abs(float(lo) - f0) > 1.0:
                        need_band_ff = True
            elif lo is not None and f0 < float(lo):
                pin_freqs.append(float(lo))
                if rule.metric in ("gain_dbi", "fb_db"):
                    need_band_ff = True
            elif hi is not None and f0 > float(hi):
                pin_freqs.append(float(hi))
                if rule.metric in ("gain_dbi", "fb_db"):
                    need_band_ff = True

        if band_ranges or pin_freqs:
            n_rwg = int((res.get("mesh") or {}).get("n_rwg_edges") or 0)
            n_band = 5 if (need_band_ff or n_rwg > 600) else 7
            sample_freqs: set[int] = {round(pf) for pf in pin_freqs}
            for lo, hi in band_ranges:
                for fv in np.linspace(lo, hi, n_band):
                    sample_freqs.add(round(float(fv)))
            extra_f = sorted(
                float(fi) for fi in sample_freqs if fi not in pts_by_f
            )
            if extra_f:
                if need_band_ff:
                    for ef_hz in extra_f:
                        res_e = _solve_single_point(
                            doc,
                            freq_hz=ef_hz,
                            backend=backend,
                            include_farfield=True,
                        )
                        pts_by_f[round(ef_hz)] = {
                            "freq_hz": float(res_e["freq_hz"]),
                            "r_ohm": res_e["zin_ohm"]["re"],
                            "x_ohm": res_e["zin_ohm"]["im"],
                            "swr": (
                                res_e["swr"]
                                if res_e["swr"] is not None
                                else float("inf")
                            ),
                            "gain_dbi": res_e["max_gain_dbi"],
                            "max_gain_dbi": res_e["max_gain_dbi"],
                            "fb_db": res_e["fb_db"],
                        }
                else:
                    eff_backend = _resolve_backend(doc, backend)
                    ds_sw = sweep_frequencies(
                        doc, np.array(extra_f, dtype=float), backend_name=eff_backend
                    )
                    for sp in ds_sw.points:
                        fkey = round(float(sp.freq_hz))
                        pts_by_f[fkey] = {
                            "freq_hz": float(sp.freq_hz),
                            "r_ohm": _jfloat(sp.zin_ohm.real),
                            "x_ohm": _jfloat(sp.zin_ohm.imag),
                            "swr": (
                                _jfloat(sp.swr)
                                if sp.swr is not None
                                else float("inf")
                            ),
                            "gain_dbi": None,
                            "max_gain_dbi": None,
                            "fb_db": None,
                        }

        eval_pts = [pts_by_f[k] for k in sorted(pts_by_f)]
        report = evaluate_limits(parsed_rules, eval_pts)
        rule_rows = []
        margins: list[float] = []
        for rr in report.rules:
            m_val = _jfloat(rr.worst_margin)
            if m_val is not None:
                margins.append(m_val)
            rule_rows.append(
                {
                    "id": rr.rule_id,
                    "metric": rr.metric,
                    "op": rr.op,
                    "threshold": _jfloat(rr.threshold),
                    "passed": bool(rr.passed),
                    "margin": m_val,
                    "worst_freq_hz": _jfloat(rr.worst_freq_hz),
                }
            )
        return {
            "ok": True,
            "passed": bool(report.passed),
            "n_rules": len(rule_rows),
            "n_freq_points": len(eval_pts),
            "rules": rule_rows,
            "worst_margin": min(margins) if margins else None,
            "solve": res,
        }
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


def em_rev_branch(
    project_path: str,
    branch_name: str,
    from_rev_id: str | None = None,
) -> dict[str, Any]:
    """Create a new Git-like design revision branch inside the project file."""
    try:
        doc = load_project(project_path)
        parent_id = create_branch(doc, str(branch_name).strip(), from_rev_id=from_rev_id)
        save_project(doc, project_path)
        return {
            "ok": True,
            "path": str(project_path),
            "branch": str(branch_name).strip(),
            "from_rev_id": parent_id,
            "model_hash": document_model_hash(doc),
        }
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


def em_rev_commit(project_path: str, message: str) -> dict[str, Any]:
    """Commit the current project model snapshot to the active revision branch."""
    try:
        doc = load_project(project_path)
        rev_id = commit_revision(doc, str(message).strip())
        save_project(doc, project_path)
        branch = (doc.head or {}).get("branch", "main")
        return {
            "ok": True,
            "path": str(project_path),
            "rev_id": rev_id,
            "branch": str(branch),
            "model_hash": document_model_hash(doc),
        }
    except Exception as exc:  # noqa: BLE001
        return _err(exc)
