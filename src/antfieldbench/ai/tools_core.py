"""Core 11 AFB-10 headless AI/MCP tools (pure NumPy/stdlib).

Every tool enforces AntFieldBench's guarded core, persists mutations
atomically via :func:`save_project`, and returns a JSON-serializable
envelope ``{"ok": True, ...}`` or ``{"ok": False, "error": ...,
"error_type": ...}`` — never raising through an MCP server or Copilot loop.
"""
from __future__ import annotations

import inspect
import math
from typing import Any

import numpy as np

from ..analysis.derived import (
    fb_ratio_db,
    gain_dbi,
    polarization_summary_at,
    swr_from_zin,
)
from ..analysis.limits import evaluate_limits
from ..analysis.matching import match_series_ladder, match_series_reactance, pad_match
from ..analysis.optimizer import WireCoordParam, optimize_swr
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
    "af_build_template",
    "af_check_limits",
    "af_inspect_project",
    "af_load_preset",
    "af_match",
    "af_optimize",
    "af_rev_branch",
    "af_rev_commit",
    "af_solve",
    "af_sweep",
    "af_update_geometry",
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
    if _is_native_surface(doc) and b in ("galerkin_pws", "auto", ""):
        return "rwg_surface"
    return b


def _validate_doc_guards(doc: AntennaDocument) -> None:
    audit_res = doc.audit()
    errors = audit_res[0] if isinstance(audit_res, tuple) else audit_res.errors
    if errors:
        raise ModelGuardError("; ".join(str(e) for e in errors))
    if _is_native_surface(doc):
        spec = doc.primary_surface
        if spec is None:
            raise ModelGuardError("surface document missing primary_surface")
        build_surface_mesh_from_spec(spec, float(doc.meta.freq_hz))
    else:
        discretize_document(doc, float(doc.meta.freq_hz))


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
                idx = int(np.nanargmax(np.where(fin, ga, -np.inf)))
                max_gain = _jfloat(ga[idx])
                max_dir = {
                    "zenith": float(zen_flat[idx]),
                    "azimuth": float(az_flat[idx]),
                }
                fb_raw = ds.extras.get("fb_db")
                if fb_raw is None:
                    fb_raw = fb_ratio_db(
                        ga,
                        zen_flat,
                        az_flat,
                        rear_sector_deg=float(doc.setup.fb_rear_sector_deg),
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
        mesh_info: dict[str, Any] = {
            "is_surface": True,
            "surface_template": str(diag.get("surface_template") or ""),
            "n_triangles": int(diag.get("n_triangles", 0) or 0),
            "n_rwg_edges": n_edges,
            "max_rwg_edges": int(get_max_surface_rwg_edges()),
            "n_sources": int(diag.get("n_sources", 1) or 1),
            "solve_residual_rel": _jfloat(diag.get("solve_residual_rel")),
        }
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
    return {
        "ok": True,
        "freq_hz": freq,
        "zref_ohm": zref,
        "zin_ohm": {"re": _jfloat(zin.real), "im": _jfloat(zin.imag)},
        "swr": _jfloat(swr),
        "max_gain_dbi": max_gain,
        "max_gain_dir_deg": max_dir,
        "fb_db": fb_val,
        "polarization": pol_info,
        "power_balance_rel": p_bal,
        "mesh": mesh_info,
        "provenance": prov,
    }


_BUILD_SURFACE_KWARGS = frozenset({
    "ground_mode",
    "zref_ohm",
    "wire_conductivity_s_per_m",
    "offset_m",
    "rotation_deg",
    "limits",
})


def _build_surface_from_options(
    f_hz: float, kind: str, opts: dict[str, Any]
) -> AntennaDocument:
    raw = dict(opts)
    raw.pop("template", None)
    raw.pop("kind", None)
    kwargs: dict[str, Any] = {}
    surf_params: dict[str, Any] = {}
    nested_params = raw.pop("params", None)
    if isinstance(nested_params, dict):
        surf_params.update(nested_params)
    for k, v in raw.items():
        if k in _BUILD_SURFACE_KWARGS:
            if k in ("offset_m", "rotation_deg") and isinstance(v, (list, tuple)) and len(v) == 3:
                kwargs[k] = (float(v[0]), float(v[1]), float(v[2]))
            else:
                kwargs[k] = v
        else:
            surf_params[str(k)] = v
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


def af_build_template(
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
        _validate_doc_guards(doc)
        saved = save_project(doc, out_path)
        return {
            "ok": True,
            "path": str(saved),
            "template": key,
            "freq_hz": float(doc.meta.freq_hz),
            "model_hash": document_model_hash(doc),
            "summary": doc.stats(),
        }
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


def af_load_preset(preset_key: str, out_path: str) -> dict[str, Any]:
    """Load a built-in AntFieldBench preset by key and save it to out_path."""
    try:
        entry = find_preset(str(preset_key or "").strip())
        if entry is None:
            sample = [str(p["key"]) for p in all_presets()[:15]]
            return _err(
                ValueError(
                    f"unknown preset {preset_key!r}; call af_list_catalog('presets') "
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


def af_inspect_project(project_path: str) -> dict[str, Any]:
    """Inspect a project file: full document JSON, audit errors/warnings, stats, and min Δ/a."""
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
        if not _is_native_surface(doc):
            try:
                model = discretize_document(doc, float(doc.meta.freq_hz))
                if model.n_segments > 0:
                    ratios = model.lengths / np.maximum(model.radii, 1e-12)
                    min_da = _jfloat(np.min(ratios))
            except ModelGuardError as exc:
                errors.append(str(exc))
        return {
            "ok": True,
            "path": str(project_path),
            "model_hash": document_model_hash(doc),
            "document": doc.to_dict(),
            "check": {
                "errors": errors,
                "warnings": warnings,
                "stats": doc.stats(),
            },
            "min_delta_over_a": min_da,
        }
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


def af_update_geometry(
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
            existing = ant.get("surface")
            if isinstance(existing, dict) and "template" not in surf_in:
                merged_s = dict(existing)
                if isinstance(surf_in.get("params"), dict):
                    mp = dict(merged_s.get("params") or {})
                    mp.update(surf_in["params"])
                    merged_s["params"] = mp
                for k_s, v_s in surf_in.items():
                    if k_s != "params":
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
        _validate_doc_guards(new_doc)
        saved = save_project(new_doc, project_path)
        return {
            "ok": True,
            "path": str(saved),
            "model_hash": document_model_hash(new_doc),
            "changed_sections": changed,
            "summary": new_doc.stats(),
        }
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


def af_solve(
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


def af_sweep(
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
            rows.append(
                {
                    "freq_hz": float(pt.freq_hz),
                    "r_ohm": _jfloat(pt.zin_ohm.real),
                    "x_ohm": _jfloat(pt.zin_ohm.imag),
                    "swr": _jfloat(pt.swr),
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


def af_match(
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


def af_optimize(
    project_path: str,
    params: list[Any],
    out_path: str,
    freq_hz: float | None = None,
    max_evals: int = 120,
    backend: str = "galerkin_pws",
) -> dict[str, Any]:
    """Optimize wire coordinates to minimize SWR at freq_hz and save to out_path."""
    try:
        doc = load_project(project_path)
        if _is_native_surface(doc):
            raise ModelGuardError(
                "wire-coordinate SWR optimizer applies to wire models only; "
                "for 3D surfaces use af_edit_antenna('update_surface_params', ...)"
            )
        specs = [_parse_opt_param(p) for p in params]
        if not specs:
            raise ValueError("params must contain at least one WireCoordParam")
        f = float(doc.meta.freq_hz if freq_hz is None else freq_hz)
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


def af_check_limits(
    project_path: str,
    freq_hz: float | None = None,
    backend: str = "galerkin_pws",
) -> dict[str, Any]:
    """Solve the project and evaluate setup.limits pass/fail rules and margins."""
    try:
        doc = load_project(project_path)
        _validate_doc_guards(doc)
        res = _solve_single_point(
            doc, freq_hz=freq_hz, backend=backend, include_farfield=True
        )
        pt = {
            "freq_hz": res["freq_hz"],
            "r_ohm": res["zin_ohm"]["re"],
            "x_ohm": res["zin_ohm"]["im"],
            "swr": res["swr"] if res["swr"] is not None else float("inf"),
            "gain_dbi": res["max_gain_dbi"],
            "max_gain_dbi": res["max_gain_dbi"],
            "fb_db": res["fb_db"],
        }
        report = evaluate_limits(doc.setup.limits, [pt])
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
            "rules": rule_rows,
            "worst_margin": min(margins) if margins else None,
            "solve": res,
        }
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


def af_rev_branch(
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


def af_rev_commit(project_path: str, message: str) -> dict[str, Any]:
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
