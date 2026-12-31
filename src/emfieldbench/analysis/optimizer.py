"""M8 geometry optimizer (black-box, derivative-free).

Every objective evaluation is a FULL gated solve — the optimizer can
never fabricate an answer: the returned ``best_solution`` is a fresh
solve of the winning document carrying its own provenance, and the
evaluation budget is a hard cap (overrun is a refusal, not a quiet
"best so far" report).

Strategy decision (documented, not a measured superiority claim):
Nelder-Mead — the pipeline is a black box (segmentation, backend
internals), the parameter spaces here are small (≤ a handful of wire
coordinates), and the objective is smooth in geometry at fixed segment
counts. Comparison against gradient/global alternatives is M9
performance-profile territory, not claimed here.

Objective (v1): SWR at one frequency vs the project's ``zref_ohm`` —
the classic MMANA-class single-frequency wire tuning. Arbitrary python
callables are accepted for library users; the CLI exposes SWR.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import minimize

from ..model.document import AntennaDocument
from ..model.errors import MeshValidationError, ModelGuardError
from .derived import canonical_peak_index, gain_dbi, polarization_summary_at, swr_from_zin
from .limits import evaluate_limits, parse_limits

__all__ = [
    "OptimizationResult",
    "SurfaceOptParam",
    "SurfaceOptimizationResult",
    "WireCoordParam",
    "apply_params",
    "apply_surface_params",
    "optimize_surface",
    "optimize_swr",
]


@dataclass(frozen=True)
class WireCoordParam:
    """One bounded wire-endpoint coordinate (project length units)."""

    wire_id: int
    endpoint: str  # "p1" | "p2"
    axis: str  # "x" | "y" | "z"
    bounds: tuple[float, float]
    initial: float | None = None  # None = current document value


@dataclass
class OptimizationResult:
    best_params: list[float]
    best_objective: float  # SWR (or the custom objective's value)
    zin_ohm: complex
    swr: float
    evals: int
    history: list[dict[str, Any]] = field(default_factory=list)
    best_document: AntennaDocument | None = None
    best_solution: Any = None  # solver Solution (late import keeps layers clean)


def apply_params(
    doc: AntennaDocument,
    specs: list[WireCoordParam],
    values: list[float],
) -> AntennaDocument:
    """Return a NEW document with the endpoint coordinates replaced."""
    dd = doc.to_dict()
    for spec, v in zip(specs, values, strict=True):
        for antenna in dd["antennas"]:
            for wire in antenna["wires"]:
                if wire["id"] == spec.wire_id:
                    wire[spec.endpoint][spec.axis] = float(v)
                    break
    return AntennaDocument.from_dict(dd)


def _validate_specs(doc: AntennaDocument, specs: list[WireCoordParam]) -> list[float]:
    if not specs:
        raise ModelGuardError("optimize: no parameters given")
    if len({(s.wire_id, s.endpoint, s.axis) for s in specs}) != len(specs):
        raise ModelGuardError("optimize: duplicate parameter specs")
    wires: dict[int, dict[str, Any]] = {}
    ambiguous: set[int] = set()
    for a in doc.to_dict()["antennas"]:
        for w in a["wires"]:
            wid = int(w["id"])
            if wid in wires:
                ambiguous.add(wid)
            else:
                wires[wid] = w
    x0 = []
    for s in specs:
        if s.endpoint not in ("p1", "p2") or s.axis not in ("x", "y", "z"):
            raise ModelGuardError(
                f"optimize: endpoint/axis must be p1|p2 / x|y|z, got "
                f"{s.endpoint!r}/{s.axis!r}"
            )
        if s.wire_id in ambiguous:
            raise ModelGuardError(
                f"optimize: wire id {s.wire_id} appears in multiple antennas — ambiguous"
            )
        w = wires.get(s.wire_id)
        if w is None:
            raise ModelGuardError(f"optimize: wire id {s.wire_id} not in document")
        lo, hi = s.bounds
        if not (np.isfinite(lo) and np.isfinite(hi) and lo < hi):
            raise ModelGuardError(
                f"optimize: wire {s.wire_id} {s.endpoint}.{s.axis}: bounds must "
                f"be finite with lo < hi, got {s.bounds!r}"
            )
        cur = float(w[s.endpoint][s.axis])
        start = cur if s.initial is None else float(s.initial)
        if not (lo <= start <= hi):
            raise ModelGuardError(
                f"optimize: wire {s.wire_id} {s.endpoint}.{s.axis}: start {start} "
                f"outside bounds {s.bounds}"
            )
        x0.append(start)
    return x0


def optimize_swr(
    doc: AntennaDocument,
    specs: list[WireCoordParam],
    *,
    freq_hz: float | None = None,
    zref_ohm: float | None = None,
    max_evals: int = 300,
    backend: str = "reference_dense",
) -> OptimizationResult:
    """Minimize SWR(freq) over the bounded endpoint coordinates.

    Raises ``ModelGuardError`` on budget overrun or malformed specs —
    never returns a quietly-truncated search.
    """
    from ..solver import get_backend
    from ..solver.protocol import SolveProblem, SolverOptions

    freq = float(doc.meta.freq_hz if freq_hz is None else freq_hz)
    if not math.isfinite(freq) or freq <= 0.0:
        raise ModelGuardError(f"optimize: freq_hz must be finite and > 0, got {freq!r}")
    zref = float(zref_ohm if zref_ohm is not None else doc.setup.zref_ohm)
    if not math.isfinite(zref) or zref <= 0.0:
        raise ModelGuardError(f"optimize: zref_ohm must be finite and > 0, got {zref!r}")
    if isinstance(max_evals, bool) or int(max_evals) < 1:
        raise ModelGuardError(f"optimize: max_evals must be an integer >= 1, got {max_evals!r}")
    x0 = _validate_specs(doc, specs)
    bounds = [(s.bounds[0], s.bounds[1]) for s in specs]
    eff_backend = str(backend or "rwg_surface").strip() or "rwg_surface"
    if eff_backend in ("rwg_surface", "auto"):
        spec0 = doc.primary_surface
        sub0 = spec0.substrate if spec0 is not None else None
        if spec0 is not None and (
            spec0.template == "dielectric_dra"
            or (sub0 is not None and sub0.model == "pmchwt_3d")
        ):
            eff_backend = "pmchwt_rwg"
        elif sub0 is not None and sub0.model == "multilayer_25d":
            eff_backend = "multilayer_25d_mom"
    be = get_backend(eff_backend)

    history: list[dict[str, Any]] = []

    class Budget(Exception):
        pass

    def objective(x: np.ndarray) -> float:
        if len(history) >= int(max_evals):
            raise Budget
        doc_x = apply_params(doc, specs, [float(v) for v in x])
        sol = be.solve(SolveProblem(document=doc_x, freq_hz=freq),
                       SolverOptions(backend=backend))
        s = swr_from_zin(sol.zin, zref)
        history.append({
            "eval": len(history) + 1,
            "params": [float(v) for v in x],
            "swr": s,
            "zin_re": sol.zin.real,
            "zin_im": sol.zin.imag,
        })
        return s

    try:
        res = minimize(
            objective, x0, method="Nelder-Mead", bounds=bounds,
            options={
                "xatol": 1e-4,
                "fatol": 1e-8,
                "maxiter": int(max_evals) + 1,
                "maxfev": int(max_evals) + 1,
            },
        )
    except Budget as exc:  # pragma: no cover - path exercised in tests
        raise ModelGuardError(
            f"optimize: evaluation budget ({max_evals} full solves) exhausted "
            f"without convergence — raise --max-evals or narrow the bounds"
        ) from exc
    if not res.success:
        raise ModelGuardError(
            f"optimize: Nelder-Mead did not converge ({res.message}) after "
            f"{len(history)} evaluation(s) — raise --max-evals or narrow bounds"
        )

    best_x = [float(v) for v in res.x]
    # THE verification leg: re-solve the winning document from scratch —
    # the reported answer is a fresh gated solve, not the optimizer's word
    best_doc = apply_params(doc, specs, best_x)
    best_sol = be.solve(SolveProblem(document=best_doc, freq_hz=freq),
                        SolverOptions(backend=backend))
    best_swr = swr_from_zin(best_sol.zin, zref)
    return OptimizationResult(
        best_params=best_x,
        best_objective=best_swr,
        zin_ohm=best_sol.zin,
        swr=best_swr,
        evals=len(history),
        history=history,
        best_document=best_doc,
        best_solution=best_sol,
    )


_IMPORTED_SCALE_PARAMS = frozenset(
    {"scale_x", "scale_y", "scale_z", "scale_xy", "scale_uniform"}
)
_SURFACE_OBJECTIVES = frozenset({"swr", "swr_gain", "gain", "cp", "limits"})
_HALTON_PRIMES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29)


@dataclass(frozen=True)
class SurfaceOptParam:
    """One bounded 3D surface optimization variable (template param or CAD scale)."""

    name: str
    bounds: tuple[float, float]
    initial: float | None = None


@dataclass
class SurfaceOptimizationResult:
    """Verified outcome of Global -> Local 3D surface optimization."""

    best_params: dict[str, float]
    best_objective: float
    zin_ohm: complex
    swr: float
    max_gain_dbi: float | None
    max_gain_dir_deg: dict[str, float] | None
    ar_db: float | None
    pol_sense: str | None
    dx_df_ohm_per_ghz: float | None
    resonance_branch: str | None
    evals: int
    converged: bool
    top_candidates: list[dict[str, Any]] = field(default_factory=list)
    best_document: AntennaDocument | None = None
    best_solution: Any = None


def _halton_sequence(n: int, dim: int) -> np.ndarray:
    """Deterministic low-discrepancy Halton samples in ``[0, 1]^dim``."""
    pts = np.zeros((max(0, int(n)), max(1, int(dim))), dtype=np.float64)
    for d in range(dim):
        base = _HALTON_PRIMES[d % len(_HALTON_PRIMES)]
        for i in range(n):
            f = 1.0
            r = 0.0
            k = i + 1
            while k > 0:
                f /= base
                r += f * (k % base)
                k //= base
            pts[i, d] = r
    return pts


def _is_imported_mesh_doc(doc: AntennaDocument) -> tuple[bool, str]:
    surf = doc.antennas[0].surface if doc.antennas else None
    if surf is None:
        raise ModelGuardError("optimize_surface: document has no 3D surface antenna")
    tpl = str(surf.template or "").strip()
    return tpl == "imported_mesh", tpl


def _validate_surface_specs(
    doc: AntennaDocument,
    specs: list[SurfaceOptParam],
) -> list[float]:
    from ..formulation.rwg_meshes import SURFACE_PARAM_SPECS, default_surface_params

    if not specs:
        raise ModelGuardError("optimize_surface: no parameters given")
    names = [str(s.name).strip() for s in specs]
    if len(set(names)) != len(names):
        raise ModelGuardError("optimize_surface: duplicate parameter names")

    is_imported, tpl = _is_imported_mesh_doc(doc)
    surf = doc.antennas[0].surface
    assert surf is not None

    if is_imported:
        allowed = _IMPORTED_SCALE_PARAMS | {"altitude_m"}
        if "scale_uniform" in names and any(
            k in names for k in ("scale_x", "scale_y", "scale_z", "scale_xy")
        ):
            raise ModelGuardError(
                "optimize_surface: cannot combine 'scale_uniform' with axis-specific scales"
            )
        if "scale_xy" in names and ("scale_x" in names or "scale_y" in names):
            raise ModelGuardError(
                "optimize_surface: cannot combine 'scale_xy' with 'scale_x' or 'scale_y'"
            )
        spec_bounds: dict[str, tuple[float, float]] = {}
        cur_vals: dict[str, float] = {k: 1.0 for k in _IMPORTED_SCALE_PARAMS}
        cur_vals["altitude_m"] = float(doc.ground.add_height_m)
    else:
        raw_specs = SURFACE_PARAM_SPECS.get(tpl, [])
        spec_bounds = {}
        for row in raw_specs:
            pname, unit, lo_v, hi_v = str(row[0]), str(row[2]), float(row[3]), float(row[4])
            if unit == "int":
                continue  # integer mesh counts are not continuous optimization variables
            scale_u = 1e-3 if unit == "mm" else 1.0
            spec_bounds[pname] = (lo_v * scale_u, hi_v * scale_u)
        allowed = set(spec_bounds) | {"altitude_m"}
        defaults = default_surface_params(tpl, float(doc.meta.freq_hz))
        cur_vals = {k: float(v) for k, v in defaults.items()}
        for k, v in (surf.params or {}).items():
            cur_vals[str(k)] = float(v)
        cur_vals["altitude_m"] = float(doc.ground.add_height_m)

    x0: list[float] = []
    for s in specs:
        nm = str(s.name).strip()
        if nm not in allowed:
            raise ModelGuardError(
                f"optimize_surface: unknown or non-continuous parameter {nm!r} for "
                f"{tpl!r}; allowed: {sorted(allowed)}"
            )
        lo, hi = float(s.bounds[0]), float(s.bounds[1])
        if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
            raise ModelGuardError(
                f"optimize_surface: {nm} bounds must be finite with lo < hi, got {s.bounds!r}"
            )
        if nm in _IMPORTED_SCALE_PARAMS:
            if lo < 0.05 or hi > 5.0:
                raise ModelGuardError(
                    f"optimize_surface: scale parameter {nm} bounds must stay within "
                    f"[0.05, 5.0], got [{lo}, {hi}]"
                )
        elif nm == "altitude_m":
            if lo < 0.0:
                raise ModelGuardError(
                    f"optimize_surface: altitude_m lower bound must be >= 0, got {lo}"
                )
        elif nm in spec_bounds:
            g_lo, g_hi = spec_bounds[nm]
            if lo < g_lo - 1e-12 or hi > g_hi + 1e-12:
                raise ModelGuardError(
                    f"optimize_surface: {nm} bounds [{lo:g}, {hi:g}] exceed template "
                    f"guard range [{g_lo:g}, {g_hi:g}]"
                )
        cur = float(cur_vals.get(nm, 0.5 * (lo + hi)))
        start = float(s.initial) if s.initial is not None else max(lo, min(hi, cur))
        start = max(lo, min(hi, start))
        x0.append(start)
    return x0


def apply_surface_params(
    doc: AntennaDocument,
    specs: list[SurfaceOptParam],
    values: list[float],
) -> AntennaDocument:
    """Return a NEW 3D surface document with template params or CAD scales applied."""
    from ..io.cad_mesh import scale_imported_mesh_surface

    is_imported, _tpl = _is_imported_mesh_doc(doc)
    dd = doc.to_dict()
    surf_d = dd["antennas"][0]["surface"]
    val_map = {str(s.name).strip(): float(v) for s, v in zip(specs, values, strict=True)}

    if "altitude_m" in val_map:
        dd["ground"]["add_height_m"] = float(val_map["altitude_m"])

    if is_imported:
        sx = val_map.get("scale_x", val_map.get("scale_xy", val_map.get("scale_uniform", 1.0)))
        sy = val_map.get("scale_y", val_map.get("scale_xy", val_map.get("scale_uniform", 1.0)))
        sz = val_map.get("scale_z", val_map.get("scale_uniform", 1.0))
        if any(k in val_map for k in _IMPORTED_SCALE_PARAMS):
            dd["antennas"][0]["surface"] = scale_imported_mesh_surface(
                surf_d, scale_x=sx, scale_y=sy, scale_z=sz
            )
    else:
        pdict = dict(surf_d.get("params") or {})
        for k, v in val_map.items():
            if k != "altitude_m":
                pdict[k] = float(v)
        surf_d["params"] = pdict
        sub_d = surf_d.get("substrate")
        if isinstance(sub_d, dict):
            layers = sub_d.get("layers")
            if isinstance(layers, list) and layers and isinstance(layers[0], dict):
                h_key = (
                    "dra_height_m"
                    if "dra_height_m" in val_map
                    else ("height_m" if "height_m" in val_map else None)
                )
                if h_key is not None:
                    layers[0]["thickness_m"] = round(float(val_map[h_key]), 9)
    return AntennaDocument.from_dict(dd)


def _quick_surface_farfield(
    doc: AntennaDocument,
    sol: Any,
    freq_hz: float,
    *,
    step_deg: float = 10.0,
    need_pol: bool = False,
) -> tuple[float | None, dict[str, float] | None, float | None, str | None, float | None]:
    """Fast surface far-field summary on an angular grid (10 deg screen / 5 deg verify)."""
    from ..fields.farfield import compute_surface_far_field

    upper = doc.ground.mode in ("perfect", "real")
    zen_axis = np.arange(0.0, (90.0 if upper else 180.0) + 1e-9, float(step_deg))
    az_axis = np.arange(0.0, 360.0, float(step_deg))
    zz, aa = np.meshgrid(zen_axis, az_axis, indexing="ij")
    zen_flat = zz.ravel()
    az_flat = aa.ravel()

    ds = compute_surface_far_field(
        doc,
        sol.effective_currents(),
        sol.provenance,
        freq_hz=freq_hz,
        p_acc_w=float(sol.diagnostics.get("p_acc_w", 0.0)),
        zenith_deg=zen_flat,
        azimuth_deg=az_flat,
        rear_sector_deg=float(doc.setup.fb_rear_sector_deg),
    )
    p_acc = float(ds.extras.get("p_acc_w", 0.0) or 0.0)
    if p_acc <= 0.0:
        return None, None, None, None, None
    ga = gain_dbi(ds.e_theta, ds.e_phi, p_acc)
    fin = np.isfinite(ga)
    if not np.any(fin):
        return None, None, None, None, None
    _g_pk, idx = canonical_peak_index(ga, fin, zen_flat, az_flat)
    idx = int(idx)
    max_g = float(ga[idx])
    max_dir = {"zenith": float(zen_flat[idx]), "azimuth": float(az_flat[idx])}
    fb_v = ds.extras.get("fb_db") if "fb_db" in ds.extras else None
    fb_f = float(fb_v) if fb_v is not None and math.isfinite(float(fb_v)) else None
    ar_f: float | None = None
    sense_s: str | None = None
    if need_pol:
        ps = polarization_summary_at(ds.e_theta, ds.e_phi, p_acc, idx)
        sense_s = str(ps.get("sense") or "")
        ar_raw = ps.get("ar_db")
        if ar_raw is not None and math.isfinite(float(ar_raw)):
            ar_f = float(ar_raw)
    return max_g, max_dir, ar_f, sense_s, fb_f


def _limit_violation_penalty(
    lim_rules: list[Any],
    points_by_f: dict[int, dict[str, Any]],
) -> float:
    """Compute smooth non-negative penalty from any violated ``doc.setup.limits`` rules."""
    if not lim_rules:
        return 0.0
    pts = list(points_by_f.values())
    pen = 0.0
    for rule in lim_rules:
        try:
            rep = evaluate_limits([rule], pts)
        except ValueError:
            continue  # band does not overlap evaluated frequencies
        for item in rep.rules:
            if item.passed:
                continue
            m = abs(float(item.worst_margin)) if math.isfinite(float(item.worst_margin)) else 10.0
            scale = 0.1 if item.metric in ("r_ohm", "x_ohm") else 1.0
            v = m * scale
            pen += 3.0 * v * v + 1.5 * v + 0.5
    return pen


def optimize_surface(
    doc: AntennaDocument,
    specs: list[SurfaceOptParam],
    *,
    freq_hz: float | None = None,
    zref_ohm: float | None = None,
    objective: str = "swr_gain",
    max_evals: int = 50,
    backend: str = "rwg_surface",
    target_zenith_deg: float | None = None,
    max_swr: float = 2.0,
    respect_limits: bool = True,
) -> SurfaceOptimizationResult:
    """Global -> Local multi-objective optimizer for 3D surface templates & CAD meshes.

    Stage 1 explores the full bounded parameter box using deterministic Halton
    low-discrepancy sampling (crossing non-convex inter-mode ridges cleanly).
    Stage 2 polishes the top spatially distinct basin(s) with bounded
    Nelder-Mead, incorporating band-edge limit checks when ``doc.setup.limits``
    defines frequency bands. Stage 3 re-solves the winning geometry from scratch
    at full 5-deg far-field resolution and classifies ``dX/df`` resonance branch.
    """
    from ..solver import get_backend
    from ..solver.protocol import SolveProblem, SolverOptions

    freq = float(doc.meta.freq_hz if freq_hz is None else freq_hz)
    if not math.isfinite(freq) or freq <= 0.0:
        raise ModelGuardError(f"optimize_surface: freq_hz must be finite and > 0, got {freq!r}")
    zref = float(zref_ohm if zref_ohm is not None else doc.setup.zref_ohm)
    if not math.isfinite(zref) or zref <= 0.0:
        raise ModelGuardError(f"optimize_surface: zref_ohm must be finite and > 0, got {zref!r}")
    obj_mode = str(objective or "swr_gain").strip().lower()
    if obj_mode not in _SURFACE_OBJECTIVES:
        raise ModelGuardError(
            f"optimize_surface: objective must be one of {sorted(_SURFACE_OBJECTIVES)}, "
            f"got {objective!r}"
        )
    budget = max(8, min(200, int(max_evals)))
    x0 = _validate_surface_specs(doc, specs)
    bounds = [(float(s.bounds[0]), float(s.bounds[1])) for s in specs]
    lo_arr = np.array([b[0] for b in bounds], dtype=np.float64)
    hi_arr = np.array([b[1] for b in bounds], dtype=np.float64)
    span_arr = np.maximum(hi_arr - lo_arr, 1e-12)
    dim = len(specs)

    eff_backend = str(backend or "rwg_surface").strip() or "rwg_surface"
    if eff_backend in ("rwg_surface", "auto"):
        spec0 = doc.primary_surface
        sub0 = spec0.substrate if spec0 is not None else None
        if spec0 is not None and (
            spec0.template == "dielectric_dra"
            or (sub0 is not None and sub0.model == "pmchwt_3d")
        ):
            eff_backend = "pmchwt_rwg"
        elif sub0 is not None and sub0.model == "multilayer_25d":
            eff_backend = "multilayer_25d_mom"
    be = get_backend(eff_backend)
    lim_rules = parse_limits(doc.setup.limits) if (respect_limits and doc.setup.limits) else []
    need_edge_ff = any(r.metric in ("gain_dbi", "fb_db") for r in lim_rules)
    need_ff = (
        obj_mode in ("swr_gain", "gain", "cp", "limits")
        or target_zenith_deg is not None
        or need_edge_ff
    )
    need_pol = obj_mode == "cp"
    band_edge_rwg_cap = 4500

    # Collect unique band-edge & single-frequency pin targets from setup.limits
    band_edges: list[float] = []
    for r in lim_rules:
        cand_fs: list[float] = []
        if r.f_min_hz is not None and r.f_max_hz is not None:
            if r.f_max_hz > r.f_min_hz:
                cand_fs = [float(r.f_min_hz), float(r.f_max_hz)]
            else:
                cand_fs = [float(r.f_min_hz)]
        elif r.f_min_hz is not None and freq < float(r.f_min_hz):
            cand_fs = [float(r.f_min_hz)]
        elif r.f_max_hz is not None and freq > float(r.f_max_hz):
            cand_fs = [float(r.f_max_hz)]
        for fe in cand_fs:
            if abs(fe - freq) > 1.0 and all(abs(fe - e) > 1.0 for e in band_edges):
                band_edges.append(fe)

    eval_records: list[dict[str, Any]] = []
    probe_errors: list[str] = []
    eval_count = 0

    def _evaluate(x_vec: np.ndarray, *, check_band_edges: bool = False) -> float:
        nonlocal eval_count
        if eval_count >= budget:
            return 1.0e9
        xc = np.clip(np.asarray(x_vec, dtype=np.float64), lo_arr, hi_arr)
        eval_count += 1
        try:
            doc_x = apply_surface_params(doc, specs, [float(v) for v in xc])
            sol = be.solve(
                SolveProblem(document=doc_x, freq_hz=freq),
                SolverOptions(backend=eff_backend),
            )
        except (ModelGuardError, MeshValidationError, ValueError, RuntimeError) as exc:
            err_msg = str(exc).strip()
            if err_msg and err_msg not in probe_errors and len(probe_errors) < 3:
                probe_errors.append(err_msg)
            return 1.0e6

        zin = complex(sol.zin)
        swr = float(swr_from_zin(zin, zref))
        if not math.isfinite(swr):
            return 1.0e6

        max_g: float | None = None
        max_dir: dict[str, float] | None = None
        ar_f: float | None = None
        sense_s: str | None = None
        fb_f: float | None = None
        if need_ff:
            max_g, max_dir, ar_f, sense_s, fb_f = _quick_surface_farfield(
                doc_x, sol, freq, step_deg=10.0, need_pol=need_pol
            )

        pts_by_f: dict[int, dict[str, Any]] = {
            round(freq): {
                "freq_hz": freq,
                "r_ohm": float(zin.real),
                "x_ohm": float(zin.imag),
                "swr": swr,
                "gain_dbi": max_g,
                "fb_db": fb_f,
            }
        }
        n_rwg = int(sol.diagnostics.get("n_edges", sol.diagnostics.get("n_segments", 0)) or 0)
        edges_evaluated = 0
        if check_band_edges and band_edges and n_rwg <= band_edge_rwg_cap:
            for fe in band_edges[:4]:
                try:
                    sol_e = be.solve(
                        SolveProblem(document=doc_x, freq_hz=fe),
                        SolverOptions(backend=backend),
                    )
                    ze = complex(sol_e.zin)
                    eg: float | None = None
                    efb: float | None = None
                    if need_edge_ff:
                        eg, _edir, _ear, _esense, efb = _quick_surface_farfield(
                            doc_x, sol_e, fe, step_deg=15.0, need_pol=False
                        )
                    pts_by_f[round(fe)] = {
                        "freq_hz": fe,
                        "r_ohm": float(ze.real),
                        "x_ohm": float(ze.imag),
                        "swr": float(swr_from_zin(ze, zref)),
                        "gain_dbi": eg,
                        "fb_db": efb,
                    }
                    edges_evaluated += 1
                except Exception:  # noqa: BLE001
                    pass

        did_check_band = bool(
            check_band_edges and band_edges and edges_evaluated == len(band_edges[:4])
        )
        lim_pen = _limit_violation_penalty(lim_rules, pts_by_f) if lim_rules else 0.0
        swr_pen = (swr - 1.0) ** 2 + 0.5 * max(0.0, swr - 1.0)
        g_val = float(max_g) if max_g is not None and math.isfinite(max_g) else -10.0
        beam_pen = 0.0
        if target_zenith_deg is not None and max_dir is not None:
            beam_pen = 0.025 * abs(float(max_dir["zenith"]) - float(target_zenith_deg))

        if obj_mode == "swr":
            cost = swr + lim_pen + beam_pen
        elif obj_mode == "swr_gain":
            cost = swr_pen - 0.35 * g_val + lim_pen + beam_pen
        elif obj_mode == "gain":
            over_swr = max(0.0, swr - float(max_swr))
            cost = -g_val + 4.0 * over_swr * over_swr + 1.5 * over_swr + lim_pen + beam_pen
        elif obj_mode == "cp":
            ar_val = float(ar_f) if ar_f is not None and math.isfinite(ar_f) else 40.0
            cost = swr_pen + 0.45 * ar_val - 0.15 * g_val + lim_pen + beam_pen
        else:  # "limits"
            cost = lim_pen + swr_pen - 0.25 * g_val + beam_pen

        eval_records.append(
            {
                "x": xc.copy(),
                "u": (xc - lo_arr) / span_arr,
                "cost": float(cost),
                "zin_re": float(zin.real),
                "zin_im": float(zin.imag),
                "swr": swr,
                "max_gain_dbi": max_g,
                "max_gain_dir_deg": max_dir,
                "ar_db": ar_f,
                "lim_pen": float(lim_pen),
                "band_checked": did_check_band,
            }
        )
        return float(cost)

    # --- Stage 1: Global deterministic space-filling exploration ---
    # Sample wide positive scale ratios (hi/lo >= 2.5) in log-space so small
    # aspect-ratio basins (e.g. 0.15..0.35x) get equal coverage per octave.
    log_mask = np.array(
        [
            (sp.name in _IMPORTED_SCALE_PARAMS and b[0] > 0.0 and (b[1] / b[0]) >= 2.5)
            for sp, b in zip(specs, bounds, strict=True)
        ],
        dtype=bool,
    )

    def _u_to_x(u_vec: np.ndarray) -> np.ndarray:
        x_out = lo_arr + u_vec * span_arr
        for d in range(dim):
            if log_mask[d]:
                l0, l1 = math.log(lo_arr[d]), math.log(hi_arr[d])
                x_out[d] = math.exp(l0 + float(u_vec[d]) * (l1 - l0))
        return np.clip(x_out, lo_arr, hi_arr)

    n_global = max(6, min(int(round(budget * 0.52)), 14 + 9 * dim))
    u_seeds: list[np.ndarray] = [
        (np.asarray(x0, dtype=np.float64) - lo_arr) / span_arr,
        np.full(dim, 0.5, dtype=np.float64),
    ]
    halton = _halton_sequence(max(0, n_global - len(u_seeds)), dim)
    for row in halton:
        u_seeds.append(row)

    for idx_u, u in enumerate(u_seeds):
        if eval_count >= n_global:
            break
        # Seed 0 is the exact starting point x0; subsequent seeds use _u_to_x
        x_probe = np.asarray(x0, dtype=np.float64) if idx_u == 0 else _u_to_x(u)
        _evaluate(x_probe, check_band_edges=False)

    if not eval_records:
        reason = f" (first failure: {probe_errors[0]})" if probe_errors else ""
        scale_hint = ""
        if any(sp.name in _IMPORTED_SCALE_PARAMS for sp in specs):
            scale_hint = (
                " Note: scale_* bounds are relative multipliers on project_path "
                "(not absolute scales from an earlier baseline) — bracket around 1.0 "
                "when refining an already-scaled file, or pass the unscaled baseline."
            )
        raise ModelGuardError(
            "optimize_surface: every global probe failed solver/mesh guards; "
            f"narrow bounds or check mesh quality{reason}.{scale_hint}"
        )

    # Pick up to 2 spatially distinct promising basins for local Nelder-Mead polish.
    # When band-edge limits exist, screen the top distinct Stage-1 basins WITH true
    # band-edge evaluation before picking Stage-2 starts so narrowband center spikes
    # do not crowd out genuine full-band basins.
    ranked = sorted(eval_records, key=lambda r: r["cost"])
    if band_edges and (eval_count + 2 < budget):
        distinct_s1: list[dict[str, Any]] = [ranked[0]]
        for rec in ranked[1:]:
            if all(float(np.linalg.norm(rec["u"] - s["u"])) >= 0.20 for s in distinct_s1):
                distinct_s1.append(rec)
                if len(distinct_s1) >= 4:
                    break
        for rec in distinct_s1:
            if eval_count >= budget - 4:
                break
            _evaluate(rec["x"], check_band_edges=True)
        band_recs = [r for r in eval_records if r["band_checked"]]
        ranked = sorted(band_recs or eval_records, key=lambda r: r["cost"])

    starts: list[dict[str, Any]] = [ranked[0]]
    for rec in ranked[1:]:
        if all(float(np.linalg.norm(rec["u"] - s["u"])) >= 0.25 for s in starts):
            starts.append(rec)
            if len(starts) >= 2:
                break

    # --- Stage 2: Bounded Nelder-Mead local polish (with band-edge checks if present) ---
    converged_any = False
    rem_total = max(0, budget - eval_count)
    if rem_total >= 4:
        allocs = (
            [int(round(rem_total * 0.65)), rem_total - int(round(rem_total * 0.65))]
            if len(starts) >= 2 and rem_total >= 12
            else [rem_total]
        )
        for st_rec, sub_budget in zip(starts, allocs, strict=False):
            if sub_budget < 4 or eval_count >= budget:
                break
            sub_used = 0
            # Build a well-scaled initial simplex around the basin center (~10% of span)
            x_start = st_rec["x"].copy()
            simplex = np.tile(x_start, (dim + 1, 1))
            for d in range(dim):
                step = 0.08 * span_arr[d]
                cand_v = x_start[d] + step
                if cand_v > hi_arr[d]:
                    cand_v = max(lo_arr[d], x_start[d] - step)
                simplex[d + 1, d] = cand_v

            class _SubBudget(Exception):
                pass

            def _sub_obj(x_arr: np.ndarray, _lim: int = sub_budget) -> float:
                nonlocal sub_used
                if sub_used >= _lim or eval_count >= budget:
                    raise _SubBudget
                sub_used += 1
                return _evaluate(x_arr, check_band_edges=bool(band_edges))

            try:
                nm_res = minimize(
                    _sub_obj,
                    x_start,
                    method="Nelder-Mead",
                    bounds=bounds,
                    options={
                        "initial_simplex": simplex,
                        "xatol": 2e-3,
                        "fatol": 1e-3,
                        "maxiter": sub_budget + 1,
                        "maxfev": sub_budget + 1,
                    },
                )
                if nm_res.success:
                    converged_any = True
            except _SubBudget:
                pass

    # When band_edges exist, always rank genuinely band-checked candidates ahead of
    # single-frequency Stage-1 records so a candidate that ignores band edges can
    # never beat a band-verified candidate (even when no candidate passes all rules).
    has_band_checked = bool(band_edges) and any(r["band_checked"] for r in eval_records)
    final_ranked = sorted(
        eval_records,
        key=lambda r: (
            0
            if (r["band_checked"] and r["lim_pen"] == 0.0)
            else (
                1
                if (not has_band_checked and r["lim_pen"] == 0.0)
                else (2 if r["band_checked"] else 3)
            ),
            r["cost"],
        ),
    )
    winner = final_ranked[0]

    # Collect up to 3 spatially distinct basin summaries for Pareto transparency
    top_basins: list[dict[str, Any]] = []
    seen_u: list[np.ndarray] = []
    for rec in final_ranked:
        if all(float(np.linalg.norm(rec["u"] - su)) >= 0.20 for su in seen_u):
            seen_u.append(rec["u"])
            top_basins.append(
                {
                    "params": {
                        sp.name: round(float(val), 5)
                        for sp, val in zip(specs, rec["x"], strict=True)
                    },
                    "zin_ohm": {"re": round(rec["zin_re"], 3), "im": round(rec["zin_im"], 3)},
                    "swr": round(float(rec["swr"]), 4),
                    "max_gain_dbi": (
                        round(float(rec["max_gain_dbi"]), 3)
                        if rec["max_gain_dbi"] is not None
                        else None
                    ),
                    "max_gain_dir_deg": rec["max_gain_dir_deg"],
                    "limits_penalty": round(float(rec["lim_pen"]), 4),
                    "band_checked": bool(rec["band_checked"]),
                }
            )
            if len(top_basins) >= 3:
                break

    # --- Stage 3: Fresh guarded full verification leg (5-deg far-field + dX/df) ---
    best_x = [float(v) for v in winner["x"]]
    best_doc = apply_surface_params(doc, specs, best_x)
    best_sol = be.solve(
        SolveProblem(document=best_doc, freq_hz=freq),
        SolverOptions(backend=backend),
    )
    best_zin = complex(best_sol.zin)
    best_swr = float(swr_from_zin(best_zin, zref))
    v_gain, v_dir, v_ar, v_sense, _v_fb = _quick_surface_farfield(
        best_doc, best_sol, freq, step_deg=5.0, need_pol=True
    )

    dx_df: float | None = None
    branch_lbl: str | None = None
    try:
        df = 0.01 * freq
        sol_lo = be.solve(
            SolveProblem(document=best_doc, freq_hz=freq - df),
            SolverOptions(backend=backend),
        )
        sol_hi = be.solve(
            SolveProblem(document=best_doc, freq_hz=freq + df),
            SolverOptions(backend=backend),
        )
        dx_df = float((complex(sol_hi.zin).imag - complex(sol_lo.zin).imag) / ((2.0 * df) / 1e9))
        branch_lbl = "series (dX/df > 0)" if dx_df >= 0.0 else "parallel (dX/df < 0)"
    except Exception:  # noqa: BLE001
        pass

    return SurfaceOptimizationResult(
        best_params={sp.name: float(val) for sp, val in zip(specs, best_x, strict=True)},
        best_objective=float(winner["cost"]),
        zin_ohm=best_zin,
        swr=best_swr,
        max_gain_dbi=v_gain,
        max_gain_dir_deg=v_dir,
        ar_db=v_ar,
        pol_sense=v_sense,
        dx_df_ohm_per_ghz=dx_df,
        resonance_branch=branch_lbl,
        evals=int(eval_count),
        converged=bool(converged_any),
        top_candidates=top_basins,
        best_document=best_doc,
        best_solution=best_sol,
    )
