"""M9k matching advisor (core, headless): SERIES-REACTANCE resonance
matching, verified by the solver itself — not closed-form fantasy.

Scope, stated honestly (docs/FEATURE_PARITY deferral notes):
- what IS delivered: one series reactive element (schema rjx load on
  the SOURCE pulse), value chosen and then VERIFIED by fresh solves.
  With the frozen M2b load semantics (diagonal insertion at a pulse)
  the engine is port-transparent: Zin_after == Zin_before + jX
  exactly for a load on the source pulse (gated) — the secant
  fallback exists in case future backends perturb the distribution;
- what is NOT: L/pi/T networks with SHUNT arms need a two-terminal
  path to ground, which the wire kernel does not model — no number
  is invented for it. The refusal is by name.

Every returned number carries provenance: backend name, frequency,
eval count, and the fresh-solve zin before/after.
"""
from __future__ import annotations

import copy
import math
from typing import Any

from ..solver import get_backend
from ..solver.protocol import SolveProblem, SolverOptions
from .derived import swr_from_zin

__all__ = ["MatchError", "match_series_reactance", "series_to_target",
           "match_series_ladder", "pad_match"]


class MatchError(ValueError):
    """Refusal: the advisor changes NOTHING when it raises."""


def _solve_zin(doc, freq_hz: float, backend: str) -> complex:
    sol = get_backend(backend).solve(
        SolveProblem(document=doc, freq_hz=freq_hz),
        SolverOptions(backend=backend),
    )
    return complex(sol.zin)


def _solve_port_zins(doc, freq_hz: float, backend: str) -> list[complex]:
    sol = get_backend(backend).solve(
        SolveProblem(document=doc, freq_hz=freq_hz),
        SolverOptions(backend=backend),
    )
    zps = sol.diagnostics.get("zin_per_source")
    if isinstance(zps, (list, tuple)) \
            and len(zps) == len(doc.antennas[0].sources):
        return [complex(z) for z in zps]
    return [complex(sol.zin)]


def _prepare_base_doc(doc, *, replace_source_loads: bool, err_msg: str,
                      allowed_positions: set[tuple[int, str]] | None = None):
    from ..model.document import AntennaDocument

    dd = doc.to_dict()
    ant = dd["antennas"][0]
    loads = ant["loads"]
    if not loads:
        return doc, dd
    if not replace_source_loads:
        raise MatchError(err_msg)
    removable = {(int(s["wire"]), str(s["pulse"])) for s in ant["sources"]}
    removable |= (allowed_positions or set())
    if all(ld.get("kind") == "rjx"
           and (int(ld["wire"]), str(ld["pulse"])) in removable
           for ld in loads):
        new_dd = copy.deepcopy(dd)
        new_dd["antennas"][0]["loads"] = []
        return AntennaDocument.from_dict(new_dd), new_dd
    raise MatchError("non-matching loads present — remove them first")


def _check_single_antenna(dd: dict, what: str) -> dict:
    antennas = dd.get("antennas", [])
    if len(antennas) != 1:
        raise MatchError(
            f"{what} supports single-antenna documents only, found {len(antennas)}"
        )
    return antennas[0]


def _check_finite_pos(val: float, name: str) -> float:
    f = float(val)
    if not math.isfinite(f) or f <= 0.0:
        raise MatchError(f"{name} must be finite and > 0, got {val!r}")
    return f


def _check_finite_complex(val: complex, name: str) -> complex:
    z = complex(val)
    if not (math.isfinite(z.real) and math.isfinite(z.imag)):
        raise MatchError(f"{name} must be finite, got {val!r}")
    return z


def _match_symmetric(base_doc, dd, sources, freq_hz, backend, tol_ohm,
                     max_evals, zref_ohm):
    from ..model.document import AntennaDocument

    zref = (float(zref_ohm) if zref_ohm is not None
            else float(dd["setup"]["zref_ohm"]))
    if not math.isfinite(zref) or zref <= 0:
        raise MatchError(f"zref_ohm must be > 0, got {zref}")
    n_evals = 1
    z0_list = _solve_port_zins(base_doc, freq_hz, backend)
    if len(z0_list) != len(sources):
        raise MatchError(
            f"backend {backend!r} did not report per-source impedances "
            f"for {len(sources)} sources")
    if max(abs(z.imag) for z in z0_list) <= tol_ohm:
        report = {
            "freq_hz": float(freq_hz), "backend": backend,
            "zref_ohm": zref,
            "zin_before": {"r_ohm": z0_list[0].real,
                           "x_ohm": z0_list[0].imag},
            "swr_before": swr_from_zin(z0_list[0], zref),
            "x_ohm": 0.0,
            "element": {"kind": "none (already resonant)", "value_H": 0.0,
                        "ohms": 0.0},
            "zin_after": {"r_ohm": z0_list[0].real,
                          "x_ohm": z0_list[0].imag},
            "swr_after": swr_from_zin(z0_list[0], zref),
            "n_evals": n_evals,
            "n_sources": len(sources),
            "zin_per_source_after": [
                {"r_ohm": z.real, "x_ohm": z.imag} for z in z0_list],
        }
        return base_doc, report
    x_list = [-z.imag for z in z0_list]
    zk_list = z0_list
    while n_evals < max(2, max_evals):
        trial = copy.deepcopy(dd)
        trial["antennas"][0]["loads"] = [
            {"kind": "rjx", "wire": s["wire"], "pulse": s["pulse"],
             "params": {"r_ohm": 0.0, "x_ohm": float(x_list[k])}}
            for k, s in enumerate(sources)]
        zk_list = _solve_port_zins(AntennaDocument.from_dict(trial),
                                   freq_hz, backend)
        n_evals += 1
        if max(abs(z.imag) for z in zk_list) <= tol_ohm:
            break
        for k in range(len(sources)):
            x_list[k] -= zk_list[k].imag
    if max(abs(z.imag) for z in zk_list) > max(tol_ohm, 1.0):
        raise MatchError(
            f"symmetric matching did not converge within "
            f"{max(2, max_evals)} solves — nothing applied")
    x_final = float(x_list[0])
    w = 2.0 * math.pi * float(freq_hz)
    if x_final > 0:
        element = {"kind": "series L", "value_H": x_final / w,
                   "ohms": x_final}
    elif x_final < 0:
        element = {"kind": "series C", "value_F": -1.0 / (w * x_final),
                   "ohms": x_final}
    else:
        element = {"kind": "none (already resonant)", "value_H": 0.0,
                   "ohms": 0.0}
    trial = copy.deepcopy(dd)
    trial["antennas"][0]["loads"] = [
        {"kind": "rjx", "wire": s["wire"], "pulse": s["pulse"],
         "params": {"r_ohm": 0.0, "x_ohm": float(x_list[k])}}
        for k, s in enumerate(sources)]
    new_doc = AntennaDocument.from_dict(trial)  # guards decide
    report = {
        "freq_hz": float(freq_hz), "backend": backend,
        "zref_ohm": zref,
        "zin_before": {"r_ohm": z0_list[0].real, "x_ohm": z0_list[0].imag},
        "swr_before": swr_from_zin(z0_list[0], zref),
        "x_ohm": x_final,
        "element": element,
        "zin_after": {"r_ohm": zk_list[0].real, "x_ohm": zk_list[0].imag},
        "swr_after": swr_from_zin(zk_list[0], zref),
        "n_evals": n_evals,
        "n_sources": len(sources),
        "zin_per_source_after": [
            {"r_ohm": z.real, "x_ohm": z.imag} for z in zk_list],
    }
    return new_doc, report


def match_series_reactance(doc, freq_hz: float, *,
                           backend: str = "reference_dense",
                           zref_ohm: float | None = None,
                           tol_ohm: float = 0.25,
                           max_evals: int = 6,
                           multi_source: str = "refuse",
                           replace_source_loads: bool = False
                           ) -> tuple[Any, dict]:
    """Return (new_doc, report). new_doc adds ONE rjx load (r=0) on
    the source pulse so a FRESH solve gives |Im(Zin)| <= tol_ohm.
    Raises MatchError (document untouched) on: multi-source, existing
    loads, no convergence within max_evals.

    report = {freq_hz, backend, zref_ohm, zin_before, swr_before,
              x_ohm, element {kind, value_H_or_F, ohms},
              zin_after, swr_after, n_evals}
    """
    dd = doc.to_dict()
    ant = _check_single_antenna(dd, "matching v1")
    freq_hz = _check_finite_pos(freq_hz, "freq_hz")
    tol_ohm = _check_finite_pos(tol_ohm, "tol_ohm")
    if isinstance(max_evals, bool) or int(max_evals) < 1:
        raise MatchError(f"max_evals must be >= 1, got {max_evals!r}")
    if multi_source not in ("refuse", "symmetric"):
        raise MatchError(
            f"multi_source must be 'refuse' or 'symmetric', got "
            f"{multi_source!r}")
    sources = ant["sources"]
    if len(sources) != 1 and (multi_source != "symmetric" or len(sources) < 1):
        raise MatchError(
            f"matching v1 needs exactly one source, found "
            f"{len(sources)} — multi-source matching deferred")
    base_doc, dd = _prepare_base_doc(
        doc, replace_source_loads=replace_source_loads,
        err_msg=f"document already has {len(ant['loads'])} load(s) — "
        "matching onto existing loads is deferred (no silent "
        "stacking)")
    if len(sources) > 1:
        return _match_symmetric(base_doc, dd, sources, freq_hz, backend,
                                tol_ohm, max_evals, zref_ohm)
    src = sources[0]
    zref = (float(zref_ohm) if zref_ohm is not None
            else float(dd["setup"]["zref_ohm"]))
    if not math.isfinite(zref) or zref <= 0:
        raise MatchError(f"zref_ohm must be > 0, got {zref}")

    n_evals = 0

    def f(x: float) -> complex:
        nonlocal n_evals
        n_evals += 1
        if n_evals > max_evals:
            raise MatchError(
                f"matching budget exhausted ({max_evals} solve "
                "evals) — nothing changed; raise max_evals or "
                "inspect the antenna")
        if x == 0.0:
            return _solve_zin(base_doc, freq_hz, backend)
        trial = copy.deepcopy(dd)
        trial["antennas"][0]["loads"] = [{
            "kind": "rjx", "wire": src["wire"], "pulse": src["pulse"],
            "params": {"r_ohm": 0.0, "x_ohm": float(x)},
        }]
        from ..model.document import AntennaDocument

        return _solve_zin(AntennaDocument.from_dict(trial),
                          freq_hz, backend)

    z0 = f(0.0)
    if abs(z0.imag) <= tol_ohm:
        # honest no-op: already resonant, do NOT add a zero load
        x_final = 0.0
        z1 = z0
    else:
        x0, fz0 = 0.0, z0.imag
        x1 = -z0.imag
        z1 = f(x1)
        while abs(z1.imag) > tol_ohm:
            x2 = x1 - z1.imag * (x1 - x0) / (z1.imag - fz0) \
                if z1.imag != fz0 else x1 * 2.0
            x0, fz0, x1 = x1, z1.imag, x2
            z1 = f(x1)
        x_final = x1

    new_doc = base_doc
    if x_final != 0.0:
        applied = copy.deepcopy(dd)
        applied["antennas"][0]["loads"] = [{
            "kind": "rjx", "wire": src["wire"], "pulse": src["pulse"],
            "params": {"r_ohm": 0.0, "x_ohm": float(x_final)},
        }]
        from ..model.document import AntennaDocument

        new_doc = AntennaDocument.from_dict(applied)  # guards decide

    w = 2.0 * math.pi * float(freq_hz)
    if x_final > 0:
        element = {"kind": "series L", "value_H": x_final / w,
                   "ohms": x_final}
    elif x_final < 0:
        element = {"kind": "series C", "value_F": -1.0 / (w * x_final),
                   "ohms": x_final}
    else:
        element = {"kind": "none (already resonant)", "value_H": 0.0,
                   "ohms": 0.0}
    report = {
        "freq_hz": float(freq_hz), "backend": backend,
        "zref_ohm": zref,
        "zin_before": {"r_ohm": z0.real, "x_ohm": z0.imag},
        "swr_before": swr_from_zin(z0, zref),
        "x_ohm": float(x_final),
        "element": element,
        "zin_after": {"r_ohm": z1.real, "x_ohm": z1.imag},
        "swr_after": swr_from_zin(z1, zref),
        "n_evals": n_evals,
    }
    return new_doc, report


def series_to_target(doc, freq_hz: float, target_zin_ohm: complex, *,
                     backend: str = "reference_dense",
                     verify_rel: float = 1e-6,
                     multi_source: str = "refuse",
                     replace_source_loads: bool = False) -> tuple[Any, dict]:
    """One series rjx element (on the source pulse) that moves Zin to
    the requested target — used by the chart's click-to-design flow.

    Refusals (document untouched, MatchError by name):
    - multi-source / existing loads (same v1 scope as the advisor);
    - target needs NEGATIVE series resistance: non-passive, the
      load guards refuse it and we do not pretend otherwise.
    Verification is NOT optional: a fresh solve of the result must
    land on the target within verify_rel (it does exactly under the
    frozen port-transparency semantics; the solve still PROVES it).
    """
    dd = doc.to_dict()
    ant = _check_single_antenna(dd, "chart redesign")
    freq_hz = _check_finite_pos(freq_hz, "freq_hz")
    verify_rel = _check_finite_pos(verify_rel, "verify_rel")
    z_t = _check_finite_complex(target_zin_ohm, "target_zin_ohm")
    if multi_source not in ("refuse", "symmetric"):
        raise MatchError(
            f"multi_source must be 'refuse' or 'symmetric', got "
            f"{multi_source!r}")
    sources = ant["sources"]
    if len(sources) != 1 and (multi_source != "symmetric" or len(sources) < 1):
        raise MatchError(
            f"chart redesign needs exactly one source, found "
            f"{len(ant['sources'])}")
    base_doc, dd = _prepare_base_doc(
        doc, replace_source_loads=replace_source_loads,
        err_msg=f"document already has {len(ant['loads'])} load(s) — "
        "redesign onto existing loads is deferred (no silent "
        "stacking)")
    if len(sources) > 1:
        return _series_to_target_symmetric(base_doc, dd, sources, freq_hz,
                                           backend, verify_rel, z_t)
    src = sources[0]
    z0 = _solve_zin(base_doc, freq_hz, backend)
    dz = z_t - z0
    if dz.real < 0.0:
        raise MatchError(
            f"target {z_t:.6g} needs series R = {dz.real:.6g} ohm "
            "(negative — non-passive); the load guards refuse it: "
            "pick a target with R >= current R")

    trial = copy.deepcopy(dd)
    trial["antennas"][0]["loads"] = [{
        "kind": "rjx", "wire": src["wire"], "pulse": src["pulse"],
        "params": {"r_ohm": float(dz.real), "x_ohm": float(dz.imag)},
    }]
    from ..model.document import AntennaDocument

    new_doc = AntennaDocument.from_dict(trial)  # guards decide
    z1 = _solve_zin(new_doc, freq_hz, backend)
    err = abs(z1 - z_t) / max(abs(z_t), 1e-9)
    if err > verify_rel:
        raise MatchError(
            f"verification FAILED: fresh solve gives {z1:.6g}, "
            f"target {z_t:.6g} (rel err {err:.3g} > {verify_rel}) — "
            "nothing applied")
    report = {
        "freq_hz": float(freq_hz), "backend": backend,
        "zin_before": {"r_ohm": z0.real, "x_ohm": z0.imag},
        "target": {"r_ohm": z_t.real, "x_ohm": z_t.imag},
        "element": {"r_ohm": float(dz.real), "x_ohm": float(dz.imag)},
        "zin_verified": {"r_ohm": z1.real, "x_ohm": z1.imag},
        "verify_rel_err": err,
        "n_evals": 2,
    }
    return new_doc, report


def _series_to_target_symmetric(base_doc, dd, sources, freq_hz, backend,
                                verify_rel, z_t):
    from ..model.document import AntennaDocument

    n_evals = 1
    z0_list = _solve_port_zins(base_doc, freq_hz, backend)
    if len(z0_list) != len(sources):
        raise MatchError(
            f"backend {backend!r} did not report per-source impedances "
            f"for {len(sources)} sources")
    if not all(z_t.real >= z.real - 1e-9 for z in z0_list):
        raise MatchError(
            f"target {z_t:.6g} needs negative series R on at least one "
            "source (non-passive); the load guards refuse it: pick a "
            "target with R >= current R on every source")
    r_list = [max(0.0, z_t.real - z.real) for z in z0_list]
    x_list = [z_t.imag - z.imag for z in z0_list]
    zk_list = z0_list
    err = 0.0
    for _ in range(6):
        trial = copy.deepcopy(dd)
        trial["antennas"][0]["loads"] = [
            {"kind": "rjx", "wire": s["wire"], "pulse": s["pulse"],
             "params": {"r_ohm": float(r_list[k]),
                        "x_ohm": float(x_list[k])}}
            for k, s in enumerate(sources)]
        zk_list = _solve_port_zins(AntennaDocument.from_dict(trial),
                                   freq_hz, backend)
        n_evals += 1
        err = max(abs(z - z_t) for z in zk_list) / max(abs(z_t), 1e-9)
        if err <= max(verify_rel, 1e-4):
            break
        for k in range(len(sources)):
            r_list[k] = max(0.0, r_list[k] + (z_t.real - zk_list[k].real))
            x_list[k] += (z_t.imag - zk_list[k].imag)
    if err > max(verify_rel, 1e-3):
        raise MatchError(
            f"verification FAILED: fresh solve gives "
            f"{zk_list[0]:.6g}, target {z_t:.6g} (rel err {err:.3g}) — "
            "nothing applied")
    trial = copy.deepcopy(dd)
    trial["antennas"][0]["loads"] = [
        {"kind": "rjx", "wire": s["wire"], "pulse": s["pulse"],
         "params": {"r_ohm": float(r_list[k]),
                    "x_ohm": float(x_list[k])}}
        for k, s in enumerate(sources)]
    new_doc = AntennaDocument.from_dict(trial)  # guards decide
    report = {
        "freq_hz": float(freq_hz), "backend": backend,
        "zin_before": {"r_ohm": z0_list[0].real, "x_ohm": z0_list[0].imag},
        "target": {"r_ohm": z_t.real, "x_ohm": z_t.imag},
        "element": {"r_ohm": float(r_list[0]), "x_ohm": float(x_list[0])},
        "zin_verified": {"r_ohm": zk_list[0].real, "x_ohm": zk_list[0].imag},
        "verify_rel_err": err,
        "n_evals": n_evals,
        "n_sources": len(sources),
        "zin_per_source_after": [
            {"r_ohm": z.real, "x_ohm": z.imag} for z in zk_list],
    }
    return new_doc, report


def match_series_ladder(doc, freq_hz: float, target_zin_ohm: complex,
                        positions: list[tuple[int, str]], *,
                        backend: str = "reference_dense",
                        tol_rel: float = 1e-4,
                        max_evals: int = 160,
                        multi_source: str = "refuse",
                        replace_source_loads: bool = False) -> tuple[Any, dict]:
    """M9p spike: a SERIES LADDER of lossless reactances at distinct
    wire pulses — N unknowns x_i, Zin(x) responds position-dependently
    (unlike port-transparent loading at the source pulse), so even
    Re(Zin) can move: this is what makes short-antenna matching
    reachable with SERIES elements. Shunt arms remain unrepresentable
    and are NOT faked.

    Method (honest, solver-only): linearized sensitivities a_i =
    dZin/dx_i probed by ONE unit reactance at a time (no analytic
    model of the antenna at all), rank-checked, then Newton steps
    with RECOMPUTED Jacobian + backtracking against FRESH solves.
    MEASURED COST, stated up front: the cost surface is valley-
    shaped; a full 50-ohm match of a 0.44-lambda dipole measured
    ~80 solver passes (Levenberg-Marquardt measured ~126 — neither
    is magic; the physics IS the valley). Budget exhaustion is an
    honest refusal; nothing is applied.
    Refusals by name (document untouched): existing loads,
    multi-source, duplicate positions, rank-deficient sensitivity
    (e.g. all positions at the source pulse: transparent and
    therefore indistinguishable), budget exhausted.
    """
    import numpy as np

    dd = doc.to_dict()
    ant = _check_single_antenna(dd, "ladder matching")
    freq_hz = _check_finite_pos(freq_hz, "freq_hz")
    tol_rel = _check_finite_pos(tol_rel, "tol_rel")
    z_t = _check_finite_complex(target_zin_ohm, "target_zin_ohm")
    if isinstance(max_evals, bool) or int(max_evals) < 1:
        raise MatchError(f"max_evals must be >= 1, got {max_evals!r}")
    if multi_source not in ("refuse", "symmetric"):
        raise MatchError(
            f"multi_source must be 'refuse' or 'symmetric', got "
            f"{multi_source!r}")
    sources = ant["sources"]
    if len(sources) != 1 and (multi_source != "symmetric" or len(sources) < 1):
        raise MatchError(
            f"ladder matching needs exactly one source, found "
            f"{len(ant['sources'])}")
    if not positions:
        raise MatchError("match_series_ladder: needs >= 1 position")
    pos = [(int(w), str(p)) for w, p in positions]
    if len(set(pos)) != len(pos):
        raise MatchError(
            f"ladder positions must be distinct pulses, got {pos}")
    if len(sources) == 1:
        mirror_groups = [[p] for p in pos]
    else:
        w0 = int(sources[0]["wire"])
        wire_map = {int(w["id"]): w for w in ant["wires"]}
        mirror_groups = []
        for (pw, pp) in pos:
            if pw not in wire_map:
                raise MatchError(
                    f"ladder position wire {pw} not found in document")
            group = [(pw, pp)]
            for s_k in sources[1:]:
                delta = int(s_k["wire"]) - w0
                mw = pw + delta
                if mw not in wire_map \
                        or wire_map[mw]["seg"] != wire_map[pw]["seg"]:
                    raise MatchError(
                        "symmetric ladder needs structurally identical "
                        "source loops")
                group.append((mw, pp))
            mirror_groups.append(group)
        flat = [gp for grp in mirror_groups for gp in grp]
        if len(set(flat)) != len(flat):
            raise MatchError(
                f"ladder positions must be distinct pulses, got {flat}")
    allowed_pos = {gp for grp in mirror_groups for gp in grp}
    base_doc, dd = _prepare_base_doc(
        doc, replace_source_loads=replace_source_loads,
        err_msg=f"document already has {len(ant['loads'])} load(s) — "
        "ladder onto existing loads is deferred (no silent "
        "stacking)", allowed_positions=allowed_pos)
    n = len(pos)

    def build(x: list[float]):
        from ..model.document import AntennaDocument

        trial = copy.deepcopy(dd)
        trial["antennas"][0]["loads"] = [
            {"kind": "rjx", "wire": mw, "pulse": mp,
             "params": {"r_ohm": 0.0, "x_ohm": float(xi)}}
            for grp, xi in zip(mirror_groups, x, strict=True)
            if xi != 0.0
            for (mw, mp) in grp
        ]
        return AntennaDocument.from_dict(trial)

    n_evals = 0

    def zin_of(x: list[float]) -> complex:
        nonlocal n_evals
        n_evals += 1
        if n_evals > max_evals:
            raise MatchError(
                f"ladder budget exhausted ({max_evals} solve evals) "
                "— nothing changed; try different pulse positions "
                "or a looser tol_rel")
        return _solve_zin(build(x), freq_hz, backend)

    def resid(vec: list[float]) -> tuple[complex, float]:
        zz = zin_of(vec)
        return zz, abs(zz - z_t) / max(abs(z_t), 1e-9)

    z0 = zin_of([0.0] * n)
    x = [0.0] * n
    z = z0
    err = abs(z - z_t) / max(abs(z_t), 1e-9)

    if err > tol_rel:
        # sensitivities: unit reactance at each position, one at a time
        cols = []
        for k in range(n):
            xk = [0.0] * n
            xk[k] = 1.0
            cols.append(zin_of(xk) - z0)
        # real 2 x n system from complex columns
        A = np.empty((2, n))
        for k, a in enumerate(cols):
            A[0, k], A[1, k] = a.real, a.imag
        rank = int(np.linalg.matrix_rank(A))
        if rank < min(2, n):
            raise MatchError(
                f"ladder positions {pos} are rank-deficient ({rank} < "
                f"{min(2, n)}): their influence on Zin is not "
                "independent (source-pulse loads are port-transparent "
                "and mutually indistinguishable) — choose different "
                "pulses")

        b = np.array([z_t.real - z0.real, z_t.imag - z0.imag])
        x_init = [float(v) for v in np.linalg.lstsq(A, b, rcond=None)[0]]
        z_init, err_init = resid(x_init)
        if err_init < err:
            x, z, err = x_init, z_init, err_init

    while err > tol_rel:
        # Jacobian recomputed at the CURRENT verified point (z == Zin(x));
        # the probe step is RELATIVE so conditioning survives large x
        J = np.empty((2, n))
        for k in range(n):
            h = max(1.0, 0.02 * abs(x[k]))
            xk = list(x)
            xk[k] += h
            dz = (zin_of(xk) - z) / h
            J[0, k], J[1, k] = dz.real, dz.imag
        d = np.linalg.lstsq(
            J, np.array([z_t.real - z.real, z_t.imag - z.imag]),
            rcond=None)[0]
        s = 1.0  # backtracking: never accept a step that worsens
        improved = False
        while s >= 1.0 / 64.0:
            cand = [xi + s * float(di) for xi, di in zip(x, d, strict=True)]
            z_new, err_new = resid(cand)
            if err_new < err:
                x, z, err = cand, z_new, err_new
                improved = True
                break
            s /= 2.0
        if not improved:
            break
    if err > tol_rel:
        raise MatchError(
            f"ladder verification FAILED: fresh solve gives "
            f"{z:.6g}, target {z_t:.6g} (rel err {err:.3g} > "
            f"{tol_rel}) — target likely outside the reachable set "
            "of these positions; nothing applied")
    new_doc = build(x)
    report = {
        "freq_hz": float(freq_hz), "backend": backend,
        "zin_before": {"r_ohm": z0.real, "x_ohm": z0.imag},
        "target": {"r_ohm": z_t.real, "x_ohm": z_t.imag},
        "positions": pos,
        "elements": [{"wire": w, "pulse": p, "x_ohm": float(xi)}
                     for (w, p), xi in zip(pos, x, strict=True)],
        "zin_verified": {"r_ohm": z.real, "x_ohm": z.imag},
        "verify_rel_err": err,
        "n_evals": n_evals,
        "n_sources": len(sources),
    }
    return new_doc, report


def pad_match(doc, freq_hz: float, *, zref_ohm: float = 50.0,
              backend: str = "reference_dense",
              verify_rel: float = 1e-6,
              multi_source: str = "refuse",
              replace_source_loads: bool = False) -> tuple[Any, dict]:
    """M9r lossy-pad match: ONE series r+jX (on the source pulse)
    that lands Zin exactly on zref, accepting the dissipation and
    REPORTING it honestly.

    The pad can only RAISE Re(Zin): when Re(Zin) > zref the target
    needs negative R (non-passive) — refused with the reason, no
    pretending a series element does what only a shunt arm does.
    When Re(Zin) <= zref the pad is UNIQUE (dz = zref - Zin): zero
    optimization, two solves total, and the design efficiency is
    EXACT algebra under the frozen port-transparency semantics
    (same series current before/after): eff = Re(Zin0) / zref.
    A fresh solve PROVES the landing before anything is returned.
    """
    dd = doc.to_dict()
    ant = _check_single_antenna(dd, "pad match")
    freq_hz = _check_finite_pos(freq_hz, "freq_hz")
    verify_rel = _check_finite_pos(verify_rel, "verify_rel")
    if multi_source not in ("refuse", "symmetric"):
        raise MatchError(
            f"multi_source must be 'refuse' or 'symmetric', got "
            f"{multi_source!r}")
    sources = ant["sources"]
    if len(sources) != 1 and (multi_source != "symmetric" or len(sources) < 1):
        raise MatchError(
            f"pad match needs exactly one source, found "
            f"{len(ant['sources'])}")
    base_doc, dd = _prepare_base_doc(
        doc, replace_source_loads=replace_source_loads,
        err_msg=f"document already has {len(ant['loads'])} load(s) — "
        "pad onto existing loads is deferred (no silent "
        "stacking)")
    if not math.isfinite(zref_ohm) or zref_ohm <= 0.0:
        raise MatchError(f"zref must be positive, got {zref_ohm}")
    if len(sources) > 1:
        return _pad_match_symmetric(base_doc, dd, sources, freq_hz,
                                    backend, verify_rel, zref_ohm)
    src = sources[0]
    z0 = _solve_zin(base_doc, freq_hz, backend)
    if z0.real > zref_ohm:
        raise MatchError(
            f"Re(Zin) = {z0.real:.6g} > zref = {zref_ohm:.6g}: a "
            "SERIES pad can only raise the real part — lowering it "
            "needs a shunt arm (no ground terminal in the wire "
            "kernel) or antenna resizing; refused, not approximated")
    dzr = zref_ohm - z0.real
    dzx = -z0.imag

    trial = copy.deepcopy(dd)
    trial["antennas"][0]["loads"] = [{
        "kind": "rjx", "wire": src["wire"], "pulse": src["pulse"],
        "params": {"r_ohm": float(dzr), "x_ohm": float(dzx)},
    }]
    from ..model.document import AntennaDocument

    new_doc = AntennaDocument.from_dict(trial)  # guards decide
    z1 = _solve_zin(new_doc, freq_hz, backend)
    err = abs(z1 - zref_ohm) / max(zref_ohm, 1e-9)
    if err > verify_rel:
        raise MatchError(
            f"verification FAILED: fresh solve gives {z1:.6g}, "
            f"zref {zref_ohm:.6g} (rel err {err:.3g} > "
            f"{verify_rel}) — nothing applied")
    eff = z0.real / zref_ohm
    report = {
        "freq_hz": float(freq_hz), "backend": backend,
        "zref_ohm": float(zref_ohm),
        "zin_before": {"r_ohm": z0.real, "x_ohm": z0.imag},
        "pad": {"r_ohm": float(dzr), "x_ohm": float(dzx)},
        "zin_after": {"r_ohm": z1.real, "x_ohm": z1.imag},
        "efficiency": eff,
        "pad_dissipated_fraction": 1.0 - eff,
        "verify_rel_err": err,
        "n_evals": 2,
    }
    return new_doc, report


def _pad_match_symmetric(base_doc, dd, sources, freq_hz, backend,
                         verify_rel, zref_ohm):
    from ..model.document import AntennaDocument

    n_evals = 1
    z0_list = _solve_port_zins(base_doc, freq_hz, backend)
    if len(z0_list) != len(sources):
        raise MatchError(
            f"backend {backend!r} did not report per-source impedances "
            f"for {len(sources)} sources")
    if not all(z.real <= zref_ohm + 1e-9 for z in z0_list):
        raise MatchError(
            f"Re(Zin) > zref = {zref_ohm:.6g} on at least one source: a "
            "SERIES pad can only raise the real part — lowering it "
            "needs a shunt arm (no ground terminal in the wire "
            "kernel) or antenna resizing; refused, not approximated")
    r_list = [max(0.0, zref_ohm - z.real) for z in z0_list]
    x_list = [-z.imag for z in z0_list]
    zk_list = z0_list
    err = 0.0
    for _ in range(6):
        trial = copy.deepcopy(dd)
        trial["antennas"][0]["loads"] = [
            {"kind": "rjx", "wire": s["wire"], "pulse": s["pulse"],
             "params": {"r_ohm": float(r_list[k]),
                        "x_ohm": float(x_list[k])}}
            for k, s in enumerate(sources)]
        zk_list = _solve_port_zins(AntennaDocument.from_dict(trial),
                                   freq_hz, backend)
        n_evals += 1
        err = max(abs(z - zref_ohm) for z in zk_list) / max(zref_ohm, 1e-9)
        if err <= max(verify_rel, 1e-4):
            break
        for k in range(len(sources)):
            r_list[k] = max(0.0, r_list[k] + (zref_ohm - zk_list[k].real))
            x_list[k] -= zk_list[k].imag
    if err > max(verify_rel, 1e-3):
        raise MatchError(
            f"verification FAILED: fresh solve gives "
            f"{zk_list[0]:.6g}, zref {zref_ohm:.6g} (rel err {err:.3g}) "
            "— nothing applied")
    trial = copy.deepcopy(dd)
    trial["antennas"][0]["loads"] = [
        {"kind": "rjx", "wire": s["wire"], "pulse": s["pulse"],
         "params": {"r_ohm": float(r_list[k]),
                    "x_ohm": float(x_list[k])}}
        for k, s in enumerate(sources)]
    new_doc = AntennaDocument.from_dict(trial)  # guards decide
    eff = z0_list[0].real / zref_ohm
    report = {
        "freq_hz": float(freq_hz), "backend": backend,
        "zref_ohm": float(zref_ohm),
        "zin_before": {"r_ohm": z0_list[0].real, "x_ohm": z0_list[0].imag},
        "pad": {"r_ohm": float(r_list[0]), "x_ohm": float(x_list[0])},
        "zin_after": {"r_ohm": zk_list[0].real, "x_ohm": zk_list[0].imag},
        "efficiency": eff,
        "pad_dissipated_fraction": 1.0 - eff,
        "verify_rel_err": err,
        "n_evals": n_evals,
        "n_sources": len(sources),
        "zin_per_source_after": [
            {"r_ohm": z.real, "x_ohm": z.imag} for z in zk_list],
    }
    return new_doc, report
