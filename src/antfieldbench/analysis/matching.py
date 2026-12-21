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
        SolveProblem(document=doc, freq_hz=freq_hz), SolverOptions())
    return complex(sol.zin)


def match_series_reactance(doc, freq_hz: float, *,
                           backend: str = "reference_dense",
                           zref_ohm: float | None = None,
                           tol_ohm: float = 0.25,
                           max_evals: int = 6) -> tuple[Any, dict]:
    """Return (new_doc, report). new_doc adds ONE rjx load (r=0) on
    the source pulse so a FRESH solve gives |Im(Zin)| <= tol_ohm.
    Raises MatchError (document untouched) on: multi-source, existing
    loads, no convergence within max_evals.

    report = {freq_hz, backend, zref_ohm, zin_before, swr_before,
              x_ohm, element {kind, value_H_or_F, ohms},
              zin_after, swr_after, n_evals}
    """
    dd = doc.to_dict()
    ant = dd["antennas"][0]
    sources = ant["sources"]
    if len(sources) != 1:
        raise MatchError(
            f"matching v1 needs exactly one source, found "
            f"{len(sources)} — multi-source matching deferred")
    if ant["loads"]:
        raise MatchError(
            f"document already has {len(ant['loads'])} load(s) — "
            "matching onto existing loads is deferred (no silent "
            "stacking)")
    src = sources[0]
    zref = (float(zref_ohm) if zref_ohm is not None
            else float(dd["setup"]["zref_ohm"]))
    if zref <= 0:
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
            return _solve_zin(doc, freq_hz, backend)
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

    new_doc = doc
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
                     verify_rel: float = 1e-6) -> tuple[Any, dict]:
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
    ant = dd["antennas"][0]
    if len(ant["sources"]) != 1:
        raise MatchError(
            f"chart redesign needs exactly one source, found "
            f"{len(ant['sources'])}")
    if ant["loads"]:
        raise MatchError(
            f"document already has {len(ant['loads'])} load(s) — "
            "redesign onto existing loads is deferred (no silent "
            "stacking)")
    src = ant["sources"][0]
    z0 = _solve_zin(doc, freq_hz, backend)
    z_t = complex(target_zin_ohm)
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


def match_series_ladder(doc, freq_hz: float, target_zin_ohm: complex,
                        positions: list[tuple[int, str]], *,
                        backend: str = "reference_dense",
                        tol_rel: float = 1e-4,
                        max_evals: int = 160) -> tuple[Any, dict]:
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
    ant = dd["antennas"][0]
    if len(ant["sources"]) != 1:
        raise MatchError(
            f"ladder matching needs exactly one source, found "
            f"{len(ant['sources'])}")
    if ant["loads"]:
        raise MatchError(
            f"document already has {len(ant['loads'])} load(s) — "
            "ladder onto existing loads is deferred (no silent "
            "stacking)")
    if not positions:
        raise MatchError("match_series_ladder: needs >= 1 position")
    pos = [(int(w), str(p)) for w, p in positions]
    if len(set(pos)) != len(pos):
        raise MatchError(
            f"ladder positions must be distinct pulses, got {pos}")
    n = len(pos)

    def build(x: list[float]):
        from ..model.document import AntennaDocument

        trial = copy.deepcopy(dd)
        trial["antennas"][0]["loads"] = [
            {"kind": "rjx", "wire": w, "pulse": p,
             "params": {"r_ohm": 0.0, "x_ohm": float(xi)}}
            for (w, p), xi in zip(pos, x, strict=True)
            if xi != 0.0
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

    z_t = complex(target_zin_ohm)
    z0 = zin_of([0.0] * n)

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

    x = [0.0] * n
    z = z0
    err = abs(z - z_t) / max(abs(z_t), 1e-9)
    b = np.array([z_t.real - z0.real, z_t.imag - z0.imag])
    x = list(np.linalg.lstsq(A, b, rcond=None)[0])

    def resid(vec):
        zz = zin_of(vec)
        return zz, abs(zz - z_t) / max(abs(z_t), 1e-9)

    while err > tol_rel:
        # Jacobian recomputed at the CURRENT point (loading is
        # strongly nonlinear: a fixed linearization drifts); the
        # probe step is RELATIVE so conditioning survives large x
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
        while True:
            cand = [xi + s * di for xi, di in zip(x, d, strict=True)]
            z_new, err_new = resid(cand)
            if err_new < err or s < 1 / 32:
                break
            s /= 2.0
        x, z, err = cand, z_new, err_new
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
    }
    return new_doc, report


def pad_match(doc, freq_hz: float, *, zref_ohm: float = 50.0,
              backend: str = "reference_dense",
              verify_rel: float = 1e-6) -> tuple[Any, dict]:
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
    ant = dd["antennas"][0]
    if len(ant["sources"]) != 1:
        raise MatchError(
            f"pad match needs exactly one source, found "
            f"{len(ant['sources'])}")
    if ant["loads"]:
        raise MatchError(
            f"document already has {len(ant['loads'])} load(s) — "
            "pad onto existing loads is deferred (no silent "
            "stacking)")
    if zref_ohm <= 0.0:
        raise MatchError(f"zref must be positive, got {zref_ohm}")
    src = ant["sources"][0]
    z0 = _solve_zin(doc, freq_hz, backend)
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
