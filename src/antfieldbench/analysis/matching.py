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

__all__ = ["MatchError", "match_series_reactance", "series_to_target"]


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
