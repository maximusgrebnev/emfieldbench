"""Lumped-load impedance models (M2b) — formulation AFB-EFIE-PULSE-1.0.

Pure functions: kind + schema params + angular frequency -> complex load
impedance [ohm]. Insertion into the MoM system is a diagonal update
``Z[s, s] += Z_load`` at the load's resolved pulse segment (NEC2 GL-card
class semantics, docs/NUMERICAL_CONVENTIONS.md §6):

- ``rlc`` — series R-L-C: ``Z = R + j(wL - 1/(wC))``; a zero element drops
  its term (schema guarantees at least one non-zero element overall).
- ``trap`` — MMANA LC trap (parallel L || C with unloaded quality factor Q):
  the inductive branch carries the loss ``R_loss = wL/Q`` (Q = 0 -> lossless),
  ``Z = 1 / (1/(R_loss + jwL) + jwC)``. A **lossless** trap at (numerically)
  exact self-resonance (``w^2 L C == 1``, relative-threshold guard) is an
  open circuit — honest :class:`ModelGuardError`, never a fabricated finite
  impedance.
- ``rjx`` — explicit ``Z = R + jX``.
- ``laplace`` — rational Z(s) = A(s)/B(s) with **ascending-power real
  coefficients** (``a[k]`` multiplies ``s^k``, MMANA A0..An/B0..Bn order),
  evaluated at ``s = jw``; a pole on the jw axis (``B(jw) == 0``) is a
  :class:`ModelGuardError` (the load is not describable at this frequency).

Units follow the schema (docs/FILE_FORMATS.md §1): ``r_ohm``/``x_ohm`` ohm,
``l_h`` henry, ``c_f`` farad, ``l_uh`` microhenry, ``c_pf`` picofarad,
``q`` dimensionless. References: MMANA-GAL load types C / 1 / S (behavioural
semantics only — research report §2.2); NEC2 GL card class.
"""
from __future__ import annotations

import math

from ..model.errors import ModelGuardError

#: exact-self-resonance guard threshold is exact equality (see module doc)
_UH = 1.0e-6
_PF = 1.0e-12


def load_impedance(kind: str, params: dict, omega: float) -> complex:
    """Complex load impedance [ohm] at angular frequency ``omega`` [rad/s].

    Raises :class:`ModelGuardError` for degenerate physics (lossless trap at
    exact resonance, jw-axis pole of a Laplace load). Schema-level validation
    (kinds, key sets, non-negativity) already happened at load time; this
    function is defensive, not a re-validation layer.
    """
    if not math.isfinite(omega) or omega <= 0.0:
        raise ModelGuardError(f"load impedance needs omega > 0, got {omega!r}")
    if kind == "rlc":
        r = float(params.get("r_ohm", 0.0))
        l_h = float(params.get("l_h", 0.0))
        c_f = float(params.get("c_f", 0.0))
        z = complex(r, 0.0)
        if l_h != 0.0:
            z += 1j * omega * l_h
        if c_f != 0.0:
            z += 1.0 / (1j * omega * c_f)
        return complex(z)
    if kind == "trap":
        l_h = float(params["l_uh"]) * _UH
        c_f = float(params["c_pf"]) * _PF
        q = float(params.get("q", 0.0))
        r_loss = (omega * l_h / q) if q > 0.0 else 0.0
        y_ind = 1.0 / (complex(r_loss, omega * l_h))
        y_cap = 1j * omega * c_f
        y = y_ind + y_cap
        # Open-circuit guard: a lossless trap at (numerically) exact
        # self-resonance has Y = 0 -> Z = infinity. Relative threshold:
        # unit round-trips (uH/pF -> H/F) can miss exact resonance by ~1 ulp,
        # and any |Y| this small is an open circuit for every practical
        # purpose (Z beyond fp64-meaningful range in a ohm-scale system).
        # Q > 0 always leaves a finite resonant resistance Q*wL — never
        # guarded. Honest refusal, never a fabricated finite impedance.
        scale = max(abs(y_ind), abs(y_cap))
        if q == 0.0 and abs(y) <= 1.0e-12 * scale:
            raise ModelGuardError(
                "lossless LC trap at (numerically) exact self-resonance "
                "(w^2*L*C == 1) is an open circuit — infinite load impedance; "
                "add Q > 0 loss or move the operating frequency "
                "(docs/NUMERICAL_CONVENTIONS.md §6)"
            )
        return complex(1.0 / y)
    if kind == "rjx":
        return complex(float(params["r_ohm"]), float(params["x_ohm"]))
    if kind == "laplace":
        s = 1j * omega
        a_coeffs = [complex(c) for c in params["a"]]
        b_coeffs = [complex(c) for c in params["b"]]
        num = _horner_ascending(a_coeffs, s)
        den = _horner_ascending(b_coeffs, s)
        b_scale = max(
            (abs(c) * (omega ** k) for k, c in enumerate(b_coeffs)),
            default=0.0,
        )
        if den == 0.0 or (b_scale > 0.0 and abs(den) <= 1.0e-12 * b_scale):
            raise ModelGuardError(
                "Laplace load has a pole on the jw axis at this frequency "
                "(B(jw) == 0) — the load is not describable here "
                "(docs/NUMERICAL_CONVENTIONS.md §6)"
            )
        z = num / den
        if not (math.isfinite(z.real) and math.isfinite(z.imag)):
            raise ModelGuardError(
                f"Laplace load produced a non-finite impedance {z!r} — refusing"
            )
        return complex(z)
    raise ModelGuardError(f"unknown load kind {kind!r}")  # schema-gated; defensive


def _horner_ascending(coeffs: list[complex], s: complex) -> complex:
    """Evaluate ``sum(coeffs[k] * s^k)`` (ascending power order) by Horner."""
    acc = 0.0 + 0.0j
    for c in reversed(coeffs):
        acc = acc * s + c
    return acc


def trap_self_resonance_hz(l_uh: float, c_pf: float) -> float:
    """Ideal parallel-resonance frequency [Hz] of an LC trap (display use).

    ``f0 = 1 / (2*pi*sqrt(L*C))`` — MMANA's trap-resonance display semantics;
    informational only (never fed back into the solver).
    """
    l_h = l_uh * _UH
    c_f = c_pf * _PF
    return 1.0 / (2.0 * math.pi * math.sqrt(l_h * c_f))


__all__ = ["load_impedance", "trap_self_resonance_hz"]
