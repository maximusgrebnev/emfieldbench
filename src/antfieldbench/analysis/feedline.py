"""Feedline/balun transform — AFB-03 §3 (pure headless, no GUI imports).

Transforms an antenna-terminal ``Zin`` through an ideal balun and a lossy
transmission line to the transceiver ("shack") end. Order is frozen:
**balun first, then line**.

Attenuation law (v0.2.0 convention): skin-effect ``sqrt(f)`` scaling of a
catalogue value at 100 MHz — ``alpha(f) = alpha_100 * sqrt(f / 100 MHz)``.
The dielectric ``∝ f`` term is omitted; the catalogue ``alpha_100`` already
lumps conductor + dielectric loss at 100 MHz.

⚠ The ``alpha_100mhz_db_per_100m`` values in :data:`CABLE_PRESETS` are
**typical catalogue values at 100 MHz** — presets for honest engineering
estimates, NOT measurements of any specific cable sample. The ``"custom"``
cable must supply its own alpha.

Pure module: no PySide6/PyQt/pyvista/matplotlib imports.
"""
from __future__ import annotations

import cmath
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ..constants import C0
from .derived import reflection_coefficient, swr_from_zin

#: skin-effect attenuation law identifier recorded in every provenance dict
ATTENUATION_LAW = "skin_sqrt_f_v0.2.0"
BALUN_MODEL = "ideal_transformer"
ORDER = "balun_then_line"


@dataclass(frozen=True)
class CablePreset:
    """One cable preset (typical catalogue values at 100 MHz, not measurements)."""

    key: str
    label: str
    z0_ohm: float
    vf: float
    alpha_100mhz_db_per_100m: float
    note: str = ""


CABLE_PRESETS: dict[str, CablePreset] = {
    "ideal_50": CablePreset(
        key="ideal_50", label="Ideal 50 Ω line", z0_ohm=50.0, vf=1.00,
        alpha_100mhz_db_per_100m=0.0, note="lossless reference line",
    ),
    "rg58": CablePreset(
        key="rg58", label="RG-58", z0_ohm=50.0, vf=0.66,
        alpha_100mhz_db_per_100m=6.0, note="typical catalogue value at 100 MHz",
    ),
    "rg213": CablePreset(
        key="rg213", label="RG-213", z0_ohm=50.0, vf=0.66,
        alpha_100mhz_db_per_100m=3.0, note="typical catalogue value at 100 MHz",
    ),
    "lmr400": CablePreset(
        key="lmr400", label="LMR-400", z0_ohm=50.0, vf=0.85,
        alpha_100mhz_db_per_100m=2.2, note="typical catalogue value at 100 MHz",
    ),
    "rg6_75": CablePreset(
        key="rg6_75", label="RG-6 (75 Ω)", z0_ohm=75.0, vf=0.82,
        alpha_100mhz_db_per_100m=5.5, note="typical catalogue value at 100 MHz",
    ),
    "ladder_450": CablePreset(
        key="ladder_450", label="450 Ω ladder line", z0_ohm=450.0, vf=0.91,
        alpha_100mhz_db_per_100m=1.6, note="typical catalogue value at 100 MHz",
    ),
}

BALUN_RATIOS: dict[str, float] = {
    "1:1": 1.0,
    "4:1": 4.0,
    "9:1": 9.0,
    "1:4": 0.25,
}


@dataclass(frozen=True)
class FeedlineSpec:
    """Feedline/balun configuration for :func:`transform`."""

    cable: str = "ideal_50"
    length_m: float = 0.0
    balun_ratio: str = "1:1"
    zref_ohm: float = 50.0
    custom_z0_ohm: float | None = None
    custom_vf: float | None = None
    custom_alpha_100mhz_db_per_100m: float | None = None


def resolve_cable(spec: FeedlineSpec) -> CablePreset:
    """Resolve ``spec.cable`` to a :class:`CablePreset`.

    ``"custom"`` requires finite ``custom_z0_ohm > 0``, ``0 < custom_vf <= 1``
    and ``custom_alpha_100mhz_db_per_100m >= 0``; anything else raises
    ``ValueError``.
    """
    key = str(spec.cable)
    if key == "custom":
        z0 = spec.custom_z0_ohm
        vf = spec.custom_vf
        alpha = spec.custom_alpha_100mhz_db_per_100m
        if z0 is None or not math.isfinite(z0) or z0 <= 0.0:
            raise ValueError(
                f"custom cable requires finite custom_z0_ohm > 0, got {z0!r}"
            )
        if vf is None or not math.isfinite(vf) or not (0.0 < vf <= 1.0):
            raise ValueError(
                f"custom cable requires finite custom_vf in (0, 1], got {vf!r}"
            )
        if alpha is None or not math.isfinite(alpha) or alpha < 0.0:
            raise ValueError(
                "custom cable requires finite custom_alpha_100mhz_db_per_100m "
                f">= 0, got {alpha!r}"
            )
        return CablePreset(
            key="custom",
            label="Custom cable",
            z0_ohm=float(z0),
            vf=float(vf),
            alpha_100mhz_db_per_100m=float(alpha),
            note="user-supplied parameters",
        )
    preset = CABLE_PRESETS.get(key)
    if preset is None:
        raise ValueError(
            f"unknown cable preset {key!r}; expected one of "
            f"{sorted(CABLE_PRESETS)} or 'custom'"
        )
    return preset


@dataclass(frozen=True)
class FeedlineResult:
    """Transform result at one frequency (all impedances in ohm)."""

    freq_hz: float
    z_ant: complex
    z_bal: complex
    z_shack: complex
    gamma_shack: complex
    swr_shack: float
    line_loss_db: float
    delivered_power_fraction: float
    provenance: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe dict (complex as ``{"re", "im"}``, non-finite floats as None)."""

        def _c(z: complex) -> dict[str, float | None]:
            return {"re": _f(z.real), "im": _f(z.imag)}

        def _f(x: float) -> float | None:
            x = float(x)
            return x if math.isfinite(x) else None

        return {
            "freq_hz": _f(self.freq_hz),
            "z_ant": _c(self.z_ant),
            "z_bal": _c(self.z_bal),
            "z_shack": _c(self.z_shack),
            "gamma_shack": _c(self.gamma_shack),
            "swr_shack": _f(self.swr_shack),
            "line_loss_db": _f(self.line_loss_db),
            "delivered_power_fraction": _f(self.delivered_power_fraction),
            "provenance": dict(self.provenance),
        }


def alpha_np_per_m(cable: str | CablePreset, freq_hz: float) -> float:
    """Attenuation constant [Np/m] from the sqrt(f) skin-effect law.

    ``alpha_dB_per_m = alpha_100 * sqrt(f / 100 MHz) / 100`` then
    ``alpha_Np = alpha_dB * ln(10) / 20``.
    """
    if not math.isfinite(freq_hz) or freq_hz <= 0.0:
        raise ValueError(f"freq_hz must be finite and > 0, got {freq_hz!r}")
    if isinstance(cable, CablePreset):
        preset = cable
    else:
        preset = CABLE_PRESETS.get(str(cable))
        if preset is None:
            raise ValueError(
                f"unknown cable preset {cable!r}; expected one of "
                f"{sorted(CABLE_PRESETS)} or 'custom'"
            )
    alpha_db_per_m = (
        preset.alpha_100mhz_db_per_100m * math.sqrt(freq_hz / 100.0e6) / 100.0
    )
    return alpha_db_per_m * (math.log(10.0) / 20.0)


def _safe_tanh(u: complex) -> complex:
    """Overflow-safe ``tanh``: for large positive real part, tanh -> 1."""
    if u.real > 50.0:
        return 1.0 + 0.0j
    return cmath.tanh(u)


def transform(z_ant: complex, freq_hz: float, spec: FeedlineSpec) -> FeedlineResult:
    """Transform antenna-terminal ``z_ant`` through balun + line to the shack.

    Order (frozen): balun first (``Z_bal = Z_ant / N``), then the lossy line
    (ABCD / tanh transform). ``delivered_power_fraction`` is the accepted
    power at the antenna terminals divided by the available power from a
    ``zref`` source with the line + balun in place (line loss AND mismatch
    loss included, computed from an overflow-safe ABCD cascade).
    """
    z = complex(z_ant)
    if not (math.isfinite(z.real) and math.isfinite(z.imag)):
        raise ValueError(f"z_ant must be finite, got {z_ant!r}")
    if not math.isfinite(freq_hz) or freq_hz <= 0.0:
        raise ValueError(f"freq_hz must be finite and > 0, got {freq_hz!r}")
    length = float(spec.length_m)
    if not math.isfinite(length) or length < 0.0:
        raise ValueError(f"length_m must be finite and >= 0, got {spec.length_m!r}")
    zref = float(spec.zref_ohm)
    if not math.isfinite(zref) or zref <= 0.0:
        raise ValueError(f"zref_ohm must be finite and > 0, got {spec.zref_ohm!r}")
    if spec.balun_ratio not in BALUN_RATIOS:
        raise ValueError(
            f"unknown balun_ratio {spec.balun_ratio!r}; expected one of "
            f"{sorted(BALUN_RATIOS)}"
        )
    preset = resolve_cable(spec)
    if not (0.0 < preset.vf <= 1.0):
        raise ValueError(f"vf must lie in (0, 1], got {preset.vf!r}")

    n = BALUN_RATIOS[spec.balun_ratio]
    z_bal = z / n
    z0 = preset.z0_ohm

    alpha = alpha_np_per_m(preset, freq_hz)
    beta = 2.0 * math.pi * freq_hz / (C0 * preset.vf)
    gamma = alpha + 1j * beta
    u = gamma * length

    if u.real <= 50.0:
        ch = cmath.cosh(u)
        sh = cmath.sinh(u)
        denom = z0 * ch + z_bal * sh
        if abs(denom) == 0.0:
            raise ValueError(
                f"line transform singular (Z0*cosh(gamma*L) + Z_bal*sinh(gamma*L) == 0) "
                f"at freq {freq_hz!r} Hz"
            )
        z_shack = z0 * (z_bal * ch + z0 * sh) / denom
    else:
        th = _safe_tanh(u)
        denom = z0 + z_bal * th
        if abs(denom) == 0.0:
            raise ValueError(
                f"line transform singular (Z0 + Z_bal*tanh(gamma*L) == 0) "
                f"at freq {freq_hz!r} Hz"
            )
        z_shack = z0 * (z_bal + z0 * th) / denom

    # matched-load line loss, NEGATIVE dB convention
    alpha_l = alpha * length
    line_loss_db = 0.0 if alpha_l == 0.0 else -20.0 * math.log10(math.exp(alpha_l))

    # delivered power fraction (exact ABCD cascade, pole-free at lambda/4 and overflow-safe)
    if z_bal.real <= 0.0:
        delivered = 0.0
    elif u.real <= 50.0:
        denom_abcd = ch * z_bal + sh * z0 + zref * (sh * z_bal / z0 + ch)
        if abs(denom_abcd) == 0.0:
            delivered = 0.0
        else:
            delivered = 4.0 * zref * z_bal.real / (abs(denom_abcd) ** 2)
            if delivered > 1.0 and delivered <= 1.0 + 1e-9:
                delivered = 1.0
            delivered = min(max(delivered, 0.0), 1.0)
    else:
        sech2 = 4.0 * math.exp(-2.0 * u.real) / abs(1.0 + cmath.exp(-2.0 * u)) ** 2
        denom_scaled = (z_bal + z0) + zref * (z_bal / z0 + 1.0)
        delivered = 4.0 * zref * z_bal.real * sech2 / (abs(denom_scaled) ** 2)
        delivered = min(max(delivered, 0.0), 1.0)

    provenance: dict[str, Any] = {
        "cable": preset.key,
        "label": preset.label,
        "z0_ohm": preset.z0_ohm,
        "vf": preset.vf,
        "alpha_100mhz_db_per_100m": preset.alpha_100mhz_db_per_100m,
        "balun_ratio": spec.balun_ratio,
        "length_m": length,
        "zref_ohm": zref,
        "attenuation_law": ATTENUATION_LAW,
        "balun_model": BALUN_MODEL,
        "order": ORDER,
    }

    return FeedlineResult(
        freq_hz=float(freq_hz),
        z_ant=z,
        z_bal=z_bal,
        z_shack=z_shack,
        gamma_shack=reflection_coefficient(z_shack, zref),
        swr_shack=swr_from_zin(z_shack, zref),
        line_loss_db=line_loss_db,
        delivered_power_fraction=delivered,
        provenance=provenance,
    )


def _point_freq_zin(point: Any) -> tuple[float, complex]:
    """Extract ``(freq_hz, zin)`` from a SweepPoint, tuple or dict."""
    if isinstance(point, dict):
        return float(point["freq_hz"]), complex(point["zin"])
    if isinstance(point, (tuple, list)):
        return float(point[0]), complex(point[1])
    freq = float(point.freq_hz)
    if hasattr(point, "zin"):
        zin = complex(point.zin)
    elif hasattr(point, "zin_ohm"):
        zin = complex(point.zin_ohm)
    else:
        raise ValueError(
            f"sweep point {point!r} has neither .zin nor .zin_ohm attribute"
        )
    return freq, zin


def sweep_transform(
    points: Sequence[Any], spec: FeedlineSpec
) -> list[FeedlineResult]:
    """Transform every sweep point (never mutates the input points).

    Accepts objects with ``.freq_hz`` and ``.zin``/``.zin_ohm`` (e.g.
    :class:`~antfieldbench.analysis.sweep.SweepPoint`), ``(freq_hz, zin)``
    tuples, or ``{"freq_hz": ..., "zin": ...}`` dicts.
    """
    out: list[FeedlineResult] = []
    for point in points:
        freq_hz, zin = _point_freq_zin(point)
        out.append(transform(zin, freq_hz, spec))
    return out


__all__ = [
    "ATTENUATION_LAW",
    "BALUN_MODEL",
    "BALUN_RATIOS",
    "CABLE_PRESETS",
    "ORDER",
    "CablePreset",
    "FeedlineResult",
    "FeedlineSpec",
    "alpha_np_per_m",
    "resolve_cable",
    "sweep_transform",
    "transform",
]
