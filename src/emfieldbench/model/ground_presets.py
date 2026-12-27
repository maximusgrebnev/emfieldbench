"""Standard ITU-R P.527-6 / ARRL / NEC-2 real-world physical ground profiles.

Pure Python (no Qt/PyVista imports) so both the Geometry tab UI, CLI/model
helpers, and 3D viewport ground-plane rendering share identical definitions.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class GroundPreset:
    """Electrical earth profile and matching 3D ground-plane palette."""

    key: str
    eps_r: float
    sigma_ms_per_m: float
    color_dark: str
    grid_dark: str
    color_light: str
    grid_light: str
    opacity_dark: float = 0.25
    opacity_light: float = 0.22


GROUND_PRESETS: tuple[GroundPreset, ...] = (
    GroundPreset(
        key="average",
        eps_r=13.0,
        sigma_ms_per_m=5.0,
        color_dark="#7C5C3E",
        grid_dark="#A8845F",
        color_light="#B08962",
        grid_light="#8C6843",
        opacity_dark=0.25,
        opacity_light=0.22,
    ),
    GroundPreset(
        key="sea",
        eps_r=80.0,
        sigma_ms_per_m=5000.0,
        color_dark="#1B5E8A",
        grid_dark="#4FA3D9",
        color_light="#2B7BB9",
        grid_light="#1E5F91",
        opacity_dark=0.30,
        opacity_light=0.26,
    ),
    GroundPreset(
        key="fresh_water",
        eps_r=80.0,
        sigma_ms_per_m=10.0,
        color_dark="#256F8C",
        grid_dark="#58B0CF",
        color_light="#3E95B8",
        grid_light="#2B728F",
        opacity_dark=0.28,
        opacity_light=0.24,
    ),
    GroundPreset(
        key="farmland",
        eps_r=20.0,
        sigma_ms_per_m=30.3,
        color_dark="#3E6B3E",
        grid_dark="#71A86E",
        color_light="#64965B",
        grid_light="#45703E",
        opacity_dark=0.26,
        opacity_light=0.22,
    ),
    GroundPreset(
        key="forest",
        eps_r=12.0,
        sigma_ms_per_m=2.0,
        color_dark="#355C40",
        grid_dark="#62946F",
        color_light="#558462",
        grid_light="#3B6146",
        opacity_dark=0.26,
        opacity_light=0.22,
    ),
    GroundPreset(
        key="suburban",
        eps_r=5.0,
        sigma_ms_per_m=2.0,
        color_dark="#5E6472",
        grid_dark="#8D95A6",
        color_light="#8C93A2",
        grid_light="#687080",
        opacity_dark=0.26,
        opacity_light=0.22,
    ),
    GroundPreset(
        key="city",
        eps_r=5.0,
        sigma_ms_per_m=1.0,
        color_dark="#555B66",
        grid_dark="#858E9E",
        color_light="#7F8694",
        grid_light="#5C6370",
        opacity_dark=0.28,
        opacity_light=0.24,
    ),
    GroundPreset(
        key="rocky",
        eps_r=13.0,
        sigma_ms_per_m=1.0,
        color_dark="#6F6860",
        grid_dark="#A1988E",
        color_light="#9A9188",
        grid_light="#726A62",
        opacity_dark=0.26,
        opacity_light=0.22,
    ),
    GroundPreset(
        key="desert",
        eps_r=3.0,
        sigma_ms_per_m=0.1,
        color_dark="#A68452",
        grid_dark="#D4B27D",
        color_light="#D1AF7A",
        grid_light="#9E7E4C",
        opacity_dark=0.26,
        opacity_light=0.24,
    ),
    GroundPreset(
        key="ice",
        eps_r=3.0,
        sigma_ms_per_m=0.03,
        color_dark="#7DA1BF",
        grid_dark="#B4D2EA",
        color_light="#A7CBE6",
        grid_light="#6E96B5",
        opacity_dark=0.26,
        opacity_light=0.26,
    ),
)

_BY_KEY: dict[str, GroundPreset] = {p.key: p for p in GROUND_PRESETS}


def get_ground_preset(key: str) -> GroundPreset | None:
    return _BY_KEY.get(str(key or "").strip().lower())


def match_ground_preset(
    eps_r: float | None,
    sigma_ms_per_m: float | None,
    *,
    rel_tol: float = 0.02,
) -> str:
    """Return the matching ground preset key within relative tolerance, or ``'custom'``."""
    if eps_r is None or sigma_ms_per_m is None:
        return "custom"
    try:
        ev = float(eps_r)
        sv = float(sigma_ms_per_m)
    except (TypeError, ValueError):
        return "custom"
    if not (math.isfinite(ev) and math.isfinite(sv)):
        return "custom"
    for p in GROUND_PRESETS:
        if math.isclose(ev, p.eps_r, rel_tol=rel_tol, abs_tol=1e-6) and math.isclose(
            sv, p.sigma_ms_per_m, rel_tol=rel_tol, abs_tol=1e-6
        ):
            return p.key
    return "custom"


def ground_preset_colors(
    eps_r: float | None,
    sigma_s_per_m: float | None,
    is_dark: bool,
) -> tuple[str, str, float]:
    """Map real-ground ``(eps_r, sigma_s_per_m [S/m])`` to ``(surface, grid, opacity)``."""
    sigma_ms = (
        float(sigma_s_per_m) * 1e3
        if sigma_s_per_m is not None
        else None
    )
    key = match_ground_preset(eps_r, sigma_ms)
    preset = _BY_KEY.get(key) or _BY_KEY["average"]
    if is_dark:
        return (preset.color_dark, preset.grid_dark, preset.opacity_dark)
    return (preset.color_light, preset.grid_light, preset.opacity_light)


__all__ = [
    "GROUND_PRESETS",
    "GroundPreset",
    "get_ground_preset",
    "ground_preset_colors",
    "match_ground_preset",
]
