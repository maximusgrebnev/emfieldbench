"""AFB-08 Band Strip — headless band definitions and crosshair helpers.

Pure Python + numpy only: no GUI, rendering, or solver imports.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

__all__ = [
    "BANDS",
    "BandOverlap",
    "BandSpec",
    "interpolate_sweep_readout",
    "interpolate_trace",
    "overlaps",
]


@dataclass(frozen=True)
class BandSpec:
    name: str
    f_min_mhz: float
    f_max_mhz: float
    color: str
    category: str


BANDS: tuple[BandSpec, ...] = (
    BandSpec("160m", 1.8, 2.0, "#7c3aed", "amateur"),
    BandSpec("80m", 3.5, 4.0, "#2563eb", "amateur"),
    BandSpec("40m", 7.0, 7.3, "#0891b2", "amateur"),
    BandSpec("20m", 14.0, 14.35, "#059669", "amateur"),
    BandSpec("15m", 21.0, 21.45, "#65a30d", "amateur"),
    BandSpec("10m", 28.0, 29.7, "#ca8a04", "amateur"),
    BandSpec("6m", 50.0, 54.0, "#ea580c", "amateur"),
    BandSpec("2m", 144.0, 148.0, "#dc2626", "amateur"),
    BandSpec("70cm", 430.0, 440.0, "#db2777", "amateur"),
    BandSpec("ISM 915", 902.0, 928.0, "#475569", "ism"),
    BandSpec("ISM 2.4G", 2400.0, 2483.5, "#334155", "ism"),
    BandSpec("ISM 5.8G", 5725.0, 5875.0, "#1e293b", "ism"),
)


@dataclass(frozen=True)
class BandOverlap:
    band: BandSpec
    f_start_mhz: float
    f_stop_mhz: float
    frac_start: float
    frac_stop: float
    width_frac: float
    show_label: bool


def overlaps(
    bands: Iterable[BandSpec],
    f_min_mhz: float,
    f_max_mhz: float,
    *,
    min_label_frac: float = 0.04,
) -> list[BandOverlap]:
    if not (math.isfinite(f_min_mhz) and math.isfinite(f_max_mhz)):
        return []
    if f_max_mhz <= f_min_mhz:
        return []
    span = f_max_mhz - f_min_mhz
    result: list[BandOverlap] = []
    for band in bands:
        if not (band.f_max_mhz >= f_min_mhz and band.f_min_mhz <= f_max_mhz):
            continue
        f_start = max(band.f_min_mhz, f_min_mhz)
        f_stop = min(band.f_max_mhz, f_max_mhz)
        frac_start = (f_start - f_min_mhz) / span
        frac_stop = (f_stop - f_min_mhz) / span
        width_frac = frac_stop - frac_start
        result.append(
            BandOverlap(
                band=band,
                f_start_mhz=float(f_start),
                f_stop_mhz=float(f_stop),
                frac_start=float(frac_start),
                frac_stop=float(frac_stop),
                width_frac=float(width_frac),
                show_label=bool(width_frac >= min_label_frac),
            )
        )
    result.sort(key=lambda item: item.f_start_mhz)
    return result


def interpolate_trace(
    xs: np.ndarray | Sequence[float],
    ys: np.ndarray | Sequence[float],
    x: float,
) -> float | None:
    if not math.isfinite(x):
        return None
    try:
        x_arr = np.asarray(xs, dtype=np.float64)
        y_arr = np.asarray(ys, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if x_arr.ndim != 1 or y_arr.ndim != 1:
        return None
    if x_arr.size == 0 or y_arr.size == 0:
        return None
    if x_arr.size != y_arr.size:
        return None
    if not np.all(np.isfinite(x_arr)):
        return None
    order = np.argsort(x_arr, kind="stable")
    x_sorted = x_arr[order]
    y_sorted = y_arr[order]
    if x < float(x_sorted[0]) or x > float(x_sorted[-1]):
        return None
    # Exact (within tolerance) sample match, including single-point case.
    idx = int(np.searchsorted(x_sorted, x))
    for candidate in (idx - 1, idx):
        if 0 <= candidate < x_sorted.size and (
            abs(float(x) - float(x_sorted[candidate])) <= 1e-12
        ):
            y_val = float(y_sorted[candidate])
            return y_val if math.isfinite(y_val) else None
    if x_sorted.size == 1:
        return None
    if idx <= 0 or idx >= x_sorted.size:
        return None
    x0 = float(x_sorted[idx - 1])
    x1 = float(x_sorted[idx])
    y0 = float(y_sorted[idx - 1])
    y1 = float(y_sorted[idx])
    if not (math.isfinite(y0) and math.isfinite(y1)):
        return None
    if x1 == x0:
        return y0
    return float(y0 + (y1 - y0) * (float(x) - x0) / (x1 - x0))


def interpolate_sweep_readout(
    f_mhz: np.ndarray | Sequence[float],
    r_ohm: np.ndarray | Sequence[float],
    x_ohm: np.ndarray | Sequence[float],
    swr: np.ndarray | Sequence[float],
    x_mhz: float,
    *,
    gain_dbi: np.ndarray | Sequence[float] | None = None,
) -> dict[str, float] | None:
    if not math.isfinite(x_mhz):
        return None
    try:
        f_arr = np.asarray(f_mhz, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if f_arr.ndim != 1 or f_arr.size == 0:
        return None
    if not np.all(np.isfinite(f_arr)):
        return None
    if x_mhz < float(np.min(f_arr)) or x_mhz > float(np.max(f_arr)):
        return None
    r_val = interpolate_trace(f_mhz, r_ohm, x_mhz)
    x_val = interpolate_trace(f_mhz, x_ohm, x_mhz)
    swr_val = interpolate_trace(f_mhz, swr, x_mhz)
    if r_val is None or x_val is None or swr_val is None:
        return None
    readout: dict[str, float] = {
        "freq_mhz": float(x_mhz),
        "r_ohm": float(r_val),
        "x_ohm": float(x_val),
        "swr": float(swr_val),
    }
    if gain_dbi is not None:
        gain_val = interpolate_trace(f_mhz, gain_dbi, x_mhz)
        if gain_val is not None and math.isfinite(gain_val):
            readout["gain_dbi"] = float(gain_val)
    return readout
