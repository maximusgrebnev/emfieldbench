"""Headless trace arithmetic and VNA-vs-simulation deltas — AFB-09.

Pure NumPy/stdlib only (no PySide6/PyVista/VTK/matplotlib). All helpers
validate equal shapes and finite inputs, raising ``ValueError`` otherwise.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..io.touchstone import gamma_to_z
from .derived import reflection_coefficient

__all__ = [
    "VnaSimDelta",
    "compute_vna_delta",
    "impedance_error",
    "interpolate_trace",
    "trace_diff",
    "trace_sum",
    "xpd",
]


def _validate_pair(
    a: np.ndarray, b: np.ndarray, *, real_only: bool = False, label: str = "inputs"
) -> tuple[np.ndarray, np.ndarray]:
    arr_a = np.asarray(a)
    arr_b = np.asarray(b)
    if arr_a.shape != arr_b.shape:
        raise ValueError(f"{label} shape mismatch: {arr_a.shape} vs {arr_b.shape}")
    if real_only and (np.iscomplexobj(arr_a) or np.iscomplexobj(arr_b)):
        raise ValueError(f"{label} must be real arrays")
    if not np.all(np.isfinite(arr_a)) or not np.all(np.isfinite(arr_b)):
        raise ValueError(f"{label} must be finite")
    return arr_a, arr_b


def trace_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``a - b`` on finite real arrays of equal shape."""
    arr_a, arr_b = _validate_pair(a, b, real_only=True, label="trace_diff inputs")
    return arr_a - arr_b


def trace_sum(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``a + b`` on finite real or complex arrays of equal shape."""
    arr_a, arr_b = _validate_pair(a, b, label="trace_sum inputs")
    return arr_a + arr_b


def impedance_error(z_a: np.ndarray, z_b: np.ndarray) -> np.ndarray:
    """``|Z_a - Z_b|`` in ohms on finite arrays of equal shape."""
    arr_a, arr_b = _validate_pair(z_a, z_b, label="impedance_error inputs")
    return np.abs(np.asarray(arr_a, dtype=np.complex128) - np.asarray(arr_b, dtype=np.complex128))


def xpd(gain_co: np.ndarray, gain_cross: np.ndarray) -> np.ndarray:
    """Cross-polarization discrimination ``gain_co - gain_cross`` [dB]."""
    arr_co, arr_cross = _validate_pair(
        gain_co, gain_cross, real_only=True, label="xpd inputs"
    )
    return arr_co - arr_cross


def interpolate_trace(
    src_x: np.ndarray,
    src_y: np.ndarray,
    dst_x: np.ndarray,
    *,
    extrapolate: bool = False,
    clamp: bool = False,
) -> np.ndarray:
    """Linearly interpolate a 1-D real or complex trace onto ``dst_x``.

    ``src_x`` must be strictly increasing and finite; ``src_y`` must be
    finite and match ``src_x`` in length. Outside the source range the
    result is ``NaN`` by default (masking), clamped to the nearest endpoint
    when ``clamp=True``, or linearly extrapolated from the end segment
    when ``extrapolate=True`` (``extrapolate`` takes precedence).
    """
    x = np.asarray(src_x, dtype=np.float64)
    y = np.asarray(src_y)
    dst = np.asarray(dst_x, dtype=np.float64)
    if x.ndim != 1 or y.ndim != 1 or dst.ndim != 1:
        raise ValueError("interpolate_trace inputs must be 1-D")
    if x.shape != y.shape:
        raise ValueError(f"src_x/src_y shape mismatch: {x.shape} vs {y.shape}")
    if x.size < 2:
        raise ValueError("interpolate_trace requires at least 2 source points")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)) or not np.all(np.isfinite(dst)):
        raise ValueError("interpolate_trace inputs must be finite")
    if not np.all(np.diff(x) > 0.0):
        raise ValueError("src_x must be strictly increasing")

    is_complex = np.iscomplexobj(y)
    y_work = np.asarray(y, dtype=np.complex128 if is_complex else np.float64)
    result = np.interp(dst, x, y_work.real) + (
        1j * np.interp(dst, x, y_work.imag) if is_complex else 0.0
    )
    if is_complex:
        result = np.asarray(result, dtype=np.complex128)
    else:
        result = np.asarray(result, dtype=np.float64)

    outside = (dst < x[0]) | (dst > x[-1])
    if np.any(outside):
        if extrapolate:
            # Linear extrapolation from the nearest end segment.
            slope_lo = (y_work[1] - y_work[0]) / (x[1] - x[0])
            slope_hi = (y_work[-1] - y_work[-2]) / (x[-1] - x[-2])
            result = np.where(dst < x[0], y_work[0] + slope_lo * (dst - x[0]), result)
            result = np.where(dst > x[-1], y_work[-1] + slope_hi * (dst - x[-1]), result)
        elif clamp:
            result = np.where(dst < x[0], y_work[0], result)
            result = np.where(dst > x[-1], y_work[-1], result)
        else:
            result = np.where(outside, np.nan + 0j if is_complex else np.nan, result)
    return result


@dataclass
class VnaSimDelta:
    """Simulated-vs-measured (VNA) delta summary at the design frequency."""

    design_freq_hz: float
    sim_f0_mhz: float
    meas_f0_mhz: float
    df0_mhz: float
    sim_swr_min: float
    meas_swr_min: float
    dswr_min: float
    sim_zin_at_f0: complex
    meas_zin_at_f0: complex | None
    dzin_ohm: complex | None
    overlap_freqs_hz: np.ndarray
    overlap_sim_zin: np.ndarray
    overlap_meas_zin: np.ndarray
    overlap_z_err_ohm: np.ndarray
    overlap_swr_diff: np.ndarray


def _swr_from_gamma(gamma: np.ndarray) -> np.ndarray:
    mag = np.abs(np.asarray(gamma, dtype=np.complex128))
    with np.errstate(divide="ignore", invalid="ignore"):
        swr = (1.0 + mag) / (1.0 - mag)
    return np.where(mag >= 1.0, np.inf, swr)


def _validate_trace(
    freqs: np.ndarray, values: np.ndarray, label: str
) -> tuple[np.ndarray, np.ndarray]:
    f = np.asarray(freqs, dtype=np.float64)
    v = np.asarray(values)
    if f.ndim != 1 or v.ndim != 1 or f.shape != v.shape:
        raise ValueError(f"{label}: freqs/values must be 1-D arrays of equal length")
    if f.size < 2:
        raise ValueError(f"{label}: requires at least 2 points")
    if not np.all(np.isfinite(f)) or not np.all(np.isfinite(v)):
        raise ValueError(f"{label}: inputs must be finite")
    if not np.all(np.diff(f) > 0.0):
        raise ValueError(f"{label}: frequencies must be strictly increasing")
    return f, v


def compute_vna_delta(
    sim_freqs_hz: np.ndarray,
    sim_zin_ohm: np.ndarray,
    meas_freqs_hz: np.ndarray,
    meas_gamma: np.ndarray,
    *,
    zref_ohm: float = 50.0,
    design_freq_hz: float | None = None,
) -> VnaSimDelta:
    """Compare a simulated Zin sweep against measured ``.s1p`` gamma data."""
    if not (math.isfinite(float(zref_ohm)) and float(zref_ohm) > 0.0):
        raise ValueError(f"zref_ohm must be finite and > 0, got {zref_ohm!r}")
    zref = float(zref_ohm)
    sim_f, sim_z = _validate_trace(sim_freqs_hz, sim_zin_ohm, "sim trace")
    meas_f, meas_g = _validate_trace(meas_freqs_hz, meas_gamma, "meas trace")
    sim_z = np.asarray(sim_z, dtype=np.complex128)
    meas_g = np.asarray(meas_g, dtype=np.complex128)

    meas_zin = gamma_to_z(meas_g, zref)
    sim_gamma = np.array(
        [reflection_coefficient(complex(z), zref) for z in sim_z], dtype=np.complex128
    )
    sim_swr = _swr_from_gamma(sim_gamma)
    meas_swr = _swr_from_gamma(meas_g)

    sim_idx = int(np.argmin(sim_swr))
    meas_idx = int(np.argmin(meas_swr))
    sim_f0_hz = float(sim_f[sim_idx])
    meas_f0_hz = float(meas_f[meas_idx])
    sim_swr_min = float(sim_swr[sim_idx])
    meas_swr_min = float(meas_swr[meas_idx])

    if design_freq_hz is None:
        design = sim_f0_hz
    else:
        design = float(design_freq_hz)
        if not math.isfinite(design):
            raise ValueError(f"design_freq_hz must be finite, got {design_freq_hz!r}")

    sim_zin_at_f0 = complex(interpolate_trace(sim_f, sim_z, np.array([design]), clamp=True)[0])

    if design < meas_f[0] or design > meas_f[-1]:
        meas_zin_at_f0: complex | None = None
        dzin: complex | None = None
    else:
        meas_zin_at_f0 = complex(interpolate_trace(meas_f, meas_zin, np.array([design]))[0])
        dzin = meas_zin_at_f0 - sim_zin_at_f0

    lo = max(float(sim_f[0]), float(meas_f[0]))
    hi = min(float(sim_f[-1]), float(meas_f[-1]))
    if hi < lo:
        overlap_freqs = np.empty(0, dtype=np.float64)
    else:
        overlap_freqs = sim_f[(sim_f >= lo) & (sim_f <= hi)]
        if overlap_freqs.size == 0:
            overlap_freqs = meas_f[(meas_f >= lo) & (meas_f <= hi)]

    if overlap_freqs.size:
        overlap_sim_zin = interpolate_trace(sim_f, sim_z, overlap_freqs)
        overlap_meas_zin = interpolate_trace(meas_f, meas_zin, overlap_freqs)
        overlap_meas_gamma = interpolate_trace(meas_f, meas_g, overlap_freqs)
        overlap_z_err = impedance_error(overlap_sim_zin, overlap_meas_zin)
        overlap_sim_gamma = np.array(
            [reflection_coefficient(complex(z), zref) for z in overlap_sim_zin],
            dtype=np.complex128,
        )
        overlap_swr_diff = trace_diff(
            _swr_from_gamma(overlap_sim_gamma), _swr_from_gamma(overlap_meas_gamma)
        )
    else:
        overlap_sim_zin = np.empty(0, dtype=np.complex128)
        overlap_meas_zin = np.empty(0, dtype=np.complex128)
        overlap_z_err = np.empty(0, dtype=np.float64)
        overlap_swr_diff = np.empty(0, dtype=np.float64)

    return VnaSimDelta(
        design_freq_hz=design,
        sim_f0_mhz=sim_f0_hz / 1.0e6,
        meas_f0_mhz=meas_f0_hz / 1.0e6,
        df0_mhz=meas_f0_hz / 1.0e6 - sim_f0_hz / 1.0e6,
        sim_swr_min=sim_swr_min,
        meas_swr_min=meas_swr_min,
        dswr_min=meas_swr_min - sim_swr_min,
        sim_zin_at_f0=sim_zin_at_f0,
        meas_zin_at_f0=meas_zin_at_f0,
        dzin_ohm=dzin,
        overlap_freqs_hz=np.asarray(overlap_freqs, dtype=np.float64),
        overlap_sim_zin=np.asarray(overlap_sim_zin, dtype=np.complex128),
        overlap_meas_zin=np.asarray(overlap_meas_zin, dtype=np.complex128),
        overlap_z_err_ohm=np.asarray(overlap_z_err, dtype=np.float64),
        overlap_swr_diff=np.asarray(overlap_swr_diff, dtype=np.float64),
    )
