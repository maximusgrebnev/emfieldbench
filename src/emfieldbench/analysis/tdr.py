"""Headless TDR impedance profile (AFB-07). numpy only.

Callers must resample non-uniform frequency grids before calling
``compute_tdr_profile``; non-uniform grids are refused.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..constants import C0

VALID_TDR_WINDOWS = ("hann", "rectangular", "kaiser")
__all__ = [
    "TDRPeak",
    "TDRProfile",
    "compute_tdr_profile",
    "detect_tdr_peaks",
    "write_tdr_csv",
    "VALID_TDR_WINDOWS",
]


@dataclass
class TDRPeak:
    distance_m: float
    time_ns: float
    impulse: float
    rho_after: float | None = None
    z_after_ohm: float | None = None


def _safe_float(value: object) -> float | None:
    try:
        result = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


@dataclass
class TDRProfile:
    distance_m: np.ndarray
    z_ohm: np.ndarray
    rho: np.ndarray
    impulse: np.ndarray
    time_s: np.ndarray
    resolution_m: float
    bandwidth_hz: float
    window: str
    z0_ohm: float = 50.0
    vf: float = 1.0
    peaks: list[dict[str, float | None]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        z_arr = np.asarray(self.z_ohm, dtype=float)
        return {
            "distance_m": [
                float(v) for v in np.asarray(self.distance_m, dtype=float)
            ],
            "z_ohm": [_safe_float(v) for v in z_arr],
            "z_ohm_has_inf": bool(np.any(~np.isfinite(z_arr))),
            "rho": [float(v) for v in np.asarray(self.rho, dtype=float)],
            "impulse": [float(v) for v in np.asarray(self.impulse, dtype=float)],
            "time_s": [float(v) for v in np.asarray(self.time_s, dtype=float)],
            "resolution_m": float(self.resolution_m),
            "bandwidth_hz": float(self.bandwidth_hz),
            "window": str(self.window),
            "z0_ohm": float(self.z0_ohm),
            "vf": float(self.vf),
            "peaks": [dict(p) for p in self.peaks],
            "warnings": list(self.warnings),
        }


def detect_tdr_peaks(
    profile_or_arrays,
    threshold_frac: float = 0.10,
    max_peaks: int = 8,
) -> list[dict[str, float | None]]:
    """Detect local maxima of |impulse| above threshold_frac*max.

    Accepts a TDRProfile or a tuple (distance_m, impulse, rho, z_ohm,
    time_s, resolution_m). Returns a list of dicts.
    """
    if isinstance(profile_or_arrays, TDRProfile):
        p = profile_or_arrays
        dist, imp, rho, z, ts, res = (
            p.distance_m,
            p.impulse,
            p.rho,
            p.z_ohm,
            p.time_s,
            p.resolution_m,
        )
    else:
        dist, imp, rho, z, ts, res = profile_or_arrays
        dist = np.asarray(dist, dtype=float)
        imp = np.asarray(imp, dtype=float)
        rho = np.asarray(rho, dtype=float)
        z = np.asarray(z, dtype=float)
        ts = np.asarray(ts, dtype=float)
    if imp.size == 0:
        return []
    aimp = np.abs(imp)
    mx = float(np.max(aimp)) if aimp.size else 0.0
    if mx <= 0 or not math.isfinite(mx):
        return []
    thresh = float(threshold_frac) * mx
    min_sep = max(float(res) * 0.5, 1e-12)
    cand: list[int] = []
    for i in range(1, len(imp) - 1):
        if aimp[i] >= thresh and aimp[i] >= aimp[i - 1] and aimp[i] > aimp[i + 1]:
            cand.append(i)
    if len(imp) > 1 and aimp[-1] >= thresh and aimp[-1] > aimp[-2]:
        cand.append(len(imp) - 1)
    cand.sort(key=lambda i: -aimp[i])
    chosen: list[int] = []
    for i in cand:
        if all(abs(float(dist[i]) - float(dist[j])) >= min_sep for j in chosen):
            chosen.append(i)
        if len(chosen) >= int(max_peaks):
            break
    chosen.sort()
    out: list[dict[str, float | None]] = []
    for i in chosen:
        target = float(dist[i]) + 0.8 * float(res)
        j = int(np.argmin(np.abs(dist - target))) if dist.size else i
        out.append(
            {
                "distance_m": float(dist[i]),
                "time_ns": float(ts[i] * 1e9),
                "impulse": float(imp[i]),
                "rho_after": _safe_float(rho[j]),
                "z_after_ohm": _safe_float(z[j]),
            }
        )
    return out


def compute_tdr_profile(
    freqs_hz,
    gamma,
    *,
    z0_ohm: float = 50.0,
    vf: float = 1.0,
    window: str = "hann",
    kaiser_beta: float = 8.6,
    n_fft: int = 4096,
) -> TDRProfile:
    """Compute a TDR profile. Callers must resample non-uniform grids first."""
    freqs = np.asarray(freqs_hz, dtype=float)
    gam = np.asarray(gamma, dtype=complex)
    if freqs.ndim != 1 or gam.ndim != 1:
        raise ValueError("freqs_hz and gamma must be 1-D")
    if len(freqs) < 8:
        raise ValueError("need at least 8 frequency points")
    if len(freqs) != len(gam):
        raise ValueError("freqs_hz and gamma length mismatch")
    if (
        not np.all(np.isfinite(freqs))
        or not np.all(np.isfinite(gam.real))
        or not np.all(np.isfinite(gam.imag))
    ):
        raise ValueError("freqs_hz and gamma must be finite")
    if not np.all(np.diff(freqs) > 0):
        raise ValueError("freqs must be strictly increasing")
    if freqs[0] < 0:
        raise ValueError("freqs[0] must be >= 0")
    if not math.isfinite(float(z0_ohm)) or float(z0_ohm) <= 0:
        raise ValueError("z0_ohm must be finite and > 0")
    if not math.isfinite(float(vf)) or not (0 < float(vf) <= 1.0):
        raise ValueError("vf must be finite and in (0, 1.0]")
    if window not in VALID_TDR_WINDOWS:
        raise ValueError(f"window must be one of {VALID_TDR_WINDOWS}")
    diffs = np.diff(freqs)
    df_est = float(diffs[0])
    if df_est <= 0:
        raise ValueError("non-uniform frequency grid: df <= 0")
    if float(np.max(np.abs(diffs - df_est))) / df_est > 1e-3:
        raise ValueError(
            "non-uniform frequency grid: resample to a uniform grid "
            "before calling compute_tdr_profile"
        )
    warnings: list[str] = []
    mags = np.abs(gam)
    if np.any(mags > 1.0 + 1e-9):
        raise ValueError("|gamma| > 1 + 1e-9: passive data only")
    if np.any(mags > 1.0):
        warnings.append("|gamma| slightly exceeded 1.0; clamped magnitude to 1.0")
        gam = gam * np.where(mags > 1.0, 1.0 / np.where(mags > 0, mags, 1.0), 1.0)
    df = float((freqs[-1] - freqs[0]) / (len(freqs) - 1))
    m_max = int(round(freqs[-1] / df))
    m0 = int(round(freqs[0] / df))
    spec = np.zeros(m_max + 1, dtype=np.complex128)
    if abs(freqs[0] - m0 * df) <= 1e-3 * df:
        for freq, value in zip(freqs, gam, strict=True):
            spec[int(round(freq / df))] = value
    else:
        fm = np.arange(m_max + 1) * df
        spec[m0 : m_max + 1] = np.interp(
            fm[m0 : m_max + 1], freqs, gam.real
        ) + 1j * np.interp(fm[m0 : m_max + 1], freqs, gam.imag)
    if m0 > 0:
        dphi = 0.0
        if m0 + 1 <= m_max and abs(spec[m0]) > 1e-12 and abs(spec[m0 + 1]) > 1e-12:
            dphi = float(np.angle(spec[m0 + 1] * np.conj(spec[m0])))
        for m in range(1, m0):
            value = spec[m0] * np.exp(-1j * (m0 - m) * dphi)
            cap = min(abs(spec[m0]), 1.0)
            if abs(value) > cap and abs(value) > 0:
                value = value * (cap / abs(value))
            spec[m] = value
        spec[0] = float(np.real(spec[m0] * np.exp(-1j * m0 * dphi)))
        if m0 > 1:
            warnings.append(
                f"sub-f0 DC extrapolation from f_0={float(freqs[0]):.6g} Hz "
                f"(m0={m0} bins below first measured frequency)"
            )
    if window == "rectangular":
        win = np.ones(m_max + 1)
    elif window == "hann":
        if m_max > 0:
            win = 0.5 * (1.0 + np.cos(np.pi * np.arange(m_max + 1) / m_max))
        else:
            win = np.ones(1)
    else:  # kaiser
        raw = np.kaiser(2 * m_max + 1, float(kaiser_beta))[m_max:]
        win = raw / raw[0] if raw[0] != 0 else raw
    spec = spec * win
    spec[0] = float(np.real(spec[0]))
    n_fft_use = max(int(n_fft), 1 << (2 * (m_max + 1) - 1).bit_length())
    h = np.fft.irfft(spec, n=n_fft_use)
    n_half = n_fft_use // 2
    dt = 1.0 / (n_fft_use * df)
    time_s = np.arange(n_half) * dt
    distance_m = 0.5 * C0 * float(vf) * time_s
    impulse = h[:n_half].copy()
    rho = np.cumsum(impulse)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.empty_like(rho)
        mask = np.abs(1.0 - rho) < 1e-12
        z[mask] = np.where(rho[mask] > 1.0, -np.inf, np.inf)
        z[~mask] = float(z0_ohm) * (1.0 + rho[~mask]) / (1.0 - rho[~mask])
    bandwidth_hz = float(freqs[-1] - freqs[0])
    resolution_m = (
        C0 * float(vf) / (2.0 * bandwidth_hz) if bandwidth_hz > 0 else float("inf")
    )
    if resolution_m > 1.0:
        warnings.append(
            f"bandwidth {bandwidth_hz / 1e6:.2f} MHz gives "
            f"Δx ≈ {resolution_m:.2f} m — sub-metre localisation is not possible"
        )
    prof = TDRProfile(
        distance_m=distance_m,
        z_ohm=z,
        rho=rho,
        impulse=impulse,
        time_s=time_s,
        resolution_m=float(resolution_m),
        bandwidth_hz=float(bandwidth_hz),
        window=str(window),
        z0_ohm=float(z0_ohm),
        vf=float(vf),
        warnings=warnings,
    )
    prof.peaks = detect_tdr_peaks(prof)
    return prof


def write_tdr_csv(profile: TDRProfile, path, *, force: bool = False) -> Path:
    p = Path(path)
    if p.exists() and not force:
        raise FileExistsError(f"{p} exists; pass force=True to overwrite")
    if p.parent and str(p.parent) not in ("", "."):
        p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["distance_m", "time_ns", "rho", "impulse", "z_ohm"])
        for dist, t, rho, imp, z in zip(
            profile.distance_m,
            profile.time_s,
            profile.rho,
            profile.impulse,
            profile.z_ohm,
            strict=True,
        ):
            z_text = f"{float(z):.10g}" if math.isfinite(float(z)) else ""
            writer.writerow(
                [
                    f"{float(dist):.10g}",
                    f"{float(t) * 1e9:.10g}",
                    f"{float(rho):.10g}",
                    f"{float(imp):.10g}",
                    z_text,
                ]
            )
    return p
