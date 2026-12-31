from __future__ import annotations

import csv
import io
import math
import threading
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..core.parallel import parallel_map
from ..discretization.segment import discretize_document
from ..fields.farfield import compute_far_field, compute_surface_far_field
from ..model.document import AntennaDocument
from ..model.errors import ComputeCancelled, ModelGuardError
from ..model.hashing import document_model_hash
from ..solver import get_backend
from ..solver.protocol import SolveProblem, SolverOptions
from .derived import gain_dbi

__all__ = [
    "PatternWaterfallResult",
    "SpectrogramResult",
    "compute_pattern_waterfall",
    "compute_tdr_spectrogram",
    "cut_angles",
    "cwt_spectrogram",
]


def _finite_or_none(value: Any) -> Any:
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(float(value)) else None
    return value


def _array_to_list(arr: np.ndarray) -> list[Any]:
    return [_finite_or_none(v) for v in np.asarray(arr).tolist()]


def _nested_to_list(arr: np.ndarray) -> list[list[Any]]:
    return [[_finite_or_none(v) for v in row] for row in np.asarray(arr).tolist()]


@dataclass(frozen=True)
class PatternWaterfallResult:
    freqs_hz: np.ndarray
    angles_deg: np.ndarray
    gain_dbi: np.ndarray
    fb_grid_db: np.ndarray
    fb_db: np.ndarray
    max_gain_dbi: np.ndarray
    cut: str
    step_deg: float
    backend: str
    model_hash: str
    provenance: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "freqs_hz": _array_to_list(self.freqs_hz),
            "angles_deg": _array_to_list(self.angles_deg),
            "gain_dbi": _nested_to_list(self.gain_dbi),
            "fb_grid_db": _nested_to_list(self.fb_grid_db),
            "fb_db": _array_to_list(self.fb_db),
            "max_gain_dbi": _array_to_list(self.max_gain_dbi),
            "cut": self.cut,
            "step_deg": _finite_or_none(self.step_deg),
            "backend": self.backend,
            "model_hash": self.model_hash,
            "provenance": dict(self.provenance),
        }

    def to_csv(self) -> str:
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["freq_hz", "angle_deg", "gain_dbi", "fb_db"])
        for i, f_hz in enumerate(self.freqs_hz):
            for j, ang in enumerate(self.angles_deg):
                g_val = float(self.gain_dbi[i, j])
                fb_val = float(self.fb_grid_db[i, j])
                writer.writerow([
                    float(f_hz),
                    float(ang),
                    f"{g_val:.6f}" if math.isfinite(g_val) else "",
                    f"{fb_val:.6f}" if math.isfinite(fb_val) else "",
                ])
        return buf.getvalue()


def cut_angles(
    cut: str, step_deg: float = 5.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not isinstance(cut, str):
        raise ModelGuardError(f"invalid cut: {cut!r}")
    key = cut.strip().lower()
    if key in ("az", "azimuth"):
        cut_norm = "az"
    elif key == "e":
        cut_norm = "E"
    elif key == "h":
        cut_norm = "H"
    else:
        raise ModelGuardError(f"invalid cut: {cut!r}")
    try:
        step = float(step_deg)
    except (TypeError, ValueError) as exc:
        raise ModelGuardError(f"invalid step_deg: {step_deg!r}") from exc
    if not math.isfinite(step) or not (0.0 < step <= 90.0):
        raise ModelGuardError(f"invalid step_deg: {step_deg!r}")
    n_angle = int(round(360.0 / step))
    if n_angle <= 0 or abs(n_angle * step - 360.0) > 1e-9 or n_angle % 2 != 0:
        raise ModelGuardError(f"invalid step_deg: {step_deg!r}")
    angles = np.arange(n_angle, dtype=np.float64) * float(step)
    if cut_norm == "az":
        zen = np.full(n_angle, 90.0, dtype=np.float64)
        az = angles.copy()
    elif cut_norm == "E":
        zen = np.where(angles <= 180.0, angles, 360.0 - angles)
        az = np.where(angles <= 180.0, 0.0, 180.0)
    else:
        zen = np.where(angles <= 180.0, angles, 360.0 - angles)
        az = np.where(angles <= 180.0, 90.0, 270.0)
    return angles, np.asarray(zen, dtype=np.float64), np.asarray(az, dtype=np.float64)


def compute_pattern_waterfall(
    doc: AntennaDocument,
    freqs_hz: Iterable[float],
    *,
    cut: str = "az",
    step_deg: float = 5.0,
    backend_name: str | None = None,
    precision: str = "fp64",
    progress_cb: Callable[[float], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> PatternWaterfallResult:
    try:
        freqs = [float(f) for f in freqs_hz]
    except (TypeError, ValueError) as exc:
        raise ModelGuardError("invalid freqs_hz") from exc
    if len(freqs) < 2:
        raise ModelGuardError("freqs_hz requires at least 2 frequencies")
    if any(not math.isfinite(f) or f <= 0.0 for f in freqs):
        raise ModelGuardError("freqs_hz must be finite and > 0")
    if any(freqs[i] >= freqs[i + 1] for i in range(len(freqs) - 1)):
        raise ModelGuardError("freqs_hz must be strictly increasing")
    angles, zen, az = cut_angles(cut, step_deg)
    cut_norm = {"az": "az", "azimuth": "az", "e": "E", "h": "H"}[
        str(cut).strip().lower()
    ]
    is_surface = bool(doc.has_surface and not any(a.wires for a in doc.antennas))
    if is_surface:
        resolved = "rwg_surface" if backend_name is None else str(backend_name)
        if resolved not in ("rwg_surface", "gpu_metal", "gpu_dense", "hmat", "auto"):
            raise ModelGuardError(f"invalid backend for surface: {resolved!r}")
    else:
        resolved = "galerkin_pws" if backend_name is None else str(backend_name)
    backend = get_backend(resolved)
    use_seq = resolved in ("gpu_dense", "gpu_metal", "rwg_surface", "hmat") or is_surface

    # Cache invariant 3D RWG surface mesh once across all waterfall frequencies
    prebuilt_mesh = None
    if is_surface and doc.primary_surface is not None:
        from ..formulation.rwg_meshes import build_surface_mesh_from_spec

        try:
            prebuilt_mesh = build_surface_mesh_from_spec(
                doc.primary_surface, doc.meta.freq_hz
            )
        except ValueError as exc:
            raise ModelGuardError(str(exc)) from exc

    last_ilu_k: int = 0

    def _eval_one(_idx: int, f_hz: float):
        nonlocal last_ilu_k
        if cancel_event is not None and cancel_event.is_set():
            raise ComputeCancelled("pattern waterfall cancelled")
        extra: dict[str, Any] = {}
        if prebuilt_mesh is not None:
            extra["prebuilt_surface_mesh"] = prebuilt_mesh
        if last_ilu_k > 0 and resolved in ("hmat", "auto") and is_surface:
            extra["ilu_k_hint"] = last_ilu_k
        sol = backend.solve(
            SolveProblem(document=doc, freq_hz=f_hz),
            SolverOptions(backend=resolved, precision=precision, extra=extra),
        )
        k_used = (sol.diagnostics.get("solver_extra") or {}).get("ilu_k_used")
        if isinstance(k_used, (int, float)) and int(k_used) > 0:
            last_ilu_k = min(int(k_used), 144)
        prov = sol.provenance
        if is_surface:
            ff = compute_surface_far_field(
                doc,
                sol.effective_currents(),
                prov,
                freq_hz=f_hz,
                p_acc_w=float(sol.diagnostics.get("p_acc_w", 0.0)),
                zenith_deg=zen,
                azimuth_deg=az,
                precomputed_p_rad=(0.0, None),
                surface_mesh=prebuilt_mesh,
            )
        else:
            model = discretize_document(doc, f_hz)
            ff = compute_far_field(
                model,
                sol.effective_currents(),
                prov,
                zin=sol.zin,
                feed_segment=int(model.feeds[0].segment),
                zenith_deg=zen,
                azimuth_deg=az,
                precomputed_p_rad=(0.0, None),
            )
        p_acc = float(ff.extras.get("p_acc_w") or 0.0)
        g = gain_dbi(ff.e_theta, ff.e_phi, p_acc)
        g = np.where(ff.valid, g, np.nan).astype(np.float64)
        mg = ff.extras.get("max_gain_dbi")
        fb = ff.extras.get("fb_db")
        return (
            g,
            float("nan") if mg is None else float(mg),
            float("nan") if fb is None else float(fb),
            str(prov.backend) if prov else resolved,
        )

    results = parallel_map(
        freqs,
        _eval_one,
        progress_cb=(lambda d, t: progress_cb(d / t)) if progress_cb else None,
        min_items=2,
        max_workers_cap=1 if use_seq else None,
    )
    gain_mat = np.stack([r[0] for r in results]).astype(np.float64)
    max_gain = np.array([r[1] for r in results], dtype=np.float64)
    fb_arr = np.array([r[2] for r in results], dtype=np.float64)
    actual_backend = str(results[0][3]) if results else resolved
    half = int(angles.size) // 2
    fb_grid = gain_mat - np.roll(gain_mat, -half, axis=1)
    mhash = document_model_hash(doc)
    return PatternWaterfallResult(
        freqs_hz=np.array(freqs, dtype=np.float64),
        angles_deg=np.asarray(angles, dtype=np.float64),
        gain_dbi=gain_mat,
        fb_grid_db=np.asarray(fb_grid, dtype=np.float64),
        fb_db=fb_arr,
        max_gain_dbi=max_gain,
        cut=cut_norm,
        step_deg=float(step_deg),
        backend=actual_backend,
        model_hash=mhash,
        provenance={
            "backend": actual_backend,
            "precision": precision,
            "cut": cut_norm,
            "step_deg": float(step_deg),
            "n_freq": len(freqs),
            "n_angle": int(angles.size),
            "model_hash": mhash,
        },
    )


@dataclass(frozen=True)
class SpectrogramResult:
    time_s: np.ndarray
    freqs_hz: np.ndarray
    scales: np.ndarray
    coeffs: np.ndarray
    power: np.ndarray
    power_db: np.ndarray
    omega0: float
    dt_s: float

    def peak_freq_hz(self) -> float:
        idx = int(np.argmax(np.mean(self.power, axis=1)))
        return float(self.freqs_hz[idx])

    def to_dict(self) -> dict[str, Any]:
        return {
            "time_s": _array_to_list(self.time_s),
            "freqs_hz": _array_to_list(self.freqs_hz),
            "scales": _array_to_list(self.scales),
            "power": _nested_to_list(self.power),
            "power_db": _nested_to_list(self.power_db),
            "peak_freq_hz": _finite_or_none(self.peak_freq_hz()),
            "omega0": _finite_or_none(self.omega0),
            "dt_s": _finite_or_none(self.dt_s),
        }


def cwt_spectrogram(
    h: np.ndarray | Sequence[float],
    dt: float,
    scales: np.ndarray | Sequence[float] | None = None,
    *,
    omega0: float = 6.0,
) -> SpectrogramResult:
    h_arr = np.asarray(h, dtype=np.complex128)
    if h_arr.ndim != 1 or h_arr.size < 4 or not np.all(np.isfinite(h_arr)):
        raise ModelGuardError("h must be 1D, length >= 4, and finite")
    try:
        dt_f = float(dt)
        omega0_f = float(omega0)
    except (TypeError, ValueError) as exc:
        raise ModelGuardError("invalid dt or omega0") from exc
    if not math.isfinite(dt_f) or dt_f <= 0.0:
        raise ModelGuardError("dt must be finite and > 0")
    if not math.isfinite(omega0_f) or omega0_f <= 0.0:
        raise ModelGuardError("omega0 must be finite and > 0")
    n = int(h_arr.size)
    if scales is None:
        s_min = float(omega0_f) / (2.0 * math.pi * 0.45)
        s_max = max(float(n) / 4.0, s_min * 2.0)
        scales_arr = np.geomspace(s_min, s_max, 48)
    else:
        scales_arr = np.asarray(scales, dtype=np.float64)
        if (
            scales_arr.ndim != 1
            or scales_arr.size == 0
            or not np.all(np.isfinite(scales_arr))
            or not np.all(scales_arr > 0.0)
        ):
            raise ModelGuardError("scales must be 1D, non-empty, finite, positive")
    n_fft = 1 << max(2 * n - 1, 1).bit_length()
    w_rad = 2.0 * np.pi * np.fft.fftfreq(n_fft, d=1.0)
    h_fft = np.fft.fft(h_arr, n=n_fft)
    norm_c = (math.pi ** -0.25) * math.sqrt(2.0 * math.pi)
    pos_mask = w_rad > 0.0
    coeffs = np.empty((scales_arr.size, n), dtype=np.complex128)
    for i, s in enumerate(scales_arr):
        psi_hat = np.where(
            pos_mask, norm_c * np.exp(-0.5 * (s * w_rad - omega0_f) ** 2), 0.0
        )
        coeffs[i] = np.fft.ifft(h_fft * psi_hat)[:n]
    freqs_hz = omega0_f / (2.0 * np.pi * scales_arr * float(dt_f))
    power = np.abs(coeffs) ** 2
    power_db = 10.0 * np.log10(np.maximum(power, 1e-30))
    time_s = np.arange(n, dtype=np.float64) * float(dt_f)
    return SpectrogramResult(
        time_s=time_s,
        freqs_hz=np.asarray(freqs_hz, dtype=np.float64),
        scales=np.asarray(scales_arr, dtype=np.float64),
        coeffs=coeffs,
        power=np.asarray(power, dtype=np.float64),
        power_db=np.asarray(power_db, dtype=np.float64),
        omega0=float(omega0_f),
        dt_s=float(dt_f),
    )


def compute_tdr_spectrogram(
    profile: Any, *, n_scales: int = 48, omega0: float = 6.0
) -> SpectrogramResult:
    h = np.asarray(profile.impulse, dtype=np.float64)
    if hasattr(profile, "time_s"):
        t_s = np.asarray(profile.time_s, dtype=np.float64)
    else:
        t_s = np.asarray(profile.time_ns, dtype=np.float64) * 1e-9
    if h.size < 4 or t_s.size != h.size:
        raise ModelGuardError("profile impulse/time size mismatch or too short")
    if h.ndim != 1 or t_s.ndim != 1 or not np.all(np.isfinite(h)):
        raise ModelGuardError("profile impulse must be finite 1D")
    dt = float(t_s[1] - t_s[0])
    if not math.isfinite(dt) or dt <= 0.0:
        raise ModelGuardError("profile time step must be finite and > 0")
    if int(n_scales) < 1:
        raise ModelGuardError("n_scales must be >= 1")
    s_min = float(omega0) / (2.0 * math.pi * 0.45)
    s_max = max(float(h.size) / 4.0, s_min * 2.0)
    scales = np.geomspace(s_min, s_max, int(n_scales))
    return cwt_spectrogram(h, dt, scales, omega0=omega0)
