"""Frequency sweeps — Zin/SWR (+ optional far-field Ga, F/B) per point (M2).

One solve per frequency point through the canonical solver contract
(:mod:`emfieldbench.solver.protocol`); every point carries its own
provenance (backend, precision, formulation, model hash, version) and
timing. Semantics frozen for M2:

- **frequencies are Hz (SI)** — the same unit as ``meta.freq_hz``; the
  document itself is never mutated (the backend discretizes with
  ``problem.freq_hz``, so a sweep point solves the *same geometry* at the
  point frequency). ``model_hash`` therefore identifies the document
  (geometry), and ``freq_hz`` identifies the point — both are recorded.
- **fail-fast**: the first ill-posed point raises (``ModelGuardError`` →
  rc 2, milestone refusal → rc 3); a sweep never silently skips points.
- ``swr`` uses the standard |Γ| formula against ``zref_ohm`` (default
  ``setup.zref_ohm``); ``+inf`` when ``|Γ| ≥ 1`` (§8, never fabricated).
- with ``far_field=True`` each point also computes the default-grid far
  field (``fields.farfield``): ``max_gain_dbi`` (accepted-power reference,
  §8), its direction, ``fb_db`` (rear sector from ``fb_rear_sector_deg``,
  default 120°) and ``power_balance_rel`` (M1-style closure gate). This
  costs one 400×720 radiation integral per point — sweeps with far field
  are minutes-scale at benchmark-card sizes, by design (frozen recipe).
"""
from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..core.parallel import parallel_map
from ..discretization.segment import discretize_document
from ..fields.farfield import (
    DEFAULT_AZIMUTH_STEP_DEG,
    DEFAULT_ZENITH_STEP_DEG,
    compute_far_field,
    compute_surface_far_field,
)
from ..model.document import AntennaDocument
from ..model.errors import ModelGuardError
from ..solver import get_backend
from ..solver.protocol import SolveProblem, SolverOptions
from .derived import swr_from_zin


@dataclass(frozen=True)
class SweepPoint:
    """One frequency point: solved Zin/SWR (+ far-field summary when run)."""

    freq_hz: float
    zin_ohm: complex
    swr: float
    zref_ohm: float
    n_segments: int
    solve_seconds: float
    backend: str
    precision: str
    model_hash: str
    formulation: str
    emfieldbench_version: str
    warnings: tuple[str, ...] = ()
    # far-field summary — None when far_field=False or the quantity is
    # undefined (null pattern, empty rear sector); never approximated
    max_gain_dbi: float | None = None
    max_gain_zenith_deg: float | None = None
    max_gain_azimuth_deg: float | None = None
    fb_db: float | None = None
    power_balance_rel: float | None = None

    def to_row(self) -> dict[str, Any]:
        """Flat row for CSV/JSON export (FILE_FORMATS §4 sweep columns)."""
        return {
            "freq_hz": self.freq_hz,
            "r_ohm": self.zin_ohm.real,
            "x_ohm": self.zin_ohm.imag,
            "swr": self.swr,
            "ga_dbi": self.max_gain_dbi,
            "fb_db": self.fb_db,
            "power_balance_rel": self.power_balance_rel,
            "n_segments": self.n_segments,
            "solve_seconds": self.solve_seconds,
        }


@dataclass(frozen=True)
class SweepDataset:
    """A completed frequency sweep with dataset-level provenance."""

    points: tuple[SweepPoint, ...]
    zref_ohm: float
    far_field: bool
    design_freq_hz: float
    backend: str
    precision: str
    formulation: str
    emfieldbench_version: str

    def __post_init__(self) -> None:
        if not self.points:
            raise ValueError("sweep needs at least one frequency point")

    @property
    def freqs_hz(self) -> np.ndarray:
        return np.array([p.freq_hz for p in self.points], dtype=float)

    def to_rows(self) -> list[dict[str, Any]]:
        return [p.to_row() for p in self.points]


def _validate_freqs(freqs_hz: Iterable[float]) -> list[float]:
    freqs = [float(f) for f in freqs_hz]
    if not freqs:
        raise ModelGuardError("sweep needs at least one frequency point")
    for f in freqs:
        if not math.isfinite(f) or f <= 0.0:
            raise ModelGuardError(
                f"sweep frequencies must be finite and > 0 Hz, got {f!r}"
            )
    return freqs


def sweep_frequencies(
    doc: AntennaDocument,
    freqs_hz: Iterable[float],
    *,
    backend_name: str = "reference_dense",
    precision: str = "fp64",
    far_field: bool = False,
    zref_ohm: float | None = None,
    fb_rear_sector_deg: float | None = None,
    zenith_step_deg: float = DEFAULT_ZENITH_STEP_DEG,
    azimuth_step_deg: float = DEFAULT_AZIMUTH_STEP_DEG,
    progress_cb: Callable[[float], None] | None = None,
    prebuilt_surface_mesh: Any = None,
    precomputed_solution: tuple[float, Any] | None = None,
) -> SweepDataset:
    """Solve ``doc`` at each frequency; optionally compute the far field.

    ``zref_ohm`` defaults to ``doc.setup.zref_ohm``; ``fb_rear_sector_deg``
    defaults to ``doc.setup.fb_rear_sector_deg`` (fallback 120°, §8).
    Fail-fast on the first ill-posed point (no silent skips).
    """
    from .. import __version__

    freqs = _validate_freqs(freqs_hz)
    zr = float(doc.setup.zref_ohm if zref_ohm is None else zref_ohm)
    if not (math.isfinite(zr) and zr > 0.0):
        raise ModelGuardError(f"zref_ohm must be finite and > 0, got {zr!r}")
    sector = (
        float(doc.setup.fb_rear_sector_deg)
        if fb_rear_sector_deg is None
        else float(fb_rear_sector_deg)
    )
    if not (math.isfinite(sector) and 0.0 < sector <= 360.0):
        raise ModelGuardError(
            f"fb_rear_sector_deg must be finite and in (0, 360], got {sector!r}"
        )

    backend = get_backend(backend_name)
    is_native_surface = bool(
        doc.has_surface and not any(a.wires for a in doc.antennas)
    )
    # AFB-13 Stage 3: cache invariant 3D RWG mesh/basis ONCE across the sweep
    prebuilt_mesh = prebuilt_surface_mesh
    if prebuilt_mesh is None and is_native_surface and doc.primary_surface is not None:
        from ..formulation.rwg_meshes import build_surface_mesh_from_spec

        try:
            prebuilt_mesh = build_surface_mesh_from_spec(
                doc.primary_surface, doc.meta.freq_hz
            )
        except ValueError as exc:
            raise ModelGuardError(str(exc)) from exc

    # GPU backends serialize on device; heavy 3D RWG surfaces already saturate
    # all CPU cores inside each point's assembly/far-field with lower peak RAM
    # and smooth per-point progress.
    use_outer_seq = (
        backend_name in ("gpu_dense", "gpu_metal", "rwg_surface", "hmat")
        or doc.has_surface
    )

    cached_f: float | None = None
    cached_sol: Any = None
    last_ilu_k: int = 0
    if precomputed_solution is not None:
        cached_f = float(precomputed_solution[0])
        cached_sol = precomputed_solution[1]
        k_hint = (cached_sol.diagnostics.get("solver_extra") or {}).get("ilu_k_used")
        if isinstance(k_hint, (int, float)) and int(k_hint) > 0:
            last_ilu_k = min(int(k_hint), 144)

    def _solve_one(_idx: int, f: float) -> SweepPoint:
        nonlocal last_ilu_k
        t0 = time.perf_counter()
        if (
            cached_sol is not None
            and cached_f is not None
            and abs(f - cached_f) <= 1.0e-6 * max(abs(cached_f), 1.0)
        ):
            solution = cached_sol
            timings = solution.diagnostics.get("timings_s") or {}
            solve_s = float(
                sum(v for v in timings.values() if isinstance(v, (int, float)))
            )
        else:
            extra: dict[str, Any] = {}
            if prebuilt_mesh is not None:
                extra["prebuilt_surface_mesh"] = prebuilt_mesh
            if last_ilu_k > 0 and backend_name in ("hmat", "auto") and is_native_surface:
                extra["ilu_k_hint"] = last_ilu_k
            solution = backend.solve(
                SolveProblem(document=doc, freq_hz=f),
                SolverOptions(backend=backend_name, precision=precision, extra=extra),
            )
            solve_s = time.perf_counter() - t0
            k_used = (solution.diagnostics.get("solver_extra") or {}).get("ilu_k_used")
            if isinstance(k_used, (int, float)) and int(k_used) > 0:
                last_ilu_k = min(int(k_used), 144)
        prov = solution.provenance
        if prov is None:  # pragma: no cover — backends must attach provenance
            raise ModelGuardError("solver returned no provenance — refusing a sweep point")

        gain = zenith = azimuth = fb = balance = None
        if far_field:
            if is_native_surface:
                ff = compute_surface_far_field(
                    doc,
                    solution.effective_currents(),
                    prov,
                    freq_hz=f,
                    p_acc_w=float(solution.diagnostics.get("p_acc_w", 0.0)),
                    zenith_step_deg=zenith_step_deg,
                    azimuth_step_deg=azimuth_step_deg,
                    rear_sector_deg=sector,
                    surface_mesh=prebuilt_mesh,
                )
            else:
                model = discretize_document(doc, f)
                ff = compute_far_field(
                    model,
                    solution.effective_currents(),
                    prov,
                    zin=solution.zin,
                    feed_segment=int(model.feeds[0].segment),
                    zenith_step_deg=zenith_step_deg,
                    azimuth_step_deg=azimuth_step_deg,
                    rear_sector_deg=sector,
                )
            ex = ff.extras
            gain = ex.get("max_gain_dbi")
            zenith = ex.get("max_gain_direction_zenith_deg")
            azimuth = ex.get("max_gain_direction_azimuth_deg")
            fb = ex.get("fb_db")
            balance = ex.get("power_balance_rel")

        return SweepPoint(
            freq_hz=f,
            zin_ohm=complex(solution.zin),
            swr=swr_from_zin(solution.zin, zr),
            zref_ohm=zr,
            n_segments=int(solution.diagnostics["n_segments"]),
            solve_seconds=solve_s,
            backend=str(prov.backend),
            precision=str(prov.precision),
            model_hash=str(prov.model_hash),
            formulation=str(prov.formulation),
            emfieldbench_version=str(prov.emfieldbench_version),
            warnings=tuple(str(w) for w in solution.diagnostics.get("warnings", [])),
            max_gain_dbi=None if gain is None else float(gain),
            max_gain_zenith_deg=None if zenith is None else float(zenith),
            max_gain_azimuth_deg=None if azimuth is None else float(azimuth),
            fb_db=None if fb is None else float(fb),
            power_balance_rel=(None if balance is None else float(balance)),
        )

    def _on_prog(done: int, total: int) -> None:
        if progress_cb is not None:
            progress_cb(done / total)

    points = parallel_map(
        freqs,
        _solve_one,
        progress_cb=_on_prog if progress_cb is not None else None,
        min_items=2,
        max_workers_cap=1 if use_outer_seq else None,
    )

    first = points[0]
    return SweepDataset(
        points=tuple(points),
        zref_ohm=zr,
        far_field=bool(far_field),
        design_freq_hz=float(doc.meta.freq_hz),
        backend=first.backend,
        precision=first.precision,
        formulation=first.formulation,
        emfieldbench_version=__version__,
    )


__all__ = ["SweepDataset", "SweepPoint", "sweep_frequencies"]
