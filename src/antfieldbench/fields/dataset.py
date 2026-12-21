"""Canonical ``FieldDataset`` — the frozen field-data contract (M2, PLAN.md §9).

PLAN.md §9 requires every field result to carry: coordinate frame, handedness,
axes, shape, and sample locations; complex E/H vector components and units;
frequency, phasor convention, peak/RMS convention, normalization; validity
masks and provenance. This module freezes that contract for AntFieldBench
(docs/NUMERICAL_CONVENTIONS.md §8, "freeze at M2 with the field engine").

Frozen conventions (M2):

- **frame**: right-handed Cartesian, z up, SI metres. Far-field samples are
  unit direction vectors in ``(zenith, azimuth)`` spherical coordinates
  (zenith measured from +z, azimuth from +x toward +y — the standard
  physics convention, right-handed).
- **phasor**: ``e^{+jωt}`` time convention (NUMERICAL_CONVENTIONS §3),
  **peak** amplitude phasors (not RMS).
- **far-field normalization**: the dataset stores the pattern amplitude
  ``F`` [V] such that ``E(r) ≈ F · exp(−j k R) / R`` [V/m] for ``R`` in
  metres, built from the *solved* segment currents (V = 1 V delta-gap).
  ``F_θ``/``F_φ`` are the spherical-basis components; the physical field is
  ``E = (F_θ θ̂ + F_φ φ̂) e^{−jkR}/R``.
- **near-field**: ``E`` [V/m] and ``H`` [A/m] at the sample points, Cartesian
  components (spherical components are derivable; Cartesian is stored to keep
  one unambiguous basis per dataset kind).
- **validity**: ``valid[i] == False`` marks samples outside the physical
  domain (below a ground plane in any grounded mode — the PEC half-space
  shields physically and the M2d-A reflection-coefficient model has no
  meaning below the plane). Invalid samples are computed but must not be
  exported or gated as physical.
- **no solver leakage**: provenance is a plain frozen dataclass of strings
  and floats (no backend objects — PLAN.md §3.3).

Import rule: ``fields/*`` never imports ``solver/*`` (the solver protocol
imports *this* module for ``Solution.fields``; the reverse would cycle).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

#: dataset kinds
FIELD_KINDS = ("farfield", "nearfield")

#: frozen convention strings (single source of truth for serialization)
TIME_CONVENTION = "exp(+j*omega*t)"
AMPLITUDE_CONVENTION = "peak"
FARFIELD_NORMALIZATION = (
    "pattern amplitude F [V]: E(r) = F * exp(-j*k*R) / R [V/m], "
    "solved currents (V = 1 V delta-gap), R in metres"
)
NEARFIELD_NORMALIZATION = (
    "E [V/m], H [A/m] at sample points, solved currents (V = 1 V delta-gap)"
)
FRAME_CARTESIAN = "cartesian-z-up-right-handed-sI"
FRAME_SPHERICAL = "spherical-zenith-azimuth-right-handed-z-up"

#: units per stored component (frozen)
FARFIELD_UNITS = {"e_theta": "V (pattern amplitude)", "e_phi": "V (pattern amplitude)"}
NEARFIELD_UNITS = {"e_xyz": "V/m", "h_xyz": "A/m"}


@dataclass(frozen=True)
class FieldProvenance:
    """Reproducibility metadata for a field dataset (PLAN.md §9, §12.2).

    Mirrors :class:`antfieldbench.solver.protocol.Provenance` as plain
    strings/floats — no solver objects cross into the field layer (PLAN.md
    §3.3), and ``fields`` must not import ``solver`` (import-direction rule
    in this module's docstring).
    """

    solver: str
    precision: str
    backend: str
    model_hash: str
    antfieldbench_version: str
    formulation: str
    freq_hz: float


@dataclass(frozen=True)
class FieldDataset:
    """One canonical field result: samples + components + conventions + masks.

    Arrays (all ``complex128`` unless noted):

    ``coords``      (M, 3) float64 — far: unit direction vectors; near: points [m].
    ``zenith_deg``  (M,)   float64 — far only: polar angle from +z, [0, 180].
    ``azimuth_deg`` (M,)   float64 — far only: [0, 360).
    ``e_theta``     (M,)   complex128 — far only: ``F_θ`` [V].
    ``e_phi``       (M,)   complex128 — far only: ``F_φ`` [V].
    ``e_xyz``       (M, 3) complex128 — near only: E [V/m].
    ``h_xyz``       (M, 3) complex128 — near only: H [A/m].
    ``valid``       (M,)   bool — physical-domain mask (see module docstring).

    ``extras`` carries small derived summaries (radiation/accepted power,
    max gain and its direction, F/B) — never large arrays (those live in
    ``.npy`` sidecars, docs/FILE_FORMATS.md §5).
    """

    kind: str
    frame: str
    freq_hz: float
    time_convention: str
    amplitude_convention: str
    normalization: str
    units: dict[str, str]
    coords: np.ndarray
    valid: np.ndarray
    provenance: FieldProvenance
    zenith_deg: np.ndarray | None = None
    azimuth_deg: np.ndarray | None = None
    e_theta: np.ndarray | None = None
    e_phi: np.ndarray | None = None
    e_xyz: np.ndarray | None = None
    h_xyz: np.ndarray | None = None
    extras: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.kind not in FIELD_KINDS:
            raise ValueError(f"field dataset kind {self.kind!r} not in {FIELD_KINDS}")
        n = int(self.coords.shape[0])
        if self.coords.shape != (n, 3):
            raise ValueError(f"coords must be (M, 3), got {self.coords.shape}")
        if self.valid.shape != (n,):
            raise ValueError(f"valid must be ({n},), got {self.valid.shape}")
        if self.valid.dtype != bool:
            raise ValueError("valid must be a bool array")
        if self.kind == "farfield":
            for name, arr in (
                ("zenith_deg", self.zenith_deg),
                ("azimuth_deg", self.azimuth_deg),
                ("e_theta", self.e_theta),
                ("e_phi", self.e_phi),
            ):
                if arr is None or arr.shape != (n,):
                    raise ValueError(f"farfield dataset requires {name} of shape ({n},)")
                view = arr.view(np.float64) if np.iscomplexobj(arr) else arr
                if not np.isfinite(view).all():
                    raise ValueError(f"farfield {name} contains non-finite values")
            if self.e_xyz is not None or self.h_xyz is not None:
                raise ValueError("farfield dataset must not carry e_xyz/h_xyz")
        else:
            for name, arr in (("e_xyz", self.e_xyz), ("h_xyz", self.h_xyz)):
                if arr is None or arr.shape != (n, 3):
                    raise ValueError(f"nearfield dataset requires {name} of shape ({n}, 3)")
                view = arr.view(np.float64) if np.iscomplexobj(arr) else arr
                if not np.isfinite(view).all():
                    raise ValueError(f"nearfield {name} contains non-finite values")
        if not np.isfinite(self.coords).all():
            raise ValueError("coords contain non-finite values")

    @property
    def n_samples(self) -> int:
        return int(self.coords.shape[0])

    def e_magnitude(self) -> np.ndarray:
        """|E| per sample: far — pattern amplitude |F| [V]; near — |E| [V/m]."""
        if self.kind == "farfield":
            assert self.e_theta is not None and self.e_phi is not None
            return np.sqrt(np.abs(self.e_theta) ** 2 + np.abs(self.e_phi) ** 2)
        assert self.e_xyz is not None
        return np.sqrt(np.sum(np.abs(self.e_xyz) ** 2, axis=1))


def farfield_provenance_from(solution_provenance: Any, freq_hz: float) -> FieldProvenance:
    """Build a :class:`FieldProvenance` from a solver ``Provenance``.

    Duck-typed on purpose (``fields`` must not import ``solver``); raises on
    missing attributes so an incomplete provenance can never slip through.
    """
    for attr in (
        "solver",
        "precision",
        "backend",
        "model_hash",
        "antfieldbench_version",
        "formulation",
    ):
        if not hasattr(solution_provenance, attr):
            raise ValueError(f"solver provenance is missing '{attr}'")
    return FieldProvenance(
        solver=str(solution_provenance.solver),
        precision=str(solution_provenance.precision),
        backend=str(solution_provenance.backend),
        model_hash=str(solution_provenance.model_hash),
        antfieldbench_version=str(solution_provenance.antfieldbench_version),
        formulation=str(solution_provenance.formulation),
        freq_hz=float(freq_hz),
    )


__all__ = [
    "AMPLITUDE_CONVENTION",
    "FARFIELD_NORMALIZATION",
    "FARFIELD_UNITS",
    "FIELD_KINDS",
    "FRAME_CARTESIAN",
    "FRAME_SPHERICAL",
    "NEARFIELD_NORMALIZATION",
    "NEARFIELD_UNITS",
    "TIME_CONVENTION",
    "FieldDataset",
    "FieldProvenance",
    "farfield_provenance_from",
]
