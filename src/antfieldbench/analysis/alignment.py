"""Vector phasing & beam steering from cached per-port fields (AFB-09 §4).

Pure headless NumPy/stdlib module — no PySide6/PyVista/VTK/matplotlib
imports.  The short-circuit basis (``Y_port`` + unit-voltage per-port
currents) is solved once by :func:`build_alignment_basis`; afterwards
:func:`AlignmentBasis.evaluate` superposes the cached per-port far fields
with zero solver calls, so a GUI drawer can steer live while dragging.

Frozen conventions (AFB-05 §2, AFB-09 §4):

- Per-port fields are the *short-circuit* basis fields: port ``k`` driven
  with unit voltage ``V_k = 1 V`` while every other port is shorted
  (``V_j = 0``).  Superposition with effective weights ``v_k`` therefore
  reproduces the exact multi-source solution for those port voltages.
- Accepted power from the short-circuit admittance matrix:
  ``i_port = Y_port @ v``, ``P_acc = ½ Re(vᴴ i_port)`` — identical to
  ``½ Σ_k Re(V_k · conj(I_k))`` for the full solve.
- ``SourcePhase`` delay sign: a positive coax delay ``delay_m`` (or
  ``delay_s``) *retards* the excitation, i.e. contributes
  ``-360°·f·(delay_m/(C0·vf) + delay_s)`` to the phase.
"""
from __future__ import annotations

import copy
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ..constants import C0
from ..model.document import AntennaDocument
from ..model.errors import ModelGuardError
from ..model.hashing import document_model_hash
from .derived import gain_dbi
from .multiport import _solve_short_circuit_basis

__all__ = [
    "SourcePhase",
    "SuperposedField",
    "AlignmentBasis",
    "superpose_fields",
    "build_alignment_basis",
    "apply_phases_to_document",
    "phases_from_weights",
]


def _wrap_deg(angle_deg: float) -> float:
    """Wrap an angle in degrees to ``(-180, 180]``."""
    wrapped = (float(angle_deg) + 180.0) % 360.0 - 180.0
    return 180.0 if wrapped == -180.0 else wrapped


# ---------------------------------------------------------------------------
# SourcePhase
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SourcePhase:
    """Per-source phasing: coax delay, explicit delay/phase, inversion, scale."""

    delay_m: float = 0.0
    vf: float = 1.0
    delay_s: float = 0.0
    phase_deg: float = 0.0
    invert: bool = False
    amplitude_scale: float = 1.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.vf) or not (0.0 < self.vf <= 1.0):
            raise ValueError(f"vf must be finite and in (0, 1], got {self.vf!r}")
        if not math.isfinite(self.amplitude_scale) or self.amplitude_scale < 0.0:
            raise ValueError(
                f"amplitude_scale must be finite and >= 0, got {self.amplitude_scale!r}"
            )
        for name in ("delay_m", "delay_s", "phase_deg"):
            value = getattr(self, name)
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite, got {value!r}")

    def _delay_s_total(self) -> float:
        return self.delay_m / (C0 * self.vf) + self.delay_s

    def effective_phase_deg(self, freq_hz: float) -> float:
        """Equivalent phase shift [deg] at ``freq_hz`` (delay retards)."""
        return (
            self.phase_deg
            - 360.0 * freq_hz * self._delay_s_total()
            + (180.0 if self.invert else 0.0)
        )

    def complex_factor(self, freq_hz: float) -> complex:
        """Complex multiplier applied to the base source voltage at ``freq_hz``."""
        return (
            self.amplitude_scale
            * complex(
                math.cos(
                    -2.0 * math.pi * freq_hz * self._delay_s_total()
                    + math.radians(self.phase_deg)
                ),
                math.sin(
                    -2.0 * math.pi * freq_hz * self._delay_s_total()
                    + math.radians(self.phase_deg)
                ),
            )
            * (-1.0 if self.invert else 1.0)
        )


# ---------------------------------------------------------------------------
# SuperposedField
# ---------------------------------------------------------------------------


@dataclass
class SuperposedField:
    """Superposed far field plus accepted-power-referenced gain summary."""

    e_theta: np.ndarray
    e_phi: np.ndarray
    effective_weights: tuple[complex, ...]
    p_acc_w: float | None = None
    gain_dbi: np.ndarray | None = None
    max_gain_dbi: float | None = None
    max_gain_index: int | None = None
    max_zenith_deg: float | None = None
    max_azimuth_deg: float | None = None


# ---------------------------------------------------------------------------
# AlignmentBasis
# ---------------------------------------------------------------------------


@dataclass
class AlignmentBasis:
    """Cached short-circuit basis for zero-solver-call beam steering."""

    freq_hz: float
    n_ports: int
    base_weights: tuple[complex, ...]
    source_labels: tuple[str, ...]
    y_port: np.ndarray
    zenith_deg: np.ndarray
    azimuth_deg: np.ndarray
    per_port_fields: tuple[tuple[np.ndarray, np.ndarray], ...]
    backend: str
    model_hash: str

    def evaluate(self, phases: Sequence[SourcePhase]) -> SuperposedField:
        """Superpose cached per-port fields — zero solver calls."""
        return superpose_fields(
            self.per_port_fields,
            phases,
            self.freq_hz,
            base_weights=self.base_weights,
            y_port=self.y_port,
            zenith_deg=self.zenith_deg,
            azimuth_deg=self.azimuth_deg,
        )


# ---------------------------------------------------------------------------
# Superposition
# ---------------------------------------------------------------------------


def _as_complex_array(value: object, *, what: str) -> np.ndarray:
    arr = np.asarray(value, dtype=np.complex128)
    if not np.isfinite(arr.view(np.float64)).all():
        raise ValueError(f"{what} contains non-finite values")
    return arr


def superpose_fields(
    per_port_fields: Sequence[tuple[np.ndarray, np.ndarray]],
    phases: Sequence[SourcePhase | complex],
    freq_hz: float,
    *,
    base_weights: Sequence[complex] | None = None,
    y_port: np.ndarray | None = None,
    zenith_deg: np.ndarray | None = None,
    azimuth_deg: np.ndarray | None = None,
) -> SuperposedField:
    """Superpose cached per-port fields with per-source phasing.

    ``phases`` entries may be :class:`SourcePhase` objects (primary) or raw
    complex weights, in which case the entry *is* the complex factor
    (``v_k = w_k * factor_k``).  ``base_weights`` defaults to all ``1+0j``.
    """
    if not math.isfinite(freq_hz) or freq_hz <= 0.0:
        raise ValueError(f"freq_hz must be finite and > 0, got {freq_hz!r}")
    fields = list(per_port_fields)
    if not fields:
        raise ValueError("per_port_fields must be non-empty")
    phase_list = list(phases)
    if len(phase_list) != len(fields):
        raise ValueError(
            f"phases length {len(phase_list)} != per_port_fields length {len(fields)}"
        )

    parsed: list[tuple[np.ndarray, np.ndarray]] = []
    shape: tuple[int, ...] | None = None
    for k, pair in enumerate(fields):
        try:
            e_th_raw, e_ph_raw = pair
        except (TypeError, ValueError) as exc:
            raise ValueError(f"per_port_fields[{k}] must be an (e_theta, e_phi) pair") from exc
        e_th = _as_complex_array(e_th_raw, what=f"per_port_fields[{k}].e_theta")
        e_ph = _as_complex_array(e_ph_raw, what=f"per_port_fields[{k}].e_phi")
        if e_th.shape != e_ph.shape:
            raise ValueError(
                f"per_port_fields[{k}]: e_theta shape {e_th.shape} != "
                f"e_phi shape {e_ph.shape}"
            )
        if shape is None:
            shape = e_th.shape
        elif e_th.shape != shape:
            raise ValueError(
                f"per_port_fields[{k}] shape {e_th.shape} != first port shape {shape}"
            )
        parsed.append((e_th, e_ph))

    if base_weights is None:
        weights = [1.0 + 0.0j] * len(parsed)
    else:
        weights = list(base_weights)
        if len(weights) != len(parsed):
            raise ValueError(
                f"base_weights length {len(weights)} != per_port_fields length {len(parsed)}"
            )
    for k, w in enumerate(weights):
        if not (math.isfinite(w.real) and math.isfinite(w.imag)):
            raise ValueError(f"base_weights[{k}] must be finite, got {w!r}")

    v_eff: list[complex] = []
    for k, entry in enumerate(phase_list):
        if isinstance(entry, SourcePhase):
            factor = entry.complex_factor(freq_hz)
        elif isinstance(entry, complex):
            if not (math.isfinite(entry.real) and math.isfinite(entry.imag)):
                raise ValueError(f"phases[{k}] complex weight must be finite, got {entry!r}")
            factor = entry
        else:
            raise ValueError(
                f"phases[{k}] must be a SourcePhase or complex weight, "
                f"got {type(entry).__name__}"
            )
        v_eff.append(complex(weights[k]) * factor)

    e_theta = np.zeros(shape, dtype=np.complex128)
    e_phi = np.zeros(shape, dtype=np.complex128)
    for v_k, (e_th, e_ph) in zip(v_eff, parsed, strict=True):
        e_theta += v_k * e_th
        e_phi += v_k * e_ph

    result = SuperposedField(
        e_theta=e_theta,
        e_phi=e_phi,
        effective_weights=tuple(v_eff),
    )

    if y_port is not None:
        y = np.asarray(y_port, dtype=np.complex128)
        if y.shape != (len(v_eff), len(v_eff)):
            raise ValueError(
                f"y_port shape {y.shape} != ({len(v_eff)}, {len(v_eff)})"
            )
        if not np.isfinite(y.view(np.float64)).all():
            raise ValueError("y_port contains non-finite values")
        v = np.asarray(v_eff, dtype=np.complex128)
        i_port = y @ v
        p_acc = 0.5 * float(np.real(np.vdot(v, i_port)))
        result.p_acc_w = p_acc
        if math.isfinite(p_acc) and p_acc > 0.0:
            gain = gain_dbi(e_theta, e_phi, p_acc)
            result.gain_dbi = gain
            max_idx = int(np.nanargmax(gain))
            result.max_gain_index = max_idx
            result.max_gain_dbi = float(np.asarray(gain).ravel()[max_idx])
            if zenith_deg is not None:
                result.max_zenith_deg = float(np.asarray(zenith_deg, dtype=float).ravel()[max_idx])
            if azimuth_deg is not None:
                result.max_azimuth_deg = float(
                    np.asarray(azimuth_deg, dtype=float).ravel()[max_idx]
                )
        return result

    # No Y_port: relative magnitude peak only (no absolute gain reference).
    power = np.abs(e_theta) ** 2 + np.abs(e_phi) ** 2
    max_idx = int(np.argmax(power))
    result.max_gain_index = max_idx
    if zenith_deg is not None:
        result.max_zenith_deg = float(np.asarray(zenith_deg, dtype=float).ravel()[max_idx])
    if azimuth_deg is not None:
        result.max_azimuth_deg = float(np.asarray(azimuth_deg, dtype=float).ravel()[max_idx])
    return result


# ---------------------------------------------------------------------------
# Basis construction
# ---------------------------------------------------------------------------


def _default_grid(
    doc: AntennaDocument, step_deg: float
) -> tuple[np.ndarray, np.ndarray]:
    """Full-sphere (or upper-hemisphere over ground) meshgrid, ``indexing='ij'``."""
    if not math.isfinite(step_deg) or step_deg <= 0.0:
        raise ValueError(f"step_deg must be finite and > 0, got {step_deg!r}")
    zen_max = 90.0 if doc.ground.mode in ("perfect", "real") else 180.0
    n_zen = int(round(zen_max / step_deg))
    if abs(n_zen * step_deg - zen_max) > 1e-9:
        raise ValueError(f"step_deg {step_deg} must divide {zen_max}° exactly")
    n_az = int(round(360.0 / step_deg))
    if abs(n_az * step_deg - 360.0) > 1e-9:
        raise ValueError(f"step_deg {step_deg} must divide 360° exactly")
    zen = np.arange(n_zen + 1) * step_deg  # 0..zen_max inclusive
    # 0..<360 (periodic) for the full sphere; 0..360 inclusive over ground.
    az = (
        np.arange(n_az) * step_deg
        if zen_max >= 180.0
        else np.arange(n_az + 1) * step_deg
    )
    zz, aa = np.meshgrid(zen, az, indexing="ij")
    return zz.ravel(), aa.ravel()


def _source_labels(doc: AntennaDocument) -> tuple[str, ...]:
    labels: list[str] = []
    for antenna in doc.antennas:
        for src in antenna.sources:
            labels.append(f"S{len(labels) + 1} (W{src.wire})")
    return tuple(labels)


def _base_weights(doc: AntennaDocument) -> tuple[complex, ...]:
    return tuple(
        complex(src.voltage_v * math.cos(math.radians(src.phase_deg)),
                src.voltage_v * math.sin(math.radians(src.phase_deg)))
        for antenna in doc.antennas
        for src in antenna.sources
    )


def build_alignment_basis(
    doc: AntennaDocument,
    freq_hz: float,
    *,
    backend_name: str = "galerkin_pws",
    zenith_deg: np.ndarray | None = None,
    azimuth_deg: np.ndarray | None = None,
    step_deg: float = 5.0,
) -> AlignmentBasis:
    """Solve the short-circuit basis once and cache per-port far fields."""
    if doc.has_surface and not any(a.wires for a in doc.antennas):
        raise ModelGuardError(
            "vector phasing alignment applies to multi-source wire arrays only "
            "(3D surface meshes use parametric scan/steer controls)"
        )
    n_sources = sum(len(a.sources) for a in doc.antennas)
    if n_sources < 2:
        raise ModelGuardError("vector phasing alignment needs at least two wire sources")
    if not math.isfinite(freq_hz) or freq_hz <= 0.0:
        raise ValueError(f"freq_hz must be finite and > 0, got {freq_hz!r}")

    if (zenith_deg is None) != (azimuth_deg is None):
        raise ValueError("zenith_deg and azimuth_deg must be provided together or neither")
    if zenith_deg is None:
        zen, az = _default_grid(doc, step_deg)
    else:
        zen = np.asarray(zenith_deg, dtype=np.float64).ravel()
        az = np.asarray(azimuth_deg, dtype=np.float64).ravel()
        if zen.shape != az.shape or zen.size == 0:
            raise ValueError("zenith_deg and azimuth_deg must be non-empty equal-length arrays")
        if not (np.isfinite(zen).all() and np.isfinite(az).all()):
            raise ValueError("zenith_deg/azimuth_deg must be finite")

    y_port, unit_currents, model, sol = _solve_short_circuit_basis(
        doc, freq_hz, backend_name, need_currents=True
    )
    if unit_currents is None or model is None:
        raise ModelGuardError("short-circuit basis currents unavailable")

    # compute_far_field computes p_acc from model.feeds (the *original*
    # multi-source voltages), which would corrupt the per-port basis fields'
    # gain bookkeeping.  Re-discretize a single-feed clone per port so the
    # model carries exactly one feed (voltage 1 V, phase 0) at that port's
    # segment; the returned e_theta/e_phi are then the pure unit-voltage
    # short-circuit fields, independent of the original excitation.
    from ..discretization.segment import discretize_document
    from ..fields.farfield import compute_far_field

    feed_segments = [f.segment for f in model.feeds]
    if len(feed_segments) != n_sources:
        raise ModelGuardError(
            f"feed/source count mismatch: {len(feed_segments)} feeds vs {n_sources} sources"
        )

    per_port_fields: list[tuple[np.ndarray, np.ndarray]] = []
    for k in range(n_sources):
        clone = copy.deepcopy(doc)
        keep = 0
        for antenna in clone.antennas:
            kept = []
            for src in antenna.sources:
                if keep == k:
                    src.voltage_v = 1.0
                    src.phase_deg = 0.0
                    kept.append(src)
                keep += 1
            antenna.sources = kept
        clone_model = discretize_document(clone, freq_hz)
        ds = compute_far_field(
            clone_model,
            np.asarray(unit_currents[:, k], dtype=np.complex128),
            sol.provenance,
            zin=1.0 + 0.0j,
            feed_segment=feed_segments[k],
            zenith_deg=zen,
            azimuth_deg=az,
        )
        per_port_fields.append(
            (
                np.ascontiguousarray(ds.e_theta, dtype=np.complex128),
                np.ascontiguousarray(ds.e_phi, dtype=np.complex128),
            )
        )

    return AlignmentBasis(
        freq_hz=float(freq_hz),
        n_ports=n_sources,
        base_weights=_base_weights(doc),
        source_labels=_source_labels(doc),
        y_port=np.asarray(y_port, dtype=np.complex128),
        zenith_deg=np.asarray(zen, dtype=np.float64),
        azimuth_deg=np.asarray(az, dtype=np.float64),
        per_port_fields=tuple(per_port_fields),
        backend=backend_name,
        model_hash=f"sha256:{document_model_hash(doc)}",
    )


# ---------------------------------------------------------------------------
# Document application & weight parsing
# ---------------------------------------------------------------------------


def apply_phases_to_document(
    doc: AntennaDocument,
    phases: Sequence[SourcePhase],
    freq_hz: float,
) -> AntennaDocument:
    """Return a deep copy of ``doc`` with sources updated to equivalent excitations."""
    if doc.has_surface and not any(a.wires for a in doc.antennas):
        raise ModelGuardError(
            "vector phasing alignment applies to multi-source wire arrays only "
            "(3D surface meshes use parametric scan/steer controls)"
        )
    sources = [src for antenna in doc.antennas for src in antenna.sources]
    if len(sources) < 2:
        raise ModelGuardError("vector phasing alignment needs at least two wire sources")
    phase_list = list(phases)
    if len(phase_list) != len(sources):
        raise ValueError(
            f"phases length {len(phase_list)} != source count {len(sources)}"
        )
    if not math.isfinite(freq_hz) or freq_hz <= 0.0:
        raise ValueError(f"freq_hz must be finite and > 0, got {freq_hz!r}")

    new_doc = copy.deepcopy(doc)
    idx = 0
    for antenna in new_doc.antennas:
        for src in antenna.sources:
            v_old = complex(
                src.voltage_v * math.cos(math.radians(src.phase_deg)),
                src.voltage_v * math.sin(math.radians(src.phase_deg)),
            )
            v_new = v_old * phase_list[idx].complex_factor(freq_hz)
            idx += 1
            src.voltage_v = abs(v_new)
            src.phase_deg = _wrap_deg(math.degrees(math.atan2(v_new.imag, v_new.real)))
    return new_doc


def phases_from_weights(
    weights: Sequence[complex],
    base_weights: Sequence[complex] | None = None,
) -> list[SourcePhase]:
    """Convert complex weights to :class:`SourcePhase` objects.

    Each weight is expressed relative to its base weight (default ``1+0j``):
    the resulting phase carries the magnitude ratio as ``amplitude_scale``
    and the phase difference as ``phase_deg``.
    """
    weight_list = list(weights)
    if base_weights is not None:
        base_list = list(base_weights)
        if len(base_list) != len(weight_list):
            raise ValueError(
                f"base_weights length {len(base_list)} != weights length {len(weight_list)}"
            )
    else:
        base_list = [1.0 + 0.0j] * len(weight_list)
    phases: list[SourcePhase] = []
    for k, (w, b) in enumerate(zip(weight_list, base_list, strict=True)):
        if not (math.isfinite(w.real) and math.isfinite(w.imag)):
            raise ValueError(f"weights[{k}] must be finite, got {w!r}")
        if not (math.isfinite(b.real) and math.isfinite(b.imag)):
            raise ValueError(f"base_weights[{k}] must be finite, got {b!r}")
        if b == 0:
            raise ValueError(f"base_weights[{k}] must be non-zero")
        ratio = w / b
        phases.append(
            SourcePhase(
                amplitude_scale=abs(ratio),
                phase_deg=_wrap_deg(math.degrees(math.atan2(ratio.imag, ratio.real))),
            )
        )
    return phases
