"""Multi-port S-parameters, isolation, active SWR and MIMO ECC (AFB-05, M10 part 1).

Pure headless module — no PySide6/PyQt/pyvista/matplotlib imports.

FROZEN PORT-MATRIX CONVENTION (AFB-05 §2, audit fix — short-circuit admittance):

Removing a delta-gap voltage source while leaving the wire continuous enforces
``V_k = 0`` (SHORT CIRCUIT), NOT an open circuit (``I_k = 0``). Therefore:

1. Drive port ``j`` with unit voltage ``V_j = 1 V`` while all other ports
   ``k != j`` have ``V_k = 0 V`` (unbroken continuous wire — the exact
   multi-RHS linear solve ``Z_dof @ I_dof = RHS`` with unit columns).
2. Read the complex short-circuit port currents at every feed segment:

       Y_port[k, j] = I_k^(j) / V_j

3. Compute the exact open-circuit impedance matrix and S-matrix:

       Z_port = inv(Y_port)                                # exact open-circuit Z
       S      = (I − Z0·Y_port) · (I + Z0·Y_port)^−1       # ≡ (Z_port − Z0·I)(Z_port + Z0·I)^−1

   Refuse via ``ModelGuardError`` if ``Y_port`` or ``I + Z0·Y_port`` is
   singular (reporting the condition number).

Embedded element patterns for IEEE MIMO ECC (frozen convention): the
``Z0``-terminated (``setup.zref_ohm``, typically 50 Ω) embedded patterns are
obtained by linear superposition of the short-circuit basis fields —

       F^(Z0) = F^(sc) @ inv(I + Z0·Y_port)

— zero extra solves; ``provenance["ecc_termination"] = "zref_terminated"``.

3D solid metallic surfaces (``doc.has_surface``) with two or more integral RWG
feed ports (dual-feed CP patches, phased patch arrays, Vivaldi TSAs, CubeSat
turnstiles, LEO hexagonal AESAs) are supported natively via real port-basis
multi-RHS solves ``Y_port = B^T Z^-1 B`` across ``rwg_surface``, ``gpu_metal``,
and ``gpu_dense``; single-port 3D surfaces are refused honestly with
``ModelGuardError``.
"""
from __future__ import annotations

import copy
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .. import __version__
from ..constants import ETA0
from ..core.parallel import parallel_map
from ..discretization.segment import DiscretizedModel, discretize_document
from ..fields.farfield import _directions, _spherical_bases_angles, pattern_vector
from ..formulation.rwg import (
    extract_surface_ports,
    rwg_far_field_batch,
    rwg_triangle_currents_batch,
)
from ..formulation.rwg_meshes import build_surface_mesh_from_spec
from ..io.exports import _num
from ..model.document import AntennaDocument
from ..model.errors import ModelGuardError
from ..model.hashing import document_model_hash
from ..solver import get_backend
from ..solver.protocol import Solution, SolveProblem, SolverOptions
from .derived import swr_from_zin

__all__ = [
    "SParamsResult",
    "MimoReport",
    "count_document_ports",
    "format_touchstone_snp",
    "write_touchstone_snp",
    "check_reciprocity",
    "check_passivity",
    "parse_weights_string",
    "compute_s_params",
    "sweep_s_params",
    "compute_mimo_metrics",
    "compute_mimo_from_doc",
]

#: condition-number ceiling for the port-matrix inversions (AFB-05 §2)
_COND_LIMIT = 1e12

#: supported Touchstone frequency units -> scale factor
_FREQ_UNIT_SCALE = {"Hz": 1.0, "kHz": 1e3, "MHz": 1e6, "GHz": 1e9}

#: supported Touchstone data formats
_DATA_FORMATS = ("RI", "MA", "DB")


# ---------------------------------------------------------------------------
# JSON-safe helpers
# ---------------------------------------------------------------------------

def _json_complex(z: complex) -> dict[str, float | None]:
    zr, zi = float(np.real(z)), float(np.imag(z))
    return {
        "re": None if not math.isfinite(zr) else zr,
        "im": None if not math.isfinite(zi) else zi,
    }


def _json_float(v: float) -> float | None:
    v = float(v)
    return None if not math.isfinite(v) else v


def _json_matrix(m: np.ndarray) -> list[list[dict[str, float | None]]]:
    return [[_json_complex(v) for v in row] for row in np.asarray(m)]


# ---------------------------------------------------------------------------
# SParamsResult
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SParamsResult:
    """N-port S-matrix result referenced to ``zref_ohm`` (frozen, AFB-05 §3)."""

    freq_hz: float
    zref_ohm: float
    z_port: np.ndarray
    y_port: np.ndarray
    s_params: np.ndarray
    active_z: list[complex]
    active_swr: list[float]
    weights: tuple[complex, ...]
    provenance: dict[str, Any] = field(default_factory=dict)

    @property
    def n_ports(self) -> int:
        return int(np.asarray(self.s_params).shape[0])

    def s_db(self) -> np.ndarray:
        """``20·log10(|S|)`` [dB]; exact zeros map to ``-inf`` (never clamped)."""
        mag = np.abs(np.asarray(self.s_params, dtype=np.complex128))
        with np.errstate(divide="ignore"):
            return 20.0 * np.log10(mag)

    def isolation_db(self, i: int, j: int) -> float:
        """Isolation ``-|S_ij|`` [dB] between distinct ports ``i != j``."""
        n = self.n_ports
        if not (0 <= i < n) or not (0 <= j < n):
            raise ValueError(f"port indices out of range: i={i}, j={j}, N={n}")
        if i == j:
            raise ValueError(f"isolation requires distinct ports, got i == j == {i}")
        return -float(self.s_db()[i, j])

    def active_for_weights(
        self, weights: Sequence[complex]
    ) -> tuple[list[complex], list[float], float]:
        """Active impedances, SWRs and TARC for excitation weights ``a``.

        ``b = S @ a``; ``TARC = ||b|| / ||a||``. For an undriven port ``i``
        (``a[i] == 0``) the active impedance is the port's own short-circuit
        value ``-Z0`` when a reflected wave exists (``b[i] != 0``), else
        ``+inf`` (no wave at all); SWR is ``inf`` there. Otherwise
        ``Z_act = Z0 (a_i + b_i) / (a_i − b_i)`` with a degenerate-denominator
        guard mapping to ``+inf``.
        """
        n = self.n_ports
        a = np.asarray(weights, dtype=np.complex128)
        if a.shape != (n,):
            raise ValueError(f"weights must have length N={n}, got {a.shape[0]}")
        if not np.isfinite(a.view(np.float64)).all():
            raise ValueError("weights must be finite")
        norm_a = float(np.linalg.norm(a))
        if norm_a <= 0.0:
            raise ValueError("weights must have non-zero L2 norm")
        s = np.asarray(self.s_params, dtype=np.complex128)
        b = s @ a
        tarc = float(np.linalg.norm(b) / norm_a)
        z0 = float(self.zref_ohm)
        active_z: list[complex] = []
        active_swr: list[float] = []
        for i in range(n):
            ai = complex(a[i])
            bi = complex(b[i])
            if abs(ai) == 0.0:
                z_act = complex(-z0, 0.0) if abs(bi) > 0 else complex(math.inf, 0.0)
                swr_act = math.inf
            else:
                denom = ai - bi
                if abs(denom) <= 1e-15 * max(abs(ai) + abs(bi), 1.0):
                    z_act = complex(math.inf, 0.0)
                    swr_act = math.inf
                else:
                    z_act = complex(z0 * (ai + bi) / denom)
                    swr_act = swr_from_zin(z_act, z0)
            active_z.append(z_act)
            active_swr.append(swr_act)
        return active_z, active_swr, tarc

    def to_touchstone(self, *, freq_unit: str = "MHz", data_format: str = "RI") -> str:
        """Touchstone ``.sNp`` text for this single result."""
        return format_touchstone_snp(
            [self], freq_unit=freq_unit, data_format=data_format
        )

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe dict (complex -> ``{"re", "im"}``, non-finite -> ``None``)."""
        return {
            "freq_hz": _json_float(self.freq_hz),
            "zref_ohm": _json_float(self.zref_ohm),
            "n_ports": self.n_ports,
            "z_port": _json_matrix(self.z_port),
            "y_port": _json_matrix(self.y_port),
            "s_params": _json_matrix(self.s_params),
            "s_db": [[_json_float(v) for v in row] for row in self.s_db()],
            "active_z": [_json_complex(z) for z in self.active_z],
            "active_swr": [_json_float(s) for s in self.active_swr],
            "weights": [_json_complex(w) for w in self.weights],
            "provenance": dict(self.provenance),
        }


# ---------------------------------------------------------------------------
# MimoReport
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MimoReport:
    """MIMO metrics: ECC matrix, diversity gain, TARC, per-port peak gains."""

    ecc: np.ndarray
    diversity_gain_db: np.ndarray
    tarc: float
    per_port_gains_dbi: tuple[float, ...]
    provenance: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ecc": [[_json_float(v) for v in row] for row in np.asarray(self.ecc)],
            "diversity_gain_db": [
                [_json_float(v) for v in row]
                for row in np.asarray(self.diversity_gain_db)
            ],
            "tarc": _json_float(self.tarc),
            "per_port_gains_dbi": [_json_float(g) for g in self.per_port_gains_dbi],
            "provenance": dict(self.provenance),
        }


# ---------------------------------------------------------------------------
# Touchstone helpers
# ---------------------------------------------------------------------------

def format_touchstone_snp(
    results: Sequence[SParamsResult],
    *,
    freq_unit: str = "MHz",
    data_format: str = "RI",
) -> str:
    """Touchstone ``.sNp`` text (column-major per frequency, ``io/exports`` style).

    Refuses empty input, ``N < 1``-port results (N must be >= 2) and results
    with mismatched port count or reference impedance.
    """
    if not results:
        raise ValueError("touchstone export needs at least one result")
    unit_map = {k.lower(): k for k in _FREQ_UNIT_SCALE}
    canon_unit = unit_map.get(str(freq_unit).strip().lower())
    if canon_unit is None:
        raise ValueError(
            f"freq_unit {freq_unit!r} unsupported; expected one of "
            f"{sorted(_FREQ_UNIT_SCALE)}"
        )
    canon_fmt = str(data_format).strip().upper()
    if canon_fmt not in _DATA_FORMATS:
        raise ValueError(
            f"data_format {data_format!r} unsupported; expected one of {list(_DATA_FORMATS)}"
        )
    n_ports = results[0].n_ports
    if n_ports < 2:
        raise ValueError(
            f"N=1 export is refused (use 'export touchstone'); got N={n_ports}"
        )
    zref = float(results[0].zref_ohm)
    for r in results:
        if r.n_ports != n_ports:
            raise ValueError(
                f"mismatched port count: {r.n_ports} vs {n_ports} — refusing"
            )
        if float(r.zref_ohm) != zref:
            raise ValueError(
                f"mismatched zref_ohm: {r.zref_ohm} vs {zref} — refusing"
            )

    scale = _FREQ_UNIT_SCALE[canon_unit]
    lines: list[str] = [
        f"! EMFieldBench multi-port Touchstone export (AFB-05, {n_ports}-port, {len(results)} pts)"
    ]
    prov0 = results[0].provenance
    for key in sorted(prov0):
        if key == "freq_hz":
            continue
        lines.append(f"! {key}={prov0[key]}")
    lines.append(f"# {canon_unit} S {canon_fmt} R {zref:g}")
    for r in results:
        s = np.asarray(r.s_params, dtype=np.complex128)
        row = [_num(float(r.freq_hz) / scale)]
        # column-major: for j in range(N): for i in range(N): emit S[i, j]
        for j in range(n_ports):
            for i in range(n_ports):
                v = s[i, j]
                if canon_fmt == "RI":
                    row.append(_num(float(np.real(v))))
                    row.append(_num(float(np.imag(v))))
                elif canon_fmt == "MA":
                    row.append(_num(float(np.abs(v))))
                    row.append(_num(float(np.angle(v, deg=True))))
                else:  # DB
                    mag = float(np.abs(v))
                    row.append(_num(20.0 * math.log10(mag) if mag > 0.0 else -math.inf))
                    row.append(_num(float(np.angle(v, deg=True))))
        lines.append(" ".join(row))
    return "\n".join(lines) + "\n"


def write_touchstone_snp(
    results: Sequence[SParamsResult],
    path: str | Path,
    *,
    freq_unit: str = "MHz",
    data_format: str = "RI",
    force: bool = False,
) -> Path:
    """Write ``format_touchstone_snp`` output; refuses existing files without ``force``."""
    p = Path(path)
    if p.exists() and not force:
        raise FileExistsError(f"refusing to overwrite existing file: {p}")
    text = format_touchstone_snp(
        results, freq_unit=freq_unit, data_format=data_format
    )
    p.write_text(text, encoding="utf-8")
    return p


# ---------------------------------------------------------------------------
# Verification & parsing helpers
# ---------------------------------------------------------------------------

def check_reciprocity(
    s_params: np.ndarray, *, tol: float = 1e-6
) -> tuple[bool, float]:
    """``(|S_ij − S_ji| < tol)`` for all pairs; returns ``(ok, max_deviation)``."""
    s = np.asarray(s_params, dtype=np.complex128)
    if s.ndim != 2 or s.shape[0] != s.shape[1]:
        raise ValueError(f"s_params must be square, got shape {s.shape}")
    dev = float(np.max(np.abs(s - s.T))) if s.size else 0.0
    return bool(dev < tol), dev


def check_passivity(
    s_params: np.ndarray, *, tol: float = 1e-9
) -> tuple[bool, float, float]:
    """Radiating passivity: ``I − SᴴS`` Hermitian positive-definite.

    Returns ``(ok, min_eigenvalue, max_singular_value)`` — ``||S||_2 < 1``
    within ``tol`` iff the min eigenvalue of ``I − SᴴS`` exceeds ``tol``.
    """
    s = np.asarray(s_params, dtype=np.complex128)
    if s.ndim != 2 or s.shape[0] != s.shape[1]:
        raise ValueError(f"s_params must be square, got shape {s.shape}")
    h = np.eye(s.shape[0], dtype=np.complex128) - s.conj().T @ s
    eigvals = np.linalg.eigvalsh(0.5 * (h + h.conj().T))
    min_eig = float(eigvals[0])
    max_sv = float(np.linalg.norm(s, 2))
    return bool(min_eig > tol), min_eig, max_sv


def parse_weights_string(spec: str, n_ports: int) -> list[complex]:
    """Parse ``"1,0.5j"`` (Python complex) or ``"1@0,1@90"`` (mag@deg) weights.

    Refuses wrong count, non-finite values and zero L2 norm with ``ValueError``.
    """
    parts = [p.strip() for p in spec.split(",")]
    if len(parts) != n_ports:
        raise ValueError(
            f"weights string has {len(parts)} entries, expected N={n_ports}"
        )
    weights: list[complex] = []
    for part in parts:
        if "@" in part:
            mag_s, deg_s = part.split("@", 1)
            try:
                mag = float(mag_s)
                deg = float(deg_s)
            except ValueError as exc:
                raise ValueError(f"bad weight entry {part!r}: {exc}") from exc
            weights.append(complex(mag * math.cos(math.radians(deg)),
                                   mag * math.sin(math.radians(deg))))
        else:
            try:
                weights.append(complex(part))
            except ValueError as exc:
                raise ValueError(f"bad weight entry {part!r}: {exc}") from exc
    if not all(math.isfinite(w.real) and math.isfinite(w.imag) for w in weights):
        raise ValueError("weights must be finite")
    if float(np.linalg.norm(np.asarray(weights))) <= 0.0:
        raise ValueError("weights must have non-zero L2 norm")
    return weights


# ---------------------------------------------------------------------------
# Core solvers
# ---------------------------------------------------------------------------

def _total_sources(doc: AntennaDocument) -> int:
    return sum(len(a.sources) for a in doc.antennas)


def _is_native_surface_doc(doc: AntennaDocument) -> bool:
    return bool(doc.has_surface and not any(a.wires for a in doc.antennas))


def count_document_ports(doc: AntennaDocument) -> int:
    """Return the number of driven ports (wire sources or integral 3D RWG ports)."""
    if _is_native_surface_doc(doc):
        spec = doc.primary_surface
        if spec is None:
            return 0
        verts, tris, edges, feeds, meta = build_surface_mesh_from_spec(
            spec, doc.meta.freq_hz
        )
        return len(extract_surface_ports(verts, tris, edges, feeds, meta=meta))
    return _total_sources(doc)


def _resolve_surface_backend(backend_name: str) -> str:
    if backend_name in ("rwg_surface", "gpu_metal", "gpu_dense", "hmat"):
        return backend_name
    if backend_name in ("galerkin_pws", "auto", ""):
        return "rwg_surface"
    raise ModelGuardError(
        f"backend {backend_name!r} does not support native 3D RWG surfaces — "
        "use 'rwg_surface', 'hmat', 'gpu_metal', or 'gpu_dense'"
    )


def _solve_short_circuit_basis(
    doc: AntennaDocument,
    freq_hz: float,
    backend_name: str,
    *,
    need_currents: bool = False,
    prebuilt_surface_mesh: Any = None,
) -> tuple[np.ndarray, np.ndarray | None, DiscretizedModel | None, Solution]:
    """Short-circuit port admittance basis (frozen AFB-05 §2 convention).

    Supports both multi-source wire models and multi-port solid 3D RWG
    surfaces. Returns ``(y_port, unit_currents, model_or_none, sol)``.
    """
    if _is_native_surface_doc(doc):
        if prebuilt_surface_mesh is not None:
            verts, tris, edges, feeds, meta = prebuilt_surface_mesh
        else:
            spec = doc.primary_surface
            if spec is None:
                raise ModelGuardError("multi-port surface solve requires a SurfaceSpec")
            verts, tris, edges, feeds, meta = build_surface_mesh_from_spec(
                spec, doc.meta.freq_hz
            )
            prebuilt_surface_mesh = (verts, tris, edges, feeds, meta)
        n_ports = len(extract_surface_ports(verts, tris, edges, feeds, meta=meta))
        if n_ports < 2:
            raise ModelGuardError(
                "multi-port analysis needs at least two ports "
                f"(3D surface has {n_ports} integral port)"
            )
        eff_backend = _resolve_surface_backend(backend_name)
        backend = get_backend(eff_backend)
        sol = backend.solve(
            SolveProblem(doc, freq_hz),
            SolverOptions(
                backend=eff_backend,
                extra={
                    "multiport_basis": True,
                    "prebuilt_surface_mesh": prebuilt_surface_mesh,
                },
            ),
        )
        y_port_raw = sol.diagnostics.get("y_port")
        if y_port_raw is None:
            raise ModelGuardError(
                f"backend {eff_backend!r} did not return a 3D surface Y_port matrix"
            )
        y_port = np.asarray(y_port_raw, dtype=np.complex128)
        unit_currents = sol.diagnostics.get("unit_currents_per_source")
        if y_port.shape != (n_ports, n_ports):
            raise ModelGuardError(
                f"3D surface Y_port shape {y_port.shape} != ({n_ports}, {n_ports})"
            )
        return y_port, unit_currents, None, sol

    n_sources = _total_sources(doc)
    if n_sources < 2:
        raise ModelGuardError("multi-port analysis needs at least two sources")

    model = discretize_document(doc, freq_hz)
    backend = get_backend(backend_name)
    sol = backend.solve(
        SolveProblem(doc, freq_hz), SolverOptions(backend=backend_name)
    )

    y_port_raw = sol.diagnostics.get("y_port")
    unit_currents = sol.diagnostics.get("unit_currents_per_source")
    y_port: np.ndarray | None = None
    if y_port_raw is not None:
        arr = np.asarray(y_port_raw, dtype=np.complex128)
        if arr.shape == (n_sources, n_sources):
            y_port = arr

    if y_port is None or (need_currents and unit_currents is None):
        # N single-source clones: unit drive at port j, passive ports shorted
        # (unbroken wire), wires/loads untouched.
        y_port = np.zeros((n_sources, n_sources), dtype=np.complex128)
        unit_currents = np.zeros((model.n_segments, n_sources), dtype=np.complex128)
        feed_segments = [f.segment for f in model.feeds]
        if len(feed_segments) != n_sources:
            raise ModelGuardError(
                f"feed/source count mismatch: {len(feed_segments)} feeds vs "
                f"{n_sources} sources"
            )
        for j in range(n_sources):
            clone = copy.deepcopy(doc)
            keep = 0
            for antenna in clone.antennas:
                kept_sources = []
                for src in antenna.sources:
                    if keep == j:
                        src.voltage_v = 1.0
                        src.phase_deg = 0.0
                        kept_sources.append(src)
                    keep += 1
                antenna.sources = kept_sources
            clone_backend = get_backend(backend_name)
            clone_sol = clone_backend.solve(
                SolveProblem(clone, freq_hz),
                SolverOptions(backend=backend_name),
            )
            currents_j = np.asarray(clone_sol.currents, dtype=np.complex128)
            for k in range(n_sources):
                y_port[k, j] = currents_j[feed_segments[k]]
            unit_currents[:, j] = currents_j

    return y_port, unit_currents, model, sol


def _build_s_result(
    doc: AntennaDocument,
    freq_hz: float,
    backend_name: str,
    y_port: np.ndarray,
    weights: Sequence[complex] | None,
    *,
    sol: Solution | None = None,
) -> SParamsResult:
    """Shared S-matrix construction (conditioning guards + active metrics)."""
    n = y_port.shape[0]
    z0 = float(doc.setup.zref_ohm)
    if not (math.isfinite(z0) and z0 > 0.0):
        raise ModelGuardError(f"setup.zref_ohm must be finite and > 0, got {z0!r}")

    cond_y = float(np.linalg.cond(y_port))
    if not math.isfinite(cond_y) or cond_y > _COND_LIMIT:
        raise ModelGuardError(
            f"Y_port is singular or ill-conditioned (cond = {cond_y:.3e} > "
            f"{_COND_LIMIT:.1e}) — refusing"
        )
    eye = np.eye(n, dtype=np.complex128)
    ipz = eye + z0 * y_port
    cond_ipz = float(np.linalg.cond(ipz))
    if not math.isfinite(cond_ipz) or cond_ipz > _COND_LIMIT:
        raise ModelGuardError(
            f"I + Z0*Y_port is singular or ill-conditioned (cond = {cond_ipz:.3e} "
            f"> {_COND_LIMIT:.1e}) — refusing"
        )

    z_port = np.linalg.inv(y_port)
    s_params = (eye - z0 * y_port) @ np.linalg.inv(ipz)

    if weights is None:
        w = np.zeros(n, dtype=np.complex128)
        w[0] = 1.0 + 0.0j
    else:
        w = np.asarray(weights, dtype=np.complex128)
    active_z, active_swr, _tarc = SParamsResult(
        freq_hz=float(freq_hz),
        zref_ohm=z0,
        z_port=z_port,
        y_port=y_port,
        s_params=s_params,
        active_z=[],
        active_swr=[],
        weights=(),
        provenance={},
    ).active_for_weights(w)

    provenance: dict[str, Any] = {
        "backend": backend_name,
        "formulation": "AFB-05 short-circuit Y_port",
        "port_convention": "short_circuit_admittance",
        "model_hash": f"sha256:{document_model_hash(doc)}",
        "emfieldbench_version": __version__,
        "freq_hz": float(freq_hz),
        "zref_ohm": z0,
    }
    if sol is not None and sol.provenance is not None:
        provenance["solver"] = sol.provenance.solver
        provenance["precision"] = sol.provenance.precision
        provenance["formulation"] = sol.provenance.formulation or provenance["formulation"]
    return SParamsResult(
        freq_hz=float(freq_hz),
        zref_ohm=z0,
        z_port=z_port,
        y_port=y_port,
        s_params=s_params,
        active_z=active_z,
        active_swr=active_swr,
        weights=tuple(complex(v) for v in w),
        provenance=provenance,
    )


def compute_s_params(
    doc: AntennaDocument,
    freq_hz: float,
    *,
    backend_name: str = "galerkin_pws",
    weights: Sequence[complex] | None = None,
    _prebuilt_surface_mesh: Any = None,
) -> SParamsResult:
    """Full N-port S-matrix at one frequency (frozen AFB-05 §2 convention)."""
    y_port, _unit, _model, sol = _solve_short_circuit_basis(
        doc,
        freq_hz,
        backend_name,
        prebuilt_surface_mesh=_prebuilt_surface_mesh,
    )
    eff_backend = (
        sol.provenance.backend
        if (sol is not None and sol.provenance is not None)
        else (
            _resolve_surface_backend(backend_name)
            if _is_native_surface_doc(doc)
            else backend_name
        )
    )
    return _build_s_result(doc, freq_hz, eff_backend, y_port, weights, sol=sol)


def sweep_s_params(
    doc: AntennaDocument,
    freqs_hz: Sequence[float],
    *,
    backend_name: str = "galerkin_pws",
    weights: Sequence[complex] | None = None,
) -> list[SParamsResult]:
    """S-matrix sweep over ``freqs_hz`` (parallelized across CPU cores)."""
    freq_list = [float(f) for f in freqs_hz]
    prebuilt_mesh = None
    if _is_native_surface_doc(doc) and doc.primary_surface is not None:
        prebuilt_mesh = build_surface_mesh_from_spec(
            doc.primary_surface, doc.meta.freq_hz
        )
    use_outer_seq = (
        backend_name in ("gpu_dense", "gpu_metal", "rwg_surface", "hmat")
        or doc.has_surface
    )
    return parallel_map(
        freq_list,
        lambda _idx, f: compute_s_params(
            doc,
            f,
            backend_name=backend_name,
            weights=weights,
            _prebuilt_surface_mesh=prebuilt_mesh,
        ),
        min_items=2,
        max_workers_cap=1 if use_outer_seq else None,
    )


# ---------------------------------------------------------------------------
# MIMO metrics
# ---------------------------------------------------------------------------

def _solid_angle_weights(
    theta_deg: np.ndarray, phi_deg: np.ndarray, *, field_shape: tuple[int, ...] | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Trapezoidal solid-angle weights ``dΩ = sinθ · w_θ · w_φ`` [sr] per sample.

    Accepts:
    - 1D axes ``(n_th,)``, ``(n_ph,)`` when ``field_shape`` is ``(n_th, n_ph)``
      or ``(n_th * n_ph,)``;
    - 2D meshgrids ``(n_th, n_ph)``;
    - Flat parallel regular-grid arrays ``(n_th * n_ph,)`` with ``theta_deg``
      and ``phi_deg`` ordered as ``meshgrid(th_axis, ph_axis, indexing='ij').ravel()``.
    """
    theta = np.asarray(theta_deg, dtype=float)
    phi = np.asarray(phi_deg, dtype=float)

    if theta.ndim == 2 and phi.ndim == 2:
        if theta.shape != phi.shape:
            raise ValueError("theta/phi 2D meshgrids must have identical shapes")
        th_axis = theta[:, 0]
        ph_axis = phi[0, :]
        if not (
            np.allclose(theta, th_axis[:, None], atol=1e-9)
            and np.allclose(phi, ph_axis[None, :], atol=1e-9)
        ):
            raise ValueError("theta/phi meshgrid is not a regular indexing='ij' grid")
    elif theta.ndim == 1 and phi.ndim == 1:
        is_axes = (
            field_shape is not None
            and (
                (len(field_shape) == 2 and field_shape == (theta.size, phi.size))
                or (
                    len(field_shape) == 1
                    and field_shape[0] == theta.size * phi.size
                    and theta.size != field_shape[0]
                )
            )
        )
        if is_axes:
            th_axis, ph_axis = theta, phi
        elif theta.size == phi.size:
            th_axis = np.unique(np.round(theta, 12))
            ph_axis = np.unique(np.round(phi, 12))
            if th_axis.size * ph_axis.size != theta.size:
                raise ValueError(
                    "parallel theta_deg/phi_deg arrays do not form a full regular grid"
                )
            th_grid = theta.reshape(th_axis.size, ph_axis.size)
            ph_grid = phi.reshape(th_axis.size, ph_axis.size)
            if not (
                np.allclose(th_grid, th_axis[:, None], atol=1e-7)
                and np.allclose(ph_grid, ph_axis[None, :], atol=1e-7)
            ):
                raise ValueError(
                    "parallel theta_deg/phi_deg must be ordered as (theta, phi) C-order grid"
                )
        else:
            th_axis, ph_axis = theta, phi
    else:
        raise ValueError("theta_deg/phi_deg must be 1D axes, parallel 1D arrays, or 2D meshgrids")

    def _axis_weights_rad(axis_deg: np.ndarray, *, periodic_360: bool) -> np.ndarray:
        axis_rad = np.radians(np.asarray(axis_deg, dtype=float))
        if axis_rad.size == 1:
            return np.ones(1, dtype=float)
        diffs = np.diff(axis_rad)
        if not np.allclose(diffs, diffs[0], rtol=1e-6, atol=1e-12):
            raise ValueError("grid axes must be uniformly spaced")
        step = float(diffs[0])
        if step <= 0.0:
            raise ValueError("grid axes must be strictly increasing")
        w = np.full(axis_rad.size, step, dtype=float)
        if not periodic_360:
            w[0] *= 0.5
            w[-1] *= 0.5
        return w

    if ph_axis.size > 1:
        ph_step = float(ph_axis[1] - ph_axis[0])
        ph_span = float(ph_axis[-1] - ph_axis[0])
        periodic_phi = abs(ph_span + ph_step - 360.0) < 1e-6
    else:
        periodic_phi = False
    w_theta = _axis_weights_rad(th_axis, periodic_360=False)
    w_phi = _axis_weights_rad(ph_axis, periodic_360=periodic_phi)
    return th_axis, ph_axis, w_theta, w_phi


def compute_mimo_metrics(
    per_port_fields: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    theta_deg: np.ndarray,
    phi_deg: np.ndarray,
    s_params: np.ndarray | None = None,
    weights: Sequence[complex] | None = None,
    per_port_gains_dbi: Sequence[float] | None = None,
    provenance: dict[str, Any] | None = None,
) -> MimoReport:
    """ECC, diversity gain and TARC from Z0-terminated embedded patterns.

    ``per_port_fields``: N tuples ``(f_theta, f_phi)`` with N >= 2. Fields
    may be 2D ``(n_th, n_ph)`` or flat ``(n_th*n_ph,)`` on a regular grid.

    Hermitian inner product ``G[i,j] = Σ dΩ (F_iθ F_jθ* + F_iφ F_jφ*)`` with
    ``dΩ = sinθ · w_θ · w_φ``; ``ECC_ij = |G_ij|² / (G_ii G_jj)`` clamped to
    ``[0, 1]`` (diag = 1); ``DG_ij = 10·sqrt(1 − ECC_ij)`` [dB];
    ``TARC = ||S a|| / ||a||`` when ``s_params`` is given, else ``nan``.
    """
    n = len(per_port_fields)
    if n < 2:
        raise ModelGuardError(f"MIMO metrics need at least two ports, got N={n}")

    first_ft = np.asarray(per_port_fields[0][0], dtype=np.complex128)
    th_axis, _ph_axis, w_theta, w_phi = _solid_angle_weights(
        theta_deg, phi_deg, field_shape=first_ft.shape
    )
    n_th, n_ph = w_theta.size, w_phi.size

    f_th: list[np.ndarray] = []
    f_ph: list[np.ndarray] = []
    for j, (ft, fp) in enumerate(per_port_fields):
        ft = np.asarray(ft, dtype=np.complex128)
        fp = np.asarray(fp, dtype=np.complex128)
        if ft.shape != fp.shape:
            raise ValueError(f"port {j}: f_theta/f_phi shape mismatch")
        if ft.ndim == 1:
            if ft.size != n_th * n_ph:
                raise ValueError(
                    f"port {j}: flat field length {ft.size} != n_th*n_ph "
                    f"{n_th * n_ph}"
                )
            ft = ft.reshape(n_th, n_ph)
            fp = fp.reshape(n_th, n_ph)
        elif ft.ndim == 2:
            if ft.shape != (n_th, n_ph):
                raise ValueError(
                    f"port {j}: field shape {ft.shape} != grid {(n_th, n_ph)}"
                )
        else:
            raise ValueError(f"port {j}: fields must be 1D flat or 2D grid")
        if not np.isfinite(ft.view(np.float64)).all() or not np.isfinite(
            fp.view(np.float64)
        ).all():
            raise ValueError(f"port {j}: fields contain non-finite values")
        f_th.append(ft)
        f_ph.append(fp)

    # dΩ grid [sr]: (n_th, n_ph)
    sin_th = np.sin(np.radians(th_axis))
    d_omega = (sin_th * w_theta)[:, None] * w_phi[None, :]

    g = np.zeros((n, n), dtype=np.complex128)
    for i in range(n):
        for j in range(i, n):
            val = complex(
                np.sum(
                    d_omega
                    * (f_th[i] * np.conj(f_th[j]) + f_ph[i] * np.conj(f_ph[j]))
                )
            )
            g[i, j] = val
            g[j, i] = np.conj(val)

    diag = np.array([g[i, i].real for i in range(n)])
    if np.any(diag <= 0.0):
        raise ValueError("port with zero radiated pattern norm — ECC undefined")
    ecc = np.abs(g) ** 2 / np.outer(diag, diag)
    ecc = np.clip(ecc.real, 0.0, 1.0)
    np.fill_diagonal(ecc, 1.0)
    dg = 10.0 * np.sqrt(np.clip(1.0 - ecc, 0.0, 1.0))

    if s_params is not None:
        s = np.asarray(s_params, dtype=np.complex128)
        if s.shape != (n, n):
            raise ValueError(f"s_params shape {s.shape} != ({n}, {n})")
        if weights is None:
            a = np.zeros(n, dtype=np.complex128)
            a[0] = 1.0 + 0.0j
        else:
            a = np.asarray(weights, dtype=np.complex128)
            if a.shape != (n,):
                raise ValueError(f"weights must have length N={n}")
            if not np.isfinite(a.view(np.float64)).all():
                raise ValueError("weights must be finite")
            if float(np.linalg.norm(a)) <= 0.0:
                raise ValueError("weights must have non-zero L2 norm")
        tarc = float(np.linalg.norm(s @ a) / np.linalg.norm(a))
    else:
        tarc = float("nan")

    gains = (
        tuple(float(v) for v in per_port_gains_dbi)
        if per_port_gains_dbi is not None
        else tuple(float("-inf") for _ in range(n))
    )
    prov = dict(provenance) if provenance is not None else {}
    prov.setdefault("ecc_termination", "zref_terminated")
    return MimoReport(
        ecc=ecc,
        diversity_gain_db=dg,
        tarc=tarc,
        per_port_gains_dbi=gains,
        provenance=prov,
    )


def compute_mimo_from_doc(
    doc: AntennaDocument,
    freq_hz: float,
    *,
    backend_name: str = "galerkin_pws",
    weights: Sequence[complex] | None = None,
    zenith_step_deg: float = 5.0,
    azimuth_step_deg: float = 5.0,
) -> tuple[SParamsResult, MimoReport]:
    """S-parameters + MIMO metrics from one document at one frequency.

    Z0-terminated embedded patterns via the frozen superposition
    ``F^(Z0) = F^(sc) @ inv(I + Z0·Y_port)`` (zero extra solves); per-port
    peak gain referenced to accepted power
    ``P_acc_j = ½ Re(V_z0[j,j] · conj(I_port_z0[j,j]))``.
    """
    y_port, unit_currents, model, sol = _solve_short_circuit_basis(
        doc, freq_hz, backend_name, need_currents=True
    )
    eff_backend = (
        sol.provenance.backend
        if (sol is not None and sol.provenance is not None)
        else (
            _resolve_surface_backend(backend_name)
            if _is_native_surface_doc(doc)
            else backend_name
        )
    )
    s_res = _build_s_result(doc, freq_hz, eff_backend, y_port, weights, sol=sol)
    n = y_port.shape[0]
    z0 = float(doc.setup.zref_ohm)
    if unit_currents is None:
        raise ModelGuardError("short-circuit basis currents unavailable")

    # Z0-terminated port voltages/currents by superposition of the sc basis
    ipz = np.eye(n, dtype=np.complex128) + z0 * y_port
    v_z0 = np.linalg.inv(ipz)
    i_seg_z0 = unit_currents @ v_z0          # (n_segments or n_edges, N)
    i_port_z0 = y_port @ v_z0               # (N, N)

    # regular sampling grid (frozen far-field recipe)
    upper = doc.ground.mode in ("perfect", "real")
    zen_max = 90.0 if upper else 180.0
    n_zen = int(round(zen_max / zenith_step_deg))
    if abs(n_zen * zenith_step_deg - zen_max) > 1e-9:
        raise ModelGuardError(
            f"zenith_step_deg {zenith_step_deg} must divide {zen_max}° exactly"
        )
    n_az = int(round(360.0 / azimuth_step_deg))
    if abs(n_az * azimuth_step_deg - 360.0) > 1e-9:
        raise ModelGuardError(
            f"azimuth_step_deg {azimuth_step_deg} must divide 360° exactly"
        )
    zen = np.arange(n_zen + 1) * zenith_step_deg  # 0..zen_max inclusive
    if zen_max >= 180.0:
        az = np.arange(n_az) * azimuth_step_deg   # 0..<360 (periodic)
    else:
        az = np.arange(n_az + 1) * azimuth_step_deg  # 0..360 inclusive
    zz, aa = np.meshgrid(zen, az, indexing="ij")
    theta_flat = zz.ravel()
    phi_flat = aa.ravel()

    per_port_fields: list[tuple[np.ndarray, np.ndarray]] = []
    per_port_gains: list[float] = []
    if model is None:
        # Native 3D solid metallic surface: batched embedded RWG far-field
        cached_mesh = sol.diagnostics.get("surface_mesh")
        if cached_mesh is not None:
            verts, tris, edges = cached_mesh
        else:
            spec = doc.primary_surface
            if spec is None:
                raise ModelGuardError("surface MIMO requires a SurfaceSpec")
            verts, tris, edges, _feeds, _meta = build_surface_mesh_from_spec(
                spec, doc.meta.freq_hz
            )
        cents, areas, j_tri_batch = rwg_triangle_currents_batch(
            verts, tris, edges, i_seg_z0
        )
        ground_eps_r: float | None = None
        ground_sigma_s_per_m: float | None = None
        if doc.ground.mode == "real" and doc.ground.layers:
            layer = doc.ground.layers[0]
            ground_eps_r = float(layer["eps"])
            ground_sigma_s_per_m = float(layer["sigma_ms_per_m"]) * 1.0e-3
        e_th_all, e_ph_all, _valid = rwg_far_field_batch(
            cents,
            areas,
            j_tri_batch,
            freq_hz,
            theta_flat,
            phi_flat,
            ground_mode=doc.ground.mode,
            ground_eps_r=ground_eps_r,
            ground_sigma_s_per_m=ground_sigma_s_per_m,
        )
        for j in range(n):
            f_theta = np.ascontiguousarray(e_th_all[:, j])
            f_phi = np.ascontiguousarray(e_ph_all[:, j])
            per_port_fields.append((f_theta, f_phi))
            p_acc_j = 0.5 * float(np.real(v_z0[j, j] * np.conj(i_port_z0[j, j])))
            if p_acc_j > 0.0:
                u = np.abs(f_theta) ** 2 + np.abs(f_phi) ** 2
                peak = float(np.max(u))
                gain = (
                    10.0 * math.log10(4.0 * math.pi * peak / (2.0 * ETA0 * p_acc_j))
                    if peak > 0.0
                    else float("-inf")
                )
            else:
                gain = float("-inf")
            per_port_gains.append(gain)
    else:
        rhats = _directions(theta_flat, phi_flat)
        theta_hat, phi_hat = _spherical_bases_angles(theta_flat, phi_flat)
        prefactor = -1j * model.k * ETA0 / (4.0 * math.pi)
        for j in range(n):
            nvec = pattern_vector(model, i_seg_z0[:, j], rhats)
            f_theta = prefactor * np.sum(nvec * theta_hat, axis=1)
            f_phi = prefactor * np.sum(nvec * phi_hat, axis=1)
            per_port_fields.append((f_theta, f_phi))
            p_acc_j = 0.5 * float(np.real(v_z0[j, j] * np.conj(i_port_z0[j, j])))
            if p_acc_j > 0.0:
                u = np.abs(f_theta) ** 2 + np.abs(f_phi) ** 2
                peak = float(np.max(u))
                gain = (
                    10.0 * math.log10(4.0 * math.pi * peak / (2.0 * ETA0 * p_acc_j))
                    if peak > 0.0
                    else float("-inf")
                )
            else:
                gain = float("-inf")
            per_port_gains.append(gain)

    prov = dict(s_res.provenance)
    prov["ecc_termination"] = "zref_terminated"
    mimo = compute_mimo_metrics(
        per_port_fields,
        theta_deg=theta_flat,
        phi_deg=phi_flat,
        s_params=s_res.s_params,
        weights=s_res.weights,
        per_port_gains_dbi=per_port_gains,
        provenance=prov,
    )
    return s_res, mimo
