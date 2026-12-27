"""Atomic ``.emfb.json`` project persistence (FilterBench ``project.py`` pattern).

Rules (docs/FILE_FORMATS.md §1, §7):

- every save re-validates the document and serializes with ``allow_nan=False``;
- writes go through a temporary file in the target directory + ``os.replace``
  (atomic on all supported platforms);
- every load parses with NaN/Infinity constants rejected, then strictly
  validates the schema;
- loader supports schema major N and (later) N−1 with migration hooks —
  M0 supports major 0 only.
"""
from __future__ import annotations

import contextlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from ..model.document import (
    SCHEMA_ID,
    AntennaDocument,
    AntennaModel,
    GroundSpec,
    ProjectFileError,
    ProjectMeta,
    SolveSetup,
    Source,
    Vec3,
    Wire,
)

PROJECT_EXTENSION = ".emfb.json"


def _reject_constants(token: str) -> float:
    raise ProjectFileError(f"project JSON contains non-finite constant {token!r}")


def load_project(path: str | Path) -> AntennaDocument:
    """Load and strictly validate a ``.emfb.json`` project file."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ProjectFileError(f"cannot read {path}: {exc}") from exc
    try:
        data: Any = json.loads(text, parse_constant=_reject_constants)
    except json.JSONDecodeError as exc:
        raise ProjectFileError(f"{path}: invalid JSON — {exc}") from exc
    try:
        return AntennaDocument.from_dict(data)
    except ProjectFileError as exc:
        raise ProjectFileError(f"{path}: {exc}") from exc


def save_project(doc: AntennaDocument, path: str | Path) -> Path:
    """Atomically save a validated project. Returns the written path."""
    path = Path(path)
    data = doc.to_dict()
    # Boundary re-validation: never write what we would not load.
    AntennaDocument.from_dict(data)
    payload = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=path.name + ".", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise
    return path


def new_default_project(
    name: str = "dipole_20m",
    freq_hz: float = 14.05e6,
    unit_mode: str = "m",
) -> AntennaDocument:
    """Template project: center-fed 20 m horizontal dipole at 10 m height.

    Mirrors the example in docs/FILE_FORMATS.md §1 so the CLI ``new``
    command and the format documentation stay consistent.

    The template is *solvable* by the reference dense solver — an explicit
    uniform ``seg`` count (41, odd for the C0 center feed); MMANA-style
    tapering (``seg: -1`` + ``seg_expr``) is delivered at M2c
    (docs/NUMERICAL_CONVENTIONS.md §7). The geometry — 20 m horizontal
    dipole at 10 m height (0.47 λ) — stands clear of the ground plane, so
    switching ``ground.mode`` to ``"real"`` with a single half-space layer
    is accepted at M2d-A (Fresnel-weighted fields, PEC-image Z; contact /
    sub-plane penetration / multi-layer stay honest refusals —
    docs/NUMERICAL_CONVENTIONS.md §11).
    """
    import math

    if unit_mode not in ("m", "lambda"):
        raise ProjectFileError(f"unit_mode must be 'm' or 'lambda', got {unit_mode!r}")
    if (
        isinstance(freq_hz, bool)
        or not isinstance(freq_hz, (int, float))
        or not math.isfinite(float(freq_hz))
        or float(freq_hz) <= 0.0
    ):
        raise ProjectFileError(f"freq_hz must be finite and > 0, got {freq_hz!r}")
    meta = ProjectMeta(
        name=name,
        unit_mode=unit_mode,
        freq_hz=float(freq_hz),
        emfieldbench_version="",  # filled by caller if desired
    )
    ground = GroundSpec(mode="free", layers=[], add_height_m=0.0, virtual_ground=False)
    setup = SolveSetup()
    # Keep the template physically identical in both unit modes:
    # a 20 m dipole at 10 m height, expressed in the chosen unit system.
    # In "lambda" mode every length — including the radius (§2 of
    # docs/NUMERICAL_CONVENTIONS.md) — is expressed in wavelengths.
    if unit_mode == "m":
        half, height, radius = 10.0, 10.0, 1.5
    else:
        from ..constants import lambda0

        lam = lambda0(float(freq_hz))
        half, height, radius = 10.0 / lam, 10.0 / lam, 0.0015 / lam
    antenna = AntennaModel(
        name="A1",
        wires=[
            Wire(
                id=1,
                p1=Vec3(x=0.0, y=-half, z=height),
                p2=Vec3(x=0.0, y=half, z=height),
                radius_mm=radius,
                seg=41,
            )
        ],
        sources=[Source(wire=1, pulse="C0", voltage_v=1.0, phase_deg=0.0)],
    )
    doc = AntennaDocument(
        meta=meta, ground=ground, setup=setup, antennas=[antenna]
    )
    return AntennaDocument.from_dict(doc.to_dict())


__all__ = ["PROJECT_EXTENSION", "SCHEMA_ID", "load_project", "save_project", "new_default_project"]
