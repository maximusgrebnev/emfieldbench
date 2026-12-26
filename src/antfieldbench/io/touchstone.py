"""Headless Touchstone 1.0 1-port (``.s1p``) reader — AFB-09.

Pure NumPy/stdlib only (no PySide6/PyVista/VTK/matplotlib). Parses
``# <unit> <param> <format> R <z0>`` option lines with ``S`` or ``Z``
parameters in ``RI``/``MA``/``DB`` format, renormalizes the reflection
coefficient to the requested ``zref_ohm``, and refuses malformed input
with :class:`~antfieldbench.model.document.ProjectFileError`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..model.document import ProjectFileError

__all__ = [
    "Touchstone1Port",
    "gamma_to_z",
    "parse_s1p_text",
    "read_s1p",
    "z_to_gamma",
]

_UNIT_MULTIPLIERS: dict[str, float] = {
    "hz": 1.0,
    "khz": 1.0e3,
    "mhz": 1.0e6,
    "ghz": 1.0e9,
}
_UNIT_CANONICAL: dict[str, str] = {
    "hz": "Hz",
    "khz": "kHz",
    "mhz": "MHz",
    "ghz": "GHz",
}
_PARAMS = ("S", "Z")
_FORMATS = ("RI", "MA", "DB")


def _validate_z0(z0: float, *, name: str = "z0") -> float:
    try:
        value = float(z0)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number > 0, got {z0!r}") from exc
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {z0!r}")
    return value


def gamma_to_z(gamma: np.ndarray, z0: float = 50.0) -> np.ndarray:
    """Vectorized ``Z = z0 * (1 + gamma) / (1 - gamma)``.

    ``|1 - gamma| < 1e-12`` (open circuit) yields ``complex(inf, 0.0)``.
    """
    zr = _validate_z0(z0)
    g = np.asarray(gamma, dtype=np.complex128)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = zr * (1.0 + g) / (1.0 - g)
    z = np.where(np.abs(1.0 - g) < 1e-12, complex(np.inf, 0.0), z)
    return np.asarray(z, dtype=np.complex128)


def z_to_gamma(z: np.ndarray, z0: float = 50.0) -> np.ndarray:
    """Vectorized ``Gamma = (Z - z0) / (Z + z0)``.

    ``np.isinf(Z.real)`` (open circuit) yields ``1.0 + 0.0j``.
    """
    zr = _validate_z0(z0)
    zz = np.asarray(z, dtype=np.complex128)
    with np.errstate(divide="ignore", invalid="ignore"):
        gamma = (zz - zr) / (zz + zr)
    gamma = np.where(np.isinf(zz.real), complex(1.0, 0.0), gamma)
    gamma = np.where(zz + zr == 0.0, complex(-1.0, 0.0), gamma)
    return np.asarray(gamma, dtype=np.complex128)


@dataclass
class Touchstone1Port:
    """Parsed 1-port Touchstone data; ``gamma`` renormalized to ``zref_ohm``."""

    freqs_hz: np.ndarray
    gamma: np.ndarray
    z0_file_ohm: float
    zref_ohm: float
    data_format: str
    param: str
    freq_unit: str
    source: str

    def __post_init__(self) -> None:
        freqs = np.asarray(self.freqs_hz, dtype=np.float64)
        gamma = np.asarray(self.gamma, dtype=np.complex128)
        if freqs.ndim != 1 or gamma.ndim != 1 or freqs.shape != gamma.shape:
            raise ValueError("freqs_hz and gamma must be 1-D arrays of equal length")
        if freqs.size < 2:
            raise ValueError("Touchstone1Port requires at least 2 data points")
        if not np.all(np.isfinite(freqs)):
            raise ValueError("freqs_hz must be finite")
        if not np.all(np.diff(freqs) > 0.0):
            raise ValueError("freqs_hz must be strictly increasing")
        if not np.all(np.isfinite(gamma.real)) or not np.all(np.isfinite(gamma.imag)):
            raise ValueError("gamma must be finite")
        self.freqs_hz = freqs
        self.gamma = gamma
        self.z0_file_ohm = _validate_z0(self.z0_file_ohm, name="z0_file_ohm")
        self.zref_ohm = _validate_z0(self.zref_ohm, name="zref_ohm")
        if self.data_format not in _FORMATS:
            raise ValueError(f"data_format must be one of {_FORMATS}, got {self.data_format!r}")
        if self.param not in _PARAMS:
            raise ValueError(f"param must be one of {_PARAMS}, got {self.param!r}")
        if self.freq_unit not in _UNIT_CANONICAL.values():
            raise ValueError(f"unknown freq_unit {self.freq_unit!r}")

    @property
    def z_ohm(self) -> np.ndarray:
        """Impedance [ohm] corresponding to ``gamma`` at ``zref_ohm``."""
        return gamma_to_z(self.gamma, self.zref_ohm)

    @property
    def swr(self) -> np.ndarray:
        """Standing-wave ratio; ``inf`` where ``|gamma| >= 1.0``."""
        mag = np.abs(self.gamma)
        with np.errstate(divide="ignore", invalid="ignore"):
            swr = (1.0 + mag) / (1.0 - mag)
        return np.where(mag >= 1.0, np.inf, swr)

    def min_swr_point(self) -> tuple[float, float]:
        """``(freq_hz, swr_min)`` at the first minimum-SWR sample."""
        swr = self.swr
        idx = int(np.argmin(swr))
        return float(self.freqs_hz[idx]), float(swr[idx])


def _parse_header(line: str) -> tuple[str, str, str, float]:
    """Parse a ``#`` option line; returns (freq_unit, param, format, z0)."""
    tokens = line[1:].split()
    if len(tokens) != 5:
        raise ProjectFileError(
            f"malformed Touchstone option line {line!r}: expected "
            "'# <unit> <param> <format> R <z0>'"
        )
    unit_raw, param_raw, format_raw, r_token, z0_raw = tokens
    unit_key = unit_raw.lower()
    if unit_key not in _UNIT_MULTIPLIERS:
        raise ProjectFileError(f"unknown frequency unit {unit_raw!r}")
    param = param_raw.upper()
    if param not in _PARAMS:
        raise ProjectFileError(f"unknown parameter {param_raw!r}")
    data_format = format_raw.upper()
    if data_format not in _FORMATS:
        raise ProjectFileError(f"unknown data format {format_raw!r}")
    if r_token.upper() != "R":
        raise ProjectFileError(f"expected 'R <z0>' in option line, got {r_token!r}")
    try:
        z0_file = float(z0_raw)
    except ValueError as exc:
        raise ProjectFileError(f"invalid R value {z0_raw!r}") from exc
    if not math.isfinite(z0_file) or z0_file <= 0.0:
        raise ProjectFileError(f"R value must be finite and > 0, got {z0_raw!r}")
    return _UNIT_CANONICAL[unit_key], param, data_format, z0_file


def parse_s1p_text(
    text: str, *, zref_ohm: float = 50.0, source: str = "<memory>"
) -> Touchstone1Port:
    """Parse Touchstone 1.0 1-port text into a :class:`Touchstone1Port`."""
    zref = _validate_z0(zref_ohm, name="zref_ohm")

    header: tuple[str, str, str, float] | None = None
    freqs_raw: list[float] = []
    v1_list: list[float] = []
    v2_list: list[float] = []

    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.split("!", 1)[0].strip()
        if not line:
            continue
        if line.startswith("#"):
            if header is not None:
                raise ProjectFileError(f"line {lineno}: duplicate Touchstone option line")
            header = _parse_header(line)
            continue
        if header is None:
            raise ProjectFileError(
                f"line {lineno}: data before Touchstone option line (missing '#') header"
            )
        tokens = line.split()
        if len(tokens) != 3:
            raise ProjectFileError(
                f"line {lineno}: expected 'freq v1 v2' (3 tokens), got {len(tokens)}"
            )
        try:
            values = (float(tokens[0]), float(tokens[1]), float(tokens[2]))
        except ValueError as exc:
            raise ProjectFileError(f"line {lineno}: non-numeric data {line!r}") from exc
        if not all(math.isfinite(v) for v in values):
            raise ProjectFileError(f"line {lineno}: non-finite data {line!r}")
        freqs_raw.append(values[0])
        v1_list.append(values[1])
        v2_list.append(values[2])

    if header is None:
        raise ProjectFileError("missing Touchstone option line ('# ...') header")
    freq_unit, param, data_format, z0_file = header
    if len(freqs_raw) < 2:
        raise ProjectFileError("Touchstone file requires at least 2 data points")

    freqs_hz = np.asarray(freqs_raw, dtype=np.float64) * _UNIT_MULTIPLIERS[freq_unit.lower()]
    if not np.all(np.diff(freqs_hz) > 0.0):
        raise ProjectFileError("frequencies must be strictly increasing (no duplicates)")
    v1 = np.asarray(v1_list, dtype=np.float64)
    v2 = np.asarray(v2_list, dtype=np.float64)
    phase = np.exp(1j * np.deg2rad(v2))

    z_val: np.ndarray | None = None
    if param == "S":
        if data_format == "RI":
            gamma_file = v1 + 1j * v2
        elif data_format == "MA":
            if np.any(v1 < 0.0):
                raise ProjectFileError("MA magnitude must not be negative")
            gamma_file = v1 * phase
        else:  # DB
            gamma_file = (10.0 ** (v1 / 20.0)) * phase
    else:  # Z: values are normalized by z0_file (Touchstone 1.0 spec)
        if data_format == "RI":
            z_val = z0_file * (v1 + 1j * v2)
        elif data_format == "MA":
            if np.any(v1 < 0.0):
                raise ProjectFileError("MA magnitude must not be negative")
            z_val = z0_file * v1 * phase
        else:  # DB
            z_val = z0_file * (10.0 ** (v1 / 20.0)) * phase
        if np.any(z_val + z0_file == 0.0):
            raise ProjectFileError("Z + z0_file == 0: reflection coefficient singular")
        gamma_file = (z_val - z0_file) / (z_val + z0_file)

    if abs(z0_file - zref) > 1e-12:
        if z_val is not None:
            with np.errstate(divide="ignore", invalid="ignore"):
                gamma_new = (z_val - zref) / (z_val + zref)
            gamma_new = np.where(z_val + zref == 0.0, complex(-1.0, 0.0), gamma_new)
        else:
            open_mask = np.abs(1.0 - gamma_file) < 1e-12
            with np.errstate(divide="ignore", invalid="ignore"):
                z_from_gamma = z0_file * (1.0 + gamma_file) / (1.0 - gamma_file)
                gamma_new = (z_from_gamma - zref) / (z_from_gamma + zref)
            gamma_new = np.where(open_mask, complex(1.0, 0.0), gamma_new)
        gamma_new = np.asarray(gamma_new, dtype=np.complex128)
    else:
        gamma_new = np.asarray(gamma_file, dtype=np.complex128)

    if not np.all(np.isfinite(gamma_new.real)) or not np.all(np.isfinite(gamma_new.imag)):
        raise ProjectFileError("non-finite reflection coefficient after conversion")
    mags = np.abs(gamma_new)
    if np.any(mags > 1.0 + 1e-9):
        raise ProjectFileError("non-passive data: |gamma| > 1 + 1e-9")
    overshoot = (mags > 1.0) & (mags <= 1.0 + 1e-9)
    if np.any(overshoot):
        gamma_new = np.where(overshoot, gamma_new / np.where(mags == 0.0, 1.0, mags), gamma_new)

    return Touchstone1Port(
        freqs_hz=freqs_hz,
        gamma=gamma_new,
        z0_file_ohm=z0_file,
        zref_ohm=zref,
        data_format=data_format,
        param=param,
        freq_unit=freq_unit,
        source=source,
    )


def read_s1p(path: str | Path, *, zref_ohm: float = 50.0) -> Touchstone1Port:
    """Read and parse a ``.s1p`` file; file errors become ``ProjectFileError``."""
    _validate_z0(zref_ohm, name="zref_ohm")
    try:
        text = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ProjectFileError(f"cannot read Touchstone file {path!r}: {exc}") from exc
    return parse_s1p_text(text, zref_ohm=zref_ohm, source=str(path))
