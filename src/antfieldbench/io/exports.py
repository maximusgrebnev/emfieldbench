"""Result exports (M2) — the FILE_FORMATS §4 CSV set, Touchstone, §5 datasets.

Frozen column sets (docs/FILE_FORMATS.md §4, MMANA-parity + modern
additions):

- ``*_currents.csv``   — wire, pulse, X, Y, Z, Re(I), Im(I), |I|, phase°
- ``*_farfield.csv``   — zenith°, azimuth°, V dBi, H dBi, V+H dBi
- ``*_nf.csv``         — X, Y, Z, component, Re, Im, |E|/|H|, phase°
- ``*_sweep.csv``      — f, R, jX, SWR, Ga, F/B
- ``*.s1p``            — Touchstone 1-port feed impedance (``# Hz Z RI R z0``)

Plus the §5 binary-dataset pattern extended to far fields: a documented
``.afb.ff.json`` / ``.afb.nf.json`` metadata file + ``.npy`` sidecars
(never base64 in JSON), each sidecar sha256-recorded for integrity.

Rules frozen here:

- **invalid samples are never exported**: far/near-field CSVs carry only
  ``valid == True`` rows (fields/dataset.py contract);
- **gains are referenced to accepted power** (§8) — the far-field CSV takes
  ``p_acc_w`` from the dataset ``extras`` and refuses when it is missing or
  non-positive rather than fabricating a reference;
- **non-finite values** serialize as the tokens ``inf`` / ``-inf`` / ``nan``
  in CSV (SWR of a mismatched feed is legitimately ``inf``) and as ``null``
  in JSON datasets;
- every file carries ``#``/``!`` comment provenance (frequency, backend,
  formulation, model hash, version) — results are self-describing;
- SI units throughout (metres, ohms, Hz, degrees for angles); the document
  ``unit_mode`` is already converted upstream in the discretization.
"""
from __future__ import annotations

import contextlib
import csv
import hashlib
import io
import json
import math
import os
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from ..analysis.derived import component_gain_dbi, gain_dbi
from ..fields.dataset import FieldDataset

#: schema id for the §5 field-dataset metadata files
FIELD_DATASET_SCHEMA = "antfieldbench/field-dataset@0.1"


# ---------------------------------------------------------------------------
# formatting helpers
# ---------------------------------------------------------------------------

def _num(v: float) -> str:
    """Finite → 10-digit scientific; non-finite → inf/-inf/nan tokens."""
    v = float(v)
    if math.isnan(v):
        return "nan"
    if math.isinf(v):
        return "inf" if v > 0.0 else "-inf"
    return f"{v:.10e}"


def _deg(v: float) -> str:
    return f"{float(v):.6f}"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=path.name + ".", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise


def _prov_comment(provenance: Any | None, freq_hz: float, kind: str) -> list[str]:
    lines = [
        f"# AntFieldBench {kind} export (FILE_FORMATS §4; SI units, angles in degrees)",
        f"# freq_hz={freq_hz:.10e}",
    ]
    if provenance is not None:
        lines.append(
            f"# backend={getattr(provenance, 'backend', '?')}"
            f" precision={getattr(provenance, 'precision', '?')}"
            f" formulation={getattr(provenance, 'formulation', '?')}"
            f" model_hash={getattr(provenance, 'model_hash', '?')}"
            f" antfieldbench={getattr(provenance, 'antfieldbench_version', '?')}"
        )
    return lines


# ---------------------------------------------------------------------------
# currents CSV
# ---------------------------------------------------------------------------

def _pulse_indices(wire_of: np.ndarray) -> np.ndarray:
    """Per-segment index within its wire (0-based), or refuse on a gap.

    The discretization emits contiguous per-wire blocks in wire-slot order;
    this *verifies* that layout instead of assuming it — an interleaved
    ``wire_of`` makes pulse indices ambiguous and is refused.
    """
    wire_of = np.asarray(wire_of)
    n = wire_of.shape[0]
    uniq, starts = np.unique(wire_of, return_index=True)
    counts = np.bincount(wire_of, minlength=int(uniq.max()) + 1)[uniq]
    ends = starts + counts
    if not np.array_equal(ends[:-1], starts[1:]):
        raise ValueError(
            "segment/wire layout is not contiguous per wire — pulse indices "
            "would be ambiguous; refusing to export"
        )
    starts_by_wire = np.zeros(int(uniq.max()) + 1, dtype=np.int64)
    starts_by_wire[uniq] = starts
    return np.arange(n, dtype=np.int64) - starts_by_wire[wire_of]


def write_currents_csv(
    model: Any,
    currents: np.ndarray,
    path: str | Path,
    *,
    provenance: Any | None = None,
) -> Path:
    """``*_currents.csv`` — one row per segment (FILE_FORMATS §4 columns).

    ``wire`` is the global wire slot index, ``pulse`` the 0-based segment
    index within that wire, ``X/Y/Z`` the segment midpoint [m], currents are
    the solved phasors [A] (peak, ``e^{+jωt}``).
    """
    path = Path(path)
    currents = np.asarray(currents, dtype=np.complex128).ravel()
    if currents.shape[0] != model.n_segments:
        raise ValueError(
            f"currents length {currents.shape[0]} != segments {model.n_segments}"
        )
    pulse = _pulse_indices(model.wire_of)
    mid = 0.5 * (model.los + model.his)
    lines = _prov_comment(
        provenance, model.freq_hz, "segment currents"
    ) + ["# columns: wire,pulse,X,Y,Z,Re(I),Im(I),|I|,phase_deg"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write("\n".join(lines) + "\n")
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["wire", "pulse", "X", "Y", "Z", "Re(I)", "Im(I)", "|I|", "phase_deg"])
        for i in range(currents.shape[0]):
            mag = abs(complex(currents[i]))
            phase = math.degrees(math.atan2(currents[i].imag, currents[i].real))
            writer.writerow(
                [
                    int(model.wire_of[i]),
                    int(pulse[i]),
                    _num(mid[i, 0]),
                    _num(mid[i, 1]),
                    _num(mid[i, 2]),
                    _num(currents[i].real),
                    _num(currents[i].imag),
                    _num(mag),
                    _deg(phase),
                ]
            )
    return path


# ---------------------------------------------------------------------------
# far-field CSV (gains, accepted-power reference — §8)
# ---------------------------------------------------------------------------

def _p_acc_or_refuse(dataset: FieldDataset) -> float:
    p_acc = dataset.extras.get("p_acc_w")
    if p_acc is None or not (math.isfinite(float(p_acc)) and float(p_acc) > 0.0):
        raise ValueError(
            "far-field gain export needs a finite positive p_acc_w in the "
            f"dataset extras, got {p_acc!r} — refusing to fabricate a reference"
        )
    return float(p_acc)


def write_farfield_csv(dataset: FieldDataset, path: str | Path) -> Path:
    """``*_farfield.csv`` — zenith°, azimuth°, V dBi, H dBi, V+H dBi (§4).

    Valid samples only (PEC lower hemisphere / not-yet-physical samples are
    computed but never exported — fields/dataset.py contract). Gains use the
    accepted-power reference from ``extras["p_acc_w"]`` (§8); ``V+H`` is the
    power-sum total-pol gain, never the magnitude sum.
    """
    if dataset.kind != "farfield":
        raise ValueError(f"expected a farfield dataset, got {dataset.kind!r}")
    assert dataset.e_theta is not None and dataset.e_phi is not None
    assert dataset.zenith_deg is not None and dataset.azimuth_deg is not None
    p_acc = _p_acc_or_refuse(dataset)
    mask = np.asarray(dataset.valid, dtype=bool)
    if not mask.any():
        raise ValueError("far-field dataset has no valid samples to export")
    ft = np.asarray(dataset.e_theta)[mask]
    fp = np.asarray(dataset.e_phi)[mask]
    v_db = component_gain_dbi(ft, p_acc)
    h_db = component_gain_dbi(fp, p_acc)
    t_db = gain_dbi(ft, fp, p_acc)
    zen = np.asarray(dataset.zenith_deg)[mask]
    az = np.asarray(dataset.azimuth_deg)[mask]

    path = Path(path)
    header = [
        "# AntFieldBench far-field export (FILE_FORMATS §4)",
        f"# freq_hz={dataset.freq_hz:.10e}  gain reference: accepted power "
        f"p_acc_w={p_acc:.10e} W (§8; V+H = power-sum total polarization)",
        f"# backend={dataset.provenance.backend}"
        f" formulation={dataset.provenance.formulation}"
        f" model_hash={dataset.provenance.model_hash}",
        "# normalization: " + dataset.normalization,
        "# columns: zenith_deg,azimuth_deg,V_dBi,H_dBi,Total_dBi (null-pattern "
        "samples carry -inf)",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write("\n".join(header) + "\n")
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["zenith_deg", "azimuth_deg", "V_dBi", "H_dBi", "Total_dBi"])
        for i in range(zen.shape[0]):
            writer.writerow(
                [_deg(zen[i]), _deg(az[i]), _num(v_db[i]), _num(h_db[i]), _num(t_db[i])]
            )
    return path


# ---------------------------------------------------------------------------
# near-field CSV (long format, one row per sample × component)
# ---------------------------------------------------------------------------

_NF_COMPONENTS = ("E_x", "E_y", "E_z", "H_x", "H_y", "H_z")


def write_nearfield_csv(dataset: FieldDataset, path: str | Path) -> Path:
    """``*_nf.csv`` — X, Y, Z, component, Re, Im, |comp|, phase° (§4).

    Long format: six rows per valid sample (E and H Cartesian components);
    ``|comp|`` is the magnitude of *that component*, phase in degrees.
    """
    if dataset.kind != "nearfield":
        raise ValueError(f"expected a nearfield dataset, got {dataset.kind!r}")
    assert dataset.e_xyz is not None and dataset.h_xyz is not None
    mask = np.asarray(dataset.valid, dtype=bool)
    if not mask.any():
        raise ValueError("near-field dataset has no valid samples to export")
    pts = np.asarray(dataset.coords)[mask]
    # SIX component rows per valid sample: E_x,E_y,E_z,H_x,H_y,H_z.
    # (M8a fix: vstack here used to append H as extra SAMPLE rows the
    # loop never reached — H was silently missing from every export;
    # no gate covered this function until the M8a CLI suite.)
    e = np.asarray(dataset.e_xyz)[mask]
    h = np.asarray(dataset.h_xyz)[mask]
    comps = np.hstack([e, h])  # (M, 6)

    path = Path(path)
    header = [
        "# AntFieldBench near-field export (FILE_FORMATS §4)",
        f"# freq_hz={dataset.freq_hz:.10e}  E [V/m], H [A/m], positions [m]",
        f"# backend={dataset.provenance.backend}"
        f" formulation={dataset.provenance.formulation}"
        f" model_hash={dataset.provenance.model_hash}",
        "# normalization: " + dataset.normalization,
        "# columns: X,Y,Z,component,Re,Im,magnitude,phase_deg",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write("\n".join(header) + "\n")
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["X", "Y", "Z", "component", "Re", "Im", "magnitude", "phase_deg"])
        for i in range(pts.shape[0]):
            for c in range(comps.shape[1]):
                z = complex(comps[i, c])
                writer.writerow(
                    [
                        _num(pts[i, 0]),
                        _num(pts[i, 1]),
                        _num(pts[i, 2]),
                        _NF_COMPONENTS[c],
                        _num(z.real),
                        _num(z.imag),
                        _num(abs(z)),
                        _deg(math.degrees(math.atan2(z.imag, z.real))),
                    ]
                )
    return path


# ---------------------------------------------------------------------------
# sweep CSV
# ---------------------------------------------------------------------------

def write_sweep_csv(dataset: Any, path: str | Path) -> Path:
    """``*_sweep.csv`` — f, R, jX, SWR, Ga, F/B (§4 frequency characteristics).

    ``Ga``/``F/B`` columns are empty when the sweep ran without far field
    (never zero-filled). ``SWR`` of a ``|Γ| ≥ 1`` feed is the token ``inf``.
    """
    path = Path(path)
    lines = [
        "# AntFieldBench frequency sweep (FILE_FORMATS §4)",
        f"# design freq_hz={dataset.design_freq_hz:.10e}  zref_ohm={dataset.zref_ohm:.10e}"
        f"  far_field={str(bool(dataset.far_field)).lower()}",
        f"# backend={dataset.backend} precision={dataset.precision}"
        f" formulation={dataset.formulation} antfieldbench={dataset.antfieldbench_version}",
        "# columns: freq_hz,r_ohm,x_ohm,swr,ga_dbi,fb_db (empty Ga/F-B = not computed)",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write("\n".join(lines) + "\n")
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["freq_hz", "r_ohm", "x_ohm", "swr", "ga_dbi", "fb_db"])
        for p in dataset.points:
            writer.writerow(
                [
                    _num(p.freq_hz),
                    _num(p.zin_ohm.real),
                    _num(p.zin_ohm.imag),
                    _num(p.swr),
                    "" if p.max_gain_dbi is None else _num(p.max_gain_dbi),
                    "" if p.fb_db is None else _num(p.fb_db),
                ]
            )
    return path


# ---------------------------------------------------------------------------
# Touchstone 1-port
# ---------------------------------------------------------------------------

def write_touchstone_s1p(
    path: str | Path,
    freqs_hz: list[float],
    zin_list: list[complex],
    zref_ohm: float,
    *,
    provenance: Any | None = None,
) -> Path:
    """``*.s1p`` — Touchstone 1.0/2.0 1-port feed impedance (FILE_FORMATS §4).

    Under Touchstone 1.0, ``Z`` parameters are normalized by the option line's
    ``R <n>`` value. Emitting ``# Hz Z RI R 1`` keeps every row in unnormalized
    absolute ohms [Ω] while remaining 100% Touchstone 1.0/2.0 spec-compliant
    in external RF tools (scikit-rf, ADS, Qucs); the project SWR reference
    impedance ``zref_ohm`` is recorded in a ``!`` comment header.
    """
    if len(freqs_hz) != len(zin_list) or not freqs_hz:
        raise ValueError("freqs_hz and zin_list must be non-empty and equal length")
    zr = float(zref_ohm)
    if not (math.isfinite(zr) and zr > 0.0):
        raise ValueError(f"zref_ohm must be finite and > 0, got {zref_ohm!r}")
    rows: list[tuple[float, complex]] = []
    for f_raw, z_raw in zip(freqs_hz, zin_list, strict=True):
        f = float(f_raw)
        z = complex(z_raw)
        if not (math.isfinite(f) and f > 0.0):
            raise ValueError(f"Touchstone frequency must be finite and > 0 Hz, got {f_raw!r}")
        if not (math.isfinite(z.real) and math.isfinite(z.imag)):
            raise ValueError(f"Touchstone impedance must be finite, got {z_raw!r}")
        rows.append((f, z))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "! AntFieldBench Touchstone 1-port — feed-point impedance (FILE_FORMATS §4)",
        "! unnormalized impedance data [ohm] (R 1 per Touchstone 1.0 spec), frequency in Hz",
        f"! zref_ohm={zr:.10g}",
    ]
    if provenance is not None:
        lines.append(
            f"! backend={getattr(provenance, 'backend', '?')}"
            f" formulation={getattr(provenance, 'formulation', '?')}"
            f" model_hash={getattr(provenance, 'model_hash', '?')}"
            f" antfieldbench={getattr(provenance, 'antfieldbench_version', '?')}"
        )
    lines.append("# Hz Z RI R 1")
    for f, z in rows:
        lines.append(f"{_num(f)} {_num(z.real)} {_num(z.imag)}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# §5 field datasets — JSON metadata + .npy sidecars
# ---------------------------------------------------------------------------

def json_safe(obj: Any) -> Any:
    """Recursively sanitize extras for strict JSON (non-finite → null)."""
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, bool) or obj is None or isinstance(obj, (str, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, complex):
        return {
            "re": obj.real if math.isfinite(obj.real) else None,
            "im": obj.imag if math.isfinite(obj.imag) else None,
        }
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.complexfloating):
        re = float(obj.real)
        im = float(obj.imag)
        return {
            "re": re if math.isfinite(re) else None,
            "im": im if math.isfinite(im) else None,
        }
    if isinstance(obj, np.ndarray):
        return json_safe(obj.tolist())
    return str(obj)


def _sidecar_name(prefix: Path, key: str) -> str:
    return f"{prefix.name}.{key}.npy"


def write_field_dataset(dataset: FieldDataset, prefix: str | Path) -> list[Path]:
    """Write the §5 dataset: ``<prefix>.afb.<kind>.json`` + ``.npy`` sidecars.

    ``prefix`` is an extension-less stem (e.g. ``out/ant`` →
    ``out/ant.afb.ff.json``, ``out/ant.coords.npy``, ...). Arrays live only
    in sidecars (never base64 in JSON); every sidecar is sha256-recorded in
    the metadata file. Returns the written paths (metadata first).
    """
    prefix = Path(prefix)
    kind_tag = "ff" if dataset.kind == "farfield" else "nf"
    meta_path = prefix.with_name(f"{prefix.name}.afb.{kind_tag}.json")
    meta_path.parent.mkdir(parents=True, exist_ok=True)

    arrays: dict[str, np.ndarray] = {"coords": dataset.coords, "valid": dataset.valid}
    if dataset.kind == "farfield":
        arrays.update(
            {
                "zenith_deg": dataset.zenith_deg,
                "azimuth_deg": dataset.azimuth_deg,
                "e_theta": dataset.e_theta,
                "e_phi": dataset.e_phi,
            }
        )
    else:
        arrays.update({"e_xyz": dataset.e_xyz, "h_xyz": dataset.h_xyz})

    sidecars: dict[str, dict[str, Any]] = {}
    written: list[Path] = []
    for key, arr in arrays.items():
        arr = np.asarray(arr)
        spath = prefix.with_name(_sidecar_name(prefix, key))
        np.save(spath, arr, allow_pickle=False)
        digest = hashlib.sha256(spath.read_bytes()).hexdigest()
        sidecars[key] = {
            "file": spath.name,
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
            "sha256": digest,
        }
        written.append(spath)

    meta: dict[str, Any] = {
        "file_schema": FIELD_DATASET_SCHEMA,
        "kind": dataset.kind,
        "frame": dataset.frame,
        "freq_hz": dataset.freq_hz,
        "time_convention": dataset.time_convention,
        "amplitude_convention": dataset.amplitude_convention,
        "normalization": dataset.normalization,
        "units": dataset.units,
        "n_samples": dataset.n_samples,
        "valid_samples": int(np.asarray(dataset.valid).sum()),
        "provenance": json_safe(asdict(dataset.provenance)),
        "extras": json_safe(dataset.extras),
        "sidecars": sidecars,
        "note": (
            "non-finite summary quantities serialize as null; invalid samples "
            "(valid == false) are outside the physical domain and must not be "
            "exported as physical (fields/dataset.py, FILE_FORMATS §5)"
        ),
    }
    payload = json.dumps(meta, indent=2, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        dir=str(meta_path.parent), prefix=meta_path.name + ".", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, meta_path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise
    return [meta_path, *written]


def write_pattern_cut_csv(
    angles_deg: list[float] | np.ndarray,
    values: list[float] | np.ndarray,
    path: str | Path,
    *,
    unit: str = "dBi",
    title: str = "",
) -> Path:
    """Export a 2D polar radiation-pattern cut (angle [deg], gain/AR value)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ang = np.asarray(angles_deg, dtype=float)
    val = np.asarray(values, dtype=float)
    buf = io.StringIO()
    if title:
        buf.write(f"# {title}\n")
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["angle_deg", f"value_{unit.replace(' ', '_')}"])
    for a, g in zip(ang, val, strict=False):
        w.writerow(
            [
                f"{float(a):.6g}",
                f"{float(g):.8g}" if math.isfinite(float(g)) else "",
            ]
        )
    _atomic_write_text(p, buf.getvalue())
    return p


def write_surface_currents_csv(
    centroids: np.ndarray,
    j_mag: np.ndarray,
    path: str | Path,
    *,
    rho_mag: np.ndarray | None = None,
) -> Path:
    """Export per-triangle 3D RWG surface current |J_s| [A/m] and charge |rho_s|."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    c = np.asarray(centroids, dtype=float)
    j = np.asarray(j_mag, dtype=float)
    r = (
        np.asarray(rho_mag, dtype=float)
        if (rho_mag is not None and len(rho_mag) == len(j))
        else None
    )
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    hdr = ["tri_index", "cx_m", "cy_m", "cz_m", "abs_js_a_per_m"]
    if r is not None:
        hdr.append("abs_rho_s_c_per_m2")
    w.writerow(hdr)
    for idx in range(len(j)):
        cx, cy, cz = (
            (float(c[idx, 0]), float(c[idx, 1]), float(c[idx, 2]))
            if idx < len(c)
            else (0.0, 0.0, 0.0)
        )
        row = [
            idx,
            f"{cx:.8g}",
            f"{cy:.8g}",
            f"{cz:.8g}",
            f"{float(j[idx]):.10g}",
        ]
        if r is not None:
            row.append(f"{float(r[idx]):.10g}")
        w.writerow(row)
    _atomic_write_text(p, buf.getvalue())
    return p


def write_surface_mesh_stl(
    verts: np.ndarray,
    tris: np.ndarray,
    path: str | Path,
    *,
    solid_name: str = "antfieldbench_surface",
) -> Path:
    """Export a 3D surface triangle mesh as standard ASCII STL (units: meters)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    v = np.asarray(verts, dtype=float)
    t = np.asarray(tris, dtype=np.int64)
    safe_name = "".join(
        ch if (ch.isalnum() or ch in ("_", "-")) else "_"
        for ch in str(solid_name or "antfieldbench_surface")
    )
    lines = [f"solid {safe_name}"]
    for tri in t:
        p0, p1, p2 = v[int(tri[0])], v[int(tri[1])], v[int(tri[2])]
        n = np.cross(p1 - p0, p2 - p0)
        nlen = float(np.linalg.norm(n))
        n = n / nlen if nlen > 1e-18 else np.array([0.0, 0.0, 1.0])
        lines.append(f"  facet normal {n[0]:.9e} {n[1]:.9e} {n[2]:.9e}")
        lines.append("    outer loop")
        lines.append(f"      vertex {p0[0]:.9e} {p0[1]:.9e} {p0[2]:.9e}")
        lines.append(f"      vertex {p1[0]:.9e} {p1[1]:.9e} {p1[2]:.9e}")
        lines.append(f"      vertex {p2[0]:.9e} {p2[1]:.9e} {p2[2]:.9e}")
        lines.append("    endloop")
        lines.append("  endfacet")
    lines.append(f"endsolid {safe_name}\n")
    _atomic_write_text(p, "\n".join(lines))
    return p


def write_multiport_csv(
    s_result: Any,
    path: str | Path,
    *,
    mimo_report: Any = None,
) -> Path:
    """Export multi-port S-matrix (dB, Re, Im) and optional MIMO ECC/DG table."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    raw_s = getattr(s_result, "s_params", None)
    if raw_s is None:
        raw_s = s_result.s_matrix
    s_mat = np.asarray(raw_s, dtype=complex)
    n = int(s_mat.shape[0])
    freq_hz = float(getattr(s_result, "freq_hz", 0.0))
    z0 = float(getattr(s_result, "zref_ohm", getattr(s_result, "z0_ohm", 50.0)))
    ecc = (
        np.asarray(mimo_report.ecc, dtype=float)
        if (mimo_report is not None and getattr(mimo_report, "ecc", None) is not None)
        else None
    )
    dg = (
        np.asarray(mimo_report.diversity_gain_db, dtype=float)
        if (
            mimo_report is not None
            and getattr(mimo_report, "diversity_gain_db", None) is not None
        )
        else None
    )
    buf = io.StringIO()
    buf.write(f"# freq_hz={freq_hz:.12g}, z0_ohm={z0:.6g}, n_ports={n}\n")
    w = csv.writer(buf, lineterminator="\n")
    hdr = ["port_i", "port_j", "s_mag_db", "s_re", "s_im", "s_phase_deg"]
    if ecc is not None:
        hdr.extend(["ecc", "diversity_gain_db"])
    w.writerow(hdr)
    for i in range(n):
        for j in range(n):
            sij = complex(s_mat[i, j])
            mag = abs(sij)
            db = 20.0 * math.log10(max(mag, 1e-12))
            ph = math.degrees(math.atan2(sij.imag, sij.real))
            row: list[Any] = [
                i + 1,
                j + 1,
                f"{db:.6f}",
                f"{sij.real:.10g}",
                f"{sij.imag:.10g}",
                f"{ph:.4f}",
            ]
            if ecc is not None:
                e_val = float(ecc[i, j]) if i < ecc.shape[0] and j < ecc.shape[1] else float("nan")
                d_val = (
                    float(dg[i, j])
                    if (dg is not None and i < dg.shape[0] and j < dg.shape[1])
                    else float("nan")
                )
                row.append(f"{e_val:.6f}" if math.isfinite(e_val) else "")
                row.append(f"{d_val:.4f}" if math.isfinite(d_val) else "")
            w.writerow(row)
    _atomic_write_text(p, buf.getvalue())
    return p


__all__ = [
    "FIELD_DATASET_SCHEMA",
    "json_safe",
    "write_currents_csv",
    "write_farfield_csv",
    "write_field_dataset",
    "write_multiport_csv",
    "write_nearfield_csv",
    "write_pattern_cut_csv",
    "write_surface_currents_csv",
    "write_surface_mesh_stl",
    "write_sweep_csv",
    "write_touchstone_s1p",
]
