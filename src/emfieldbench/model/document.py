"""EMFieldBench document model — project schema v0 (``emfieldbench/project@0.1``).

The :class:`AntennaDocument` is the single source of truth for a project:
the GUI table editors, wire/element editors, and the CLI all mutate and
serialize the same IR (PLAN.md §3, docs/ARCHITECTURE.md §3).

MMANA-GAL compatible semantics kept on purpose (docs/FILE_FORMATS.md §1):

- wire connection  = exactly equal endpoint coordinates;
- ``radius_mm == 0``  -> insulated link;
- ``radius_mm < 0``   -> taper marker (the absolute value is used).

In ``unit_mode == "lambda"`` every length (including the wire radius) is
expressed in free-space wavelengths; the field name ``radius_mm`` is kept
for ``.maa`` round-trip fidelity (docs/NUMERICAL_CONVENTIONS.md §2).

Validation policy (AGENTS.md §1): strict — non-finite numbers, unknown
schema majors, dangling wire references, and malformed pulse codes raise
:class:`ProjectFileError` with a named reason; nothing is silently fixed.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

SCHEMA_ID = "emfieldbench/project@0.1"
SCHEMA_PREFIX = "emfieldbench/project@"
LEGACY_SCHEMA_PREFIX = "antfieldbench/project@"
SCHEMA_MAJOR = 0
SUPPORTED_SCHEMA_MAJORS = (0,)

UNIT_MODES = ("m", "lambda")
# "free" added at M1 (additive, major 0): free-space problems (dipole/loop)
# must not claim a ground. Contradiction rule: "free" requires empty layers.
GROUND_MODES = ("free", "perfect", "real")
# real-ground impedance modes: "pec" = MININEC/MMANA semantics (PEC-image Z,
# half-space in the fields only — M2d-A); "sommerfeld" = NEC compose ground
# (constant-C2 image MINUS the Sommerfeld-integral remainder Q in Z — M2d-B).
GROUND_IMPEDANCE_MODES = ("pec", "sommerfeld")
SEG_MODES = ("uniform", "taper")
SEG_EXPR_KEYS = ("dm1", "dm2", "sc", "ec")
LOAD_KINDS = ("rlc", "trap", "rjx", "laplace")
#: Parametric solid 3D metallic surface templates solved natively by RWG MoM
#: (``AFB-EFIE-RWG-3D-1.0``). Additive at schema major 0; omitted from
#: wire-only documents so existing model hashes stay bit-exact.
SURFACE_TEMPLATES = (
    "patch_ground",
    "bowtie",
    "strip_dipole",
    "corner_reflector",
    "parabolic_dish",
    "hex_patch_aesa",
    "stacked_patch_array",
    "sotm_phased_array",
    "isoflux_ttc",
    "cubesat_turnstile",
    "offset_reflector_horn",
    "gnss_choke_patch",
    "vivaldi_tsa",
    "patch_eshaped",
    "patch_truncated_cp",
    "patch_seq_rot_array",
    "radar_series_patch",
    "conformal_cyl_patch",
    "vivaldi_eggcrate",
    "adaptive_null_array",
    "patch_corp_array",
    "corporate_power_divider",
    "patch_inset_substrate",
    "patch_stacked_substrate",
    "dielectric_dra",
)
#: Supported native dielectric / planar substrate formulations (AFB-15).
SUBSTRATE_MODELS = ("multilayer_25d", "pmchwt_3d")
#: Imported external 3D CAD surface mesh template (AFB-11). Kept outside
#: ``SURFACE_TEMPLATES`` so parametric template enumerations stay explicit.
IMPORTED_MESH_TEMPLATE = "imported_mesh"
ALL_SURFACE_TEMPLATES = SURFACE_TEMPLATES + (IMPORTED_MESH_TEMPLATE,)
CAD_MESH_FORMATS = ("stl", "obj")
#: pulse codes ``C/B/E`` + **signed** segment offset (M2b, MMANA semantics:
#: base B = first segment, C = centre, E = last; positive offset steps toward
#: the wire end, negative toward the beginning — resolution + range guards in
#: discretization/segment.py, docs/NUMERICAL_CONVENTIONS.md §5). Additive at
#: major 0: every pre-M2b code (unsigned) remains valid.
PULSE_RE = re.compile(r"^[CBE]-?[0-9]+$")

TOP_LEVEL_KEYS = (
    "schema",
    "meta",
    "ground",
    "setup",
    "antennas",
    "results",
    "optimizer_history",
    "head",
    "branches",
    "revisions",
)


class ProjectFileError(ValueError):
    """Raised when a project file or in-memory document is malformed."""


# ---------------------------------------------------------------------------
# validation helpers
# ---------------------------------------------------------------------------

def _finite(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ProjectFileError(f"{name}: expected a number, got {value!r}")
    if not math.isfinite(float(value)):
        raise ProjectFileError(f"{name}: non-finite value {value!r}")
    return float(value)


def _positive(name: str, value: Any) -> float:
    v = _finite(name, value)
    if v <= 0.0:
        raise ProjectFileError(f"{name}: expected > 0, got {v}")
    return v


def _nonneg(name: str, value: Any) -> float:
    v = _finite(name, value)
    if v < 0.0:
        raise ProjectFileError(f"{name}: expected >= 0, got {v}")
    return v


def _int(name: str, value: Any, *, minimum: int | None = None) -> int:
    v = _finite(name, value)
    if v != int(v):
        raise ProjectFileError(f"{name}: expected an integer, got {v}")
    iv = int(v)
    if minimum is not None and iv < minimum:
        raise ProjectFileError(f"{name}: expected >= {minimum}, got {iv}")
    return iv


def _str(name: str, value: Any) -> str:
    if not isinstance(value, str):
        raise ProjectFileError(f"{name}: expected a string, got {value!r}")
    return value


def _nonempty_str(name: str, value: Any) -> str:
    s = _str(name, value)
    if not s.strip():
        raise ProjectFileError(f"{name}: must be non-empty")
    return s


def _bool(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise ProjectFileError(f"{name}: expected a boolean, got {value!r}")
    return value


def _enum(name: str, value: Any, allowed: tuple[str, ...]) -> str:
    s = _str(name, value)
    if s not in allowed:
        raise ProjectFileError(f"{name}: {s!r} not in {allowed}")
    return s


def _obj(name: str, value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ProjectFileError(f"{name}: expected an object, got {type(value).__name__}")
    return value


def _no_unknown_keys(name: str, obj: dict[str, Any], allowed: tuple[str, ...]) -> None:
    unknown = sorted(set(obj) - set(allowed))
    if unknown:
        raise ProjectFileError(f"{name}: unknown key(s) {unknown}; allowed: {list(allowed)}")


# ---------------------------------------------------------------------------
# model entities
# ---------------------------------------------------------------------------

@dataclass
class Vec3:
    """A point in the project unit system (metres, or wavelengths in lambda mode)."""

    x: float
    y: float
    z: float

    def to_dict(self) -> dict[str, float]:
        return {"x": self.x, "y": self.y, "z": self.z}

    @staticmethod
    def from_dict(name: str, data: Any) -> Vec3:
        obj = _obj(name, data)
        _no_unknown_keys(name, obj, ("x", "y", "z"))
        return Vec3(
            x=_finite(f"{name}.x", obj.get("x")),
            y=_finite(f"{name}.y", obj.get("y")),
            z=_finite(f"{name}.z", obj.get("z")),
        )


@dataclass
class Wire:
    """Straight wire segment chain from ``p1`` to ``p2``.

    ``radius_mm`` follows MMANA semantics: ``0`` = insulated link,
    negative = taper marker (absolute value used, M2c). Units follow the
    project unit mode (docs/NUMERICAL_CONVENTIONS.md §2): millimetres in
    ``"m"`` mode, free-space wavelengths in ``"lambda"`` mode. ``seg``
    stores the MMANA SEG code (full set, M2c: ``> 0`` manual uniform,
    ``0`` automatic uniform ≤ λ/DM2, ``-1/-2/-3`` tapering both ends /
    start / end; default ``-1`` = MMANA's recommended tapering).
    """

    id: int
    p1: Vec3
    p2: Vec3
    radius_mm: float
    seg: int = -1
    seg_expr: dict[str, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "p1": self.p1.to_dict(),
            "p2": self.p2.to_dict(),
            "radius_mm": self.radius_mm,
            "seg": self.seg,
        }
        if self.seg_expr is not None:
            out["seg_expr"] = dict(self.seg_expr)
        return out

    @staticmethod
    def from_dict(name: str, data: Any) -> Wire:
        obj = _obj(name, data)
        allowed = ("id", "p1", "p2", "radius_mm", "seg", "seg_expr")
        _no_unknown_keys(name, obj, allowed)
        wire_id = _int(f"{name}.id", obj.get("id"), minimum=1)
        seg_expr: dict[str, float] | None = None
        if "seg_expr" in obj and obj["seg_expr"] is not None:
            expr = _obj(f"{name}.seg_expr", obj["seg_expr"])
            _no_unknown_keys(f"{name}.seg_expr", expr, SEG_EXPR_KEYS)
            seg_expr = {k: _positive(f"{name}.seg_expr.{k}", v) for k, v in expr.items()}
        return Wire(
            id=wire_id,
            p1=Vec3.from_dict(f"{name}.p1", obj.get("p1")),
            p2=Vec3.from_dict(f"{name}.p2", obj.get("p2")),
            radius_mm=_finite(f"{name}.radius_mm", obj.get("radius_mm")),
            seg=_int(f"{name}.seg", obj.get("seg", -1)),
            seg_expr=seg_expr,
        )

    @property
    def is_zero_length(self) -> bool:
        return (
            self.p1.x == self.p2.x
            and self.p1.y == self.p2.y
            and self.p1.z == self.p2.z
        )


@dataclass
class Source:
    """Delta-gap excitation at a pulse position of a wire.

    ``pulse`` uses the MMANA convention ``W#C/B/E<offset>`` stored without
    the wire number: ``C`` (center) / ``B`` (begin) / ``E`` (end) + offset.
    """

    wire: int
    pulse: str = "C0"
    voltage_v: float = 1.0
    phase_deg: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "wire": self.wire,
            "pulse": self.pulse,
            "voltage_v": self.voltage_v,
            "phase_deg": self.phase_deg,
        }

    @staticmethod
    def from_dict(name: str, data: Any) -> Source:
        obj = _obj(name, data)
        _no_unknown_keys(name, obj, ("wire", "pulse", "voltage_v", "phase_deg"))
        pulse = _str(f"{name}.pulse", obj.get("pulse", "C0"))
        if not PULSE_RE.fullmatch(pulse):
            raise ProjectFileError(
                f"{name}.pulse: {pulse!r} does not match C/B/E + signed offset"
            )
        voltage = _finite(f"{name}.voltage_v", obj.get("voltage_v", 1.0))
        if voltage == 0.0:
            raise ProjectFileError(f"{name}.voltage_v: must be non-zero")
        return Source(
            wire=_int(f"{name}.wire", obj.get("wire"), minimum=1),
            pulse=pulse,
            voltage_v=voltage,
            phase_deg=_finite(f"{name}.phase_deg", obj.get("phase_deg", 0.0)),
        )


@dataclass
class Load:
    """Lumped load at a pulse position of a wire.

    Kinds (docs/FILE_FORMATS.md §1): ``rlc`` (series R-L-C), ``trap``
    (parallel L‖C with Q, MMANA LC trap), ``rjx`` (R + jX), ``laplace``
    (rational S-parameter load, Z(s) = A(s)/B(s)).
    """

    kind: str
    wire: int
    pulse: str
    params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "wire": self.wire,
            "pulse": self.pulse,
            "params": dict(self.params),
        }

    @staticmethod
    def from_dict(name: str, data: Any) -> Load:
        obj = _obj(name, data)
        _no_unknown_keys(name, obj, ("kind", "wire", "pulse", "params"))
        kind = _enum(f"{name}.kind", obj.get("kind"), LOAD_KINDS)
        wire = _int(f"{name}.wire", obj.get("wire"), minimum=1)
        pulse = _str(f"{name}.pulse", obj.get("pulse"))
        if not PULSE_RE.fullmatch(pulse):
            raise ProjectFileError(
                f"{name}.pulse: {pulse!r} does not match C/B/E + signed offset"
            )
        params = _obj(f"{name}.params", obj.get("params", {}))
        _validate_load_params(f"{name}.params", kind, params)
        return Load(kind=kind, wire=wire, pulse=pulse, params=dict(params))


def _validate_load_params(name: str, kind: str, params: dict[str, Any]) -> None:
    if kind == "rlc":
        _no_unknown_keys(name, params, ("r_ohm", "l_h", "c_f"))
        for key in ("r_ohm", "l_h", "c_f"):
            _nonneg(f"{name}.{key}", params.get(key, 0.0))
        if not any(float(params.get(key, 0.0)) != 0.0 for key in ("r_ohm", "l_h", "c_f")):
            raise ProjectFileError(f"{name}: rlc load needs at least one non-zero element")
    elif kind == "trap":
        _no_unknown_keys(name, params, ("l_uh", "c_pf", "q"))
        _positive(f"{name}.l_uh", params.get("l_uh"))
        _positive(f"{name}.c_pf", params.get("c_pf"))
        _nonneg(f"{name}.q", params.get("q", 0.0))
    elif kind == "rjx":
        _no_unknown_keys(name, params, ("r_ohm", "x_ohm"))
        _finite(f"{name}.r_ohm", params.get("r_ohm"))
        _finite(f"{name}.x_ohm", params.get("x_ohm"))
    elif kind == "laplace":
        _no_unknown_keys(name, params, ("a", "b"))
        for key in ("a", "b"):
            coeff = params.get(key)
            if not isinstance(coeff, list) or not coeff:
                raise ProjectFileError(f"{name}.{key}: expected a non-empty list")
            for i, c in enumerate(coeff):
                _finite(f"{name}.{key}[{i}]", c)


@dataclass
class GroundSpec:
    """Ground model: ``free`` (no ground), ``perfect`` (PEC image theory),
    or ``real`` (half-space layers, solver support M2).

    ``free`` requires an empty ``layers`` list (contradiction guard, M1).
    ``add_height_m`` / ``virtual_ground`` are schema-legal but not applied
    by the M1 reference solver (honest refusal, M2).
    """

    mode: str = "real"
    layers: list[dict[str, float]] = field(
        default_factory=lambda: [{"eps": 5.0, "sigma_ms_per_m": 5.0}]
    )
    add_height_m: float = 0.0
    virtual_ground: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "layers": [dict(layer) for layer in self.layers],
            "add_height_m": self.add_height_m,
            "virtual_ground": self.virtual_ground,
        }

    @staticmethod
    def from_dict(name: str, data: Any) -> GroundSpec:
        obj = _obj(name, data)
        _no_unknown_keys(name, obj, ("mode", "layers", "add_height_m", "virtual_ground"))
        mode = _enum(f"{name}.mode", obj.get("mode", "real"), GROUND_MODES)
        raw_layers = obj.get("layers", [])
        if not isinstance(raw_layers, list):
            raise ProjectFileError(f"{name}.layers: expected a list")
        layers: list[dict[str, float]] = []
        for i, raw in enumerate(raw_layers):
            lname = f"{name}.layers[{i}]"
            lob = _obj(lname, raw)
            _no_unknown_keys(lname, lob, ("eps", "sigma_ms_per_m"))
            layers.append(
                {
                    "eps": _positive(f"{lname}.eps", lob.get("eps")),
                    "sigma_ms_per_m": _nonneg(
                        f"{lname}.sigma_ms_per_m", lob.get("sigma_ms_per_m", 0.0)
                    ),
                }
            )
        if mode == "real" and not layers:
            raise ProjectFileError(f"{name}: real-ground mode requires at least one layer")
        if mode in ("free", "perfect") and layers:
            raise ProjectFileError(
                f"{name}: {mode!r} ground mode requires an empty layers list"
            )
        return GroundSpec(
            mode=mode,
            layers=layers,
            add_height_m=_nonneg(f"{name}.add_height_m", obj.get("add_height_m", 0.0)),
            virtual_ground=_bool(f"{name}.virtual_ground", obj.get("virtual_ground", False)),
        )


@dataclass
class SolveSetup:
    """Solver-agnostic setup: SWR reference, F/B rear sector, segmentation defaults."""

    zref_ohm: float = 50.0
    fb_rear_sector_deg: float = 120.0
    seg_defaults: dict[str, Any] = field(
        default_factory=lambda: {"mode": "taper", "dm1": 200.0, "dm2": 20.0, "sc": 2.0, "ec": 1}
    )
    ground_impedance_mode: str = "pec"
    wire_conductivity_s_per_m: float | None = None
    limits: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "zref_ohm": self.zref_ohm,
            "fb_rear_sector_deg": self.fb_rear_sector_deg,
            "seg_defaults": dict(self.seg_defaults),
            "ground_impedance_mode": self.ground_impedance_mode,
        }
        if self.wire_conductivity_s_per_m is not None:
            out["wire_conductivity_s_per_m"] = float(self.wire_conductivity_s_per_m)
        if self.limits:
            out["limits"] = [
                r.to_dict() if hasattr(r, "to_dict") else dict(r)
                for r in self.limits
            ]
        return out

    @staticmethod
    def from_dict(name: str, data: Any) -> SolveSetup:
        obj = _obj(name, data)
        _no_unknown_keys(
            name,
            obj,
            (
                "zref_ohm",
                "fb_rear_sector_deg",
                "seg_defaults",
                "ground_impedance_mode",
                "wire_conductivity_s_per_m",
                "limits",
            ),
        )
        zref = _positive(f"{name}.zref_ohm", obj.get("zref_ohm", 50.0))
        fb = _finite(f"{name}.fb_rear_sector_deg", obj.get("fb_rear_sector_deg", 120.0))
        if not (0.0 < fb <= 360.0):
            raise ProjectFileError(f"{name}.fb_rear_sector_deg: expected in (0, 360], got {fb}")
        raw_seg = obj.get("seg_defaults")
        if raw_seg is None:
            raw_seg = {}
        seg = _validate_seg_defaults(f"{name}.seg_defaults", raw_seg)
        gim = _enum(
            f"{name}.ground_impedance_mode",
            obj.get("ground_impedance_mode", "pec"),
            GROUND_IMPEDANCE_MODES,
        )
        raw_sig = obj.get("wire_conductivity_s_per_m")
        wire_sig = (
            None
            if raw_sig is None
            else _positive(f"{name}.wire_conductivity_s_per_m", raw_sig)
        )
        raw_limits = obj.get("limits")
        limits_out: list[dict[str, Any]] = []
        if raw_limits is not None:
            from ..analysis.limits import parse_limits

            limits_out = [r.to_dict() for r in parse_limits(raw_limits)]
        return SolveSetup(
            zref_ohm=zref,
            fb_rear_sector_deg=fb,
            seg_defaults=seg,
            ground_impedance_mode=gim,
            wire_conductivity_s_per_m=wire_sig,
            limits=limits_out,
        )


def _validate_seg_defaults(name: str, value: Any) -> dict[str, Any]:
    obj = _obj(name, value)
    _no_unknown_keys(name, obj, ("mode", "dm1", "dm2", "sc", "ec"))
    mode = _enum(f"{name}.mode", obj.get("mode", "taper"), SEG_MODES)
    out: dict[str, Any] = {"mode": mode}
    for key in ("dm1", "dm2", "sc"):
        if key in obj:
            out[key] = _positive(f"{name}.{key}", obj[key])
    if "ec" in obj:
        out["ec"] = _int(f"{name}.ec", obj["ec"], minimum=0)
    return out


@dataclass
class ProjectMeta:
    """Project metadata: name, unit mode, design frequency."""

    name: str
    unit_mode: str
    freq_hz: float
    created: str = ""
    emfieldbench_version: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "unit_mode": self.unit_mode,
            "freq_hz": self.freq_hz,
            "created": self.created,
            "emfieldbench_version": self.emfieldbench_version,
        }

    @staticmethod
    def from_dict(name: str, data: Any) -> ProjectMeta:
        obj = _obj(name, data)
        _no_unknown_keys(
            name,
            obj,
            (
                "name",
                "unit_mode",
                "freq_hz",
                "created",
                "emfieldbench_version",
                "antfieldbench_version",
            ),
        )
        ver_raw = obj.get("emfieldbench_version", obj.get("antfieldbench_version", ""))
        return ProjectMeta(
            name=_nonempty_str(f"{name}.name", obj.get("name")),
            unit_mode=_enum(f"{name}.unit_mode", obj.get("unit_mode"), UNIT_MODES),
            freq_hz=_positive(f"{name}.freq_hz", obj.get("freq_hz")),
            created=_str(f"{name}.created", obj.get("created", "")),
            emfieldbench_version=_str(f"{name}.emfieldbench_version", ver_raw),
        )


@dataclass
class SurfaceSubstrateSpec:
    """Additive dielectric body or planar multilayer substrate specification (AFB-15).

    Attached optionally to :class:`SurfaceSpec` (omitted when ``None`` so all
    legacy PEC-in-air project files and model hashes stay bit-exact unchanged).
    """

    model: str  # "multilayer_25d" | "pmchwt_3d"
    material: str = "rogers_rt5880"
    layers: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "model": str(self.model),
            "material": str(self.material),
            "layers": [
                {
                    **(
                        {"name": str(layer["name"])}
                        if layer.get("name")
                        else {}
                    ),
                    "thickness_m": float(layer["thickness_m"]),
                    "eps_r": float(layer["eps_r"]),
                    "tan_delta": float(layer.get("tan_delta", 0.0)),
                    "mu_r": float(layer.get("mu_r", 1.0)),
                }
                for layer in self.layers
            ],
        }
        return out

    @staticmethod
    def from_dict(name: str, data: Any) -> SurfaceSubstrateSpec:
        obj = _obj(name, data)
        _no_unknown_keys(name, obj, ("model", "material", "layers"))
        model = _enum(f"{name}.model", obj.get("model"), SUBSTRATE_MODELS)
        material = _nonempty_str(f"{name}.material", obj.get("material", "custom"))
        raw_layers = obj.get("layers")
        if not isinstance(raw_layers, list) or not raw_layers:
            raise ProjectFileError(f"{name}.layers: expected a non-empty list")
        layers: list[dict[str, Any]] = []
        for i, raw in enumerate(raw_layers):
            lname = f"{name}.layers[{i}]"
            lob = _obj(lname, raw)
            _no_unknown_keys(lname, lob, ("name", "thickness_m", "eps_r", "tan_delta", "mu_r"))
            eps_r = _finite(f"{lname}.eps_r", lob.get("eps_r"))
            if eps_r < 1.0:
                raise ProjectFileError(f"{lname}.eps_r: expected >= 1.0, got {eps_r}")
            mu_r = _finite(f"{lname}.mu_r", lob.get("mu_r", 1.0))
            if mu_r < 1.0:
                raise ProjectFileError(f"{lname}.mu_r: expected >= 1.0, got {mu_r}")
            entry: dict[str, Any] = {
                "thickness_m": _positive(f"{lname}.thickness_m", lob.get("thickness_m")),
                "eps_r": eps_r,
                "tan_delta": _nonneg(f"{lname}.tan_delta", lob.get("tan_delta", 0.0)),
                "mu_r": mu_r,
            }
            if lob.get("name") is not None:
                entry["name"] = _str(f"{lname}.name", lob["name"])
            layers.append(entry)
        return SurfaceSubstrateSpec(model=model, material=material, layers=layers)

    def to_layer_specs(self) -> tuple[Any, ...]:
        """Convert to immutable :class:`SubstrateLayerSpec` tuple for solver core."""
        from ..formulation.materials import SubstrateLayerSpec

        return tuple(
            SubstrateLayerSpec(
                thickness_m=float(layer["thickness_m"]),
                eps_r=float(layer["eps_r"]),
                tan_delta=float(layer.get("tan_delta", 0.0)),
                mu_r=float(layer.get("mu_r", 1.0)),
                name=str(layer.get("name", "")),
            )
            for layer in self.layers
        )


@dataclass
class SurfaceSpec:
    """Solid 3D metallic surface antenna specification (RWG MoM / AFB-15 Dielectric).

    Supports the 24 parametric built-in templates (``SURFACE_TEMPLATES``) as
    well as imported external CAD meshes (``template == "imported_mesh"``,
    AFB-11). Optional ``substrate`` attaches a 2.5D multilayer planar dielectric
    stackup or 3D homogeneous PMCHWT dielectric medium (AFB-15). All length
    entries in ``params`` are stored in SI metres; angular entries in degrees;
    dimensionless fractions as floats. ``offset_m`` and ``rotation_deg`` store
    rigid-body translation [m] and Roll/Pitch/Yaw rotation [deg] applied around
    the surface bounding-box center.
    """

    template: str
    params: dict[str, float] = field(default_factory=dict)
    offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    source_format: str | None = None
    unit_scale_m: float | None = None
    vertices_m: list[list[float]] | None = None
    triangles: list[list[int]] | None = None
    vertices_b64: str | None = None
    triangles_b64: str | None = None
    feeds: list[dict[str, Any]] | None = None
    substrate: SurfaceSubstrateSpec | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"template": self.template}
        if self.template != IMPORTED_MESH_TEMPLATE or self.params:
            out["params"] = {k: float(v) for k, v in sorted(self.params.items())}
        if self.template == IMPORTED_MESH_TEMPLATE:
            if self.source_format is not None:
                out["source_format"] = str(self.source_format)
            if self.unit_scale_m is not None:
                out["unit_scale_m"] = float(self.unit_scale_m)
            if self.vertices_b64 is not None:
                out["vertices_b64"] = str(self.vertices_b64)
            elif self.vertices_m is not None:
                out["vertices_m"] = [
                    [float(c) for c in v] for v in self.vertices_m
                ]
            if self.triangles_b64 is not None:
                out["triangles_b64"] = str(self.triangles_b64)
            elif self.triangles is not None:
                out["triangles"] = [
                    [int(idx) for idx in tri] for tri in self.triangles
                ]
            if self.feeds is not None:
                out["feeds"] = [
                    {
                        "edge_idx": int(f["edge_idx"]),
                        "voltage_v": float(f.get("voltage_v", 1.0)),
                        "phase_deg": float(f.get("phase_deg", 0.0)),
                    }
                    for f in self.feeds
                ]
        if any(abs(float(x)) > 0.0 for x in self.offset_m):
            out["offset_m"] = [float(x) for x in self.offset_m]
        if any(abs(float(x)) > 0.0 for x in self.rotation_deg):
            out["rotation_deg"] = [float(x) for x in self.rotation_deg]
        if self.substrate is not None:
            out["substrate"] = self.substrate.to_dict()
        return out

    @staticmethod
    def from_dict(name: str, data: Any) -> SurfaceSpec:
        obj = _obj(name, data)
        tpl = _enum(f"{name}.template", obj.get("template"), ALL_SURFACE_TEMPLATES)
        if tpl == IMPORTED_MESH_TEMPLATE:
            _no_unknown_keys(
                name,
                obj,
                (
                    "template",
                    "params",
                    "offset_m",
                    "rotation_deg",
                    "source_format",
                    "unit_scale_m",
                    "vertices_m",
                    "triangles",
                    "vertices_b64",
                    "triangles_b64",
                    "feeds",
                    "substrate",
                ),
            )
        else:
            _no_unknown_keys(
                name, obj, ("template", "params", "offset_m", "rotation_deg", "substrate")
            )
        raw_p = obj.get("params", {})
        p_obj = _obj(f"{name}.params", raw_p)
        params: dict[str, float] = {}
        for k, v in p_obj.items():
            if not isinstance(k, str) or not k.strip():
                raise ProjectFileError(
                    f"{name}.params: parameter keys must be non-empty strings"
                )
            params[k] = _finite(f"{name}.params.{k}", v)

        def _vec3_tuple(field_name: str) -> tuple[float, float, float]:
            raw = obj.get(field_name)
            if raw is None:
                return (0.0, 0.0, 0.0)
            if not isinstance(raw, (list, tuple)) or len(raw) != 3:
                raise ProjectFileError(
                    f"{name}.{field_name}: expected a 3-element list"
                )
            return (
                _finite(f"{name}.{field_name}[0]", raw[0]),
                _finite(f"{name}.{field_name}[1]", raw[1]),
                _finite(f"{name}.{field_name}[2]", raw[2]),
            )

        source_format: str | None = None
        unit_scale_m: float | None = None
        vertices_m: list[list[float]] | None = None
        triangles: list[list[int]] | None = None
        vertices_b64: str | None = None
        triangles_b64: str | None = None
        feeds: list[dict[str, Any]] | None = None

        if tpl == IMPORTED_MESH_TEMPLATE:
            if "source_format" in obj and obj["source_format"] is not None:
                source_format = _enum(
                    f"{name}.source_format",
                    obj["source_format"],
                    CAD_MESH_FORMATS,
                )
            if "unit_scale_m" in obj and obj["unit_scale_m"] is not None:
                unit_scale_m = _positive(
                    f"{name}.unit_scale_m", obj["unit_scale_m"]
                )
            if obj.get("vertices_b64") is not None:
                vertices_b64 = _nonempty_str(
                    f"{name}.vertices_b64", obj["vertices_b64"]
                )
            elif obj.get("vertices_m") is not None:
                raw_v = obj["vertices_m"]
                if not isinstance(raw_v, list) or not raw_v:
                    raise ProjectFileError(
                        f"{name}.vertices_m: expected a non-empty list of [x, y, z]"
                    )
                vertices_m = []
                for vi, pt in enumerate(raw_v):
                    if not isinstance(pt, (list, tuple)) or len(pt) != 3:
                        raise ProjectFileError(
                            f"{name}.vertices_m[{vi}]: expected [x, y, z]"
                        )
                    vertices_m.append(
                        [
                            _finite(f"{name}.vertices_m[{vi}][0]", pt[0]),
                            _finite(f"{name}.vertices_m[{vi}][1]", pt[1]),
                            _finite(f"{name}.vertices_m[{vi}][2]", pt[2]),
                        ]
                    )
            else:
                raise ProjectFileError(
                    f"{name}: imported_mesh requires 'vertices_m' or 'vertices_b64'"
                )

            if obj.get("triangles_b64") is not None:
                triangles_b64 = _nonempty_str(
                    f"{name}.triangles_b64", obj["triangles_b64"]
                )
            elif obj.get("triangles") is not None:
                raw_t = obj["triangles"]
                if not isinstance(raw_t, list) or not raw_t:
                    raise ProjectFileError(
                        f"{name}.triangles: expected a non-empty list of [i, j, k]"
                    )
                triangles = []
                for ti, tri in enumerate(raw_t):
                    if not isinstance(tri, (list, tuple)) or len(tri) != 3:
                        raise ProjectFileError(
                            f"{name}.triangles[{ti}]: expected [i, j, k]"
                        )
                    triangles.append(
                        [
                            _int(f"{name}.triangles[{ti}][0]", tri[0], minimum=0),
                            _int(f"{name}.triangles[{ti}][1]", tri[1], minimum=0),
                            _int(f"{name}.triangles[{ti}][2]", tri[2], minimum=0),
                        ]
                    )
            else:
                raise ProjectFileError(
                    f"{name}: imported_mesh requires 'triangles' or 'triangles_b64'"
                )

            raw_feeds = obj.get("feeds", [])
            if not isinstance(raw_feeds, list):
                raise ProjectFileError(f"{name}.feeds: expected a list")
            feeds = []
            for fi, raw_f in enumerate(raw_feeds):
                fobj = _obj(f"{name}.feeds[{fi}]", raw_f)
                _no_unknown_keys(
                    f"{name}.feeds[{fi}]",
                    fobj,
                    ("edge_idx", "voltage_v", "phase_deg"),
                )
                edge_idx = _int(
                    f"{name}.feeds[{fi}].edge_idx",
                    fobj.get("edge_idx"),
                    minimum=0,
                )
                volt = _finite(
                    f"{name}.feeds[{fi}].voltage_v",
                    fobj.get("voltage_v", 1.0),
                )
                if volt == 0.0:
                    raise ProjectFileError(
                        f"{name}.feeds[{fi}].voltage_v: must be non-zero"
                    )
                phase = _finite(
                    f"{name}.feeds[{fi}].phase_deg",
                    fobj.get("phase_deg", 0.0),
                )
                feeds.append(
                    {
                        "edge_idx": edge_idx,
                        "voltage_v": volt,
                        "phase_deg": phase,
                    }
                )

        raw_sub = obj.get("substrate")
        substrate = (
            None
            if raw_sub is None
            else SurfaceSubstrateSpec.from_dict(f"{name}.substrate", raw_sub)
        )

        return SurfaceSpec(
            template=tpl,
            params=params,
            offset_m=_vec3_tuple("offset_m"),
            rotation_deg=_vec3_tuple("rotation_deg"),
            source_format=source_format,
            unit_scale_m=unit_scale_m,
            vertices_m=vertices_m,
            triangles=triangles,
            vertices_b64=vertices_b64,
            triangles_b64=triangles_b64,
            feeds=feeds,
            substrate=substrate,
        )


@dataclass
class ParametricSpec:
    """Optional vector-curve generator metadata enabling dynamic
    re-tessellation of curved wire antennas without changing legacy hashes."""

    template: str
    design_freq_hz: float
    params: dict[str, Any] = field(default_factory=dict)
    scale: float = 1.0
    offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "template": self.template,
            "design_freq_hz": float(self.design_freq_hz),
            "params": dict(sorted(self.params.items())),
        }
        if abs(float(self.scale) - 1.0) > 1e-12:
            out["scale"] = float(self.scale)
        if any(v != 0.0 for v in self.offset_m):
            out["offset_m"] = [float(v) for v in self.offset_m]
        if any(v != 0.0 for v in self.rotation_deg):
            out["rotation_deg"] = [float(v) for v in self.rotation_deg]
        return out

    @staticmethod
    def from_dict(name: str, data: Any) -> ParametricSpec:
        obj = _obj(name, data)
        _no_unknown_keys(
            name,
            obj,
            ("template", "design_freq_hz", "params", "scale", "offset_m", "rotation_deg"),
        )
        template = _nonempty_str(f"{name}.template", obj.get("template"))
        design_freq_hz = _positive(f"{name}.design_freq_hz", obj.get("design_freq_hz"))
        raw_params = obj.get("params", {})
        params = dict(_obj(f"{name}.params", raw_params))
        scale = (
            1.0 if obj.get("scale") is None
            else _positive(f"{name}.scale", obj.get("scale"))
        )
        raw_off = obj.get("offset_m")
        if raw_off is None:
            offset_m = (0.0, 0.0, 0.0)
        else:
            if not isinstance(raw_off, list) or len(raw_off) != 3:
                raise ValueError(f"{name}.offset_m must be a list of 3 floats")
            offset_m = (
                _finite(f"{name}.offset_m[0]", raw_off[0]),
                _finite(f"{name}.offset_m[1]", raw_off[1]),
                _finite(f"{name}.offset_m[2]", raw_off[2]),
            )
        raw_rot = obj.get("rotation_deg")
        if raw_rot is None:
            rotation_deg = (0.0, 0.0, 0.0)
        else:
            if not isinstance(raw_rot, list) or len(raw_rot) != 3:
                raise ValueError(f"{name}.rotation_deg must be a list of 3 floats")
            rotation_deg = (
                _finite(f"{name}.rotation_deg[0]", raw_rot[0]),
                _finite(f"{name}.rotation_deg[1]", raw_rot[1]),
                _finite(f"{name}.rotation_deg[2]", raw_rot[2]),
            )
        return ParametricSpec(
            template=template,
            design_freq_hz=design_freq_hz,
            params=params,
            scale=scale,
            offset_m=offset_m,
            rotation_deg=rotation_deg,
        )


@dataclass
class AntennaModel:
    """One antenna: wires + sources + loads (PRO-style merge = n of these),
    or a parametric solid 3D metallic ``surface`` (RWG MoM)."""

    name: str
    wires: list[Wire]
    sources: list[Source] = field(default_factory=list)
    loads: list[Load] = field(default_factory=list)
    surface: SurfaceSpec | None = None
    parametric: ParametricSpec | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "wires": [w.to_dict() for w in self.wires],
            "sources": [s.to_dict() for s in self.sources],
            "loads": [ld.to_dict() for ld in self.loads],
        }
        if self.surface is not None:
            out["surface"] = self.surface.to_dict()
        if self.parametric is not None:
            out["parametric"] = self.parametric.to_dict()
        return out

    @staticmethod
    def from_dict(name: str, data: Any) -> AntennaModel:
        obj = _obj(name, data)
        _no_unknown_keys(
            name, obj, ("name", "wires", "sources", "loads", "surface", "parametric")
        )
        model_name = _nonempty_str(f"{name}.name", obj.get("name"))
        raw_surface = obj.get("surface")
        surface = (
            None
            if raw_surface is None
            else SurfaceSpec.from_dict(f"{name}.surface", raw_surface)
        )
        raw_p = obj.get("parametric")
        parametric = (
            None if raw_p is None else ParametricSpec.from_dict(f"{name}.parametric", raw_p)
        )
        raw_wires = obj.get("wires", [] if surface is not None else None)
        if not isinstance(raw_wires, list) or (
            not raw_wires and surface is None
        ):
            raise ProjectFileError(f"{name}.wires: expected a non-empty list")
        wires = [Wire.from_dict(f"{name}.wires[{i}]", w) for i, w in enumerate(raw_wires)]
        ids = [w.id for w in wires]
        if len(set(ids)) != len(ids):
            raise ProjectFileError(f"{name}.wires: duplicate wire ids {ids}")
        raw_sources = obj.get("sources", [])
        if not isinstance(raw_sources, list):
            raise ProjectFileError(f"{name}.sources: expected a list")
        sources = [Source.from_dict(f"{name}.sources[{i}]", s) for i, s in enumerate(raw_sources)]
        raw_loads = obj.get("loads", [])
        if not isinstance(raw_loads, list):
            raise ProjectFileError(f"{name}.loads: expected a list")
        loads = [Load.from_dict(f"{name}.loads[{i}]", ld) for i, ld in enumerate(raw_loads)]
        model = AntennaModel(
            name=model_name,
            wires=wires,
            sources=sources,
            loads=loads,
            surface=surface,
            parametric=parametric,
        )
        model._check_refs(name)
        return model

    def _check_refs(self, name: str) -> None:
        wire_ids = {w.id for w in self.wires}
        for i, src in enumerate(self.sources):
            if src.wire not in wire_ids:
                raise ProjectFileError(
                    f"{name}.sources[{i}]: wire {src.wire} does not exist in this antenna"
                )
        for i, ld in enumerate(self.loads):
            if ld.wire not in wire_ids:
                raise ProjectFileError(
                    f"{name}.loads[{i}]: wire {ld.wire} does not exist in this antenna"
                )


@dataclass
class AntennaDocument:
    """Root project object (schema ``emfieldbench/project@0.1``)."""

    meta: ProjectMeta
    ground: GroundSpec
    setup: SolveSetup
    antennas: list[AntennaModel]
    results: list[dict[str, Any]] = field(default_factory=list)
    optimizer_history: list[dict[str, Any]] = field(default_factory=list)
    head: dict[str, Any] = field(default_factory=lambda: {"branch": "main", "rev_id": None})
    branches: dict[str, str | None] = field(default_factory=lambda: {"main": None})
    revisions: dict[str, dict[str, Any]] = field(default_factory=dict)

    # -- serialization -------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "schema": SCHEMA_ID,
            "meta": self.meta.to_dict(),
            "ground": self.ground.to_dict(),
            "setup": self.setup.to_dict(),
            "antennas": [a.to_dict() for a in self.antennas],
            "results": [dict(r) for r in self.results],
            "optimizer_history": [dict(h) for h in self.optimizer_history],
        }
        has_rev_data = bool(self.revisions) or self.branches != {"main": None} or (
            self.head != {"branch": "main", "rev_id": None}
        )
        if has_rev_data:
            import copy

            out["head"] = dict(self.head)
            out["branches"] = dict(self.branches)
            out["revisions"] = copy.deepcopy(self.revisions)
        return out

    @staticmethod
    def from_dict(data: Any) -> AntennaDocument:
        obj = _obj("project", data)
        schema = _str("project.schema", obj.get("schema"))
        if schema.startswith(SCHEMA_PREFIX):
            major_raw = schema[len(SCHEMA_PREFIX):]
        elif schema.startswith(LEGACY_SCHEMA_PREFIX):
            major_raw = schema[len(LEGACY_SCHEMA_PREFIX):]
        else:
            raise ProjectFileError(
                f"project.schema: {schema!r} is not an EMFieldBench project schema"
            )
        ver_match = re.fullmatch(r"(\d+)\.(\d+)", major_raw)
        if ver_match is None:
            raise ProjectFileError(
                f"project.schema: bad version {major_raw!r} (expected MAJOR.MINOR)"
            )
        major = int(ver_match.group(1))
        if major not in SUPPORTED_SCHEMA_MAJORS:
            raise ProjectFileError(
                f"project.schema: major version {major} unsupported "
                f"(supported: {SUPPORTED_SCHEMA_MAJORS})"
            )
        _no_unknown_keys("project", obj, TOP_LEVEL_KEYS)
        for key in ("meta", "ground", "setup", "antennas"):
            if key not in obj:
                raise ProjectFileError(f"project: missing required section {key!r}")
        raw_antennas = obj["antennas"]
        if not isinstance(raw_antennas, list) or not raw_antennas:
            raise ProjectFileError("project.antennas: expected a non-empty list")
        antennas = [
            AntennaModel.from_dict(f"project.antennas[{i}]", a)
            for i, a in enumerate(raw_antennas)
        ]
        results = obj.get("results", [])
        history = obj.get("optimizer_history", [])
        for name, value in (("results", results), ("optimizer_history", history)):
            if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
                raise ProjectFileError(f"project.{name}: expected a list of objects")
        head_val: dict[str, Any] = {"branch": "main", "rev_id": None}
        branches_val: dict[str, str | None] = {"main": None}
        revisions_val: dict[str, dict[str, Any]] = {}
        if any(k in obj for k in ("head", "branches", "revisions")):
            from ..core.revisions import validate_revision_fields

            head_val, branches_val, revisions_val = validate_revision_fields(
                obj.get("head", head_val),
                obj.get("branches", branches_val),
                obj.get("revisions", revisions_val),
            )
        return AntennaDocument(
            meta=ProjectMeta.from_dict("project.meta", obj["meta"]),
            ground=GroundSpec.from_dict("project.ground", obj["ground"]),
            setup=SolveSetup.from_dict("project.setup", obj["setup"]),
            antennas=antennas,
            results=[dict(r) for r in results],
            optimizer_history=[dict(h) for h in history],
            head=head_val,
            branches=branches_val,
            revisions=revisions_val,
        )

    @property
    def has_surface(self) -> bool:
        """True if any antenna defines a solid 3D metallic surface mesh."""
        return any(a.surface is not None for a in self.antennas)

    @property
    def primary_surface(self) -> SurfaceSpec | None:
        """First solid 3D surface specification in this document, if any."""
        for a in self.antennas:
            if a.surface is not None:
                return a.surface
        return None

    @property
    def has_parametric(self) -> bool:
        return any(a.parametric is not None for a in self.antennas)

    @property
    def primary_parametric(self) -> ParametricSpec | None:
        for a in self.antennas:
            if a.parametric is not None:
                return a.parametric
        return None

    # -- model audit (CLI `check`) -------------------------------------------

    def audit(self) -> tuple[list[str], list[str]]:
        """Return (errors, warnings) for the loaded model.

        M0 scope: structural sanity only. Connectivity/junction graph,
        wire-crossing checks, and segmentation guards arrive at M2.
        """
        errors: list[str] = []
        warnings: list[str] = []
        for ai, antenna in enumerate(self.antennas):
            where = f"antennas[{ai}] ({antenna.name!r})"
            if antenna.surface is not None:
                from ..formulation.rwg_meshes import validate_surface_params

                for err in validate_surface_params(
                    antenna.surface.template, antenna.surface.params
                ):
                    errors.append(f"{where}: surface: {err}")
            seen: dict[tuple, int] = {}
            for wire in antenna.wires:
                if wire.is_zero_length:
                    errors.append(f"{where}: wire {wire.id} has zero length (p1 == p2)")
                p1_t = (wire.p1.x, wire.p1.y, wire.p1.z)
                p2_t = (wire.p2.x, wire.p2.y, wire.p2.z)
                endpoints = (p1_t, p2_t) if p1_t <= p2_t else (p2_t, p1_t)
                key = (*endpoints, abs(wire.radius_mm))
                if key in seen:
                    warnings.append(
                        f"{where}: wires {seen[key]} and {wire.id} are geometric duplicates"
                    )
                else:
                    seen[key] = wire.id
            if not antenna.sources and antenna.surface is None:
                warnings.append(f"{where}: no source defined — solve will fail at M1+")
        return errors, warnings

    def stats(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "antennas": len(self.antennas),
            "wires": sum(len(a.wires) for a in self.antennas),
            "sources": sum(len(a.sources) for a in self.antennas),
            "loads": sum(len(a.loads) for a in self.antennas),
            "results": len(self.results),
        }
        if self.has_surface:
            out["surfaces"] = sum(1 for a in self.antennas if a.surface is not None)
        return out
