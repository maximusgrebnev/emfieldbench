"""AntFieldBench document model — project schema v0 (``antfieldbench/project@0.1``).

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

SCHEMA_ID = "antfieldbench/project@0.1"
SCHEMA_PREFIX = "antfieldbench/project@"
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

    def to_dict(self) -> dict[str, Any]:
        return {
            "zref_ohm": self.zref_ohm,
            "fb_rear_sector_deg": self.fb_rear_sector_deg,
            "seg_defaults": dict(self.seg_defaults),
            "ground_impedance_mode": self.ground_impedance_mode,
        }

    @staticmethod
    def from_dict(name: str, data: Any) -> SolveSetup:
        obj = _obj(name, data)
        _no_unknown_keys(
            name, obj, ("zref_ohm", "fb_rear_sector_deg", "seg_defaults", "ground_impedance_mode")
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
        return SolveSetup(
            zref_ohm=zref, fb_rear_sector_deg=fb, seg_defaults=seg, ground_impedance_mode=gim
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
    antfieldbench_version: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "unit_mode": self.unit_mode,
            "freq_hz": self.freq_hz,
            "created": self.created,
            "antfieldbench_version": self.antfieldbench_version,
        }

    @staticmethod
    def from_dict(name: str, data: Any) -> ProjectMeta:
        obj = _obj(name, data)
        _no_unknown_keys(
            name, obj, ("name", "unit_mode", "freq_hz", "created", "antfieldbench_version")
        )
        return ProjectMeta(
            name=_nonempty_str(f"{name}.name", obj.get("name")),
            unit_mode=_enum(f"{name}.unit_mode", obj.get("unit_mode"), UNIT_MODES),
            freq_hz=_positive(f"{name}.freq_hz", obj.get("freq_hz")),
            created=_str(f"{name}.created", obj.get("created", "")),
            antfieldbench_version=_str(
                f"{name}.antfieldbench_version", obj.get("antfieldbench_version", "")
            ),
        )


@dataclass
class AntennaModel:
    """One antenna: wires + sources + loads (PRO-style merge = n of these)."""

    name: str
    wires: list[Wire]
    sources: list[Source] = field(default_factory=list)
    loads: list[Load] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "wires": [w.to_dict() for w in self.wires],
            "sources": [s.to_dict() for s in self.sources],
            "loads": [ld.to_dict() for ld in self.loads],
        }

    @staticmethod
    def from_dict(name: str, data: Any) -> AntennaModel:
        obj = _obj(name, data)
        _no_unknown_keys(name, obj, ("name", "wires", "sources", "loads"))
        model_name = _nonempty_str(f"{name}.name", obj.get("name"))
        raw_wires = obj.get("wires")
        if not isinstance(raw_wires, list) or not raw_wires:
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
        model = AntennaModel(name=model_name, wires=wires, sources=sources, loads=loads)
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
    """Root project object (schema ``antfieldbench/project@0.1``)."""

    meta: ProjectMeta
    ground: GroundSpec
    setup: SolveSetup
    antennas: list[AntennaModel]
    results: list[dict[str, Any]] = field(default_factory=list)
    optimizer_history: list[dict[str, Any]] = field(default_factory=list)

    # -- serialization -------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA_ID,
            "meta": self.meta.to_dict(),
            "ground": self.ground.to_dict(),
            "setup": self.setup.to_dict(),
            "antennas": [a.to_dict() for a in self.antennas],
            "results": [dict(r) for r in self.results],
            "optimizer_history": [dict(h) for h in self.optimizer_history],
        }

    @staticmethod
    def from_dict(data: Any) -> AntennaDocument:
        obj = _obj("project", data)
        schema = _str("project.schema", obj.get("schema"))
        if not schema.startswith(SCHEMA_PREFIX):
            raise ProjectFileError(
                f"project.schema: {schema!r} is not an AntFieldBench project schema"
            )
        major_raw = schema[len(SCHEMA_PREFIX):]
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
        return AntennaDocument(
            meta=ProjectMeta.from_dict("project.meta", obj["meta"]),
            ground=GroundSpec.from_dict("project.ground", obj["ground"]),
            setup=SolveSetup.from_dict("project.setup", obj["setup"]),
            antennas=antennas,
            results=[dict(r) for r in results],
            optimizer_history=[dict(h) for h in history],
        )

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
            if not antenna.sources:
                warnings.append(f"{where}: no source defined — solve will fail at M1+")
        return errors, warnings

    def stats(self) -> dict[str, Any]:
        return {
            "antennas": len(self.antennas),
            "wires": sum(len(a.wires) for a in self.antennas),
            "sources": sum(len(a.sources) for a in self.antennas),
            "loads": sum(len(a.loads) for a in self.antennas),
            "results": len(self.results),
        }
