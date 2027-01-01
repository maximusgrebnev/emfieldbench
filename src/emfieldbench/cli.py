"""EMFieldBench CLI (M1).

Exit codes (docs/CLI_REFERENCE.md):

- ``0`` success
- ``2`` validation / input / model error (``error: ...`` on stderr)
- ``3`` not implemented yet (milestone pending — see PLAN.md §7)
- ``130`` interrupted
- ``1`` unexpected internal error

M0 implemented ``new`` / ``check`` / ``info`` / ``gui``. M1 adds ``solve``
(dense CPU FP64 reference, formulation AFB-EFIE-PULSE-1.0) and ``bench``
(benchmark-card regression gates). M2a adds ``farfield`` / ``sweep`` /
``export`` (field engine + the FILE_FORMATS §4 CSV set, Touchstone, §5
field datasets). The near-field *engine* ships at M2a as library + tests;
its CLI window lands at M8. Remaining analysis commands are honest stubs
that name their milestone instead of pretending.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from . import __version__
from .fields.farfield import DEFAULT_AZIMUTH_STEP_DEG, DEFAULT_ZENITH_STEP_DEG
from .io.project import load_project, new_default_project, save_project
from .model.document import SCHEMA_ID, ProjectFileError
from .model.errors import ModelGuardError

#: commands not implemented at M2a -> milestone that delivers them (PLAN.md §7)
_PLANNED: dict[str, str] = {}

#: default benchmark-card directory (repo layout: <root>/benchmarks/cards)
_DEFAULT_CARDS_DIR = Path(__file__).resolve().parents[2] / "benchmarks" / "cards"


def _err(message: str) -> None:
    print(f"error: {message}", file=sys.stderr)


def _stub(command: str, args: argparse.Namespace) -> int:
    milestone = _PLANNED[command]
    _err(f"'{command}' is not implemented yet (planned: {milestone} — see PLAN.md §7)")
    return 3


# ---------------------------------------------------------------------------
# implemented commands
# ---------------------------------------------------------------------------

def cmd_new(args: argparse.Namespace) -> int:
    path = Path(args.path)
    if path.exists() and not args.force:
        _err(f"{path} already exists (use --force to overwrite)")
        return 2
    try:
        doc = new_default_project(name=args.name, freq_hz=args.freq, unit_mode=args.unit)
        doc.meta.emfieldbench_version = __version__
        save_project(doc, path)
    except (ProjectFileError, OSError) as exc:
        _err(str(exc))
        return 2
    print(f"created {path} (schema {SCHEMA_ID})")
    return 0


def cmd_presets(args: argparse.Namespace) -> int:
    """M9s preset library: grouped built-ins + user-saved designs."""
    from . import presets as P
    from .model.hashing import document_model_hash

    store = args.store
    try:
        if args.action == "list":
            for group, items in P.grouped_presets(store):
                print(f"[{group}]")
                for e in items:
                    print(f"  {e['key']:22s} {e['preset_label']}")
            return 0
        if args.key is None:
            _err(f"{args.action} needs a preset key")
            return 2
        if args.action == "save" and not args.from_project:
            _err("save needs --from PROJECT")
            return 2
        if args.action == "show":
            entry = P.find_preset(args.key, store)
            if entry is None:
                _err(f"no preset {args.key!r}")
                return 2
            for f in ("title", "badge", "summary", "specs", "cli"):
                if entry.get(f):
                    print(f"{f}: {entry[f]}")
            return 0
        if args.action == "build":
            entry = P.find_preset(args.key, store)
            if entry is None:
                _err(f"no preset {args.key!r}")
                return 2
            doc = P.preset_document(entry)
            print(f"preset {entry['key']}: model hash "
                  f"{document_model_hash(doc)[:18]}…")
            if args.out:
                out = Path(args.out)
                if out.exists() and not args.force:
                    _err(f"{out} already exists (use --force)")
                    return 2
                doc.meta.emfieldbench_version = __version__
                save_project(doc, out)
                print(f"saved -> {out}")
            else:
                print("analysis only: nothing written (use --out OUT)")
            return 0
        if args.action == "save":
            doc = load_project(args.from_project)
            entry = P.save_user_preset(args.key, doc.to_dict(),
                                       summary=args.summary or "",
                                       path=store)
            print(f"saved user preset {entry['key']!r} "
                  f"(model hash {document_model_hash(doc)[:18]}…)")
            return 0
        # rm
        if P.delete_user_preset(args.key, store):
            print(f"deleted user preset {args.key!r}")
            return 0
        _err(f"cannot delete {args.key!r} (built-ins are protected; "
             "unknown keys are not deleted)")
        return 2
    except (ProjectFileError, OSError, ValueError, TypeError) as exc:
        _err(str(exc))
        return 2


def cmd_build(args: argparse.Namespace) -> int:
    """Parametric builders (M9i/M9j): guard-valid documents from templates."""
    from .model import builders

    path = Path(args.path)
    if path.exists() and not args.force:
        _err(f"{path} already exists (use --force to overwrite)")
        return 2
    # --seg omitted -> keep each builder's own odd default: blindly
    # passing taper (-1) could produce even-N wires with C pulses
    extra = {} if args.seg is None else {"seg": args.seg}
    try:
        if args.template == "dipole":
            kw_d: dict[str, Any] = {}
            if args.height is not None:
                kw_d["height_m"] = args.height
            if args.ground_mode != "free":
                kw_d["ground_mode"] = args.ground_mode
            doc = builders.build_dipole(
                args.freq, length_m=args.length,
                radius_mm=args.radius_mm, **extra, **kw_d,
                zref_ohm=args.zref)
        elif args.template == "loop":
            doc = builders.build_loop(
                args.freq, perimeter_lambda=args.perimeter_lambda,
                radius_mm=args.radius_mm, **extra,
                zref_ohm=args.zref)
        elif args.template == "vertical":
            doc = builders.build_vertical(
                args.freq, height_m=args.height,
                radius_mm=args.radius_mm, **extra,
                zref_ohm=args.zref)
        elif args.template in ("vquad", "triangle"):
            fn = (builders.build_vquad if args.template == "vquad"
                  else builders.build_triangle)
            doc = fn(args.freq, perimeter_lambda=args.perimeter_lambda,
                     radius_mm=args.radius_mm, **extra,
                     zref_ohm=args.zref)
        elif args.template == "fan":
            arms = []
            for raw in args.arm:
                parts = raw.split(":")
                if len(parts) != 2:
                    _err(f"--arm needs ANGLE:LEN, got {raw!r}")
                    return 2
                arms.append({"angle_deg": float(parts[0]),
                             "length": float(parts[1])})
            kw_f: dict[str, Any] = {}
            if args.height is not None:
                kw_f["height_m"] = args.height
            if args.ground_mode != "free":
                kw_f["ground_mode"] = args.ground_mode
            doc = builders.build_fan(args.freq, arms,
                                     radius_mm=args.radius_mm,
                                     **extra, **kw_f, zref_ohm=args.zref)
        elif args.template == "gp":
            doc = builders.build_gp(
                args.freq, n_radials=args.radials,
                radial_length_m=args.radial_length,
                feed_height_m=args.feed_height,
                height_m=args.height,
                radial_tilt_deg=args.tilt,
                radius_mm=args.radius_mm, **extra,
                zref_ohm=args.zref)
        elif args.template == "inverted_v":
            kw_iv: dict[str, Any] = {}
            if args.height is not None:
                kw_iv["height_m"] = args.height
            if args.ground_mode != "free":
                kw_iv["ground_mode"] = args.ground_mode
            doc = builders.build_inverted_v(
                args.freq, leg_length_m=args.leg_length,
                included_angle_deg=args.included_angle,
                radius_mm=args.radius_mm, **extra, **kw_iv,
                zref_ohm=args.zref)
        elif args.template == "inverted_l":
            if args.height is None or args.top is None:
                _err("inverted_l needs --height and --top "
                     "(no default: resonance depends on the H:T split)")
                return 2
            doc = builders.build_inverted_l(
                args.freq, height_m=args.height, top_m=args.top,
                radius_mm=args.radius_mm, **extra,
                zref_ohm=args.zref)
        elif args.template == "moxon":
            doc = builders.build_moxon(
                args.freq, radius_mm=args.radius_mm, **extra,
                zref_ohm=args.zref)
        elif args.template == "quad":
            kw_q: dict[str, Any] = {}
            if args.height is not None:
                kw_q["height_m"] = args.height
            if args.ground_mode != "free":
                kw_q["ground_mode"] = args.ground_mode
            doc = builders.build_quad(
                args.freq,
                spacing_lambda=(0.16 if args.spacing_lambda is None else args.spacing_lambda),
                radius_mm=args.radius_mm, **extra, **kw_q,
                zref_ohm=args.zref)
        elif args.template == "biquad":
            doc = builders.build_biquad(
                args.freq, n_ref_wires=args.ref_wires,
                radius_mm=args.radius_mm, **extra,
                zref_ohm=args.zref)
        elif args.template == "corner_reflector":
            doc = builders.build_corner_reflector(
                args.freq, wing_angle_deg=args.wing_angle,
                n_wires_per_wing=args.ref_wires,
                radius_mm=args.radius_mm, **extra,
                zref_ohm=args.zref)
        elif args.template == "circle":
            kw: dict[str, Any] = {}
            if args.radius_lambda is not None:
                kw["radius_lambda"] = args.radius_lambda
            if args.sides is not None:
                kw["sides"] = args.sides
            if args.plane is not None:
                kw["plane"] = args.plane
            doc = builders.build_circle(
                args.freq, radius_mm=args.radius_mm, **extra, **kw,
                zref_ohm=args.zref)
        elif args.template == "ellipse":
            kw = {}
            if args.rx_lambda is not None:
                kw["rx_lambda"] = args.rx_lambda
            if args.ry_lambda is not None:
                kw["ry_lambda"] = args.ry_lambda
            if args.sides is not None:
                kw["sides"] = args.sides
            if args.plane is not None:
                kw["plane"] = args.plane
            doc = builders.build_ellipse(
                args.freq, radius_mm=args.radius_mm, **extra, **kw,
                zref_ohm=args.zref)
        elif args.template == "star":
            kw = {}
            if args.points is not None:
                kw["points"] = args.points
            if args.r_outer_lambda is not None:
                kw["r_outer_lambda"] = args.r_outer_lambda
            if args.r_inner_lambda is not None:
                kw["r_inner_lambda"] = args.r_inner_lambda
            if args.plane is not None:
                kw["plane"] = args.plane
            if getattr(args, "phased", False):
                kw["phased"] = True
            doc = builders.build_star(
                args.freq, radius_mm=args.radius_mm, **extra, **kw,
                zref_ohm=args.zref)
        elif args.template == "spiral":
            kw = {}
            if args.turns is not None:
                kw["turns"] = args.turns
            if args.r_inner_lambda is not None:
                kw["r_inner_lambda"] = args.r_inner_lambda
            if args.r_outer_lambda is not None:
                kw["r_outer_lambda"] = args.r_outer_lambda
            if args.height_lambda is not None:
                kw["height_lambda"] = args.height_lambda
            if args.segs_per_turn is not None:
                kw["segs_per_turn"] = args.segs_per_turn
            if args.arm_mode is not None:
                kw["arm_mode"] = args.arm_mode
            if args.n_radials is not None:
                kw["n_radials"] = args.n_radials
            doc = builders.build_spiral(
                args.freq, radius_mm=args.radius_mm, **extra, **kw,
                zref_ohm=args.zref)
        elif args.template == "parabolic":
            kw = {}
            if args.diameter_lambda is not None:
                kw["diameter_lambda"] = args.diameter_lambda
            if args.focal_ratio is not None:
                kw["focal_ratio"] = args.focal_ratio
            if args.ribs is not None:
                kw["n_ribs"] = args.ribs
            if args.rings is not None:
                kw["n_rings"] = args.rings
            doc = builders.build_parabolic(
                args.freq, radius_mm=args.radius_mm, **extra, **kw,
                zref_ohm=args.zref)
        elif args.template == "conical":
            kw = {}
            if args.kind is not None:
                kw["kind"] = args.kind
            if args.ribs is not None:
                kw["n_ribs"] = args.ribs
            if args.height_lambda is not None:
                kw["height_lambda"] = args.height_lambda
            if args.radius_lambda is not None:
                kw["radius_lambda"] = args.radius_lambda
            doc = builders.build_conical(
                args.freq, radius_mm=args.radius_mm, **extra, **kw,
                zref_ohm=args.zref)
        elif args.template == "spherical":
            kw = {}
            if args.radius_lambda is not None:
                kw["radius_lambda"] = args.radius_lambda
            if args.meridians is not None:
                kw["n_meridians"] = args.meridians
            if args.rings is not None:
                kw["n_rings"] = args.rings
            doc = builders.build_spherical(
                args.freq, radius_mm=args.radius_mm, **extra, **kw,
                zref_ohm=args.zref)
        elif args.template == "vbeam":
            kw = {}
            if args.leg_lambda is not None:
                kw["leg_lambda"] = args.leg_lambda
            if args.apex_angle is not None:
                kw["apex_angle_deg"] = args.apex_angle
            if args.height_lambda is not None:
                kw["height_lambda"] = args.height_lambda
            if args.ground_mode != "free":
                kw["ground_mode"] = args.ground_mode
            doc = builders.build_vbeam(
                args.freq, radius_mm=args.radius_mm, **extra, **kw,
                zref_ohm=args.zref)
        elif args.template == "rhombic":
            kw = {}
            if args.leg_lambda is not None:
                kw["leg_lambda"] = args.leg_lambda
            if args.tilt_deg is not None:
                kw["tilt_deg"] = args.tilt_deg
            if args.height_lambda is not None:
                kw["height_lambda"] = args.height_lambda
            if args.rhombic_ground is not None:
                kw["ground_mode"] = args.rhombic_ground
            if args.load_ohm is not None:
                kw["load_ohm"] = args.load_ohm
            doc = builders.build_rhombic(
                args.freq, radius_mm=args.radius_mm, **extra, **kw,
                zref_ohm=args.zref)
        elif args.template == "collinear":
            kw = {}
            if args.bays is not None:
                kw["n_bays"] = args.bays
            if args.stub_lambda is not None:
                kw["stub_lambda"] = args.stub_lambda
            doc = builders.build_collinear(
                args.freq, radius_mm=args.radius_mm, **extra, **kw,
                zref_ohm=args.zref)
        elif args.template == "jpole":
            kw = {}
            if args.kind is not None:
                kw["kind"] = args.kind
            if args.stub_spacing_lambda is not None:
                kw["stub_spacing_lambda"] = args.stub_spacing_lambda
            if args.tap_height_lambda is not None:
                kw["tap_height_lambda"] = args.tap_height_lambda
            if args.stub_height_lambda is not None:
                kw["stub_height_lambda"] = args.stub_height_lambda
            if args.radiator_height_lambda is not None:
                kw["radiator_height_lambda"] = args.radiator_height_lambda
            doc = builders.build_jpole(
                args.freq, radius_mm=args.radius_mm, **extra, **kw,
                zref_ohm=args.zref)
        elif args.template == "folded_dipole":
            kw = {}
            if args.length_lambda is not None:
                kw["length_lambda"] = args.length_lambda
            if args.spacing_lambda is not None:
                kw["spacing_lambda"] = args.spacing_lambda
            doc = builders.build_folded_dipole(
                args.freq, radius_mm=args.radius_mm, **extra, **kw,
                zref_ohm=args.zref)
        elif args.template == "ocfd":
            kw = {}
            if args.length_lambda is not None:
                kw["length_lambda"] = args.length_lambda
            if args.feed_fraction is not None:
                kw["feed_fraction"] = args.feed_fraction
            if args.height is not None:
                kw["height_m"] = args.height
            if args.ground_mode != "free":
                kw["ground_mode"] = args.ground_mode
            doc = builders.build_ocfd(
                args.freq, radius_mm=args.radius_mm, **extra, **kw,
                zref_ohm=args.zref)
        elif args.template == "lpda":
            kw = {}
            if args.n_elements is not None:
                kw["n_elements"] = args.n_elements
            if args.tau is not None:
                kw["tau"] = args.tau
            if args.sigma is not None:
                kw["sigma"] = args.sigma
            if args.boom_spacing_lambda is not None:
                kw["boom_spacing_lambda"] = args.boom_spacing_lambda
            if args.lead_lambda is not None:
                kw["lead_lambda"] = args.lead_lambda
            doc = builders.build_lpda(
                args.freq, radius_mm=args.radius_mm, **extra, **kw,
                zref_ohm=args.zref)
        elif args.template == "qfh":
            kw = {}
            if args.turns is not None:
                kw["turns"] = args.turns
            if args.dh_ratio is not None:
                kw["diameter_height_ratio"] = args.dh_ratio
            if args.loop_length_lambda is not None:
                kw["loop_length_lambda"] = args.loop_length_lambda
            if args.segs_per_helix is not None:
                kw["segs_per_helix"] = args.segs_per_helix
            if args.wind_sense is not None:
                kw["wind_sense"] = args.wind_sense
            doc = builders.build_qfh(
                args.freq, radius_mm=args.radius_mm, **extra, **kw,
                zref_ohm=args.zref)
        elif args.template == "cloverleaf":
            kw = {}
            if args.lobes is not None:
                kw["n_lobes"] = args.lobes
            if args.lobe_perimeter_lambda is not None:
                kw["lobe_perimeter_lambda"] = args.lobe_perimeter_lambda
            if args.tilt_deg is not None:
                kw["tilt_deg"] = args.tilt_deg
            if args.alpha_deg is not None:
                kw["alpha_deg"] = args.alpha_deg
            if args.gap_lambda is not None:
                kw["gap_lambda"] = args.gap_lambda
            if args.segs_arc is not None:
                kw["segs_arc"] = args.segs_arc
            doc = builders.build_cloverleaf(
                args.freq, radius_mm=args.radius_mm, **extra, **kw,
                zref_ohm=args.zref)
        elif args.template == "phased_array":
            kw = {}
            if args.architecture is not None:
                kw["architecture"] = args.architecture
            if args.nx is not None:
                kw["nx"] = args.nx
            if args.ny is not None:
                kw["ny"] = args.ny
            if args.dx_lambda is not None:
                kw["dx_lambda"] = args.dx_lambda
            if args.dy_lambda is not None:
                kw["dy_lambda"] = args.dy_lambda
            if args.steer_az is not None:
                kw["steer_az_deg"] = args.steer_az
            if args.steer_el is not None:
                kw["steer_el_deg"] = args.steer_el
            if args.null_az is not None:
                kw["null_az_deg"] = args.null_az
            if args.taper is not None:
                kw["taper"] = args.taper
            if args.no_reflector:
                kw["reflector"] = False
            if args.plane is not None:
                kw["plane"] = args.plane
            if args.element_length_lambda is not None:
                kw["element_length_lambda"] = args.element_length_lambda
            if args.ground_mode != "free":
                kw["ground_mode"] = args.ground_mode
            doc = builders.build_phased_array(
                args.freq, radius_mm=args.radius_mm, **extra, **kw,
                zref_ohm=args.zref)
        elif args.template == "reflectarray":
            kw = {}
            if args.nx is not None:
                kw["nx"] = args.nx
            if args.ny is not None:
                kw["ny"] = args.ny
            if args.spacing_lambda is not None:
                kw["spacing_lambda"] = args.spacing_lambda
            if args.focal_lambda is not None:
                kw["focal_lambda"] = args.focal_lambda
            if args.steer_az is not None:
                kw["steer_az_deg"] = args.steer_az
            if args.steer_el is not None:
                kw["steer_el_deg"] = args.steer_el
            doc = builders.build_reflectarray(
                args.freq, radius_mm=args.radius_mm, **extra, **kw,
                zref_ohm=args.zref)
        elif args.template == "surface":
            s_params: dict[str, float] = {}
            for raw in args.surface_param:
                if "=" not in raw:
                    _err(f"--surface-param needs KEY=VAL, got {raw!r}")
                    return 2
                k, _, v = raw.partition("=")
                s_params[k.strip()] = float(v.strip())
            sub_dict: dict[str, Any] | None = None
            raw_sub_layers = list(getattr(args, "substrate_layer", None) or [])
            if (
                args.substrate_model is not None
                or args.substrate_material is not None
                or args.eps_r is not None
                or raw_sub_layers
            ):
                from .formulation.materials import find_material

                mat_key = args.substrate_material or "custom"
                mat_entry = find_material(mat_key)
                sub_model = args.substrate_model or (
                    "pmchwt_3d" if args.surface_kind == "dielectric_dra" else "multilayer_25d"
                )
                if raw_sub_layers:
                    parsed_layers: list[dict[str, Any]] = []
                    for spec_s in raw_sub_layers:
                        bits = spec_s.split(":")
                        if len(bits) not in (3, 4):
                            _err(
                                "--substrate-layer expects H_MM:EPS_R:TAN_DELTA[:NAME], "
                                f"got {spec_s!r}"
                            )
                            return 2
                        l_entry: dict[str, Any] = {
                            "thickness_m": round(float(bits[0]) * 1.0e-3, 9),
                            "eps_r": float(bits[1]),
                            "tan_delta": float(bits[2]),
                            "mu_r": 1.0,
                        }
                        if len(bits) == 4 and bits[3].strip():
                            l_entry["name"] = bits[3].strip()
                        parsed_layers.append(l_entry)
                    sub_dict = {
                        "model": sub_model,
                        "material": mat_entry.key if mat_entry is not None else mat_key,
                        "layers": parsed_layers,
                    }
                else:
                    eps_r_v = (
                        float(args.eps_r)
                        if args.eps_r is not None
                        else (float(mat_entry.eps_r) if mat_entry is not None else 2.2)
                    )
                    td_v = (
                        float(args.tan_delta)
                        if args.tan_delta is not None
                        else (float(mat_entry.tan_delta) if mat_entry is not None else 0.0)
                    )
                    h_mm_v = (
                        float(args.substrate_h_mm)
                        if args.substrate_h_mm is not None
                        else (
                            float(s_params.get("height_m", 0.0)) * 1000.0
                            if s_params.get("height_m")
                            else (
                                float(mat_entry.default_thickness_mm)
                                if mat_entry is not None
                                else 1.575
                            )
                        )
                    )
                    sub_dict = {
                        "model": sub_model,
                        "material": mat_entry.key if mat_entry is not None else mat_key,
                        "layers": [
                            {
                                "thickness_m": round(h_mm_v * 1.0e-3, 9),
                                "eps_r": eps_r_v,
                                "tan_delta": td_v,
                                "mu_r": 1.0,
                            }
                        ],
                    }
            doc = builders.build_surface(
                args.freq,
                kind=args.surface_kind,
                params=s_params or None,
                ground_mode=args.ground_mode,
                zref_ohm=args.zref,
                wire_conductivity_s_per_m=args.conductivity,
                substrate=sub_dict,
            )
        elif args.template == "aesa-custom":
            from .analysis.array_taper import estimate_aesa_footprint

            pitch_m = (
                float(args.pitch_mm) * 1e-3 if args.pitch_mm is not None else None
            )
            rings_val = int(args.rings) if args.rings is not None else 4
            taper_val = args.taper or "taylor"
            if taper_val == "cosine":
                taper_val = "cosine_pedestal"
            doc = builders.build_custom_aesa(
                args.freq,
                lattice=args.lattice,
                rings=rings_val,
                pitch_m=pitch_m,
                element_type=args.element_type,
                taper_type=taper_val,
                taylor_sll_db=float(args.sll),
                taylor_nbar=int(args.nbar),
                scan_theta_deg=float(args.scan_theta),
                scan_phi_deg=float(args.scan_phi),
                pol=args.pol,
                port_mode=args.port_mode,
                mesh_subdiv=int(args.subdiv),
                zref_ohm=args.zref,
                ground_mode=args.ground_mode,
            )
            eff_pitch = (
                pitch_m
                if pitch_m is not None
                else float(doc.primary_surface.params["pitch_m"])
            )
            fp = estimate_aesa_footprint(
                lattice=args.lattice,
                rings=rings_val,
                pitch_m=eff_pitch,
                freq_hz=args.freq,
                scan_theta_deg=float(args.scan_theta),
                mesh_subdiv=int(args.subdiv),
                element_type=args.element_type,
            )
            print(
                f"aesa-custom: {fp['n_elements']} el ({args.lattice}, {rings_val} rings) "
                f"~{fp['est_rwg_edges']} RWG edges, ~{fp['est_ram_mb']:.1f} MB FP64"
            )
            if fp["grating_lobe_warning"]:
                print(
                    f"  warning: pitch {eff_pitch * 1e3:.2f} mm exceeds grating-lobe limit "
                    f"{fp['grating_lobe_limit_m'] * 1e3:.2f} mm at scan {args.scan_theta:g} deg"
                )
        else:  # yagi
            elements = []
            for raw in args.element:
                parts = raw.split(":")
                if len(parts) not in (2, 3):
                    _err("--element needs X:LEN[:SEG], got "
                         f"{raw!r}")
                    return 2
                el: dict = {"x": float(parts[0]),
                            "length": float(parts[1])}
                if len(parts) == 3:
                    el["seg"] = int(parts[2])
                elements.append(el)
            y_kw: dict = {}
            if args.height is not None:
                y_kw["height_m"] = args.height
            if args.ground_mode != "free":
                y_kw["ground_mode"] = args.ground_mode
            doc = builders.build_yagi(
                args.freq, elements, source_index=args.source_index,
                radius_mm=args.radius_mm, **extra, **y_kw,
                zref_ohm=args.zref)
        doc.meta.emfieldbench_version = __version__
        save_project(doc, path)
    except (ProjectFileError, OSError, ValueError) as exc:
        _err(str(exc))
        return 2
    from .model.hashing import document_model_hash

    print(f"built {args.template} -> {path} "
          f"(model {document_model_hash(doc)[:18]}…)")
    return 0


def cmd_match(args: argparse.Namespace) -> int:
    """M9k matching advisor / M9p series-ladder spike."""
    from .analysis.matching import MatchError, match_series_reactance

    doc = _load(args)
    if doc is None:
        return 2
    ladder = bool(args.ladder or args.target)
    if ladder and not (args.ladder and args.target):
        _err("--ladder and --target must be given together")
        return 2
    if args.pad and ladder:
        _err("--pad cannot combine with --ladder/--target")
        return 2
    freq_hz = doc.meta.freq_hz if args.freq is None else args.freq
    try:
        if args.pad:
            from .analysis.matching import pad_match

            zref = (args.zref if args.zref is not None
                    else doc.setup.zref_ohm)
            new_doc, rep = pad_match(
                doc, freq_hz,
                zref_ohm=zref, backend=args.backend)
            b, a, p = (rep["zin_before"], rep["zin_after"],
                       rep["pad"])
            print(f"zin  {b['r_ohm']:.4g}{b['x_ohm']:+.4g}j   "
                  f"(backend {rep['backend']}, {rep['freq_hz']:g} Hz)")
            print(f"pad: series r = {p['r_ohm']:.4g}, x = "
                  f"{p['x_ohm']:+.4g} ohm")
            print(f"EFFICIENCY {rep['efficiency'] * 100:.4g}% "
                  f"(pad dissipates "
                  f"{rep['pad_dissipated_fraction'] * 100:.4g}%)")
            print(f"after: zin {a['r_ohm']:.4g}{a['x_ohm']:+.4g}j "
                  f"(verified, rel err {rep['verify_rel_err']:.2g}, "
                  f"{rep['n_evals']} solves)")
        elif ladder:
            from .analysis.matching import match_series_ladder

            target = complex(args.target)
            positions = []
            for raw in args.ladder.split(","):
                w, _, p = raw.partition(":")
                positions.append((int(w.strip()), p.strip()))
            new_doc, rep = match_series_ladder(
                doc, freq_hz, target, positions,
                backend=args.backend, max_evals=args.ladder_evals)
            z0, z1 = rep["zin_before"], rep["zin_verified"]
            print(f"zin  {z0['r_ohm']:.4g}{z0['x_ohm']:+.4g}j   "
                  f"(backend {rep['backend']}, {rep['freq_hz']:g} Hz)")
            print(f"ladder ({rep['n_evals']} solver passes):")
            for el in rep["elements"]:
                print(f"  wire {el['wire']} pulse {el['pulse']}: "
                      f"x = {el['x_ohm']:+.4g} ohm")
            print(f"verified zin {z1['r_ohm']:.4g}{z1['x_ohm']:+.4g}j "
                  f"(rel err {rep['verify_rel_err']:.2g})")
        else:
            new_doc, rep = match_series_reactance(
                doc, freq_hz,
                backend=args.backend, zref_ohm=args.zref,
                max_evals=args.max_evals)
            z0, z1 = rep["zin_before"], rep["zin_after"]
            el = rep["element"]
            print(f"zin  {z0['r_ohm']:.4g}{z0['x_ohm']:+.4g}j  SWR "
                  f"{rep['swr_before']:.4g}   (backend "
                  f"{rep['backend']}, {rep['freq_hz']:g} Hz, "
                  f"zref {rep['zref_ohm']:g})")
            if el["kind"] == "series L":
                print(f"match: series L = {el['value_H'] * 1e6:.4g} "
                      f"uH ({el['ohms']:+.4g} ohm)")
            elif el["kind"] == "series C":
                print(f"match: series C = {el['value_F'] * 1e12:.4g} "
                      f"pF ({el['ohms']:+.4g} ohm)")
            else:
                print("match: already resonant within tolerance — no "
                      "element")
            print(f"after: zin {z1['r_ohm']:.4g}{z1['x_ohm']:+.4g}j  "
                  f"SWR {rep['swr_after']:.4g}   (fresh solve, "
                  f"{rep['n_evals']} evals)")
    except (MatchError, ValueError) as exc:
        _err(str(exc))
        return 2
    if args.apply:
        out = Path(args.apply)
        if out.exists() and not args.force:
            _err(f"{out} already exists (use --force to overwrite)")
            return 2
        new_doc.meta.emfieldbench_version = __version__
        try:
            save_project(new_doc, out)
        except OSError as exc:
            _err(str(exc))
            return 2
        print(f"applied -> {out} (rjx loads)")
    else:
        print("analysis only: nothing written (use --apply OUT)")
    return 0


def _load(args: argparse.Namespace):
    """Load a project or return None after reporting the error (rc 2)."""
    try:
        return load_project(args.path)
    except (ProjectFileError, OSError) as exc:
        _err(str(exc))
        return None


def cmd_check(args: argparse.Namespace) -> int:
    doc = _load(args)
    if doc is None:
        return 2
    errors, warnings = doc.audit()
    report = {"ok": not errors, "errors": errors, "warnings": warnings, "stats": doc.stats()}
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"{args.path}: {'OK' if not errors else 'FAILED'}")
        for problem in errors:
            print(f"  error:   {problem}")
        for warning in warnings:
            print(f"  warning: {warning}")
        stats = doc.stats()
        print(
            f"  antennas={stats['antennas']} wires={stats['wires']} "
            f"sources={stats['sources']} loads={stats['loads']}"
        )
    return 0 if not errors else 2


def cmd_info(args: argparse.Namespace) -> int:
    doc = _load(args)
    if doc is None:
        return 2
    info: dict[str, Any] = {
        "schema": SCHEMA_ID,
        "name": doc.meta.name,
        "unit_mode": doc.meta.unit_mode,
        "freq_hz": doc.meta.freq_hz,
        "ground": doc.ground.mode,
        "zref_ohm": doc.setup.zref_ohm,
        **doc.stats(),
    }
    if args.json:
        print(json.dumps(info, indent=2))
    else:
        for key, value in info.items():
            print(f"{key:>18}: {value}")
    return 0


def cmd_nec_export(args: argparse.Namespace) -> int:
    """Translate a project into nec2c-dialect NEC cards (M2e, Strategy H).

    The card format reference lives in
    :mod:`emfieldbench.solver.nec2c.cardgen`; features outside the spike
    envelope raise honest refusals (rc 3) exactly like the adapter solve.
    """
    from .solver.nec2c import nec_card

    doc = _load(args)
    if doc is None:
        return 2
    card = nec_card(doc, args.freq_hz)
    if args.output:
        try:
            out_p = Path(args.output)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(card, encoding="utf-8")
        except OSError as exc:
            _err(str(exc))
            return 2
        print(f"wrote nec2c card: {args.output}")
    else:
        print(card, end="")
    return 0


def cmd_gui(args: argparse.Namespace) -> int:
    from .ui.main_window import run_gui

    return run_gui(args.path, lang=args.lang)


def cmd_mcp(args: argparse.Namespace) -> int:
    """MCP server (stdio / streamable-http / sse) & harness installer (AFB-10)."""
    from .mcp_server import main as mcp_main

    argv: list[str] = []
    if getattr(args, "core_only", False):
        argv.append("--core-only")
    transport = getattr(args, "transport", None)
    if transport:
        argv.extend(["--transport", str(transport)])
    host = getattr(args, "host", None)
    if host:
        argv.extend(["--host", str(host)])
    port = getattr(args, "port", None)
    if port is not None:
        argv.extend(["--port", str(port)])
    path = getattr(args, "path", None)
    if path:
        argv.extend(["--path", str(path)])
    if getattr(args, "stateless", False):
        argv.append("--stateless")
    if getattr(args, "status", False):
        argv.append("--status")
    install_target = getattr(args, "install", None)
    if install_target:
        argv.extend(["--install", str(install_target)])
    remove_target = getattr(args, "remove", None)
    if remove_target:
        argv.extend(["--remove", str(remove_target)])
    http_url = getattr(args, "http_url", None)
    if http_url:
        argv.extend(["--http-url", str(http_url)])
    return mcp_main(argv)


def cmd_solve(args: argparse.Namespace) -> int:
    """Dense CPU FP64 reference solve (M1, Strategy A)."""
    from .io.exports import json_safe
    from .solver import get_backend
    from .solver.protocol import SolveProblem, SolverOptions

    doc = _load(args)
    if doc is None:
        return 2
    freq = float(doc.meta.freq_hz if args.freq is None else args.freq)
    try:
        problem = SolveProblem(document=doc, freq_hz=freq)
        options = SolverOptions(backend=args.backend, precision=args.precision)
        solution = get_backend(args.backend).solve(problem, options)
    except ValueError as exc:
        _err(str(exc))
        return 2

    if args.json:
        # JSON-safe diagnostics: every complex value (zin_per_source,
        # load_impedances_ohm, etc.) becomes {"re", "im"} via json_safe.
        diag = json_safe(solution.diagnostics)
        payload: dict[str, Any] = {
            "freq_hz": freq,
            "zin_ohm": {"re": solution.zin.real, "im": solution.zin.imag},
            "currents": [
                {"re": float(c.real), "im": float(c.imag)} for c in solution.currents
            ],
            "diagnostics": diag,
            "provenance": (
                json_safe(solution.provenance.__dict__) if solution.provenance else None
            ),
        }
        print(json.dumps(payload, indent=2, allow_nan=False))
        return 0

    print(f"Zin = {solution.zin.real:+.6f} {solution.zin.imag:+.6f}j ohm")
    diag = solution.diagnostics
    per_source = diag.get("zin_per_source", [])
    if len(per_source) > 1:
        for i, z in enumerate(per_source):
            print(f"  source {i}: Zin = {z.real:+.6f} {z.imag:+.6f}j ohm")
    n_wires = diag.get("n_wires")
    if n_wires is not None and "junction_rows" in diag:
        print(
            f"  N = {diag['n_segments']} segments, {n_wires} wire(s), "
            f"{diag['junction_rows']} junction row(s)"
        )
    else:
        print(
            f"  N = {diag.get('n_segments', '?')} segments "
            "(geometry bookkeeping lives inside the external engine)"
        )
    if "solve_residual_rel" in diag and "z_symmetry_rel" in diag:
        print(
            f"  residual = {diag['solve_residual_rel']:.2e}, "
            f"Z symmetry = {diag['z_symmetry_rel']:.2e}"
        )
    else:
        print("  residual: not measurable on an external-engine solve "
              "(comparison metadata in diagnostics)")
    for warning in diag.get("warnings", []):
        print(f"  warning: {warning}")
    prov = solution.provenance
    if prov is not None:
        print(f"  formulation: {prov.formulation}  ({prov.backend}, {prov.precision})")
        print(f"  model_hash:  {prov.model_hash}")
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    """Benchmark-card regression gates (M1)."""
    from .benchmarks.runner import (
        RC_PASS,
        exit_code_for,
        format_report,
        run_cards,
    )

    paths = [Path(p) for p in (args.cards or [])]
    directory = Path(args.dir) if args.dir else (_DEFAULT_CARDS_DIR if not paths else None)
    if not paths and (directory is None or not directory.is_dir()):
        _err(
            f"no benchmark cards found (looked in {directory or _DEFAULT_CARDS_DIR}; "
            "pass card paths or --dir)"
        )
        return 2
    results = run_cards(paths=paths or None, directory=directory)
    if args.json:
        from .io.exports import json_safe

        print(json.dumps(json_safe([r.to_dict() for r in results]), indent=2, allow_nan=False))
    else:
        print(format_report(results))
    rc = exit_code_for(results)
    if rc != RC_PASS:
        # frozen CLI semantics: a non-zero bench exit always carries the
        # reason on stderr (CI captures stderr without parsing stdout);
        # refusals use the rc-3 "not implemented" convention wording
        if not results:
            _err(
                f"no benchmark cards found (looked in {directory}; "
                "pass card paths or --dir)"
            )
        for r in results:
            if r.status == "passed" or not r.message:
                continue
            prefix = "not implemented: " if r.status == "refused" else ""
            _err(f"{prefix}{r.message}")
    return rc


# ---------------------------------------------------------------------------
# M7 command: bakeoff
# ---------------------------------------------------------------------------


def cmd_bakeoff(args: argparse.Namespace) -> int:
    """Full-portfolio bake-off over one deck (M7 dashboard generator)."""
    from .analysis.bakeoff import run_bakeoff, save_bakeoff

    doc = _load(args)
    if doc is None:
        return 2
    try:
        freqs = (
            [float(x) for x in args.freqs.split(",")]
            if args.freqs
            else [doc.meta.freq_hz]
        )
        specs = (
            [tuple(x.split(":", 1)) if ":" in x else (x, "fp64")
             for x in args.backends.split(",")]
            if args.backends
            else None
        )
        report = run_bakeoff(doc, freqs, specs=specs, repeat=args.repeat)
        if args.out:
            save_bakeoff(report, Path(args.out))
            print(f"bake-off report: {args.out}")
    except (ValueError, OSError) as exc:
        _err(str(exc))
        return 2
    for r in report["results"]:
        if r["status"] == "ok":
            extra = ""
            if "rel_zin_vs_reference" in r:
                extra = f"  dZin={r['rel_zin_vs_reference']:.1e}"
            it = r.get("iterations", {})
            it_s = f"  iters={it}" if it else ""
            print(f"  {r['backend']:<14} {r['precision']:<7} "
                  f"{r['wall_ms_min']:9.2f} ms{it_s}{extra}")
        else:
            print(f"  {r['backend']:<14} {r['precision']:<7} "
                  f"{r['status']}")
    return 0


# ---------------------------------------------------------------------------
# M8 command: nearfield
# ---------------------------------------------------------------------------


def _parse_nearfield_points(args: argparse.Namespace) -> np.ndarray | None:
    """--points 'x,y,z;...' or --box x0,y0,z0,x1,y1,z1 --samples nx,ny,nz.

    Metres, project frame (z-up; samples below a ground plane are masked
    invalid by the engine, never silently zeroed).
    """
    if args.points and args.box:
        _err("nearfield accepts either --points or --box, not both")
        return None
    if args.points:
        rows = [r for r in args.points.replace(" ", "").split(";") if r]
        if not rows:
            _err("--points needs at least one 'x,y,z' triple")
            return None
        parsed_rows = []
        for r in rows:
            cols = r.split(",")
            if len(cols) != 3:
                _err("--points needs 'x,y,z' triples separated by ';'")
                return None
            try:
                parsed_rows.append([float(x) for x in cols])
            except ValueError as exc:
                _err(f"--points parse error: {exc}")
                return None
        return np.array(parsed_rows, dtype=float)
    if args.box:
        try:
            vals = [float(x) for x in args.box.replace(" ", "").split(",")]
        except ValueError as exc:
            _err(f"--box parse error: {exc}")
            return None
        if len(vals) != 6 or not all(math.isfinite(v) for v in vals):
            _err("--box needs 6 finite values x0,y0,z0,x1,y1,z1 (metres)")
            return None
        (x0, y0, z0, x1, y1, z1) = vals
        try:
            ns = [int(s) for s in (args.samples or "5,5,5").split(",")]
        except ValueError as exc:
            _err(f"--samples parse error: {exc}")
            return None
        if len(ns) != 3 or any(s < 1 for s in ns):
            _err("--samples needs three positive integers nx,ny,nz")
            return None
        if ns[0] * ns[1] * ns[2] > 100_000:
            _err("near-field grid exceeds 100000 samples — narrow the window")
            return None
        gx = np.linspace(x0, x1, ns[0])
        gy = np.linspace(y0, y1, ns[1])
        gz = np.linspace(z0, z1, ns[2])
        xx, yy, zz = np.meshgrid(gx, gy, gz, indexing="ij")
        return np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])
    _err("nearfield needs --points or --box (sample window, metres)")
    return None


def cmd_nearfield(args: argparse.Namespace) -> int:
    """Near-field E/H samples at the design frequency (M8; engine M2a)."""
    from .discretization.segment import discretize_document
    from .fields.nearfield import compute_near_field
    from .io.exports import json_safe, write_nearfield_csv

    doc = _load(args)
    if doc is None:
        return 2
    pts = _parse_nearfield_points(args)
    if pts is None:
        return 2
    solution = _solve_design(doc, args.backend)
    try:
        model = discretize_document(doc, float(doc.meta.freq_hz))
        ds = compute_near_field(
            model, solution.currents, solution.provenance, points=pts
        )
    except ValueError as exc:  # ModelGuardError is a ValueError
        _err(str(exc))
        return 2

    written: list[str] = []
    if args.out:
        try:
            written = [str(write_nearfield_csv(ds, args.out))]
        except (ValueError, OSError) as exc:
            _err(str(exc))
            return 2

    e = np.asarray(ds.e_xyz)
    h = np.asarray(ds.h_xyz)
    valid = np.asarray(ds.valid)
    if args.json:
        payload = {
            "kind": "nearfield",
            "freq_hz": ds.freq_hz,
            "normalization": ds.normalization,
            "units": ds.units,
            "n_samples": ds.n_samples,
            "valid_samples": int(valid.sum()),
            "samples": [
                {
                    "point": [float(x) for x in ds.coords[i]],
                    "valid": bool(valid[i]),
                    "e_v_per_m": [
                        {"re": float(c.real), "im": float(c.imag)} for c in e[i]
                    ],
                    "h_a_per_m": [
                        {"re": float(c.real), "im": float(c.imag)} for c in h[i]
                    ],
                }
                for i in range(ds.n_samples)
            ],
            "provenance": json_safe(asdict(ds.provenance)),
            "written": written,
        }
        print(json.dumps(payload, indent=2))
        return 0

    print(
        f"Near field @ {ds.freq_hz:.6g} Hz "
        f"({ds.n_samples} samples, {int(valid.sum())} valid; "
        f"{ds.provenance.backend}, {ds.provenance.precision})"
    )
    for i in range(ds.n_samples):
        x, y, z = ds.coords[i]
        if not valid[i]:
            print(f"  [{i + 1:4d}] ({x:8.3f},{y:8.3f},{z:8.3f}) m  masked invalid")
            continue
        # |E| per component re/im for the dominant component (engineering view):
        jdom = int(np.argmax(np.abs(e[i])))
        print(
            f"  [{i + 1:4d}] ({x:8.3f},{y:8.3f},{z:8.3f}) m  "
            f"|E|={np.linalg.norm(e[i]):10.4e} V/m  "
            f"|H|={np.linalg.norm(h[i]):10.4e} A/m  "
            f"E{'xyz'[jdom]}={e[i][jdom].real:+.4e}{e[i][jdom].imag:+.4e}j"
        )
    if written:
        print(f"  written: {', '.join(written)}")
    return 0


# ---------------------------------------------------------------------------
# M8 command: optimize
# ---------------------------------------------------------------------------


def _parse_param_spec(raw: str):
    from .analysis.optimizer import WireCoordParam

    parts = raw.split(":")
    if len(parts) not in (5, 6):
        _err("--param needs WIRE:ENDPOINT:AXIS:LO:HI[:INIT], got "
             f"{raw!r}")
        return None
    try:
        wire_id = int(parts[0])
        lo, hi = float(parts[3]), float(parts[4])
        init = float(parts[5]) if len(parts) == 6 else None
    except ValueError:
        _err(f"--param: non-numeric field in {raw!r}")
        return None
    return WireCoordParam(wire_id, parts[1], parts[2], (lo, hi), init)


def cmd_optimize(args: argparse.Namespace) -> int:
    """Single-frequency SWR optimizer over wire-endpoint coordinates (M8b)."""
    from .analysis.optimizer import optimize_swr

    doc = _load(args)
    if doc is None:
        return 2
    specs = []
    for raw in args.param:
        spec = _parse_param_spec(raw)
        if spec is None:
            return 2
        specs.append(spec)
    try:
        result = optimize_swr(
            doc, specs,
            freq_hz=args.freq, zref_ohm=args.zref,
            max_evals=args.max_evals, backend=args.backend,
        )
    except ValueError as exc:  # ModelGuardError is a ValueError
        _err(str(exc))
        return 2

    if args.out:
        try:
            save_project(result.best_document, args.out)
        except (ProjectFileError, OSError) as exc:
            _err(str(exc))
            return 2

    opt_freq = doc.meta.freq_hz if args.freq is None else args.freq
    start = _swr_of(doc, opt_freq,
                    args.zref if args.zref is not None else doc.setup.zref_ohm,
                    args.backend)
    if args.json:
        from .io.exports import json_safe

        print(json.dumps({
            "best_params": result.best_params,
            "swr_start_doc": json_safe(start),
            "swr_final": json_safe(result.swr),
            "zin_ohm": {"re": result.zin_ohm.real, "im": result.zin_ohm.imag},
            "evals": result.evals,
            "provenance": json_safe(asdict(result.best_solution.provenance)),
            "written": [str(args.out)] if args.out else [],
        }, indent=2, allow_nan=False))
        return 0

    print(f"optimize: {len(specs)} parameter(s), {result.evals} full-solve "
          f"evaluations")
    for spec, v in zip(specs, result.best_params, strict=True):
        print(f"  wire {spec.wire_id} {spec.endpoint}.{spec.axis} -> {v:.6f}")
    print(f"  SWR {start:.4f} -> {result.swr:.6f}   Zin "
          f"{result.zin_ohm.real:+.6f}{result.zin_ohm.imag:+.6f}j ohm")
    if args.out:
        print(f"  optimized document written: {args.out}")
    return 0


def _swr_of(doc, freq_hz: float, zref_ohm: float, backend: str) -> float:
    from .analysis.derived import swr_from_zin
    from .solver import get_backend
    from .solver.protocol import SolveProblem, SolverOptions

    sol = get_backend(backend).solve(
        SolveProblem(document=doc, freq_hz=freq_hz),
        SolverOptions(backend=backend),
    )
    return swr_from_zin(sol.zin, zref_ohm)


# ---------------------------------------------------------------------------
# M8 command: report
# ---------------------------------------------------------------------------


def cmd_report(args: argparse.Namespace) -> int:
    """Bilingual vector PDF dossier + figures (M8e)."""
    from .io.report import collect_report_data, write_figures, write_pdf_report

    doc = _load(args)
    if doc is None:
        return 2
    band = None
    if args.band:
        if (
            len(args.band) != 2
            or not (math.isfinite(args.band[0]) and math.isfinite(args.band[1]))
            or not (0 < args.band[0] < args.band[1])
        ):
            _err("--band needs finite 'F1 F2' (Hz) with 0 < F1 < F2")
            return 2
        band = (args.band[0], args.band[1])
    try:
        payload = collect_report_data(
            doc, freq_hz=args.freq, backend=args.backend,
            sweep_band=band, sweep_points=args.points,
            include_convergence=bool(getattr(args, "verify_mesh", False)),
            convergence_factor=float(getattr(args, "convergence_factor", 1.4)),
        )
        written: list[str] = []
        if args.out:
            written.append(str(write_pdf_report(payload, args.out,
                                               lang=args.lang)))
        if args.figs:
            written.extend(str(p) for p in write_figures(
                payload, args.figs, fmt=args.fig_format, lang=args.lang))
    except (ValueError, OSError) as exc:
        _err(str(exc))
        return 2

    if args.json:
        from .io.exports import json_safe

        print(json.dumps(json_safe(payload), indent=2, default=str))
        return 0

    g = payload["max_gain_dbi"]
    print(f"report: {payload['project']} @ {payload['freq_hz']:.6g} Hz "
          f"({payload['backend']}, {payload['formulation']})")
    print(f"  Zin {payload['zin_re']:+.4f}{payload['zin_im']:+.4f}j ohm   "
          f"SWR {payload['swr']:.4f}   "
          f"max gain {g if g is None else f'{g:.3f}'} dBi")
    if written:
        print("  written: " + ", ".join(written))
    else:
        print("  (nothing written: add --out report.pdf and/or --figs STEM)")
    return 0


# ---------------------------------------------------------------------------
# M8 command: convert
# ---------------------------------------------------------------------------


def cmd_convert(args: argparse.Namespace) -> int:
    """Clean-room .maa <-> .emfb.json interoperability (M8c)."""
    from .io.maa import document_to_maa, maa_to_document

    src, dst = Path(args.src), Path(args.dst)
    if not src.is_file():
        _err(f"input file not found: {src}")
        return 2
    src_is_maa = src.suffix.lower() in (".maa", ".mma")
    dst_is_maa = dst.suffix.lower() in (".maa", ".mma")
    if src_is_maa == dst_is_maa:
        _err("convert needs exactly one .maa/.mma side and one .emfb.json side")
        return 2

    if src_is_maa:
        try:
            doc, report = maa_to_document(src.read_text(encoding="utf-8"))
            save_project(doc, dst)
        except (ValueError, OSError, UnicodeDecodeError) as exc:
            _err(str(exc))
            return 2
        print(f"imported .maa variant {report.variant}: "
              f"{doc.meta.name} @ {doc.meta.freq_hz:.6g} Hz")
        if report.ground_soil_note:
            print(f"  note: {report.ground_soil_note}")
        for w in report.warnings:
            print(f"  warning: {w}")
        for s in report.ignored_sections:
            print(f"  ignored: {s}")
    else:
        args.path = str(src)
        doc = _load(args)
        if doc is None:
            return 2
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(document_to_maa(doc), encoding="utf-8")
        except (ValueError, OSError) as exc:
            _err(str(exc))
            return 2
        print(f"exported variant B: {doc.meta.name} -> {dst}")
    return 0


# ---------------------------------------------------------------------------
# M2a commands: farfield / sweep / export
# ---------------------------------------------------------------------------

def _solve_design(doc, backend_name: str = "reference_dense", freq_hz: float | None = None):
    """Solve at the document design frequency or explicit override (shared M2a helper)."""
    from .solver import get_backend
    from .solver.protocol import SolveProblem, SolverOptions

    freq = float(doc.meta.freq_hz if freq_hz is None else freq_hz)
    return get_backend(backend_name).solve(
        SolveProblem(document=doc, freq_hz=freq),
        SolverOptions(backend=backend_name, precision="fp64"),
    )


def _farfield_dataset(
    doc,
    solution,
    *,
    zenith_step_deg: float,
    azimuth_step_deg: float,
    freq_hz: float | None = None,
):
    """Far-field dataset of a single-frequency solve (shared M2a helper).

    Re-discretizes deterministically (same input → same model as the
    backend) to reach the SI-metre segment arrays the field integrators
    consume; the feed segment comes from the resolved feeds.
    """
    from .discretization.segment import discretize_document
    from .fields.farfield import compute_far_field, compute_surface_far_field

    freq = float(doc.meta.freq_hz if freq_hz is None else freq_hz)
    if doc.has_surface and not any(a.wires for a in doc.antennas):
        return compute_surface_far_field(
            doc,
            solution.effective_currents(),
            solution.provenance,
            freq_hz=freq,
            p_acc_w=float(solution.diagnostics.get("p_acc_w", 0.0)),
            zenith_step_deg=zenith_step_deg,
            azimuth_step_deg=azimuth_step_deg,
            rear_sector_deg=doc.setup.fb_rear_sector_deg,
        )
    model = discretize_document(doc, freq)
    return compute_far_field(
        model,
        solution.effective_currents(),
        solution.provenance,
        zin=solution.zin,
        feed_segment=int(model.feeds[0].segment),
        zenith_step_deg=zenith_step_deg,
        azimuth_step_deg=azimuth_step_deg,
        rear_sector_deg=float(doc.setup.fb_rear_sector_deg),
    )


def _parse_freq_args(args: argparse.Namespace) -> list[float]:
    """``--freqs`` list or ``--range f1 f2 n`` (Hz) → frequency list."""
    freqs = getattr(args, "freqs", None)
    f_range = getattr(args, "f_range", None)
    if freqs:
        try:
            vals = [float(tok) for tok in freqs.split(",") if tok.strip()]
        except ValueError as exc:
            raise ModelGuardError(f"--freqs parse error: {exc}") from exc
    elif f_range is not None:
        f1, f2, n = (float(f_range[0]), float(f_range[1]), int(f_range[2]))
        if n < 1:
            raise ModelGuardError(f"--range point count must be >= 1, got {n}")
        vals = [float(x) for x in np.linspace(f1, f2, n)]
    else:
        raise ModelGuardError(
            "this command needs --freqs f1,f2,... or --range f1 f2 n (frequencies in Hz)"
        )
    if not vals:
        raise ModelGuardError("no frequencies parsed")
    return vals


def cmd_farfield(args: argparse.Namespace) -> int:
    """Far-field pattern at the design frequency (M2a)."""
    from .io.exports import json_safe, write_field_dataset

    doc = _load(args)
    if doc is None:
        return 2
    freq = doc.meta.freq_hz if args.freq is None else args.freq
    try:
        solution = _solve_design(doc, args.backend, freq_hz=freq)
        ds = _farfield_dataset(
            doc,
            solution,
            zenith_step_deg=args.zenith_step,
            azimuth_step_deg=args.azimuth_step,
            freq_hz=freq,
        )
        written: list[str] = []
        if args.out:
            written = [str(p) for p in write_field_dataset(ds, args.out)]
    except (ValueError, OSError) as exc:
        _err(str(exc))
        return 2

    ex = ds.extras
    if args.json:
        payload = {
            "kind": "farfield",
            "freq_hz": ds.freq_hz,
            "n_samples": ds.n_samples,
            "valid_samples": int(np.asarray(ds.valid).sum()),
            "extras": json_safe(ex),
            "provenance": json_safe(asdict(ds.provenance)),
            "written": written,
        }
        print(json.dumps(payload, indent=2, allow_nan=False))
        return 0

    n_zen = int(round(180.0 / args.zenith_step)) + 1
    n_az = int(round(360.0 / args.azimuth_step))
    print(
        f"Far field @ {ds.freq_hz:.6g} Hz "
        f"({ex['ground_mode']} ground, {solution.diagnostics.get('n_segments', '?')} segments, "
        f"{solution.diagnostics.get('n_wires', '?')} wire(s))"
    )
    print(f"  grid: {n_zen} zenith × {n_az} azimuth = {ds.n_samples} samples "
          f"({int(np.asarray(ds.valid).sum())} valid)")
    print(
        f"  P_rad = {ex['p_rad_w']:.6e} W   P_acc = {ex['p_acc_w']:.6e} W   "
        f"balance = {ex['power_balance_rel']:.3e}"
    )
    mg = ex["max_gain_dbi"]
    if mg is None:
        print("  max Ga: undefined (null pattern over valid samples)")
    else:
        print(
            f"  max Ga = {mg:.4f} dBi at zenith "
            f"{ex['max_gain_direction_zenith_deg']:.3f}°, azimuth "
            f"{ex['max_gain_direction_azimuth_deg']:.3f}°"
        )
    fb = ex["fb_db"]
    fb_str = f"{fb:.4f} dB" if fb is not None else "undefined (empty rear sector)"
    print(f"  F/B (rear sector {doc.setup.fb_rear_sector_deg:g}°): {fb_str}")
    for warning in solution.diagnostics.get("warnings", []):
        print(f"  warning: {warning}")
    prov = ds.provenance
    print(f"  formulation: {prov.formulation}  ({prov.backend}, {prov.precision})")
    print(f"  model_hash:  {prov.model_hash}")
    for path in written:
        print(f"  wrote {path}")
    return 0


def cmd_sweep(args: argparse.Namespace) -> int:
    """Frequency sweep: Zin/SWR + optional far field per point (M2a)."""
    from .analysis.sweep import sweep_frequencies
    from .io.exports import json_safe, write_sweep_csv

    doc = _load(args)
    if doc is None:
        return 2
    try:
        freqs = _parse_freq_args(args)
        ds = sweep_frequencies(
            doc,
            freqs,
            backend_name=args.backend,
            far_field=args.far_field,
            zenith_step_deg=args.zenith_step,
            azimuth_step_deg=args.azimuth_step,
        )
    except ValueError as exc:
        _err(str(exc))
        return 2

    written: list[str] = []
    if args.out:
        try:
            written = [str(write_sweep_csv(ds, args.out))]
        except (ValueError, OSError) as exc:
            _err(str(exc))
            return 2

    if args.json:
        payload = {
            "zref_ohm": ds.zref_ohm,
            "far_field": ds.far_field,
            "design_freq_hz": ds.design_freq_hz,
            "backend": ds.backend,
            "precision": ds.precision,
            "formulation": ds.formulation,
            "emfieldbench_version": ds.emfieldbench_version,
            "points": json_safe(ds.to_rows()),
            "written": written,
        }
        print(json.dumps(payload, indent=2, allow_nan=False))
        return 0

    header = "        f [Hz]          R [ohm]         jX [ohm]          SWR"
    if ds.far_field:
        header += "      Ga [dBi]       F/B [dB]"
    print(header)
    for p in ds.points:
        line = (
            f"  {p.freq_hz:12.6e}  {p.zin_ohm.real:12.6f}  "
            f"{p.zin_ohm.imag:12.6f}  {p.swr:8.4f}"
        )
        if ds.far_field:
            ga = "     n/a" if p.max_gain_dbi is None else f"  {p.max_gain_dbi:8.4f}"
            fb = "     n/a" if p.fb_db is None else f"  {p.fb_db:8.4f}"
            line += ga + fb
        print(line)
    print(
        f"  ({len(ds.points)} point(s), zref {ds.zref_ohm:g} ohm, "
        f"{ds.backend}/{ds.precision}, fail-fast)"
    )
    seen_warnings: set[str] = set()
    for p in ds.points:
        for warning in p.warnings:
            if warning not in seen_warnings:
                seen_warnings.add(warning)
                print(f"  warning: {warning}")
    for path in written:
        print(f"  wrote {path}")
    return 0


def _default_export_stem(project_path: Path) -> Path:
    name = project_path.name
    if name.endswith(".emfb.json"):
        name = name[: -len(".emfb.json")]
    elif name.endswith(".afb.json"):
        name = name[: -len(".afb.json")]
    elif project_path.suffix:
        name = project_path.stem
    return project_path.with_name(name)


def cmd_export(args: argparse.Namespace) -> int:
    """Result exports: currents / farfield / sweep / touchstone (M2a)."""
    from .io.exports import (
        write_currents_csv,
        write_farfield_csv,
        write_field_dataset,
        write_sweep_csv,
        write_touchstone_s1p,
    )

    doc = _load(args)
    if doc is None:
        return 2
    stem = Path(args.out) if args.out else _default_export_stem(Path(args.path))
    kind = args.kind
    try:
        files: list[str]
        if kind == "sweep":
            from .analysis.sweep import sweep_frequencies

            freqs = _parse_freq_args(args)
            ds = sweep_frequencies(
                doc,
                freqs,
                backend_name=args.backend,
                far_field=args.far_field,
                zenith_step_deg=args.zenith_step,
                azimuth_step_deg=args.azimuth_step,
            )
            out_csv = (
                stem
                if stem.suffix.lower() == ".csv"
                else stem.with_name(f"{stem.name}_sweep.csv")
            )
            files = [str(write_sweep_csv(ds, out_csv))]
        else:
            solution = _solve_design(doc, args.backend)
            if kind == "currents":
                from .discretization.segment import discretize_document

                model = discretize_document(doc, float(doc.meta.freq_hz))
                path = write_currents_csv(
                    model,
                    solution.currents,
                    stem.with_name(f"{stem.name}_currents.csv"),
                    provenance=solution.provenance,
                )
                files = [str(path)]
            elif kind == "touchstone":
                s1p_path = (
                    stem
                    if stem.suffix.lower() == ".s1p"
                    else stem.with_name(f"{stem.name}.s1p")
                )
                path = write_touchstone_s1p(
                    s1p_path,
                    [float(doc.meta.freq_hz)],
                    [complex(solution.zin)],
                    float(doc.setup.zref_ohm),
                    provenance=solution.provenance,
                )
                files = [str(path)]
            elif kind == "farfield":
                ds = _farfield_dataset(
                    doc,
                    solution,
                    zenith_step_deg=args.zenith_step,
                    azimuth_step_deg=args.azimuth_step,
                )
                written = write_field_dataset(ds, stem)
                csv_path = write_farfield_csv(
                    ds, stem.with_name(f"{stem.name}_farfield.csv")
                )
                files = [str(p) for p in written] + [str(csv_path)]
            else:  # pragma: no cover — argparse choices prevent this
                raise ModelGuardError(f"unknown export kind {kind!r}")
    except (ValueError, OSError) as exc:
        _err(str(exc))
        return 2

    if args.json:
        print(json.dumps({"kind": kind, "files": files}, indent=2))
    else:
        for path in files:
            print(f"wrote {path}")
    return 0


# ---------------------------------------------------------------------------
# parser
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="emfieldbench",
        description="EMFieldBench — open-source wire-antenna MoM modeling & analysis bench",
    )
    parser.add_argument(
        "--version", action="version", version=f"emfieldbench {__version__}"
    )
    sub = parser.add_subparsers(dest="command", metavar="<command>")

    p_new = sub.add_parser("new", help="create a template .emfb.json project")
    p_new.add_argument("path")
    p_new.add_argument(
        "--name", default="dipole_20m",
        help="project name (default: dipole_20m)",
    )
    p_new.add_argument("--freq", type=float, default=14.05e6, help="design frequency [Hz]")
    p_new.add_argument(
        "--unit", choices=("m", "lambda"), default="m",
        help="project length unit: m or lambda (default: m)",
    )
    p_new.add_argument("--force", action="store_true", help="overwrite existing file")
    p_new.set_defaults(func=cmd_new)

    p_build = sub.add_parser(
        "build", help="parametric antenna templates -> guard-valid "
                      "projects (M9i/M9j)")
    p_build.add_argument("template", choices=(
        "dipole", "loop", "vertical", "yagi", "vquad", "triangle",
        "fan", "gp", "inverted_v", "inverted_l",
        "moxon", "quad", "biquad", "corner_reflector",
        "circle", "ellipse", "star", "spiral",
        "parabolic", "conical", "spherical",
        "vbeam", "rhombic", "collinear",
        "jpole", "folded_dipole", "ocfd", "lpda", "qfh", "cloverleaf",
        "phased_array", "reflectarray", "surface", "aesa-custom"))
    p_build.add_argument("path")
    p_build.add_argument("--freq", type=float, default=14.05e6,
                         help="design frequency [Hz]")
    p_build.add_argument(
        "--zref", type=float, default=50.0,
        help="reference impedance [ohm] (default: 50)",
    )
    p_build.add_argument(
        "--radius-mm", type=float, default=1.0,
        help="wire radius [mm] (default: 1.0)",
    )
    p_build.add_argument("--seg", type=int, default=None,
                         help="MMANA SEG code (default: per-template "
                              "odd uniform count)")
    p_build.add_argument("--length", type=float, default=None,
                         help="dipole: total length [m] "
                              "(default: measured resonance 0.4745*lambda)")
    p_build.add_argument("--perimeter-lambda", type=float, default=0.1,
                         help="loop/vquad/triangle: perimeter in "
                             "wavelengths (validated envelope (0, 0.3])")
    p_build.add_argument("--height", type=float, default=None,
                         help="vertical/gp/inverted_l: height [m]")
    p_build.add_argument("--arm", action="append", default=[],
                         metavar="ANGLE:LEN",
                         help="fan: repeatable arm spec [deg:m]")
    p_build.add_argument("--radials", type=int, default=4,
                         help="gp: number of radials")
    p_build.add_argument("--radial-length", type=float, default=None,
                         help="gp: radial length [m] (default 0.1*lambda)")
    p_build.add_argument("--feed-height", type=float, default=None,
                         help="gp: feed point height [m] (default "
                              "0.15*lambda; >= 0.1*lambda required)")
    p_build.add_argument("--tilt", type=float, default=0.0,
                         help="gp: radial droop angle [deg]")
    p_build.add_argument("--leg-length", type=float, default=None,
                         help="inverted_v: leg length [m]")
    p_build.add_argument("--included-angle", type=float, default=90.0,
                         help="inverted_v: angle between legs [deg]")
    p_build.add_argument("--top", type=float, default=None,
                         help="inverted_l: top length [m]")
    p_build.add_argument("--element", action="append", default=[],
                         metavar="X:LEN[:SEG]",
                         help="yagi: repeatable element spec")
    p_build.add_argument("--source-index", type=int, default=0,
                         help="yagi: driven element index")
    p_build.add_argument("--ground-mode", default="free",
                         choices=("free", "perfect", "real"),
                         help="yagi: ground mode (free|perfect|real)")
    p_build.add_argument("--spacing-lambda", type=float, default=None,
                         help="quad/folded_dipole: spacing in wavelengths")
    p_build.add_argument("--ref-wires", type=int, default=7,
                         help="biquad/corner_reflector: reflector wire count")
    p_build.add_argument("--wing-angle", type=float, default=90.0,
                         help="corner_reflector: V-wing angle [deg]")
    p_build.add_argument("--radius-lambda", type=float, default=None,
                         help="circle/conical/spherical: radius in wavelengths")
    p_build.add_argument("--rx-lambda", type=float, default=None,
                         help="ellipse: semi-axis a in wavelengths")
    p_build.add_argument("--ry-lambda", type=float, default=None,
                         help="ellipse: semi-axis b in wavelengths")
    p_build.add_argument("--sides", type=int, default=None,
                         help="circle/ellipse: polygon side count")
    p_build.add_argument("--plane", default=None, choices=("XY", "XZ", "YZ"),
                         help="circle/ellipse/star: loop plane")
    p_build.add_argument("--points", type=int, default=None,
                         help="star: number of radial dipole pairs (>= 2)")
    p_build.add_argument("--phased", action="store_true", default=False,
                         help="star: progressively phased crossed dipoles (RHCP)")
    p_build.add_argument("--r-inner-lambda", type=float, default=None,
                         help="star/spiral: inner radius in wavelengths")
    p_build.add_argument("--r-outer-lambda", type=float, default=None,
                         help="star/spiral: outer radius in wavelengths")
    p_build.add_argument("--turns", type=float, default=None,
                         help="spiral: number of turns")
    p_build.add_argument("--height-lambda", type=float, default=None,
                         help="spiral/conical/vbeam/rhombic: height in wavelengths")
    p_build.add_argument("--segs-per-turn", type=int, default=None,
                         help="spiral: chords per turn")
    p_build.add_argument("--arm-mode", default=None,
                         choices=("two_arm", "helix"),
                         help="spiral: two_arm (planar/conical) or helix")
    p_build.add_argument("--n-radials", type=int, default=None,
                         help="spiral (helix): reflector radial count")
    p_build.add_argument("--diameter-lambda", type=float, default=None,
                         help="parabolic: dish aperture diameter in wavelengths")
    p_build.add_argument("--focal-ratio", type=float, default=None,
                         help="parabolic: focal length / diameter (f/D)")
    p_build.add_argument("--ribs", type=int, default=None,
                         help="parabolic/conical: radial rib count")
    p_build.add_argument("--rings", type=int, default=None,
                         help="parabolic/spherical/aesa-custom: concentric ring count (1..12)")
    p_build.add_argument("--kind", default=None,
                         choices=("discone", "biconical", "cone", "jpole", "slim_jim"),
                         help="conical/jpole: variant kind")
    p_build.add_argument("--meridians", type=int, default=None,
                         help="spherical: number of meridians")
    p_build.add_argument("--leg-lambda", type=float, default=None,
                         help="vbeam/rhombic: leg length in wavelengths")
    p_build.add_argument("--apex-angle", type=float, default=None,
                         help="vbeam: included apex angle [deg]")
    p_build.add_argument("--tilt-deg", type=float, default=None,
                         help="rhombic: tilt angle [deg]")
    p_build.add_argument("--rhombic-ground", default=None,
                         choices=("free", "perfect", "real"),
                         help="rhombic: ground mode (free|perfect|real)")
    p_build.add_argument("--load-ohm", type=float, default=None,
                         help="rhombic: terminating load resistance [ohm]")
    p_build.add_argument("--bays", type=int, default=None,
                         help="collinear: odd number of radiating bays")
    p_build.add_argument("--stub-lambda", type=float, default=None,
                         help="collinear: hairpin phasing stub length [lambda]")
    p_build.add_argument("--stub-spacing-lambda", type=float, default=None,
                         help="jpole: matching stub wire spacing [lambda]")
    p_build.add_argument("--tap-height-lambda", type=float, default=None,
                         help="jpole: feed tap height above bottom [lambda]")
    p_build.add_argument("--stub-height-lambda", type=float, default=None,
                         help="jpole: matching stub height [lambda]")
    p_build.add_argument("--radiator-height-lambda", type=float, default=None,
                         help="jpole: total radiator height [lambda]")
    p_build.add_argument("--length-lambda", type=float, default=None,
                         help="folded_dipole/ocfd: total length [lambda]")
    p_build.add_argument("--feed-fraction", type=float, default=None,
                         help="ocfd: off-center feed fraction in [0.10, 0.50]")
    p_build.add_argument("--n-elements", type=int, default=None,
                         help="lpda: number of dipole elements")
    p_build.add_argument("--tau", type=float, default=None,
                         help="lpda: geometric scaling factor tau")
    p_build.add_argument("--sigma", type=float, default=None,
                         help="lpda: spacing factor sigma")
    p_build.add_argument("--boom-spacing-lambda", type=float, default=None,
                         help="lpda: twin-boom separation [lambda]")
    p_build.add_argument("--lead-lambda", type=float, default=None,
                         help="lpda: front apex feed lead [lambda]")
    p_build.add_argument("--dh-ratio", type=float, default=None,
                         help="qfh: diameter-to-height ratio")
    p_build.add_argument("--loop-length-lambda", type=float, default=None,
                         help="qfh: bifilar loop perimeter [lambda]")
    p_build.add_argument("--segs-per-helix", type=int, default=None,
                         help="qfh: chord steps per helical arm")
    p_build.add_argument("--wind-sense", default=None, choices=("rhcp", "lhcp"),
                         help="qfh: circular polarization handedness")
    p_build.add_argument("--lobes", type=int, default=None,
                         help="cloverleaf: petal count (3=Cloverleaf, 4=SPW)")
    p_build.add_argument("--lobe-perimeter-lambda", type=float, default=None,
                         help="cloverleaf: single-lobe perimeter [lambda]")
    p_build.add_argument("--alpha-deg", type=float, default=None,
                         help="cloverleaf: petal arc angle [deg]")
    p_build.add_argument("--gap-lambda", type=float, default=None,
                         help="cloverleaf: central feed hub gap [lambda]")
    p_build.add_argument("--segs-arc", type=int, default=None,
                         help="cloverleaf: arc chord segments per petal")
    p_build.add_argument("--architecture", default=None,
                         help="phased_array: architecture code (linear, planar, "
                              "hybrid, dbf_dual, adaptive_null, butler, "
                              "conformal_ring, sparse, curtain, endfire, tcda, "
                              "phased_yagi, cross_yagi, phased_verticals, "
                              "four_square, collinear)")
    p_build.add_argument("--nx", type=int, default=None,
                         help="phased_array/reflectarray: X/horizontal element count")
    p_build.add_argument("--ny", type=int, default=None,
                         help="phased_array/reflectarray: Y/vertical tier count")
    p_build.add_argument("--dx-lambda", type=float, default=None,
                         help="phased_array: spacing along X/Y/radius [lambda]")
    p_build.add_argument("--dy-lambda", type=float, default=None,
                         help="phased_array: row/tier spacing [lambda]")
    p_build.add_argument("--steer-az", type=float, default=None,
                         help="phased_array/reflectarray: azimuth beam steer [deg]")
    p_build.add_argument("--steer-el", type=float, default=None,
                         help="phased_array/reflectarray: elevation beam steer [deg]")
    p_build.add_argument("--null-az", type=float, default=None,
                         help="phased_array(adaptive_null): interference null angle [deg]")
    p_build.add_argument(
        "--taper",
        default=None,
        choices=("uniform", "cosine", "taylor", "chebyshev", "cosine_pedestal"),
        help="phased_array/aesa-custom: amplitude taper window",
    )
    p_build.add_argument(
        "--lattice",
        default="hex",
        choices=("hex", "rect", "circular_rings"),
        help="aesa-custom: array lattice topology (hex|rect|circular_rings)",
    )
    p_build.add_argument(
        "--pitch-mm",
        type=float,
        default=None,
        help="aesa-custom: element center-to-center pitch [mm]",
    )
    p_build.add_argument(
        "--element-type",
        default="dual_feed_patch",
        choices=("dual_feed_patch", "truncated_patch", "stacked_patch"),
        help="aesa-custom: radiating element topology",
    )
    p_build.add_argument(
        "--sll",
        type=float,
        default=28.0,
        help="aesa-custom: target peak sidelobe level [dB] (signed or positive, 15..50)",
    )
    p_build.add_argument(
        "--nbar",
        type=int,
        default=4,
        help="aesa-custom: Taylor n-bar equal-sidelobe parameter (2..10)",
    )
    p_build.add_argument(
        "--scan-theta",
        type=float,
        default=0.0,
        help="aesa-custom: elevation scan angle off boresight [deg] (-75..+75)",
    )
    p_build.add_argument(
        "--scan-phi",
        type=float,
        default=0.0,
        help="aesa-custom: azimuth scan plane angle [deg]",
    )
    p_build.add_argument(
        "--pol",
        default="rhcp",
        choices=("rhcp", "lhcp", "lp"),
        help="aesa-custom: polarization sense (rhcp|lhcp|lp)",
    )
    p_build.add_argument(
        "--port-mode",
        default="superposed_single",
        choices=("superposed_single", "multiport_per_element"),
        help="aesa-custom: superposed single excitation or per-element multi-port mode",
    )
    p_build.add_argument(
        "--subdiv",
        type=int,
        default=1,
        help="aesa-custom: per-patch mesh subdivision level (1..4, default 1)",
    )
    p_build.add_argument("--no-reflector", action="store_true",
                         help="phased_array: omit rear wire-grid reflector screen")
    p_build.add_argument("--element-length-lambda", type=float, default=None,
                         help="phased_array: element dipole length [lambda]")
    p_build.add_argument("--focal-lambda", type=float, default=None,
                         help="reflectarray: focal feed distance [lambda]")
    from .model.document import SURFACE_TEMPLATES

    p_build.add_argument(
        "--surface-kind",
        default="patch_ground",
        choices=SURFACE_TEMPLATES,
        help="surface: solid 3D metallic surface template (RWG MoM)",
    )
    p_build.add_argument(
        "--surface-param",
        action="append",
        default=[],
        metavar="KEY=VAL",
        help="surface: repeatable SI parameter override (e.g. patch_l_m=0.055)",
    )
    p_build.add_argument(
        "--conductivity",
        type=float,
        default=None,
        help="surface: finite metallic conductivity sigma [S/m] (default: PEC)",
    )
    p_build.add_argument(
        "--substrate-model",
        default=None,
        choices=("multilayer_25d", "pmchwt_3d"),
        help="surface: AFB-15 dielectric solver model (multilayer_25d | pmchwt_3d)",
    )
    p_build.add_argument(
        "--substrate-material",
        default=None,
        help=(
            "surface: curated RF material key "
            "(rogers_rt5880, fr4, rogers_ro4350b, alumina_995, ...)"
        ),
    )
    p_build.add_argument(
        "--eps-r",
        type=float,
        default=None,
        help="surface: dielectric relative permittivity εr (>= 1.0)",
    )
    p_build.add_argument(
        "--tan-delta",
        type=float,
        default=None,
        help="surface: dielectric loss tangent tan δ (>= 0.0)",
    )
    p_build.add_argument(
        "--substrate-h-mm",
        type=float,
        default=None,
        help="surface: dielectric thickness [mm]",
    )
    p_build.add_argument(
        "--substrate-layer",
        action="append",
        default=[],
        help=(
            "surface: repeatable bottom-to-top multilayer stackup layer "
            "H_MM:EPS_R:TAN_DELTA[:NAME] (overrides single-layer flags)"
        ),
    )
    p_build.add_argument(
        "--force", action="store_true", help="overwrite existing output file"
    )
    p_build.set_defaults(func=cmd_build)

    p_pre = sub.add_parser(
        "presets", help="M9s preset library: grouped built-ins + "
        "user-saved designs (full validated documents)")
    p_pre.add_argument("action", choices=("list", "show", "build",
                                          "save", "rm"))
    p_pre.add_argument("key", nargs="?", default=None,
                       help="preset key (from list)")
    p_pre.add_argument("--out", default=None,
                       help="build: save the design to this file")
    p_pre.add_argument("--from", dest="from_project", default=None,
                       help="save: project file to capture")
    p_pre.add_argument("--summary", default=None,
                       help="save: one-line summary")
    p_pre.add_argument("--store", default=None,
                       help="user preset store JSON (default: the "
                            "per-user emfieldbench presets.json)")
    p_pre.add_argument(
        "--force", action="store_true",
        help="overwrite an existing output file during preset build",
    )
    p_pre.set_defaults(func=cmd_presets)

    p_match = sub.add_parser(
        "match", help="solver-verified series-reactance matching "
                      "advisor (M9k)")
    p_match.add_argument("path")
    p_match.add_argument("--freq", type=float, default=None,
                         help="match frequency [Hz] "
                              "(default: meta.freq_hz)")
    p_match.add_argument("--zref", type=float, default=None,
                         help="reference Z [ohm] "
                              "(default: setup.zref_ohm)")
    p_match.add_argument(
        "--backend",
        default="reference_dense",
        help="solver backend (galerkin_pws | rwg_surface | galerkin_dense | "
             "reference_dense | mixed_dense | matrix_free | hmat | auto | "
             "gpu_dense | gpu_metal | nec2c; default: reference_dense)",
    )
    p_match.add_argument("--max-evals", type=int, default=6,
                         help="solve budget; exhaustion = refusal")
    p_match.add_argument("--ladder", default=None,
                         metavar="W:PULSE[,W:PULSE...]",
                         help="M9p spike: series ladder at distinct "
                              "pulses (lossless reactances)")
    p_match.add_argument("--target", default=None,
                         metavar="R+Xj",
                         help="ladder target Zin [ohm]")
    p_match.add_argument("--ladder-evals", type=int, default=160,
                         help="ladder solve budget (a full match "
                              "measures ~80 passes)")
    p_match.add_argument("--pad", action="store_true",
                         help="M9r lossy pad: one series r+jX lands "
                              "Zin on --zref exactly; efficiency is "
                              "reported, never hidden")
    p_match.add_argument("--apply", default=None, metavar="OUT",
                         help="write matched project (rjx load on the "
                              "source pulse) to OUT")
    p_match.add_argument(
        "--force", action="store_true", help="overwrite the output project file"
    )
    p_match.set_defaults(func=cmd_match)

    p_check = sub.add_parser("check", help="validate a project file and audit the model")
    p_check.add_argument("path")
    p_check.add_argument("--json", action="store_true", help="machine-readable report")
    p_check.set_defaults(func=cmd_check)

    p_info = sub.add_parser("info", help="summarize a project file")
    p_info.add_argument("path")
    p_info.add_argument(
        "--json", action="store_true", help="machine-readable report"
    )
    p_info.set_defaults(func=cmd_info)

    p_gui = sub.add_parser("gui", help="launch the desktop GUI (requires the gui extra)")
    p_gui.add_argument("path", nargs="?", default=None)
    p_gui.add_argument("--lang", default="en", choices=("en", "ru"),
                       help="workbench language (M9c; action log stays English)")
    p_gui.set_defaults(func=cmd_gui)

    p_mcp = sub.add_parser(
        "mcp",
        help="run the MCP server (stdio / streamable-http) or install into AI harnesses",
    )
    p_mcp.add_argument(
        "--core-only",
        action="store_true",
        help="expose only the 11 core AFB-10 tools (default: all 26)",
    )
    p_mcp.add_argument(
        "--transport",
        default="stdio",
        choices=("stdio", "streamable-http", "sse"),
        help="MCP transport protocol (default: stdio)",
    )
    p_mcp.add_argument(
        "--host",
        default="127.0.0.1",
        help="bind host for streamable-http / sse transport (default: 127.0.0.1)",
    )
    p_mcp.add_argument(
        "--port",
        type=int,
        default=8765,
        help="bind port for streamable-http / sse transport (default: 8765)",
    )
    p_mcp.add_argument(
        "--path",
        default="/mcp",
        help="URL path for streamable-http transport (default: /mcp)",
    )
    p_mcp.add_argument(
        "--stateless",
        action="store_true",
        help="enable stateless HTTP mode for streamable-http transport",
    )
    p_mcp.add_argument(
        "--status",
        action="store_true",
        help="list detected external MCP harnesses and EMFieldBench connection status",
    )
    p_mcp.add_argument(
        "--install",
        metavar="HARNESS",
        default=None,
        help=(
            "add/update EMFieldBench MCP in a harness config "
            "(opencode|claude_code|claude_desktop|codex|antigravity|cursor|deepseek_harness|zcode|all)"
        ),
    )
    p_mcp.add_argument(
        "--remove",
        metavar="HARNESS",
        default=None,
        help="remove EMFieldBench MCP from a harness config (or 'all')",
    )
    p_mcp.add_argument(
        "--http-url",
        default=None,
        help="remote streamable-http endpoint URL to write with --install",
    )
    p_mcp.set_defaults(func=cmd_mcp)

    p_solve = sub.add_parser(
        "solve", help="dense CPU FP64 reference solve (formulation AFB-EFIE-PULSE-1.0)"
    )
    p_solve.add_argument("path")
    p_solve.add_argument("--freq", type=float, default=None,
                         help="override solve frequency [Hz] (default: meta.freq_hz)")
    p_solve.add_argument("--json", action="store_true", help="machine-readable output")
    p_solve.add_argument(
        "--backend",
        default="reference_dense",
        help="solver backend: galerkin_pws (PWS exact-kernel MoM, FP64) | "
        "rwg_surface (Full-Wave 3D Surface RWG MoM, FP64) | "
        "galerkin_dense (Galerkin v2, FP64) | "
        "reference_dense (Pulse v1, FP64) | mixed_dense (Strategy C, M4) | "
        "matrix_free (Strategy D, M5 GMRES) | hmat (Strategy E/F, M6 ACA "
        "hierarchical) | auto (M7 measured policy, docs/SOLVER_SELECTION.md) | "
        "gpu_dense (Strategy B, M3) | "
        "gpu_metal (Apple Silicon Metal / Accelerate) | "
        "nec2c (external NEC-2 engine, M2e)",
    )
    p_solve.add_argument(
        "--precision",
        default="fp64",
        help="solve precision: fp64 (reference) | fp32 | tf32 | fp16 | bf16 | "
        "split_fp32 (mixed_dense: reduced factorization + FP64 refinement, M4)",
    )
    p_solve.set_defaults(func=cmd_solve)

    p_nec = sub.add_parser(
        "nec-export",
        help="translate a project into nec2c-dialect NEC cards (M2e, Strategy H)",
    )
    p_nec.add_argument("path")
    p_nec.add_argument("-o", "--output", default=None, help="output file (default: stdout)")
    p_nec.add_argument(
        "--freq-hz",
        type=float,
        default=None,
        help="override the design frequency for the FR card (default: meta.freq_hz)",
    )
    p_nec.set_defaults(func=cmd_nec_export)

    p_bench = sub.add_parser("bench", help="run benchmark-card regression gates")
    p_bench.add_argument("cards", nargs="*", help="card JSON files (default: --dir)")
    p_bench.add_argument(
        "--dir", default=None, help=f"card directory (default: {_DEFAULT_CARDS_DIR})"
    )
    p_bench.add_argument("--json", action="store_true", help="machine-readable output")
    p_bench.set_defaults(func=cmd_bench)

    p_bo = sub.add_parser(
        "bakeoff",
        help="run the full solver portfolio over one deck and emit a "
             "reproducible benchmark dashboard (M7)",
    )
    p_bo.add_argument("path")
    p_bo.add_argument("--freqs", default=None,
                      help="comma-separated frequencies in Hz "
                           "(default: the project freq_hz)")
    p_bo.add_argument("--backends", default=None,
                      help="comma-separated backend[:precision] specs "
                           "(default: the full Strategy portfolio)")
    p_bo.add_argument("--repeat", type=int, default=3,
                      help="timed repetitions after one warmup (default 3)")
    p_bo.add_argument("--out", default=None,
                      help="write the JSON dashboard artifact to this path")
    p_bo.set_defaults(func=cmd_bakeoff)

    p_nf = sub.add_parser(
        "nearfield",
        help="near-field E/H samples at the design frequency (engine M2a, "
             "CLI window M8)",
    )
    p_nf.add_argument("path")
    p_nf.add_argument(
        "--points", default=None,
        help="'x,y,z;x,y,z,…' sample points in metres (project frame)",
    )
    p_nf.add_argument(
        "--box", default=None,
        help="window 'x0,y0,z0,x1,y1,z1' in metres (grid via --samples)",
    )
    p_nf.add_argument("--samples", default="5,5,5",
                      help="grid points per axis, nx,ny,nz (default 5,5,5)")
    p_nf.add_argument(
        "--backend",
        default="reference_dense",
        help="solver backend (galerkin_pws | rwg_surface | galerkin_dense | "
        "reference_dense | mixed_dense | matrix_free | hmat | auto | "
        "gpu_dense | gpu_metal | nec2c)",
    )
    p_nf.add_argument("--out", default=None,
                      help="write near-field CSV to this path")
    p_nf.add_argument("--json", action="store_true",
                      help="machine-readable output")
    p_nf.set_defaults(func=cmd_nearfield)

    p_opt = sub.add_parser(
        "optimize",
        help="single-frequency SWR optimizer over bounded wire-endpoint "
             "coordinates (M8b; every evaluation is a full gated solve)",
    )
    p_opt.add_argument("path")
    p_opt.add_argument(
        "--param", action="append", required=True, metavar="SPEC",
        help="WIRE:ENDPOINT:AXIS:LO:HI[:INIT] (project length units), "
             "repeatable, e.g. 1:p2:y:0.3:6.0",
    )
    p_opt.add_argument("--freq", type=float, default=None,
                       help="target frequency Hz (default: project freq_hz)")
    p_opt.add_argument("--zref", type=float, default=None,
                       help="SWR reference ohm (default: setup.zref_ohm)")
    p_opt.add_argument("--max-evals", type=int, default=300,
                       help="hard cap on full-solve evaluations (refusal on "
                            "overrun, default 300)")
    p_opt.add_argument(
        "--backend",
        default="reference_dense",
        help="solver backend (galerkin_pws | rwg_surface | galerkin_dense | "
        "reference_dense | mixed_dense | matrix_free | hmat | auto | "
        "gpu_dense | gpu_metal | nec2c)",
    )
    p_opt.add_argument("--out", default=None,
                       help="write the optimized project to this path")
    p_opt.add_argument("--json", action="store_true",
                       help="machine-readable output")
    p_opt.set_defaults(func=cmd_optimize)

    p_cv = sub.add_parser(
        "convert",
        help="clean-room .maa <-> .emfb.json interoperability (M8c)",
    )
    p_cv.add_argument("src", help="input (.maa/.mma or .emfb.json)")
    p_cv.add_argument("dst", help="output (.emfb.json or .maa)")
    p_cv.set_defaults(func=cmd_convert)

    p_rp = sub.add_parser(
        "report",
        help="bilingual (en/ru) vector PDF dossier + PNG/SVG figures (M8e)",
    )
    p_rp.add_argument("path")
    p_rp.add_argument("--freq", type=float, default=None,
                      help="report frequency Hz (default: project freq_hz)")
    p_rp.add_argument("--backend", default="reference_dense",
                      help="solver backend (galerkin_pws | rwg_surface | "
                           "galerkin_dense | reference_dense | "
                           "mixed_dense | matrix_free | hmat | auto | "
                           "gpu_dense | gpu_metal | nec2c)")
    p_rp.add_argument("--band", type=float, nargs=2, default=None,
                      metavar=("F1", "F2"),
                      help="sweep band Hz (default: design ±1%%)")
    p_rp.add_argument("--points", type=int, default=7,
                      help="sweep points (default 7)")
    p_rp.add_argument("--lang", default="en", choices=("en", "ru"),
                      help="report language (default en)")
    p_rp.add_argument("--out", default=None, help="write vector PDF here")
    p_rp.add_argument("--figs", default=None, metavar="STEM",
                      help="write sweep+pattern figures as STEM_sweep/STEM_pattern")
    p_rp.add_argument(
        "--fig-format", default="png", choices=("png", "svg"),
        help="figure format: png or svg (default: png)",
    )
    p_rp.add_argument(
        "--verify-mesh",
        action="store_true",
        help="run ~1.4x mesh convergence check and stamp deltas into the dossier (AFB-14)",
    )
    p_rp.add_argument(
        "--convergence-factor",
        type=float,
        default=1.4,
        help="refinement factor for --verify-mesh (default: 1.4)",
    )
    p_rp.add_argument("--json", action="store_true",
                      help="print the exact payload the dossier renders")
    p_rp.set_defaults(func=cmd_report)

    p_ff = sub.add_parser(
        "farfield",
        help="far-field pattern at the design frequency (M2a: gains, power balance, F/B)",
    )
    p_ff.add_argument("path")
    p_ff.add_argument("--freq", type=float, default=None,
                      help="override far-field frequency [Hz] (default: meta.freq_hz)")
    p_ff.add_argument("--json", action="store_true", help="machine-readable output")
    p_ff.add_argument(
        "--backend",
        default="reference_dense",
        help="solver backend (galerkin_pws | rwg_surface | galerkin_dense | "
        "reference_dense | mixed_dense | matrix_free | hmat | auto | "
        "gpu_dense | gpu_metal | nec2c)",
    )
    p_ff.add_argument(
        "--zenith-step",
        type=float,
        default=DEFAULT_ZENITH_STEP_DEG,
        help=f"zenith grid step [deg] (default {DEFAULT_ZENITH_STEP_DEG:g})",
    )
    p_ff.add_argument(
        "--azimuth-step",
        type=float,
        default=DEFAULT_AZIMUTH_STEP_DEG,
        help=f"azimuth grid step [deg] (default {DEFAULT_AZIMUTH_STEP_DEG:g})",
    )
    p_ff.add_argument("--out", default=None, help="dataset stem for the §5 export (JSON + .npy)")
    p_ff.set_defaults(func=cmd_farfield)

    p_sw = sub.add_parser("sweep", help="frequency sweep: Zin/SWR + optional far field (M2a)")
    p_sw.add_argument("path")
    p_sw.add_argument("--json", action="store_true", help="machine-readable output")
    p_sw.add_argument(
        "--backend",
        default="reference_dense",
        help="solver backend (galerkin_pws | rwg_surface | galerkin_dense | "
        "reference_dense | mixed_dense | matrix_free | hmat | auto | "
        "gpu_dense | gpu_metal | nec2c)",
    )
    freq_grp = p_sw.add_mutually_exclusive_group(required=True)
    freq_grp.add_argument("--freqs", help="comma-separated frequencies [Hz]")
    freq_grp.add_argument(
        "--range",
        nargs=3,
        metavar=("F1", "F2", "N"),
        dest="f_range",
        help="f1 f2 n — n linearly spaced frequencies in [f1, f2] [Hz]",
    )
    p_sw.add_argument(
        "--far-field",
        action="store_true",
        help="also compute per-point far-field Ga / F/B / power balance (slow)",
    )
    p_sw.add_argument(
        "--zenith-step", type=float, default=DEFAULT_ZENITH_STEP_DEG,
        help=f"zenith grid step [deg] (default {DEFAULT_ZENITH_STEP_DEG:g})",
    )
    p_sw.add_argument(
        "--azimuth-step", type=float, default=DEFAULT_AZIMUTH_STEP_DEG,
        help=f"azimuth grid step [deg] (default {DEFAULT_AZIMUTH_STEP_DEG:g})",
    )
    p_sw.add_argument("--out", default=None, help="write the §4 sweep CSV to this path")
    p_sw.set_defaults(func=cmd_sweep)

    p_ex = sub.add_parser(
        "export", help="result exports: currents / farfield / sweep / touchstone (M2a)"
    )
    p_ex.add_argument("path")
    p_ex.add_argument(
        "kind",
        choices=("currents", "farfield", "sweep", "touchstone"),
        help="what to export",
    )
    p_ex.add_argument(
        "--out", default=None, help="output stem (suffixes appended per kind, e.g. _currents.csv)"
    )
    p_ex.add_argument("--json", action="store_true", help="machine-readable output")
    p_ex.add_argument(
        "--backend",
        default="reference_dense",
        help="solver backend (galerkin_pws | rwg_surface | galerkin_dense | "
        "reference_dense | mixed_dense | matrix_free | hmat | auto | "
        "gpu_dense | gpu_metal | nec2c)",
    )
    ex_freq = p_ex.add_mutually_exclusive_group()
    ex_freq.add_argument("--freqs", help="for kind=sweep: comma-separated frequencies [Hz]")
    ex_freq.add_argument(
        "--range",
        nargs=3,
        metavar=("F1", "F2", "N"),
        dest="f_range",
        help="for kind=sweep: f1 f2 n linearly spaced frequencies [Hz]",
    )
    p_ex.add_argument("--far-field", action="store_true", help="for kind=sweep: include far field")
    p_ex.add_argument(
        "--zenith-step", type=float, default=DEFAULT_ZENITH_STEP_DEG,
        help=f"zenith grid step [deg] (default {DEFAULT_ZENITH_STEP_DEG:g})",
    )
    p_ex.add_argument(
        "--azimuth-step", type=float, default=DEFAULT_AZIMUTH_STEP_DEG,
        help=f"azimuth grid step [deg] (default {DEFAULT_AZIMUTH_STEP_DEG:g})",
    )
    p_ex.set_defaults(func=cmd_export)

    # -- AFB-01: git-like revisions (rev log/commit/branch/checkout/diff) ----
    p_rev = sub.add_parser(
        "rev",
        help="in-file git-like revisions: log / commit / branch / checkout / diff (AFB-01)",
    )
    rev_sub = p_rev.add_subparsers(dest="rev_cmd", metavar="ACTION")

    p_rlog = rev_sub.add_parser("log", help="list revisions (newest first)")
    p_rlog.add_argument("path")
    p_rlog.add_argument("--branch", default=None, help="walk only this branch's parent chain")
    p_rlog.add_argument("--json", action="store_true", help="machine-readable JSON array")
    p_rlog.set_defaults(func=cmd_rev_log)

    p_rcom = rev_sub.add_parser("commit", help="commit current model state as a new revision")
    p_rcom.add_argument("path")
    p_rcom.add_argument("-m", "--message", required=True, help="non-empty commit message")
    p_rcom.add_argument(
        "--metrics-json",
        default=None,
        help="optional solve/farfield JSON file to populate metrics_summary",
    )
    p_rcom.add_argument("--json", action="store_true", help="machine-readable output")
    p_rcom.set_defaults(func=cmd_rev_commit)

    p_rbr = rev_sub.add_parser("branch", help="create a new branch and switch HEAD to it")
    p_rbr.add_argument("path")
    p_rbr.add_argument("name", help="new branch name")
    p_rbr.add_argument("--from", dest="from_rev", default=None, help="base rev_id (default: HEAD)")
    p_rbr.add_argument(
        "--preset",
        dest="preset_key",
        default=None,
        help="apply a preset model as the initial commit on the new branch",
    )
    p_rbr.add_argument("--json", action="store_true", help="machine-readable output")
    p_rbr.set_defaults(func=cmd_rev_branch)

    p_rchk = rev_sub.add_parser("checkout", help="restore a branch or revision into the project")
    p_rchk.add_argument("path")
    p_rchk.add_argument("target", help="branch name or rev_id")
    p_rchk.add_argument("--json", action="store_true", help="machine-readable output")
    p_rchk.set_defaults(func=cmd_rev_checkout)

    p_rdiff = rev_sub.add_parser("diff", help="structural and metric diff between two revisions")
    p_rdiff.add_argument("path")
    p_rdiff.add_argument("rev_a", help="base revision or branch (or WORKTREE)")
    p_rdiff.add_argument("rev_b", help="target revision or branch (or WORKTREE)")
    p_rdiff.add_argument("--json", action="store_true", help="machine-readable JSON diff")
    p_rdiff.set_defaults(func=cmd_rev_diff)

    # -- AFB-02: pass/fail specification limit masks (check-limits) ----------
    p_lim = sub.add_parser(
        "check-limits",
        help="evaluate setup.limits pass/fail specification masks (AFB-02)",
    )
    p_lim.add_argument("path")
    p_lim.add_argument("--json", action="store_true", help="machine-readable LimitReport JSON")
    p_lim.add_argument(
        "--backend",
        default=None,
        help="solver backend (default: galerkin_pws for wires, rwg_surface for 3D surfaces)",
    )
    p_lim.add_argument(
        "--range",
        nargs=3,
        metavar=("F1", "F2", "N"),
        dest="f_range",
        default=None,
        help="optional f1 f2 n linear sweep [Hz] (default: single point at meta.freq_hz)",
    )
    p_lim.set_defaults(func=cmd_check_limits)

    # -- AFB-03: feedline / balun post-processing (feedline) -----------------
    p_fl = sub.add_parser(
        "feedline",
        help="transform antenna-terminal Zin through balun + lossy feedline (AFB-03)",
    )
    p_fl.add_argument("path")
    p_fl.add_argument(
        "--cable",
        default="ideal_50",
        help="cable preset (ideal_50, rg58, rg213, lmr400, rg6_75, ladder_450, custom)",
    )
    p_fl.add_argument("--length", type=float, default=0.0, help="feedline length [m]")
    p_fl.add_argument(
        "--balun",
        default="1:1",
        help="ideal balun impedance ratio (1:1, 4:1, 9:1, 1:4)",
    )
    p_fl.add_argument(
        "--freq",
        type=float,
        default=None,
        dest="freq_hz",
        help="frequency [Hz] (default: document meta.freq_hz)",
    )
    p_fl.add_argument(
        "--zref",
        type=float,
        default=None,
        help="shack-end reference impedance [ohm] (default: setup.zref_ohm)",
    )
    p_fl.add_argument(
        "--backend",
        default=None,
        help="solver backend (default: galerkin_pws for wires, rwg_surface for 3D surfaces)",
    )
    p_fl.add_argument("--custom-z0", type=float, default=None, help="custom cable Z0 [ohm]")
    p_fl.add_argument(
        "--custom-vf",
        type=float,
        default=None,
        help="custom cable velocity factor (0..1]",
    )
    p_fl.add_argument(
        "--custom-alpha",
        type=float,
        default=None,
        help="custom cable attenuation at 100 MHz [dB/100m]",
    )
    p_fl.add_argument("--json", action="store_true", help="machine-readable FeedlineResult JSON")
    p_fl.set_defaults(func=cmd_feedline)

    # -- AFB-05: multi-port S-parameters, isolation & MIMO ECC (s-params) ----
    p_sp = sub.add_parser(
        "s-params",
        help="compute multi-port Z/S matrices, active SWR, MIMO ECC and Touchstone .sNp (AFB-05)",
    )
    p_sp.add_argument("path")
    p_sp.add_argument(
        "--freq",
        type=float,
        default=None,
        dest="freq_hz",
        help="single frequency [Hz] (default: document meta.freq_hz)",
    )
    p_sp.add_argument(
        "--range",
        nargs=3,
        metavar=("F1", "F2", "N"),
        dest="f_range",
        default=None,
        help="linear frequency sweep f1 f2 n [Hz] (mutually exclusive with --freq)",
    )
    p_sp.add_argument(
        "--backend",
        default="galerkin_pws",
        help="wire solver backend (default: galerkin_pws)",
    )
    p_sp.add_argument(
        "--mimo",
        action="store_true",
        help="also compute Z0-terminated 3D-pattern MIMO ECC, diversity gain and TARC",
    )
    p_sp.add_argument(
        "--weights",
        default=None,
        help='comma-separated port excitation weights (e.g. "1,0.5j" or "1@0,1@90")',
    )
    p_sp.add_argument(
        "--out",
        default=None,
        help="write Touchstone .sNp file to this path (refuses overwrite without --force)",
    )
    p_sp.add_argument("--force", action="store_true", help="overwrite existing --out file")
    p_sp.add_argument(
        "--freq-unit",
        default="MHz",
        help="Touchstone frequency unit (Hz, kHz, MHz, GHz; default: MHz)",
    )
    p_sp.add_argument(
        "--format",
        default="RI",
        dest="ts_format",
        help="Touchstone data format (RI, MA, DB; default: RI)",
    )
    p_sp.add_argument("--json", action="store_true", help="machine-readable JSON output")
    p_sp.set_defaults(func=cmd_s_params)

    # -- AFB-07: Time-Domain Reflectometry impedance profile (tdr) -----------
    p_tdr = sub.add_parser(
        "tdr",
        help="compute distance-resolved TDR Z(x) / rho(x) impedance profile (AFB-07)",
    )
    p_tdr.add_argument("path")
    p_tdr.add_argument(
        "--range",
        nargs=3,
        required=True,
        metavar=("F1", "F2", "N"),
        dest="f_range",
        help="uniform linear frequency sweep f1 f2 n [Hz] (n >= 8)",
    )
    p_tdr.add_argument(
        "--vf",
        type=float,
        default=1.0,
        help="velocity factor in (0, 1] (default: 1.0 free space)",
    )
    p_tdr.add_argument(
        "--window",
        default="hann",
        choices=("hann", "rectangular", "kaiser"),
        help="one-sided low-pass spectral window (default: hann)",
    )
    p_tdr.add_argument(
        "--backend",
        default=None,
        help="solver backend (default: galerkin_pws for wires, rwg_surface for 3D surfaces)",
    )
    p_tdr.add_argument(
        "--out",
        default=None,
        help="write TDR profile CSV to this path (refuses overwrite without --force)",
    )
    p_tdr.add_argument("--force", action="store_true", help="overwrite existing --out file")
    p_tdr.add_argument("--json", action="store_true", help="machine-readable TDRProfile JSON")
    p_tdr.set_defaults(func=cmd_tdr)

    # -- AFB-04: Dynamic Parameter Scrub / parametric sweep (param-sweep) ----
    p_ps = sub.add_parser(
        "param-sweep",
        help="evaluate a guarded 1D parametric sweep grid (AFB-04)",
    )
    p_ps.add_argument("path")
    p_ps.add_argument(
        "--target",
        required=True,
        help=(
            "parameter spec: wire:<id>:<p1|p2>:<x|y|z|length>, "
            "wire:<id>:length, height, load:<idx>:<param>, "
            "source:<idx>:<voltage_v|phase_deg>, or frequency"
        ),
    )
    p_ps.add_argument("--min", type=float, required=True, dest="v_min", help="grid minimum (SI)")
    p_ps.add_argument("--max", type=float, required=True, dest="v_max", help="grid maximum (SI)")
    p_ps.add_argument(
        "--steps",
        type=int,
        default=31,
        help="odd number of grid points >= 3 (default: 31)",
    )
    p_ps.add_argument(
        "--backend",
        default="galerkin_pws",
        help="wire solver backend (default: galerkin_pws)",
    )
    p_ps.add_argument(
        "--include-3d",
        action="store_true",
        help="also compute 3D far-field summary per valid frame",
    )
    p_ps.add_argument("--json", action="store_true", help="machine-readable JSON summary")
    p_ps.set_defaults(func=cmd_param_sweep)

    # -- AFB-06: Tolerance Sensitivity (Tornado) & Monte Carlo Yield ---------
    p_tol = sub.add_parser(
        "tolerance",
        help="tolerance sensitivity tornado and seeded Monte Carlo yield (AFB-06)",
    )
    p_tol.add_argument("path")
    p_tol.add_argument(
        "--spec",
        action="append",
        required=True,
        help=(
            "repeatable tolerance spec: wire_length:<id>:<tol>[:pct], "
            "wire_coord:<id>:<p1|p2>:<x|y|z>:<tol>[:pct], "
            "radius:<id>:<tol_mm>[:pct], height:<tol>[:pct], "
            "or load:<idx>:<param>:<tol>[:pct]"
        ),
    )
    p_tol.add_argument(
        "--trials",
        type=int,
        default=100,
        help="number of Monte Carlo trials (default: 100)",
    )
    p_tol.add_argument(
        "--max-trials",
        type=int,
        default=10000,
        help="hard safety ceiling on --trials (default: 10000)",
    )
    p_tol.add_argument("--seed", type=int, default=42, help="RNG seed (default: 42)")
    p_tol.add_argument(
        "--backend",
        default=None,
        help="solver backend (default: gpu_dense when CUDA available, else galerkin_pws)",
    )
    p_tol.add_argument(
        "--target-swr",
        type=float,
        default=None,
        help="fallback SWR pass ceiling when setup.limits is empty (default: 2.0)",
    )
    p_tol.add_argument(
        "--range",
        nargs=3,
        default=None,
        metavar=("F1", "F2", "N"),
        dest="f_range",
        help="optional frequency band f1 f2 n [Hz] for envelope percentiles",
    )
    p_tol.add_argument("--json", action="store_true", help="machine-readable JSON report")
    p_tol.set_defaults(func=cmd_tolerance)

    # -- AFB-08: Pattern Waterfall (Angle x Frequency far-field grid) --------
    p_wf = sub.add_parser(
        "pattern-waterfall",
        help="frequency-vs-angle far-field pattern waterfall (AFB-08)",
    )
    p_wf.add_argument("path")
    p_wf.add_argument(
        "--range",
        nargs=3,
        required=True,
        metavar=("F1", "F2", "N"),
        dest="f_range",
        help="linear frequency grid f1 f2 n [Hz] (n >= 2)",
    )
    p_wf.add_argument(
        "--cut",
        default="az",
        choices=("az", "E", "H"),
        help="pattern cut plane: az, E, or H (default: az)",
    )
    p_wf.add_argument(
        "--step",
        type=float,
        default=5.0,
        help="angular step [deg] dividing 360 evenly (default: 5.0)",
    )
    p_wf.add_argument(
        "--backend",
        default=None,
        help="solver backend (default: rwg_surface for 3D surfaces, galerkin_pws for wires)",
    )
    p_wf.add_argument(
        "--out",
        default=None,
        help="optional CSV output path (freq_hz,angle_deg,gain_dbi,fb_db)",
    )
    p_wf.add_argument(
        "--force",
        action="store_true",
        help="overwrite existing --out CSV file",
    )
    p_wf.add_argument(
        "--json",
        action="store_true",
        help="machine-readable JSON output",
    )
    p_wf.set_defaults(func=cmd_pattern_waterfall)

    # -- AFB-09: NanoVNA .s1p import (vna-import) ---------------------------
    p_vna = sub.add_parser(
        "vna-import",
        help="import a NanoVNA Touchstone 1-port .s1p measurement (AFB-09)",
    )
    p_vna.add_argument("path", help="Touchstone .s1p file")
    p_vna.add_argument(
        "--zref",
        type=float,
        default=50.0,
        help="reference impedance to renormalize to [ohm] (default: 50)",
    )
    p_vna.add_argument("--json", action="store_true", help="machine-readable JSON output")
    p_vna.set_defaults(func=cmd_vna_import)

    # -- AFB-09: vector phasing / beam steering (align) ----------------------
    p_align = sub.add_parser(
        "align",
        help="superpose cached per-port fields for given weights (AFB-09)",
    )
    p_align.add_argument("path")
    p_align.add_argument(
        "--weights",
        required=True,
        help='comma-separated weights, e.g. "1@0deg,1@90deg" or "1,1j"',
    )
    p_align.add_argument(
        "--freq",
        type=float,
        default=None,
        help="frequency [Hz] (default: document meta.freq_hz)",
    )
    p_align.add_argument(
        "--backend",
        default=None,
        help="solver backend (default: galerkin_pws)",
    )
    p_align.add_argument(
        "--step",
        type=float,
        default=5.0,
        help="angular step [deg] for the far-field grid (default: 5)",
    )
    p_align.add_argument(
        "--apply",
        default=None,
        metavar="OUT",
        help="write project with equivalent source phases to OUT "
        "(refuses overwrite without --force)",
    )
    p_align.add_argument(
        "--force", action="store_true", help="overwrite existing --apply output"
    )
    p_align.add_argument("--json", action="store_true", help="machine-readable JSON output")
    p_align.set_defaults(func=cmd_align)

    # -- AFB-11: External 3D CAD surface mesh import (.stl / .obj) -----------
    p_imp = sub.add_parser(
        "import-mesh",
        help="import an external 3D CAD .stl/.obj surface mesh for RWG MoM (AFB-11)",
    )
    p_imp.add_argument("src", help="input .stl (ASCII/binary) or .obj triangle mesh file")
    p_imp.add_argument("out", help="output .emfb.json project path")
    p_imp.add_argument(
        "--unit",
        default="mm",
        choices=("mm", "cm", "m", "in"),
        help="input CAD coordinate unit (default: mm)",
    )
    p_imp.add_argument(
        "--freq",
        type=float,
        required=True,
        help="design frequency [Hz] for RWG electrical validation",
    )
    p_imp.add_argument(
        "--feed-xyz",
        nargs=3,
        type=float,
        action="append",
        default=[],
        metavar=("X", "Y", "Z"),
        help="assign delta-gap feed to nearest interior RWG edge to (X,Y,Z) [m] (repeatable)",
    )
    p_imp.add_argument(
        "--feed-edge",
        type=int,
        action="append",
        default=[],
        help="explicit interior RWG edge index for delta-gap feed (repeatable)",
    )
    p_imp.add_argument(
        "--bridge-groups",
        nargs=2,
        default=None,
        metavar=("GROUP_A", "GROUP_B"),
        help="detect delta-gap feed edge(s) spanning two named .obj groups",
    )
    p_imp.add_argument(
        "--weld-tol",
        type=float,
        default=1e-7,
        help="spatial vertex welding tolerance [m] (default: 1e-7)",
    )
    p_imp.add_argument(
        "--zref",
        type=float,
        default=50.0,
        help="reference impedance [ohm] (default: 50)",
    )
    p_imp.add_argument(
        "--ground-mode",
        default="free",
        choices=("free", "perfect", "real"),
        help="ground model (default: free)",
    )
    p_imp.add_argument(
        "--name",
        default=None,
        help="optional project name (default: stem of input file)",
    )
    p_imp.add_argument(
        "--force", action="store_true", help="overwrite existing output file"
    )
    p_imp.add_argument(
        "--json", action="store_true", help="machine-readable JSON summary"
    )
    p_imp.set_defaults(func=cmd_import_mesh)

    p_vm = sub.add_parser(
        "verify-mesh",
        help="1-click mesh convergence verification (~1.4x refinement) + trust audit (AFB-14)",
    )
    p_vm.add_argument("path", help="project .emfb.json path")
    p_vm.add_argument("--freq", type=float, default=None, help="frequency [Hz]")
    p_vm.add_argument("--backend", default="auto", help="solver backend (default: auto)")
    p_vm.add_argument(
        "--factor",
        type=float,
        default=1.4,
        help="linear refinement factor in (1.05, 3.0] (default: 1.4)",
    )
    p_vm.add_argument("--s11-tol", type=float, default=0.50, help="Δ|S11| pass threshold [dB]")
    p_vm.add_argument(
        "--zin-rel-tol", type=float, default=0.05, help="relative |ΔZin| pass threshold (0.05 = 5%)"
    )
    p_vm.add_argument("--gain-tol", type=float, default=0.25, help="ΔGain pass threshold [dB]")
    p_vm.add_argument(
        "--strict",
        action="store_true",
        help="exit with code 2 when verdict is not_converged",
    )
    p_vm.add_argument("--json", action="store_true", help="machine-readable JSON report")
    p_vm.set_defaults(func=cmd_verify_mesh)

    p_ta = sub.add_parser(
        "trust-audit",
        help="explicit validity envelope & physics-regime audit (AFB-14)",
    )
    p_ta.add_argument("path", help="project .emfb.json path")
    p_ta.add_argument("--freq", type=float, default=None, help="frequency [Hz]")
    p_ta.add_argument(
        "--backend",
        default="auto",
        help="solver backend for post-solve invariants (default: auto)",
    )
    p_ta.add_argument(
        "--pre-solve-only",
        action="store_true",
        help="audit geometry & discretization only without solving",
    )
    p_ta.add_argument("--json", action="store_true", help="machine-readable JSON report")
    p_ta.set_defaults(func=cmd_trust_audit)

    p_hw = sub.add_parser(
        "hw-bench",
        help="run measured-hardware & cross-solver benchmark suite (AFB-14)",
    )
    p_hw.add_argument("cards", nargs="*", help="optional explicit hw-*.json card paths")
    p_hw.add_argument("--dir", default=None, help="cards directory (default: benchmarks/hardware)")
    p_hw.add_argument(
        "--no-cross-solver",
        action="store_true",
        help="skip live external nec2c cross-solver check",
    )
    p_hw.add_argument(
        "--plot",
        default=None,
        help="write Matplotlib error-bar overlay figure (png/svg/pdf)",
    )
    p_hw.add_argument("--markdown", action="store_true", help="print Markdown benchmark table")
    p_hw.add_argument("--json", action="store_true", help="machine-readable JSON report")
    p_hw.set_defaults(func=cmd_hw_bench)

    p_mat = sub.add_parser(
        "materials",
        help="list curated RF dielectric & planar substrate materials (AFB-15)",
    )
    p_mat.add_argument("--json", action="store_true", help="machine-readable JSON catalog")
    p_mat.set_defaults(func=cmd_materials)

    p_mie = sub.add_parser(
        "mie-rcs",
        help="solve 3D dielectric sphere PMCHWT scattering & compare vs exact Mie series (AFB-15)",
    )
    p_mie.add_argument(
        "--freq-mhz", type=float, default=3000.0, help="frequency [MHz] (default: 3000)"
    )
    p_mie.add_argument(
        "--radius-mm", type=float, default=23.873, help="sphere radius [mm] (default: 23.873)"
    )
    p_mie.add_argument(
        "--eps-r", type=float, default=4.0, help="relative permittivity εr (default: 4.0)"
    )
    p_mie.add_argument(
        "--tan-delta", type=float, default=0.0, help="loss tangent tan δ (default: 0.0)"
    )
    p_mie.add_argument(
        "--mu-r", type=float, default=1.0, help="relative permeability μr (default: 1.0)"
    )
    p_mie.add_argument(
        "--subdiv",
        type=int,
        default=2,
        choices=(0, 1, 2, 3),
        help="icosphere subdivision (default: 2)",
    )
    p_mie.add_argument("--json", action="store_true", help="machine-readable JSON output")
    p_mie.set_defaults(func=cmd_mie_rcs)

    for command in _PLANNED:
        p = sub.add_parser(command, help=f"not implemented yet — planned: {_PLANNED[command]}")
        p.add_argument("path", nargs="?", default=None)
        p.set_defaults(func=lambda a, c=command: _stub(c, a))

    return parser


def _load_metrics_json_file(path_str: str) -> dict[str, Any]:
    """Parse ``--metrics-json FILE`` (from ``solve --json`` or ``farfield --json``)."""
    raw_path = Path(path_str)
    try:
        data = json.loads(raw_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ProjectFileError(f"cannot read --metrics-json {path_str!r}: {exc}") from exc
    if not isinstance(data, dict):
        raise ProjectFileError("--metrics-json must contain a JSON object")
    out: dict[str, Any] = {}
    if "freq_hz" in data and data["freq_hz"] is not None:
        out["freq_hz"] = float(data["freq_hz"])
    zin = data.get("zin_ohm")
    if isinstance(zin, dict):
        r = zin.get("r_ohm", zin.get("re", zin.get("r")))
        x = zin.get("x_ohm", zin.get("im", zin.get("x")))
        if r is not None and x is not None:
            out["zin_ohm"] = {"r_ohm": float(r), "x_ohm": float(x)}
    for key in ("swr", "max_gain_dbi", "fb_db"):
        if key in data and data[key] is not None:
            out[key] = float(data[key])
    if "swr" not in out and "zin_ohm" in out:
        from .analysis.derived import swr_from_zin

        z = complex(out["zin_ohm"]["r_ohm"], out["zin_ohm"]["x_ohm"])
        zref = float(data.get("zref_ohm", 50.0))
        out["swr"] = float(swr_from_zin(z, zref))
    return out


def cmd_rev_log(args: argparse.Namespace) -> int:
    """List in-file revisions newest-first (AFB-01)."""
    from .core.revisions import list_revisions

    doc = _load(args)
    if doc is None:
        return 2
    records = list_revisions(doc, branch=args.branch)
    if args.json:
        print(json.dumps(records, indent=2, allow_nan=False))
        return 0
    if not records:
        print("no revisions yet")
        return 0
    for rec in records:
        ms = rec.get("metrics_summary")
        if isinstance(ms, dict):
            parts = []
            if ms.get("swr") is not None:
                parts.append(f"SWR {ms['swr']:.2f}")
            if ms.get("max_gain_dbi") is not None:
                parts.append(f"{ms['max_gain_dbi']:.2f} dBi")
            pill = " · ".join(parts) if parts else "no solve"
        else:
            pill = "no solve"
        print(
            f"{rec['rev_id']}  {rec['branch']}  {rec['created']}  "
            f"{rec['message']}  [{pill}]"
        )
    return 0


def cmd_rev_commit(args: argparse.Namespace) -> int:
    """Commit current document state as a new revision (AFB-01)."""
    from .core.revisions import commit_revision

    doc = _load(args)
    if doc is None:
        return 2
    metrics = _load_metrics_json_file(args.metrics_json) if args.metrics_json else None
    rev_id = commit_revision(doc, args.message, metrics=metrics)
    save_project(doc, Path(args.path))
    rec = doc.revisions[rev_id]
    if args.json:
        print(json.dumps(rec, indent=2, allow_nan=False))
        return 0
    print(f"committed {rev_id} on {rec['branch']}: {rec['message']}")
    return 0


def cmd_rev_branch(args: argparse.Namespace) -> int:
    """Create a new branch and switch HEAD to it (AFB-01), optionally from a preset."""
    from .core.revisions import apply_model_on_new_branch, create_branch

    doc = _load(args)
    if doc is None:
        return 2
    preset_key = getattr(args, "preset_key", None)
    if preset_key:
        from . import presets as P

        entry = P.find_preset(str(preset_key))
        if entry is None:
            raise ModelGuardError(f"unknown preset: {preset_key!r}")
        pdoc = P.preset_document(entry)
        pdoc.meta.emfieldbench_version = __version__
        res = apply_model_on_new_branch(
            doc,
            pdoc,
            args.name,
            message=f"Apply preset: {entry['title']} ({preset_key})",
            from_rev_id=args.from_rev,
        )
        save_project(doc, Path(args.path))
        if args.json:
            print(json.dumps(res, indent=2, allow_nan=False))
            return 0
        print(
            f"switched to new branch {res['branch']} with preset {preset_key} "
            f"(tip: {res['rev_id']})"
        )
        return 0
    name = create_branch(doc, args.name, from_rev_id=args.from_rev)
    save_project(doc, Path(args.path))
    if args.json:
        print(
            json.dumps(
                {"branch": name, "rev_id": doc.branches[name], "head": doc.head},
                indent=2,
                allow_nan=False,
            )
        )
        return 0
    tip = doc.branches[name] or "none"
    print(f"switched to new branch {name} (tip: {tip})")
    return 0


def cmd_rev_checkout(args: argparse.Namespace) -> int:
    """Checkout a branch or revision and persist updated project (AFB-01)."""
    from .core.revisions import checkout_revision

    doc = _load(args)
    if doc is None:
        return 2
    metrics = checkout_revision(doc, args.target)
    save_project(doc, Path(args.path))
    if args.json:
        print(
            json.dumps(
                {"head": doc.head, "metrics_summary": metrics},
                indent=2,
                allow_nan=False,
            )
        )
        return 0
    br = doc.head.get("branch") or "DETACHED"
    rv = doc.head.get("rev_id") or "none"
    print(f"checked out {rv} (HEAD: {br})")
    return 0


def cmd_rev_diff(args: argparse.Namespace) -> int:
    """Print structural + metric diff between two revisions (AFB-01)."""
    from .core.revisions import diff_revisions

    doc = _load(args)
    if doc is None:
        return 2
    diff = diff_revisions(doc, args.rev_a, args.rev_b)
    if args.json:
        print(json.dumps(diff, indent=2, allow_nan=False))
        return 0
    print(f"diff {diff['rev_a']} -> {diff['rev_b']}")
    w = diff["wires"]
    print(
        f"  wires: +{len(w['added'])} added, -{len(w['removed'])} removed, "
        f"~{len(w['modified'])} modified"
    )
    for mod in w["modified"]:
        dl = mod.get("delta_length")
        dl_s = f" dL={dl:+.6g}" if dl is not None else ""
        print(f"    wire #{mod['wire_id']}{dl_s}")
    if diff["loads"]:
        print(f"  loads: {len(diff['loads'])} change(s)")
    if diff["sources"]:
        print(f"  sources: {len(diff['sources'])} change(s)")
    if diff["surface"] is not None:
        print("  surface/parametric: modified")
    if diff["ground"]:
        print(f"  ground: {', '.join(sorted(diff['ground']))}")
    if diff["setup"]:
        print(f"  setup: {', '.join(sorted(diff['setup']))}")
    if diff["metrics"] is not None:
        parts = []
        dz = diff["metrics"].get("delta_zin_ohm")
        if dz is not None:
            parts.append(f"dZin={dz['r']:+.3g}{dz['x']:+.3g}j ohm")
        if "delta_swr" in diff["metrics"]:
            parts.append(f"dSWR={diff['metrics']['delta_swr']:+.3g}")
        if "delta_max_gain_dbi" in diff["metrics"]:
            parts.append(f"dGain={diff['metrics']['delta_max_gain_dbi']:+.3g} dBi")
        if "delta_fb_db" in diff["metrics"]:
            parts.append(f"dFB={diff['metrics']['delta_fb_db']:+.3g} dB")
        if parts:
            print(f"  metrics: {', '.join(parts)}")
    return 0


def cmd_check_limits(args: argparse.Namespace) -> int:
    """Evaluate setup.limits pass/fail specification masks (AFB-02)."""
    from .analysis.limits import evaluate_limits, parse_limits
    from .analysis.sweep import sweep_frequencies

    doc = _load(args)
    if doc is None:
        return 2
    rules = parse_limits(doc.setup.limits)
    if args.f_range is not None:
        try:
            f1 = float(args.f_range[0])
            f2 = float(args.f_range[1])
            n_pts = int(args.f_range[2])
        except ValueError as exc:
            _err(f"--range requires F1 F2 N: {exc}")
            return 2
        if n_pts < 1 or f1 <= 0.0 or f2 < f1:
            _err(f"invalid --range {args.f_range!r}")
            return 2
        if n_pts == 1:
            freqs = [f1]
        else:
            step = (f2 - f1) / (n_pts - 1)
            freqs = [f1 + i * step for i in range(n_pts)]
    else:
        freqs = [doc.meta.freq_hz]

    backend_name = args.backend
    if backend_name is None:
        backend_name = "rwg_surface" if doc.has_surface else "galerkin_pws"
    need_ff = any(r.metric in ("gain_dbi", "fb_db") for r in rules)

    try:
        ds = sweep_frequencies(
            doc,
            freqs,
            backend_name=backend_name,
            far_field=need_ff,
        )
        report = evaluate_limits(rules, ds.points)
    except ValueError as exc:
        _err(str(exc))
        return 2

    if args.json:
        print(json.dumps(report.to_dict(), indent=2, allow_nan=False))
        return 0 if report.passed else 2

    print(report.summary_text())
    for rr in report.rules:
        status = "PASS" if rr.passed else ("UNEVAL" if not rr.evaluable else "FAIL")
        margin_s = (
            "n/a" if math.isnan(rr.worst_margin) else f"{rr.worst_margin:+.3g}"
        )
        freq_s = (
            "" if rr.worst_freq_hz is None else f" @ {rr.worst_freq_hz / 1e6:.4f} MHz"
        )
        print(
            f"  [{status}] {rr.rule_id}: {rr.metric} {rr.op} {rr.threshold:g} "
            f"(margin {margin_s}{freq_s})"
        )
    return 0 if report.passed else 2


def cmd_feedline(args: argparse.Namespace) -> int:
    """Transform antenna-terminal Zin through balun + lossy feedline (AFB-03)."""
    from .analysis.feedline import FeedlineSpec, transform
    from .solver import SolveProblem, SolverOptions, get_backend

    doc = _load(args)
    if doc is None:
        return 2
    freq_hz = float(args.freq_hz) if args.freq_hz is not None else float(doc.meta.freq_hz)
    zref = float(args.zref) if args.zref is not None else float(doc.setup.zref_ohm)
    backend_name = args.backend or ("rwg_surface" if doc.has_surface else "galerkin_pws")

    try:
        spec = FeedlineSpec(
            cable=str(args.cable),
            length_m=float(args.length),
            balun_ratio=str(args.balun),
            zref_ohm=zref,
            custom_z0_ohm=args.custom_z0,
            custom_vf=args.custom_vf,
            custom_alpha_100mhz_db_per_100m=args.custom_alpha,
        )
        backend = get_backend(backend_name)
        sol = backend.solve(
            SolveProblem(document=doc, freq_hz=freq_hz),
            SolverOptions(backend=backend_name),
        )
        res = transform(sol.zin, freq_hz, spec)
    except ValueError as exc:
        _err(str(exc))
        return 2

    if args.json:
        print(json.dumps(res.to_dict(), indent=2, allow_nan=False))
        return 0

    print(
        f"feedline ({res.provenance['label']}, L={res.provenance['length_m']:g} m, "
        f"balun {res.provenance['balun_ratio']}) @ {freq_hz / 1e6:.4f} MHz"
    )
    print(f"  Z_ant   = {res.z_ant.real:+.4f}{res.z_ant.imag:+.4f}j ohm")
    print(
        f"  Z_shack = {res.z_shack.real:+.4f}{res.z_shack.imag:+.4f}j ohm  "
        f"(SWR {res.swr_shack:.4f})"
    )
    print(
        f"  Line Loss: {res.line_loss_db:.2f} dB · "
        f"Power to Antenna: {res.delivered_power_fraction * 100.0:.1f}%"
    )
    return 0


def cmd_s_params(args: argparse.Namespace) -> int:
    """Compute multi-port Z/S matrices, active SWR, MIMO ECC and Touchstone .sNp (AFB-05)."""
    from .analysis.multiport import (
        compute_mimo_from_doc,
        compute_s_params,
        count_document_ports,
        parse_weights_string,
        sweep_s_params,
        write_touchstone_snp,
    )

    doc = _load(args)
    if doc is None:
        return 2
    if args.freq_hz is not None and args.f_range is not None:
        _err("use either --freq or --range, not both")
        return 2

    n_sources = count_document_ports(doc)
    weights = None
    if args.weights is not None:
        if n_sources < 2:
            _err("multi-port analysis needs at least two sources")
            return 2
        try:
            weights = parse_weights_string(str(args.weights), n_sources)
        except ValueError as exc:
            _err(str(exc))
            return 2

    if args.f_range is not None:
        try:
            f1 = float(args.f_range[0])
            f2 = float(args.f_range[1])
            n_pts = int(args.f_range[2])
        except ValueError as exc:
            _err(f"--range requires F1 F2 N: {exc}")
            return 2
        if n_pts < 1 or f1 <= 0.0 or f2 < f1:
            _err(f"invalid --range {args.f_range!r}")
            return 2
        if n_pts == 1:
            freqs = [f1]
        else:
            step = (f2 - f1) / (n_pts - 1)
            freqs = [f1 + i * step for i in range(n_pts)]
    else:
        freqs = [float(args.freq_hz) if args.freq_hz is not None else float(doc.meta.freq_hz)]

    try:
        mimo_rep = None
        if len(freqs) == 1:
            if args.mimo:
                s_res, mimo_rep = compute_mimo_from_doc(
                    doc, freqs[0], backend_name=args.backend, weights=weights
                )
            else:
                s_res = compute_s_params(
                    doc, freqs[0], backend_name=args.backend, weights=weights
                )
            results = [s_res]
        else:
            results = sweep_s_params(
                doc, freqs, backend_name=args.backend, weights=weights
            )
            if args.mimo:
                mid = len(freqs) // 2
                _s_mid, mimo_rep = compute_mimo_from_doc(
                    doc, freqs[mid], backend_name=args.backend, weights=weights
                )
        if args.out:
            write_touchstone_snp(
                results,
                Path(args.out),
                freq_unit=str(args.freq_unit),
                data_format=str(args.ts_format),
                force=bool(args.force),
            )
    except (ValueError, FileExistsError) as exc:
        _err(str(exc))
        return 2

    if args.json:
        if len(results) == 1:
            payload: dict[str, Any] = results[0].to_dict()
        else:
            payload = {
                "n_ports": results[0].n_ports,
                "zref_ohm": results[0].zref_ohm,
                "points": [r.to_dict() for r in results],
            }
        if mimo_rep is not None:
            payload["mimo"] = mimo_rep.to_dict()
        if args.out:
            payload["touchstone_path"] = str(args.out)
        print(json.dumps(payload, indent=2, allow_nan=False))
        return 0

    r0 = results[0]
    sdb = r0.s_db()
    print(
        f"s-params ({r0.n_ports}-port, Zref={r0.zref_ohm:g} ohm, "
        f"{len(results)} freq pt(s)) @ {r0.freq_hz / 1e6:.4f} MHz"
    )
    for i in range(r0.n_ports):
        cells = "  ".join(
            f"S{i + 1}{j + 1}={sdb[i, j]:+6.2f} dB" for j in range(r0.n_ports)
        )
        print(f"  {cells}")
    if mimo_rep is not None:
        print(
            f"  MIMO: ECC[0,1]={mimo_rep.ecc[0, 1]:.4f}  "
            f"DG[0,1]={mimo_rep.diversity_gain_db[0, 1]:.2f} dB  "
            f"TARC={mimo_rep.tarc:.4f}"
        )
    if args.out:
        print(f"  wrote Touchstone -> {args.out}")
    return 0


def cmd_tdr(args: argparse.Namespace) -> int:
    """Compute distance-resolved TDR impedance profile from a frequency sweep (AFB-07)."""
    from .analysis.derived import reflection_coefficient
    from .analysis.sweep import sweep_frequencies
    from .analysis.tdr import compute_tdr_profile, write_tdr_csv
    from .model.hashing import document_model_hash

    doc = _load(args)
    if doc is None:
        return 2
    try:
        f1 = float(args.f_range[0])
        f2 = float(args.f_range[1])
        n_pts = int(args.f_range[2])
    except ValueError as exc:
        _err(f"--range requires F1 F2 N: {exc}")
        return 2
    if n_pts < 8 or f1 <= 0.0 or f2 <= f1:
        _err(f"invalid --range {args.f_range!r} (need 0 < F1 < F2 and N >= 8)")
        return 2

    freqs = np.linspace(f1, f2, n_pts)
    backend_name = args.backend or ("rwg_surface" if doc.has_surface else "galerkin_pws")
    zref = float(doc.setup.zref_ohm)

    try:
        ds = sweep_frequencies(doc, freqs.tolist(), backend_name=backend_name)
        gammas = np.array(
            [reflection_coefficient(pt.zin_ohm, zref) for pt in ds.points],
            dtype=np.complex128,
        )
        prof = compute_tdr_profile(
            freqs,
            gammas,
            z0_ohm=zref,
            vf=float(args.vf),
            window=str(args.window),
        )
        if args.out:
            write_tdr_csv(prof, Path(args.out), force=bool(args.force))
    except (ValueError, FileExistsError, OSError) as exc:
        _err(str(exc))
        return 2

    if args.json:
        payload = prof.to_dict()
        payload["provenance"] = {
            "backend": backend_name,
            "model_hash": document_model_hash(doc),
        }
        if args.out:
            payload["csv_path"] = str(args.out)
        print(json.dumps(payload, indent=2, allow_nan=False))
        return 0

    print(
        f"tdr ({prof.window}, Vf={prof.vf:.2f}, Z0={prof.z0_ohm:g} ohm, "
        f"BW={prof.bandwidth_hz / 1e6:.2f} MHz, dx~{prof.resolution_m:.2f} m)"
    )
    if prof.peaks:
        for i, pk in enumerate(prof.peaks, 1):
            z_after = pk.get("z_after_ohm")
            z_s = "inf" if z_after is None else f"{z_after:.2f} ohm"
            print(
                f"  peak {i}: x = {pk['distance_m']:.3f} m  "
                f"rho = {pk['rho']:+.4f}  Z_after = {z_s}"
            )
    else:
        print("  peaks: none above threshold")
    for warn in prof.warnings:
        print(f"  warning: {warn}")
    if args.out:
        print(f"  wrote CSV -> {args.out}")
    return 0


def cmd_param_sweep(args: argparse.Namespace) -> int:
    """Run a guarded 1D parametric grid sweep (AFB-04)."""
    from .analysis.param_scrub import (
        build_parametric_cache,
        format_param_target,
        parse_param_target,
    )
    from .model.hashing import document_model_hash

    doc = _load(args)
    if doc is None:
        return 2
    try:
        target = parse_param_target(str(args.target))
        cache = build_parametric_cache(
            doc,
            target,
            float(args.v_min),
            float(args.v_max),
            n_steps=int(args.steps),
            backend_name=str(args.backend),
            include_3d_pattern=bool(args.include_3d),
        )
    except (ModelGuardError, ValueError) as exc:
        _err(str(exc))
        return 2

    summary = cache.to_summary_dict()
    all_refused = summary["n_ok"] == 0
    if args.json:
        summary["provenance"] = {
            "backend": str(args.backend),
            "model_hash": document_model_hash(doc),
        }
        print(json.dumps(summary, indent=2, allow_nan=False))
        if all_refused:
            _err("all parameter sweep frames were refused")
            return 2
        return 0

    unit = target.unit()
    print(
        f"param-sweep {format_param_target(target)} "
        f"[{float(args.v_min):g} .. {float(args.v_max):g}] {unit} "
        f"({len(cache.frames)} steps, ok={summary['n_ok']}, refused={summary['n_refused']})"
    )
    print(
        f"  {'value':>14s}  {'status':<8s}  {'Zin [ohm]':>20s}  "
        f"{'SWR':>7s}  {'Ga [dBi]':>8s}  {'F/B':>7s}"
    )
    for f in cache.frames:
        if f.status != "ok":
            print(f"  {f.value:14.6g}  {'refused':<8s}  {f.reason or ''}")
        else:
            zin = f.zin_ohm
            zin_s = f"{zin.real:+.2f}{zin.imag:+.2f}j" if zin is not None else "-"
            swr_s = f"{f.swr:.3f}" if f.swr is not None and math.isfinite(f.swr) else "-"
            ga_s = (
                f"{f.max_gain_dbi:+.2f}"
                if f.max_gain_dbi is not None and math.isfinite(f.max_gain_dbi)
                else "-"
            )
            fb_s = (
                f"{f.fb_db:+.2f}"
                if f.fb_db is not None and math.isfinite(f.fb_db)
                else "-"
            )
            print(
                f"  {f.value:14.6g}  {'ok':<8s}  {zin_s:>20s}  "
                f"{swr_s:>7s}  {ga_s:>8s}  {fb_s:>7s}"
            )
    if cache.best_swr_idx is not None:
        bf = cache.frames[cache.best_swr_idx]
        print(f"  best SWR: {bf.swr:.4f} at {bf.value:g} {unit} (frame #{cache.best_swr_idx})")
    if all_refused:
        _err("all parameter sweep frames were refused")
        return 2
    return 0


def cmd_tolerance(args: argparse.Namespace) -> int:
    """Run tolerance sensitivity (tornado) and seeded Monte Carlo yield (AFB-06)."""
    import numpy as np

    from .analysis.tolerance import (
        parse_tolerance_spec,
        run_monte_carlo,
        run_sensitivity,
    )

    doc = _load(args)
    if doc is None:
        return 2
    n_trials = int(args.trials)
    max_trials = int(args.max_trials)
    if max_trials < 1:
        _err("--max-trials must be >= 1")
        return 2
    if n_trials < 1 or n_trials > max_trials:
        _err(f"--trials {n_trials} outside allowed range [1, {max_trials}]")
        return 2

    freqs_hz: list[float] | None = None
    if args.f_range is not None:
        try:
            f1 = float(args.f_range[0])
            f2 = float(args.f_range[1])
            n_f = int(args.f_range[2])
        except (TypeError, ValueError):
            _err(f"invalid --range {args.f_range!r} (expected F1 F2 N)")
            return 2
        if not (math.isfinite(f1) and math.isfinite(f2) and f1 > 0.0 and f2 >= f1 and n_f >= 1):
            _err(f"invalid --range {args.f_range!r}: require 0 < F1 <= F2 and N >= 1")
            return 2
        freqs_hz = [float(f) for f in np.linspace(f1, f2, n_f)]

    try:
        params = [parse_tolerance_spec(s) for s in (args.spec or [])]
        sens_rows = run_sensitivity(
            doc,
            params,
            freqs_hz=freqs_hz,
            backend_name=args.backend,
        )
        mc = run_monte_carlo(
            doc,
            params,
            n_trials=n_trials,
            seed=int(args.seed),
            freqs_hz=freqs_hz,
            backend_name=args.backend,
            target_swr=args.target_swr,
        )
    except (ModelGuardError, NotImplementedError, ValueError) as exc:
        _err(str(exc))
        return 2

    if args.json:
        payload = {
            **mc.to_dict(),
            "sensitivity": [r.to_dict() for r in sens_rows],
            "monte_carlo": mc.to_dict(),
        }
        print(json.dumps(payload, indent=2, allow_nan=False))
        return 0

    print("Sensitivity Ranking (Tornado):")
    for idx, row in enumerate(sens_rows, 1):
        lbl = row.param.display_label()
        if row.status != "ok":
            print(f"  {idx}. {lbl:38s}  REFUSED ({row.reason})")
        else:
            print(
                f"  {idx}. {lbl:38s}  "
                f"dSWR={row.span_swr:.4f}  df0={row.span_f0_hz / 1e3:.1f} kHz  "
                f"dGain={row.span_gain_dbi:.3f} dBi"
            )
    print(f"Production Yield: {mc.yield_percent:.1f}% (n={mc.n_trials}, seed={mc.seed})")
    print(
        f"  backend={mc.backend}  ok={mc.n_ok}/{mc.n_trials}  "
        f"pass={mc.n_pass}/{mc.n_trials}  refused={mc.n_refused}"
    )
    if mc.freqs_hz is None:
        p = mc.swr_percentiles
        if p.get("p50") is not None:
            print(f"  SWR percentiles: P05={p['p05']:.3f}  P50={p['p50']:.3f}  P95={p['p95']:.3f}")
    if mc.refusals:
        print(f"  refusal reasons (first {len(mc.refusals)}):")
        for r in mc.refusals[:5]:
            print(f"    - {r}")
    return 0


def cmd_pattern_waterfall(args: argparse.Namespace) -> int:
    """Compute a frequency-vs-angle far-field pattern waterfall (AFB-08)."""
    import numpy as np

    from .analysis.waterfall import compute_pattern_waterfall

    doc = load_project(Path(args.path))
    f1_s, f2_s, n_s = args.f_range
    try:
        f1 = float(f1_s)
        f2 = float(f2_s)
        n_pts = int(n_s)
    except ValueError as exc:
        raise ModelGuardError(
            f"invalid --range {args.f_range!r}; expected F1 F2 N"
        ) from exc
    if n_pts < 2 or not (math.isfinite(f1) and math.isfinite(f2)) or f1 <= 0 or f2 <= f1:
        raise ModelGuardError(
            "--range requires finite 0 < F1 < F2 and N >= 2"
        )
    freqs = np.linspace(f1, f2, n_pts)
    res = compute_pattern_waterfall(
        doc,
        freqs,
        cut=str(args.cut),
        step_deg=float(args.step),
        backend_name=args.backend,
    )
    if args.out:
        out_path = Path(args.out)
        if out_path.exists() and not args.force:
            raise ProjectFileError(
                f"refusing to overwrite existing file {out_path}; pass --force"
            )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(res.to_csv(), encoding="utf-8")

    if args.json:
        print(json.dumps(res.to_dict(), indent=2))
        return 0

    g_fin = res.gain_dbi[np.isfinite(res.gain_dbi)]
    g_max = float(np.max(g_fin)) if g_fin.size else float("nan")
    print(
        f"pattern-waterfall: cut={res.cut}  step={res.step_deg:g} deg  "
        f"grid={res.gain_dbi.shape[0]}x{res.gain_dbi.shape[1]}  "
        f"backend={res.backend}  Gmax={g_max:+.2f} dBi"
    )
    if args.out:
        print(f"  wrote CSV: {args.out}")
    return 0


def _json_float_or_null(value: float | None) -> float | None:
    """Finite float or ``None`` (so ``allow_nan=False`` JSON stays valid)."""
    if value is None:
        return None
    v = float(value)
    return v if math.isfinite(v) else None


def cmd_vna_import(args: argparse.Namespace) -> int:
    """Import a NanoVNA Touchstone 1-port .s1p file (AFB-09)."""
    from .io.touchstone import read_s1p

    try:
        ts = read_s1p(args.path, zref_ohm=float(args.zref))
    except (ProjectFileError, ValueError, OSError) as exc:
        _err(str(exc))
        return 2
    f_min_hz = float(ts.freqs_hz[0])
    f_max_hz = float(ts.freqs_hz[-1])
    n_points = len(ts.freqs_hz)
    min_swr_freq_hz, min_swr = ts.min_swr_point()
    if args.json:
        payload: dict[str, Any] = {
            "source": ts.source,
            "n_points": n_points,
            "freq_min_hz": _json_float_or_null(f_min_hz),
            "freq_max_hz": _json_float_or_null(f_max_hz),
            "freq_unit": ts.freq_unit,
            "param": ts.param,
            "data_format": ts.data_format,
            "z0_file_ohm": _json_float_or_null(ts.z0_file_ohm),
            "zref_ohm": _json_float_or_null(ts.zref_ohm),
            "min_swr_freq_hz": _json_float_or_null(min_swr_freq_hz),
            "min_swr": _json_float_or_null(min_swr),
        }
        print(json.dumps(payload, indent=2, allow_nan=False))
        return 0
    print(f"source: {ts.source}")
    print(
        f"freq range: {f_min_hz / 1e6:.6g} .. {f_max_hz / 1e6:.6g} MHz "
        f"({ts.freq_unit}, {ts.param}/{ts.data_format})"
    )
    print(f"points: {n_points}")
    print(f"Z0: file {ts.z0_file_ohm:g} ohm -> target {ts.zref_ohm:g} ohm")
    print(
        f"min SWR {min_swr:.4g} @ {min_swr_freq_hz / 1e6:.6g} MHz"
    )
    return 0


def _normalize_weights_string(spec: str) -> str:
    """Strip trailing ``deg``/``°`` after ``@`` so ``1@0deg`` parses cleanly."""
    parts: list[str] = []
    for part in str(spec).split(","):
        part = part.strip()
        if "@" in part:
            mag, _, deg = part.partition("@")
            deg = deg.strip()
            if deg.lower().endswith("deg"):
                deg = deg[:-3].strip()
            elif deg.endswith("°"):
                deg = deg[:-1].strip()
            part = f"{mag.strip()}@{deg}"
        parts.append(part)
    return ",".join(parts)


def cmd_align(args: argparse.Namespace) -> int:
    """Superpose cached per-port fields for given weights (AFB-09)."""
    from .analysis.alignment import (
        apply_phases_to_document,
        build_alignment_basis,
        phases_from_weights,
    )
    from .analysis.multiport import parse_weights_string

    try:
        doc = load_project(args.path)
    except ProjectFileError as exc:
        _err(str(exc))
        return 2
    freq_hz = float(args.freq) if args.freq is not None else float(doc.meta.freq_hz)
    backend = args.backend or "galerkin_pws"
    # n_ports: count sources (wire) — build_alignment_basis needs >=2 anyway;
    # use count_document_ports for surface docs too.
    from .analysis.multiport import count_document_ports

    try:
        n_ports = count_document_ports(doc)
    except Exception as exc:  # surface mesh build etc. -> honest rc 2
        _err(str(exc))
        return 2
    try:
        weights = parse_weights_string(_normalize_weights_string(args.weights), n_ports)
    except ValueError as exc:
        _err(str(exc))
        return 2
    try:
        basis = build_alignment_basis(
            doc, freq_hz, backend_name=backend, step_deg=float(args.step)
        )
    except (ModelGuardError, ValueError) as exc:
        _err(str(exc))
        return 2
    try:
        phases = phases_from_weights(weights, base_weights=basis.base_weights)
        sup = basis.evaluate(phases)
    except (ModelGuardError, ValueError) as exc:
        _err(str(exc))
        return 2

    applied_out: str | None = None
    if args.apply:
        out_path = Path(args.apply)
        if out_path.exists() and not args.force:
            _err(f"{out_path} already exists (use --force to overwrite)")
            return 2
        try:
            new_doc = apply_phases_to_document(doc, phases, freq_hz)
            new_doc.meta.emfieldbench_version = __version__
            save_project(new_doc, out_path)
        except (ModelGuardError, ValueError, ProjectFileError, OSError) as exc:
            _err(str(exc))
            return 2
        applied_out = str(args.apply)

    if args.json:
        payload: dict[str, Any] = {
            "freq_hz": _json_float_or_null(freq_hz),
            "backend": backend,
            "n_ports": basis.n_ports,
            "weights": [
                {
                    "re": _json_float_or_null(w.real),
                    "im": _json_float_or_null(w.imag),
                    "mag": _json_float_or_null(abs(w)),
                    "phase_deg": _json_float_or_null(math.degrees(math.atan2(w.imag, w.real))),
                }
                for w in weights
            ],
            "max_gain_dbi": _json_float_or_null(sup.max_gain_dbi),
            "max_zenith_deg": _json_float_or_null(sup.max_zenith_deg),
            "max_azimuth_deg": _json_float_or_null(sup.max_azimuth_deg),
            "p_acc_w": _json_float_or_null(sup.p_acc_w),
            "applied_out": applied_out,
        }
        print(json.dumps(payload, indent=2, allow_nan=False))
        return 0

    print(
        f"align @ {freq_hz / 1e6:.6g} MHz ({backend}, {basis.n_ports} ports, "
        f"step {float(args.step):g} deg)"
    )
    if sup.max_gain_dbi is not None:
        print(f"max gain: {sup.max_gain_dbi:.4g} dBi")
    if sup.max_zenith_deg is not None and sup.max_azimuth_deg is not None:
        print(
            f"direction: zenith {sup.max_zenith_deg:.4g} deg, "
            f"azimuth {sup.max_azimuth_deg:.4g} deg"
        )
    if sup.p_acc_w is not None:
        print(f"P_acc: {sup.p_acc_w:.6g} W")
    if applied_out is not None:
        print(f"applied -> {applied_out}")
    else:
        print("analysis only: nothing written (use --apply OUT)")
    return 0


def cmd_import_mesh(args: argparse.Namespace) -> int:
    """Import and RWG-validate an external .stl / .obj 3D CAD mesh (AFB-11)."""
    from .io.cad_mesh import (
        find_bridge_feed_edges,
        find_feed_edge_nearest_xyz,
        load_cad_mesh,
        validate_rwg_mesh,
    )
    from .model.builders import build_imported_mesh_document
    from .model.hashing import document_model_hash

    src = Path(args.src)
    dst = Path(args.out)
    if not src.is_file():
        _err(f"input mesh file not found: {src}")
        return 2
    if dst.exists() and not args.force:
        _err(f"{dst} already exists (use --force to overwrite)")
        return 2

    mesh_data = load_cad_mesh(src, unit=args.unit, weld_tol_m=float(args.weld_tol))
    edges, report = validate_rwg_mesh(
        mesh_data.vertices_m, mesh_data.triangles, freq_hz=float(args.freq)
    )

    feed_specs: list[dict[str, Any]] = []
    seen_edges: set[int] = set()
    for xyz in args.feed_xyz or []:
        ei, _dist = find_feed_edge_nearest_xyz(
            mesh_data.vertices_m, edges, (float(xyz[0]), float(xyz[1]), float(xyz[2]))
        )
        if ei not in seen_edges:
            seen_edges.add(ei)
            feed_specs.append({"edge_idx": ei, "voltage_v": 1.0, "phase_deg": 0.0})
    for ei_raw in args.feed_edge or []:
        ei = int(ei_raw)
        if ei not in seen_edges:
            seen_edges.add(ei)
            feed_specs.append({"edge_idx": ei, "voltage_v": 1.0, "phase_deg": 0.0})
    if args.bridge_groups is not None:
        ga, gb = str(args.bridge_groups[0]), str(args.bridge_groups[1])
        for ei in find_bridge_feed_edges(
            mesh_data.triangles, edges, mesh_data.groups, ga, gb
        ):
            if ei not in seen_edges:
                seen_edges.add(ei)
                feed_specs.append({"edge_idx": ei, "voltage_v": 1.0, "phase_deg": 0.0})
    if not feed_specs:
        _err(
            "import-mesh requires at least one feed specification "
            "(--feed-xyz X Y Z, --feed-edge IDX, or --bridge-groups A B)"
        )
        return 2

    proj_name = str(args.name) if args.name else src.stem
    doc = build_imported_mesh_document(
        mesh_data,
        freq_hz=float(args.freq),
        feeds=feed_specs,
        name=proj_name,
        zref_ohm=float(args.zref),
        ground_mode=str(args.ground_mode),
    )
    save_project(doc, dst)
    mhash = document_model_hash(doc)

    if args.json:
        payload = {
            "out": str(dst),
            "source_format": mesh_data.source_format,
            "unit": args.unit,
            "unit_scale_m": mesh_data.unit_scale_m,
            "freq_hz": float(args.freq),
            "n_vertices": report.n_vertices,
            "n_triangles": report.n_triangles,
            "n_rwg_edges": report.n_rwg_edges,
            "matrix_mb": report.matrix_mb,
            "bbox_min_m": list(report.bbox_min_m),
            "bbox_max_m": list(report.bbox_max_m),
            "feeds": feed_specs,
            "warnings": list(report.warnings),
            "model_hash": mhash,
        }
        print(json.dumps(payload, indent=2, allow_nan=False))
        return 0

    print(
        f"imported {mesh_data.source_format.upper()} mesh -> {dst} "
        f"({report.n_triangles} tris, {report.n_rwg_edges} RWG edges, "
        f"~{report.matrix_mb:.2f} MB FP64, {len(feed_specs)} feed(s))"
    )
    for w in report.warnings:
        print(f"  warning: {w}")
    print(f"  model_hash: {mhash}")
    return 0


# ---------------------------------------------------------------------------
# AFB-14 commands: verify-mesh, trust-audit, hw-bench
# ---------------------------------------------------------------------------


def cmd_verify_mesh(args: argparse.Namespace) -> int:
    """1-click mesh convergence verification (1× vs ~1.4×) + validity audit."""
    from .analysis.convergence import ConvergenceTolerances, verify_mesh_convergence
    from .io.exports import json_safe

    doc = _load(args)
    if doc is None:
        return 2
    tol = ConvergenceTolerances(
        s11_db=float(args.s11_tol),
        zin_rel=float(args.zin_rel_tol),
        gain_db=float(args.gain_tol),
    )
    try:
        report = verify_mesh_convergence(
            doc,
            freq_hz=args.freq,
            backend=str(args.backend),
            factor=float(args.factor),
            tolerances=tol,
        )
    except (ValueError, ModelGuardError) as exc:
        _err(str(exc))
        return 2

    if args.json:
        print(json.dumps(json_safe(report.to_dict()), indent=2))
    else:
        b = report.baseline
        r = report.refined
        print(
            f"verify-mesh: {doc.meta.name} @ {report.freq_hz / 1e6:.4g} MHz "
            f"({report.refinement_strategy}, {report.total_elapsed_s:.2f}s)"
        )
        print(f"  verdict : {report.compact_stamp('en')}")
        print(
            f"  base 1× : {b.unknowns} {b.unknowns_label} [{b.backend}]  "
            f"Zin={b.zin_ohm.real:+.2f}{b.zin_ohm.imag:+.2f}j Ω  "
            f"SWR={b.swr:.3f}  |S11|={b.s11_db:.2f} dB  "
            f"Gain={b.max_gain_dbi if b.max_gain_dbi is None else f'{b.max_gain_dbi:.2f}'} dBi"
        )
        print(
            f"  refined : {r.unknowns} {r.unknowns_label} [{r.backend}]  "
            f"Zin={r.zin_ohm.real:+.2f}{r.zin_ohm.imag:+.2f}j Ω  "
            f"SWR={r.swr:.3f}  |S11|={r.s11_db:.2f} dB  "
            f"Gain={r.max_gain_dbi if r.max_gain_dbi is None else f'{r.max_gain_dbi:.2f}'} dBi"
        )
        print(
            f"  trust   : base={report.baseline_audit.badge_label} "
            f"(warn={report.baseline_audit.n_warn}, fail={report.baseline_audit.n_fail})  "
            f"refined={report.refined_audit.badge_label} "
            f"(warn={report.refined_audit.n_warn}, fail={report.refined_audit.n_fail})"
        )
    if args.strict and report.verdict == "not_converged":
        return 2
    return 0


def cmd_trust_audit(args: argparse.Namespace) -> int:
    """Explicit validity envelope & physics-regime audit."""
    from .analysis.trust import audit_validity_envelope
    from .discretization.segment import discretize_document
    from .fields.farfield import compute_far_field, compute_surface_far_field
    from .io.exports import json_safe
    from .solver import get_backend
    from .solver.protocol import SolveProblem, SolverOptions

    doc = _load(args)
    if doc is None:
        return 2
    freq = float(doc.meta.freq_hz if args.freq is None else args.freq)
    sol = None
    ff_extras = None
    if not args.pre_solve_only:
        sol = get_backend(str(args.backend)).solve(
            SolveProblem(document=doc, freq_hz=freq),
            SolverOptions(backend=str(args.backend), precision="fp64"),
        )
        eff_cur = sol.effective_currents()
        if doc.has_surface and not any(a.wires for a in doc.antennas):
            ff = compute_surface_far_field(
                doc,
                eff_cur,
                sol.provenance,
                freq_hz=freq,
                p_acc_w=float(sol.diagnostics.get("p_acc_w", 0.0)),
            )
        else:
            model = discretize_document(doc, freq)
            fseg = int((sol.diagnostics.get("feed_segments") or [int(model.feeds[0].segment)])[0])
            ff = compute_far_field(
                model, eff_cur, sol.provenance, zin=sol.zin, feed_segment=fseg
            )
        ff_extras = dict(ff.extras)

    audit = audit_validity_envelope(doc, freq, solution=sol, farfield_extras=ff_extras)
    if args.json:
        print(json.dumps(json_safe(audit.to_dict()), indent=2))
        return 0
    print(
        f"trust-audit: {doc.meta.name} @ {freq / 1e6:.4g} MHz -> "
        f"{audit.badge_label} ({audit.headline('en')})"
    )
    for fitem in audit.findings:
        print(f"  [{fitem.severity.upper():4s}] {fitem.title_en}: {fitem.detail_en}")
    if not audit.findings:
        print("  [OK  ] All discretization, geometry, and physics-regime checks passed.")
    return 0


def cmd_hw_bench(args: argparse.Namespace) -> int:
    """Run public measured-hardware & cross-solver benchmark suite."""
    from .benchmarks.hardware import (
        format_hardware_benchmark_markdown,
        run_hardware_benchmarks,
        write_hardware_benchmark_plot,
    )
    from .io.exports import json_safe

    paths = [Path(p) for p in args.cards] if args.cards else None
    results = run_hardware_benchmarks(
        paths,
        directory=args.dir,
        run_cross_solver=not bool(args.no_cross_solver),
    )
    if args.plot:
        out_plot = write_hardware_benchmark_plot(results, args.plot)
        if not args.json:
            print(f"wrote overlay plot -> {out_plot}")
    if args.json:
        payload = {
            "kind": "hardware_benchmarks",
            "n_total": len(results),
            "n_passed": sum(1 for r in results if r.status == "passed"),
            "n_failed": sum(1 for r in results if r.status == "failed"),
            "n_refused": sum(1 for r in results if r.status == "refused"),
            "n_error": sum(1 for r in results if r.status == "error"),
            "results": [r.to_dict() for r in results],
        }
        print(json.dumps(json_safe(payload), indent=2))
    elif args.markdown:
        print(format_hardware_benchmark_markdown(results), end="")
    else:
        for r in results:
            print(f"{r.card_id:34s}  {r.status.upper():7s}  ({r.elapsed_s:.2f}s)  {r.title}")
            for o in r.observables:
                cs = (
                    f"  cross={o.cross_solver_value:.2f} ({o.cross_solver_name})"
                    if o.cross_solver_value is not None
                    else ""
                )
                mark = "OK" if o.within_error_bar else "FAIL"
                print(
                    f"    [{mark:4s}] {o.observable:15s}: sim={o.simulated:.3g} "
                    f"vs meas={o.measured:.3g}±{o.uncertainty:.3g} {o.unit}{cs}"
                )
            if r.message:
                print(f"    note: {r.message}")

    if any(r.status in ("failed", "error") for r in results) or not results:
        return 2
    return 0


# ---------------------------------------------------------------------------
# AFB-15 commands: materials, mie-rcs
# ---------------------------------------------------------------------------


def cmd_materials(args: argparse.Namespace) -> int:
    from .formulation.materials import list_materials, substrates_catalog_dict

    mats = list_materials()
    if args.json:
        cat = substrates_catalog_dict()
        print(
            json.dumps(
                {
                    "kind": "materials",
                    "schema_version": cat["schema_version"],
                    "materials": [m.to_dict() for m in mats],
                    "substrates": cat["substrates"],
                },
                indent=2,
            )
        )
        return 0
    print(
        f"{'Key':20s} {'εr':>6s} {'tan δ':>8s} {'Def h':>7s} {'Max f':>8s}  "
        f"{'Std h [mm]':34s}  {'Name'}"
    )
    print("-" * 116)
    for m in mats:
        std_s = ", ".join(f"{h:g}" for h in m.standard_thicknesses_mm) or "—"
        print(
            f"{m.key:20s} {m.eps_r:6.2f} {m.tan_delta:8.4f} "
            f"{m.default_thickness_mm:7.3f} {m.max_freq_ghz:6.1f}G  "
            f"{std_s:34s}  {m.name_en}"
        )
    return 0


def cmd_mie_rcs(args: argparse.Namespace) -> int:
    from .formulation.pmchwt import (
        build_icosphere_mesh,
        mie_sphere_rcs,
        solve_pmchwt_scattering,
    )
    from .io.exports import json_safe

    freq_hz = float(args.freq_mhz) * 1.0e6
    radius_m = float(args.radius_mm) * 1.0e-3
    eps_r = float(args.eps_r)
    tan_d = float(args.tan_delta)
    mu_r = float(args.mu_r)
    subdiv = int(args.subdiv)

    mie = mie_sphere_rcs(freq_hz, radius_m, eps_r, tan_d, mu_r)
    verts, tris = build_icosphere_mesh(radius_m, subdiv=subdiv)
    pm = solve_pmchwt_scattering(verts, tris, freq_hz, eps_r=eps_r, tan_delta=tan_d, mu_r=mu_r)

    payload = {
        "kind": "mie_pmchwt_rcs",
        "freq_hz": freq_hz,
        "radius_m": radius_m,
        "ka": mie.ka,
        "eps_r": eps_r,
        "tan_delta": tan_d,
        "mu_r": mu_r,
        "subdiv": subdiv,
        "n_triangles": pm.n_triangles,
        "n_unknowns": pm.n_unknowns,
        "pmchwt_monostatic_rcs_dbsm": pm.monostatic_rcs_dbsm,
        "mie_monostatic_rcs_dbsm": mie.monostatic_rcs_dbsm,
        "delta_monostatic_db": pm.monostatic_rcs_dbsm - mie.monostatic_rcs_dbsm,
        "pmchwt_forward_rcs_dbsm": pm.forward_rcs_dbsm,
        "mie_forward_rcs_dbsm": mie.forward_rcs_dbsm,
        "delta_forward_db": pm.forward_rcs_dbsm - mie.forward_rcs_dbsm,
        "pmchwt_scattering_cs_m2": pm.scattering_cs_m2,
        "mie_scattering_cs_m2": mie.scattering_cs_m2,
        "pmchwt_absorption_cs_m2": pm.absorption_cs_m2,
        "mie_absorption_cs_m2": mie.absorption_cs_m2,
        "optical_theorem_rel_err": pm.optical_theorem_rel_err,
        "solve_residual_rel": pm.solve_residual_rel,
    }
    if args.json:
        print(json.dumps(json_safe(payload), indent=2))
        return 0

    print(
        f"PMCHWT vs Exact Mie Sphere: f={args.freq_mhz:g} MHz, a={args.radius_mm:g} mm "
        f"(ka={mie.ka:.4f}), εr={eps_r:g}, tanδ={tan_d:g}"
    )
    print(f"  Mesh: {pm.n_triangles} tris, {pm.n_edges} RWG edges, 2M={pm.n_unknowns} unknowns")
    print(
        f"  Monostatic RCS: PMCHWT = {pm.monostatic_rcs_dbsm:+.3f} dBsm | "
        f"Mie = {mie.monostatic_rcs_dbsm:+.3f} dBsm (Δ = {payload['delta_monostatic_db']:+.3f} dB)"
    )
    print(
        f"  Forward RCS:    PMCHWT = {pm.forward_rcs_dbsm:+.3f} dBsm | "
        f"Mie = {mie.forward_rcs_dbsm:+.3f} dBsm (Δ = {payload['delta_forward_db']:+.3f} dB)"
    )
    print(
        f"  Cross sections: σ_sca={pm.scattering_cs_m2:.5e} m² (Mie {mie.scattering_cs_m2:.5e}), "
        f"σ_abs={pm.absorption_cs_m2:.5e} m² (Mie {mie.absorption_cs_m2:.5e}), "
        f"optical_err={pm.optical_theorem_rel_err:.2e}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    from .runtime import ensure_utf8_stdio

    ensure_utf8_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)
    func = getattr(args, "func", None)
    if func is None:  # no subcommand
        parser.print_help(sys.stderr)
        return 2
    try:
        return int(func(args))
    except ProjectFileError as exc:
        _err(str(exc))
        return 2
    except ModelGuardError as exc:
        _err(str(exc))
        return 2
    except NotImplementedError as exc:
        _err(f"not implemented: {exc}")
        return 3
    except KeyboardInterrupt:
        _err("interrupted")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
