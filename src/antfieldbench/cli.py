"""AntFieldBench CLI (M1).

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
        doc.meta.antfieldbench_version = __version__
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
                doc.meta.antfieldbench_version = __version__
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
            doc = builders.build_dipole(
                args.freq, length_m=args.length,
                radius_mm=args.radius_mm, **extra,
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
            doc = builders.build_fan(args.freq, arms,
                                     radius_mm=args.radius_mm,
                                     **extra, zref_ohm=args.zref)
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
            doc = builders.build_inverted_v(
                args.freq, leg_length_m=args.leg_length,
                included_angle_deg=args.included_angle,
                radius_mm=args.radius_mm, **extra,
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
            doc = builders.build_quad(
                args.freq, spacing_lambda=args.spacing_lambda,
                radius_mm=args.radius_mm, **extra,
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
        doc.meta.antfieldbench_version = __version__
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
        new_doc.meta.antfieldbench_version = __version__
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
    :mod:`antfieldbench.solver.nec2c.cardgen`; features outside the spike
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
            sweep_band=band, sweep_points=args.points)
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
    """Clean-room .maa <-> .afb.json interoperability (M8c)."""
    from .io.maa import document_to_maa, maa_to_document

    src, dst = Path(args.src), Path(args.dst)
    if not src.is_file():
        _err(f"input file not found: {src}")
        return 2
    src_is_maa = src.suffix.lower() in (".maa", ".mma")
    dst_is_maa = dst.suffix.lower() in (".maa", ".mma")
    if src_is_maa == dst_is_maa:
        _err("convert needs exactly one .maa/.mma side and one .afb.json side")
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
    from .fields.farfield import compute_far_field

    freq = float(doc.meta.freq_hz if freq_hz is None else freq_hz)
    model = discretize_document(doc, freq)
    return compute_far_field(
        model,
        solution.currents,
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
            "antfieldbench_version": ds.antfieldbench_version,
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
    if name.endswith(".afb.json"):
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
        prog="antfieldbench",
        description="AntFieldBench — open-source wire-antenna MoM modeling & analysis bench",
    )
    parser.add_argument(
        "--version", action="version", version=f"antfieldbench {__version__}"
    )
    sub = parser.add_subparsers(dest="command", metavar="<command>")

    p_new = sub.add_parser("new", help="create a template .afb.json project")
    p_new.add_argument("path")
    p_new.add_argument("--name", default="dipole_20m")
    p_new.add_argument("--freq", type=float, default=14.05e6, help="design frequency [Hz]")
    p_new.add_argument("--unit", choices=("m", "lambda"), default="m")
    p_new.add_argument("--force", action="store_true", help="overwrite existing file")
    p_new.set_defaults(func=cmd_new)

    p_build = sub.add_parser(
        "build", help="parametric antenna templates -> guard-valid "
                      "projects (M9i/M9j)")
    p_build.add_argument("template", choices=(
        "dipole", "loop", "vertical", "yagi", "vquad", "triangle",
        "fan", "gp", "inverted_v", "inverted_l",
        "moxon", "quad", "biquad", "corner_reflector"))
    p_build.add_argument("path")
    p_build.add_argument("--freq", type=float, default=14.05e6,
                         help="design frequency [Hz]")
    p_build.add_argument("--zref", type=float, default=50.0)
    p_build.add_argument("--radius-mm", type=float, default=1.0)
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
    p_build.add_argument("--spacing-lambda", type=float, default=0.16,
                         help="quad: reflector spacing in wavelengths")
    p_build.add_argument("--ref-wires", type=int, default=7,
                         help="biquad/corner_reflector: reflector wire count")
    p_build.add_argument("--wing-angle", type=float, default=90.0,
                         help="corner_reflector: V-wing angle [deg]")
    p_build.add_argument("--force", action="store_true")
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
                            "per-user antfieldbench presets.json)")
    p_pre.add_argument("--force", action="store_true")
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
    p_match.add_argument("--backend", default="reference_dense")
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
    p_match.add_argument("--force", action="store_true")
    p_match.set_defaults(func=cmd_match)

    p_check = sub.add_parser("check", help="validate a project file and audit the model")
    p_check.add_argument("path")
    p_check.add_argument("--json", action="store_true", help="machine-readable report")
    p_check.set_defaults(func=cmd_check)

    p_info = sub.add_parser("info", help="summarize a project file")
    p_info.add_argument("path")
    p_info.add_argument("--json", action="store_true")
    p_info.set_defaults(func=cmd_info)

    p_gui = sub.add_parser("gui", help="launch the desktop GUI (requires the gui extra)")
    p_gui.add_argument("path", nargs="?", default=None)
    p_gui.add_argument("--lang", default="en", choices=("en", "ru"),
                       help="workbench language (M9c; action log stays English)")
    p_gui.set_defaults(func=cmd_gui)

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
        help="solver backend: reference_dense | mixed_dense (Strategy C, M4) | "
        "matrix_free (Strategy D, M5 GMRES) | hmat (Strategy E/F, M6 ACA "
        "hierarchical) | auto (M7 measured policy, docs/SOLVER_SELECTION.md) | "
        "gpu_dense (Strategy B, M3) | "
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
        help="solver backend (reference_dense | mixed_dense | matrix_free "
        "| hmat | auto | gpu_dense | nec2c)",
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
        help="solver backend (reference_dense | mixed_dense | matrix_free "
        "| hmat | auto | gpu_dense | nec2c)",
    )
    p_opt.add_argument("--out", default=None,
                       help="write the optimized project to this path")
    p_opt.add_argument("--json", action="store_true",
                       help="machine-readable output")
    p_opt.set_defaults(func=cmd_optimize)

    p_cv = sub.add_parser(
        "convert",
        help="clean-room .maa <-> .afb.json interoperability (M8c)",
    )
    p_cv.add_argument("src", help="input (.maa/.mma or .afb.json)")
    p_cv.add_argument("dst", help="output (.afb.json or .maa)")
    p_cv.set_defaults(func=cmd_convert)

    p_rp = sub.add_parser(
        "report",
        help="bilingual (en/ru) vector PDF dossier + PNG/SVG figures (M8e)",
    )
    p_rp.add_argument("path")
    p_rp.add_argument("--freq", type=float, default=None,
                      help="report frequency Hz (default: project freq_hz)")
    p_rp.add_argument("--backend", default="reference_dense",
                      help="solver backend (reference_dense | mixed_dense | "
                           "matrix_free | hmat | auto | gpu_dense | nec2c)")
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
    p_rp.add_argument("--fig-format", default="png", choices=("png", "svg"))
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
        help="solver backend (reference_dense | mixed_dense | matrix_free "
        "| hmat | auto | gpu_dense | nec2c)",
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
        help="solver backend (reference_dense | mixed_dense | matrix_free "
        "| hmat | auto | gpu_dense | nec2c)",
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
    p_sw.add_argument("--zenith-step", type=float, default=DEFAULT_ZENITH_STEP_DEG)
    p_sw.add_argument("--azimuth-step", type=float, default=DEFAULT_AZIMUTH_STEP_DEG)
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
        help="solver backend (reference_dense | mixed_dense | matrix_free "
        "| hmat | auto | gpu_dense | nec2c)",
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
    p_ex.add_argument("--zenith-step", type=float, default=DEFAULT_ZENITH_STEP_DEG)
    p_ex.add_argument("--azimuth-step", type=float, default=DEFAULT_AZIMUTH_STEP_DEG)
    p_ex.set_defaults(func=cmd_export)

    for command in _PLANNED:
        p = sub.add_parser(command, help=f"not implemented yet — planned: {_PLANNED[command]}")
        p.add_argument("path", nargs="?", default=None)
        p.set_defaults(func=lambda a, c=command: _stub(c, a))

    return parser


def main(argv: list[str] | None = None) -> int:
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
