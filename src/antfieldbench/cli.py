"""AntFieldBench CLI (M1).

Exit codes (docs/CLI_REFERENCE.md):

- ``0`` success
- ``2`` validation / input / model error (``error: ...`` on stderr)
- ``3`` not implemented yet (milestone pending — see PLAN.md §7)
- ``130`` interrupted
- ``1`` unexpected internal error

M0 implemented ``new`` / ``check`` / ``info`` / ``gui``. M1 adds ``solve``
(dense CPU FP64 reference, formulation AFB-EFIE-PULSE-1.0) and ``bench``
(benchmark-card regression gates). Remaining analysis commands are honest
stubs that name their milestone instead of pretending.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .io.project import load_project, new_default_project, save_project
from .model.document import SCHEMA_ID, ProjectFileError
from .model.errors import ModelGuardError

#: commands not implemented at M1 -> milestone that delivers them (PLAN.md §7)
_PLANNED: dict[str, str] = {
    "sweep": "M2 (frequency characteristics)",
    "farfield": "M2 (far-field integrator)",
    "nearfield": "M8 (near-field window)",
    "optimize": "M8 (optimizer)",
    "export": "M2 (CSV/Touchstone) / M8 (PDF)",
    "convert": "M8 (.maa interoperability)",
}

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
        print("  note: M0 check is structural; connectivity/crossing checks arrive at M2")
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


def cmd_gui(args: argparse.Namespace) -> int:
    from .ui.main_window import run_gui

    return run_gui(args.path)


def cmd_solve(args: argparse.Namespace) -> int:
    """Dense CPU FP64 reference solve (M1, Strategy A)."""
    from .solver import get_backend
    from .solver.protocol import SolveProblem, SolverOptions

    doc = _load(args)
    if doc is None:
        return 2
    problem = SolveProblem(document=doc, freq_hz=doc.meta.freq_hz)
    options = SolverOptions(backend=args.backend, precision="fp64")
    solution = get_backend(args.backend).solve(problem, options)

    if args.json:
        # JSON-safe diagnostics: complex zin_per_source entries become
        # {"re", "im"} objects (same shape as zin_ohm); everything else is
        # natively serializable (str/int/float/list/dict).
        diag = dict(solution.diagnostics)
        if "zin_per_source" in diag:
            diag["zin_per_source"] = [
                {"re": float(z.real), "im": float(z.imag)}
                for z in diag["zin_per_source"]
            ]
        payload: dict[str, Any] = {
            "zin_ohm": {"re": solution.zin.real, "im": solution.zin.imag},
            "currents": [
                {"re": float(c.real), "im": float(c.imag)} for c in solution.currents
            ],
            "diagnostics": diag,
            "provenance": (
                solution.provenance.__dict__ if solution.provenance else None
            ),
        }
        print(json.dumps(payload, indent=2))
        return 0

    print(f"Zin = {solution.zin.real:+.6f} {solution.zin.imag:+.6f}j ohm")
    diag = solution.diagnostics
    per_source = diag.get("zin_per_source", [])
    if len(per_source) > 1:
        for i, z in enumerate(per_source):
            print(f"  source {i}: Zin = {z.real:+.6f} {z.imag:+.6f}j ohm")
    print(
        f"  N = {diag['n_segments']} segments, {diag['n_wires']} wire(s), "
        f"{diag['junction_rows']} junction row(s)"
    )
    print(
        f"  residual = {diag['solve_residual_rel']:.2e}, "
        f"Z symmetry = {diag['z_symmetry_rel']:.2e}"
    )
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
            f"no benchmark cards found (looked in {_DEFAULT_CARDS_DIR}; "
            "pass card paths or --dir)"
        )
        return 2
    results = run_cards(paths=paths or None, directory=directory)
    if args.json:
        print(json.dumps([r.to_dict() for r in results], indent=2))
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
    p_gui.set_defaults(func=cmd_gui)

    p_solve = sub.add_parser(
        "solve", help="dense CPU FP64 reference solve (formulation AFB-EFIE-PULSE-1.0)"
    )
    p_solve.add_argument("path")
    p_solve.add_argument("--json", action="store_true", help="machine-readable output")
    p_solve.add_argument(
        "--backend", default="reference_dense", help="solver backend (M1: reference_dense)"
    )
    p_solve.set_defaults(func=cmd_solve)

    p_bench = sub.add_parser("bench", help="run benchmark-card regression gates")
    p_bench.add_argument("cards", nargs="*", help="card JSON files (default: --dir)")
    p_bench.add_argument(
        "--dir", default=None, help=f"card directory (default: {_DEFAULT_CARDS_DIR})"
    )
    p_bench.add_argument("--json", action="store_true", help="machine-readable output")
    p_bench.set_defaults(func=cmd_bench)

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
