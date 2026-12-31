"""Public Measured-Hardware & Cross-Solver Benchmark Suite (AFB-14).

Pure headless module (zero Qt/VTK/PyVista imports). Loads versioned
``emfieldbench/hardware-benchmark@0.1`` cards from ``benchmarks/hardware/``,
verifies SHA-256 problem integrity, runs EMFieldBench's active solver
(``galerkin_pws`` for thin wires, ``rwg_surface`` for 3D surfaces) plus live
``nec2c`` cross-validation when installed, and compares every observable
against published IEEE/NBS/NASA measurements with explicit ± error bars.

Cards whose physics requires an unimplemented solver capability (for example
``requires_capability: "dielectric_mom_or_fem"`` for Mie dielectric spheres or
Rogers/FR-4 substrate patches pending AFB-15/AFB-16) are reported honestly as
``"refused"`` — never silently approximated or skipped.
"""
from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..analysis.derived import swr_from_zin
from ..discretization.segment import discretize_document
from ..fields.farfield import compute_far_field, compute_surface_far_field
from ..model.document import SCHEMA_ID, AntennaDocument, ProjectFileError
from ..model.errors import ModelGuardError
from ..model.hashing import hash_json
from ..solver import get_backend
from ..solver.nec2c import is_engine_installed as is_nec2c_installed
from ..solver.protocol import SolveProblem, SolverOptions

HARDWARE_CARD_SCHEMA = "emfieldbench/hardware-benchmark@0.1"


def _default_hardware_dir() -> Path:
    """Resolve ``benchmarks/hardware`` cleanly in source checkouts and frozen bundles."""
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        cand = Path(meipass) / "benchmarks" / "hardware"
        if cand.is_dir():
            return cand
    return Path(__file__).resolve().parents[3] / "benchmarks" / "hardware"


DEFAULT_HARDWARE_DIR = _default_hardware_dir()

#: Capabilities currently implemented by EMFieldBench's native solver stack.
AVAILABLE_CAPABILITIES = frozenset(
    {
        "wire_mom_pws",
        "surface_mom_rwg_pec",
        "dielectric_mom_pmchwt",
        "substrate_25d_mom",
        "dielectric_mom_or_fem",
    }
)

KNOWN_HW_OBSERVABLES = frozenset(
    {
        "max_gain_dbi",
        "fb_db",
        "peak_ar_db",
        "swr",
        "s11_db",
        "zin_ohm_re",
        "zin_ohm_im",
        "power_balance_rel",
        "monostatic_rcs_dbsm",
        "forward_rcs_dbsm",
        "extinction_cs_m2",
    }
)


@dataclass(frozen=True)
class HardwareObservable:
    """One published measurement observable with explicit ± error bar."""

    observable: str
    measured: float
    uncertainty: float  # ± half-width error bar (strictly > 0)
    unit: str
    reference: str
    note: str = ""


@dataclass(frozen=True)
class HardwareCard:
    """Validated hardware benchmark card loaded from JSON."""

    path: Path
    data: dict[str, Any]
    observables: list[HardwareObservable]

    @property
    def id(self) -> str:
        return str(self.data["id"])

    @property
    def title(self) -> str:
        return str(self.data["title"])

    @property
    def category(self) -> str:
        return str(self.data.get("category", "general"))

    @property
    def requires_capability(self) -> str:
        return str(self.data.get("requires_capability", "wire_mom_pws"))

    @property
    def recommended_backend(self) -> str:
        return str(self.data.get("recommended_backend", "galerkin_pws"))

    @property
    def citation(self) -> str:
        prov = self.data.get("provenance") or {}
        return str(prov.get("citation", ""))

    @property
    def measurement_method(self) -> str:
        prov = self.data.get("provenance") or {}
        return str(prov.get("measurement_method", ""))

    def verify_model_hash(self) -> None:
        recorded = (self.data.get("size") or {}).get("model_hash")
        if recorded is None:
            return
        actual = f"sha256:{hash_json(self.data['problem'])}"
        if recorded != actual:
            raise ModelGuardError(
                f"hardware card {self.id}: model_hash mismatch — recorded {recorded}, "
                f"actual {actual} (cards are immutable)"
            )

    def document(self) -> AntennaDocument:
        prob = self.data["problem"]
        if prob.get("preset_key"):
            from ..presets import find_preset, preset_document

            entry = find_preset(str(prob["preset_key"]))
            if entry is None:
                raise ModelGuardError(
                    f"hardware card {self.id}: unknown preset_key {prob['preset_key']!r}"
                )
            doc = preset_document(entry)
            if "freq_hz" in prob:
                doc.meta.freq_hz = float(prob["freq_hz"])
            if "zref_ohm" in prob:
                doc.setup.zref_ohm = float(prob["zref_ohm"])
            return doc

        if prob.get("kind") == "microstrip_patch_substrate":
            from ..model.builders import build_surface

            sub = dict(prob["substrate"])
            h_m = float(sub["h_mm"]) * 1.0e-3
            l_m = float(prob["patch_l_mm"]) * 1.0e-3
            w_m = float(prob["patch_w_mm"]) * 1.0e-3
            y_in_m = float(prob.get("inset_depth_mm", 11.5)) * 1.0e-3
            gap_m = float(prob.get("inset_gap_mm", 1.2)) * 1.0e-3
            lw_m = float(prob.get("feed_line_w_mm", 4.8)) * 1.0e-3
            ll_m = float(prob.get("feed_line_l_mm", 5.0)) * 1.0e-3
            return build_surface(
                float(prob["freq_hz"]),
                kind="patch_inset_substrate",
                ground_mode="perfect",
                zref_ohm=float(prob.get("zref_ohm", 50.0)),
                params={
                    "patch_l_m": l_m,
                    "patch_w_m": w_m,
                    "height_m": h_m,
                    "inset_depth_m": y_in_m,
                    "inset_gap_m": gap_m,
                    "feed_line_w_m": lw_m,
                    "feed_line_l_m": ll_m,
                    "nx_patch": float(prob.get("nx_patch", 14)),
                    "ny_patch": float(prob.get("ny_patch", 8)),
                },
                substrate={
                    "model": "multilayer_25d",
                    "material": str(sub.get("material", "rogers_rt5880")),
                    "layers": [
                        {
                            "name": str(sub.get("name", "Substrate")),
                            "thickness_m": h_m,
                            "eps_r": float(sub["eps_r"]),
                            "tan_delta": float(sub.get("tan_delta", 0.0)),
                            "mu_r": float(sub.get("mu_r", 1.0)),
                        }
                    ],
                },
            )

        project = {
            "schema": SCHEMA_ID,
            "meta": {
                "name": self.id,
                "unit_mode": prob["unit_mode"],
                "freq_hz": prob["freq_hz"],
            },
            "ground": prob["ground"],
            "setup": {"zref_ohm": 50.0, **prob.get("setup", {})},
            "antennas": prob["antennas"],
        }
        try:
            return AntennaDocument.from_dict(project)
        except ProjectFileError as exc:
            raise ModelGuardError(
                f"hardware card {self.id}: invalid problem schema: {exc}"
            ) from exc


@dataclass(frozen=True)
class HardwareObservableResult:
    """Comparison of one live solver observable against published ± error bar."""

    observable: str
    unit: str
    measured: float
    uncertainty: float
    simulated: float
    cross_solver_value: float | None = None
    cross_solver_name: str | None = None

    @property
    def delta(self) -> float:
        return abs(self.simulated - self.measured)

    @property
    def within_error_bar(self) -> bool:
        return math.isfinite(self.simulated) and self.delta <= self.uncertainty

    def to_dict(self) -> dict[str, Any]:
        return {
            "observable": self.observable,
            "unit": self.unit,
            "measured": self.measured,
            "uncertainty": self.uncertainty,
            "simulated": self.simulated,
            "delta": self.delta,
            "within_error_bar": self.within_error_bar,
            "cross_solver_name": self.cross_solver_name,
            "cross_solver_value": self.cross_solver_value,
        }


@dataclass(frozen=True)
class HardwareBenchmarkResult:
    """Execution result for one hardware benchmark card."""

    card_id: str
    title: str
    category: str
    status: str  # "passed" | "failed" | "refused" | "error"
    citation: str
    measurement_method: str
    backend: str | None = None
    formulation: str | None = None
    cross_solver_name: str | None = None
    planned_cross_solvers: list[str] = field(default_factory=list)
    observables: list[HardwareObservableResult] = field(default_factory=list)
    message: str = ""
    elapsed_s: float = 0.0

    @property
    def passed(self) -> bool:
        return self.status == "passed"

    def to_dict(self) -> dict[str, Any]:
        return {
            "card_id": self.card_id,
            "title": self.title,
            "category": self.category,
            "status": self.status,
            "passed": self.passed,
            "citation": self.citation,
            "measurement_method": self.measurement_method,
            "backend": self.backend,
            "formulation": self.formulation,
            "cross_solver_name": self.cross_solver_name,
            "planned_cross_solvers": list(self.planned_cross_solvers),
            "observables": [o.to_dict() for o in self.observables],
            "message": self.message,
            "elapsed_s": round(self.elapsed_s, 3),
        }


def _reject_nan(tok: str) -> float:
    raise ModelGuardError(f"hardware benchmark JSON contains non-finite constant {tok!r}")


def load_hardware_card(path: str | Path) -> HardwareCard:
    """Load and validate one ``emfieldbench/hardware-benchmark@0.1`` card."""
    p = Path(path)
    try:
        data = json.loads(p.read_text(encoding="utf-8"), parse_constant=_reject_nan)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ModelGuardError(f"cannot read hardware card {p}: {exc}") from exc

    if not isinstance(data, dict):
        raise ModelGuardError(f"hardware card {p}: top level must be an object")
    if data.get("card_schema") != HARDWARE_CARD_SCHEMA:
        raise ModelGuardError(
            f"hardware card {p}: card_schema {data.get('card_schema')!r} "
            f"!= {HARDWARE_CARD_SCHEMA!r}"
        )
    cid = str(data.get("id", ""))
    if not cid.startswith("hw-"):
        raise ModelGuardError(f"hardware card {p}: id must start with 'hw-'")
    for req in ("title", "requires_capability", "problem", "expected", "provenance"):
        if req not in data:
            raise ModelGuardError(f"hardware card {cid}: missing required key {req!r}")
    prov = data["provenance"]
    if not isinstance(prov, dict) or not prov.get("citation"):
        raise ModelGuardError(f"hardware card {cid}: provenance.citation required")

    raw_exp = data["expected"]
    if not isinstance(raw_exp, list) or not raw_exp:
        raise ModelGuardError(f"hardware card {cid}: expected must be a non-empty list")
    obs_list: list[HardwareObservable] = []
    for i, item in enumerate(raw_exp):
        if not isinstance(item, dict):
            raise ModelGuardError(f"hardware card {cid}: expected[{i}] must be an object")
        name = str(item.get("observable", ""))
        if name not in KNOWN_HW_OBSERVABLES:
            raise ModelGuardError(f"hardware card {cid}: unknown observable {name!r}")
        meas = float(item["measured"])
        unc = float(item["uncertainty"])
        if not math.isfinite(meas) or not math.isfinite(unc) or unc <= 0.0:
            raise ModelGuardError(
                f"hardware card {cid}: expected[{i}] must have finite measured and uncertainty > 0"
            )
        obs_list.append(
            HardwareObservable(
                observable=name,
                measured=meas,
                uncertainty=unc,
                unit=str(item.get("unit", "")),
                reference=str(item.get("reference", prov["citation"])),
                note=str(item.get("note", "")),
            )
        )
    return HardwareCard(path=p, data=data, observables=obs_list)


def discover_hardware_cards(directory: str | Path | None = None) -> list[Path]:
    """Return sorted list of ``hw-*.json`` files in ``directory``."""
    d = DEFAULT_HARDWARE_DIR if directory is None else Path(directory)
    if not d.is_dir():
        raise ModelGuardError(f"hardware benchmarks directory not found: {d}")
    return sorted(d.glob("hw-*.json"))


def _extract_observables(
    doc: AntennaDocument,
    backend_name: str,
) -> tuple[dict[str, float], str, str]:
    freq = float(doc.meta.freq_hz)
    zref = float(doc.setup.zref_ohm)
    sol = get_backend(backend_name).solve(
        SolveProblem(document=doc, freq_hz=freq),
        SolverOptions(backend=backend_name, precision="fp64"),
    )
    eff_cur = sol.effective_currents()
    is_surface = bool(doc.has_surface and not any(a.wires for a in doc.antennas))
    if is_surface:
        ff = compute_surface_far_field(
            doc,
            eff_cur,
            sol.provenance,
            freq_hz=freq,
            p_acc_w=float(sol.diagnostics.get("p_acc_w", 0.0)),
            rear_sector_deg=float(doc.setup.fb_rear_sector_deg),
        )
    else:
        model = discretize_document(doc, freq)
        feed_seg = int(
            (sol.diagnostics.get("feed_segments") or [int(model.feeds[0].segment)])[0]
        )
        ff = compute_far_field(
            model,
            eff_cur,
            sol.provenance,
            zin=sol.zin,
            feed_segment=feed_seg,
            rear_sector_deg=float(doc.setup.fb_rear_sector_deg),
        )
    zin = complex(sol.zin)
    denom = zin + zref
    gamma = (zin - zref) / denom if abs(denom) > 1e-18 else complex(1.0, 0.0)
    s11_db = float(20.0 * math.log10(max(abs(gamma), 1e-12)))
    vals: dict[str, float] = {
        "zin_ohm_re": float(zin.real),
        "zin_ohm_im": float(zin.imag),
        "swr": float(swr_from_zin(zin, zref)),
        "s11_db": s11_db,
        "max_gain_dbi": float(ff.extras["max_gain_dbi"]),
        "fb_db": float(ff.extras["fb_db"]) if ff.extras.get("fb_db") is not None else float("nan"),
        "peak_ar_db": (
            float(ff.extras["peak_ar_db"])
            if ff.extras.get("peak_ar_db") is not None
            else float("nan")
        ),
        "power_balance_rel": float(ff.extras["power_balance_rel"]),
    }
    prov = sol.provenance
    b_out = prov.backend if prov is not None else backend_name
    f_out = prov.formulation if prov is not None else ""
    return vals, b_out, f_out


def run_hardware_card(
    card: HardwareCard,
    *,
    run_cross_solver: bool = True,
) -> HardwareBenchmarkResult:
    """Integrity-check, run, and evaluate one hardware benchmark card."""
    t0 = time.perf_counter()
    planned = list(card.data.get("planned_cross_solvers") or [])
    card.verify_model_hash()

    cap = card.requires_capability
    if cap not in AVAILABLE_CAPABILITIES:
        reason = str(
            card.data.get("refusal_reason")
            or f"requires solver capability '{cap}' (planned in AFB-15/AFB-16)"
        )
        return HardwareBenchmarkResult(
            card_id=card.id,
            title=card.title,
            category=card.category,
            status="refused",
            citation=card.citation,
            measurement_method=card.measurement_method,
            planned_cross_solvers=planned,
            message=reason,
            elapsed_s=time.perf_counter() - t0,
        )

    prob = card.data["problem"]
    if prob.get("kind") == "dielectric_sphere":
        from ..formulation.pmchwt import (
            FORMULATION_PMCHWT_ID,
            build_icosphere_mesh,
            mie_sphere_rcs,
            solve_pmchwt_scattering,
        )

        f_hz = float(prob["freq_hz"])
        a_m = float(prob["radius_m"])
        er = float(prob["eps_r"])
        td = float(prob.get("tan_delta", 0.0))
        mr = float(prob.get("mu_r", 1.0))
        subdiv = int(prob.get("subdiv", 2))
        verts_s, tris_s = build_icosphere_mesh(a_m, subdiv=subdiv)
        pm_res = solve_pmchwt_scattering(
            verts_s, tris_s, f_hz, eps_r=er, tan_delta=td, mu_r=mr
        )
        mie_ref = mie_sphere_rcs(f_hz, a_m, er, td, mr)
        sim_vals = {
            "monostatic_rcs_dbsm": float(pm_res.monostatic_rcs_dbsm),
            "forward_rcs_dbsm": float(pm_res.forward_rcs_dbsm),
            "extinction_cs_m2": float(pm_res.extinction_cs_m2),
        }
        cross_name = "mie_exact"
        cross_vals = {
            "monostatic_rcs_dbsm": float(mie_ref.monostatic_rcs_dbsm),
            "forward_rcs_dbsm": float(mie_ref.forward_rcs_dbsm),
            "extinction_cs_m2": float(mie_ref.extinction_cs_m2),
        }
        backend_used = "pmchwt_rwg"
        formulation_used = FORMULATION_PMCHWT_ID
    else:
        doc = card.document()
        sim_vals, backend_used, formulation_used = _extract_observables(
            doc, card.recommended_backend
        )

        cross_name = None
        cross_vals = None
        is_wire = not doc.has_surface
        if run_cross_solver and is_wire and is_nec2c_installed():
            try:
                cross_vals, cross_name, _ = _extract_observables(doc, "nec2c")
            except Exception:
                cross_vals = None
                cross_name = None

    obs_results: list[HardwareObservableResult] = []
    for obs in card.observables:
        sim_v = float(sim_vals.get(obs.observable, float("nan")))
        cs_v = (
            float(cross_vals[obs.observable])
            if (cross_vals is not None and obs.observable in cross_vals)
            else None
        )
        obs_results.append(
            HardwareObservableResult(
                observable=obs.observable,
                unit=obs.unit,
                measured=obs.measured,
                uncertainty=obs.uncertainty,
                simulated=sim_v,
                cross_solver_value=cs_v if (cs_v is not None and math.isfinite(cs_v)) else None,
                cross_solver_name=cross_name if cs_v is not None else None,
            )
        )

    passed = all(r.within_error_bar for r in obs_results)
    msg = ""
    if not passed:
        bad = [
            f"{r.observable}: sim={r.simulated:.3g} vs meas={r.measured:.3g}±{r.uncertainty:.3g}"
            for r in obs_results
            if not r.within_error_bar
        ]
        msg = "outside error bar: " + "; ".join(bad)

    return HardwareBenchmarkResult(
        card_id=card.id,
        title=card.title,
        category=card.category,
        status="passed" if passed else "failed",
        citation=card.citation,
        measurement_method=card.measurement_method,
        backend=backend_used,
        formulation=formulation_used,
        cross_solver_name=cross_name,
        planned_cross_solvers=planned,
        observables=obs_results,
        message=msg,
        elapsed_s=time.perf_counter() - t0,
    )


def run_hardware_benchmarks(
    paths: list[Path] | None = None,
    *,
    directory: str | Path | None = None,
    run_cross_solver: bool = True,
) -> list[HardwareBenchmarkResult]:
    """Run all selected hardware benchmark cards; never silently skip errors."""
    card_paths = list(paths) if paths else discover_hardware_cards(directory)
    out: list[HardwareBenchmarkResult] = []
    for p in card_paths:
        try:
            card = load_hardware_card(p)
            out.append(run_hardware_card(card, run_cross_solver=run_cross_solver))
        except ModelGuardError as exc:
            out.append(
                HardwareBenchmarkResult(
                    card_id=p.stem,
                    title=p.stem,
                    category="error",
                    status="error",
                    citation="",
                    measurement_method="",
                    message=str(exc),
                )
            )
    return out


def format_hardware_benchmark_markdown(results: list[HardwareBenchmarkResult]) -> str:
    """Format hardware benchmark results as a reproducible Markdown table."""
    lines = [
        "| Card | Status | Backend | Observable | Measured (± tol) | EMFieldBench | Cross-Solver |",
        "| :--- | :---: | :--- | :--- | ---: | ---: | ---: |",
    ]
    for r in results:
        if r.status == "refused":
            lines.append(
                f"| `{r.card_id}` | REFUSED | — | *Dielectric / Volumetric* | "
                f"— | *{r.message}* | {', '.join(r.planned_cross_solvers) or '—'} |"
            )
            continue
        if r.status == "error":
            lines.append(f"| `{r.card_id}` | ERROR | — | — | — | {r.message} | — |")
            continue
        for i, o in enumerate(r.observables):
            cid = f"`{r.card_id}`" if i == 0 else ""
            st = ("PASS" if r.passed else "FAIL") if i == 0 else ""
            be = f"`{r.backend}`" if i == 0 and r.backend else ""
            cs = (
                f"{o.cross_solver_value:.2f} ({o.cross_solver_name})"
                if o.cross_solver_value is not None
                else "—"
            )
            unit = f" {o.unit}" if o.unit else ""
            lines.append(
                f"| {cid} | {st} | {be} | `{o.observable}` | "
                f"{o.measured:.2f} ± {o.uncertainty:.2f}{unit} | "
                f"{o.simulated:.2f}{unit} | {cs} |"
            )
    return "\n".join(lines) + "\n"


def write_hardware_benchmark_plot(
    results: list[HardwareBenchmarkResult],
    out_path: str | Path,
) -> Path:
    """Write a headless Matplotlib error-bar overlay plot (PNG/SVG/PDF)."""
    from matplotlib.figure import Figure

    rows: list[tuple[str, HardwareObservableResult]] = []
    for r in results:
        if r.status not in ("passed", "failed"):
            continue
        # Plot primary gain/impedance/AR observables normalized by error-bar z-score
        for o in r.observables:
            rows.append((f"{r.card_id}\n{o.observable} ({o.unit or '1'})", o))

    fig_h = max(4.2, 0.52 * max(len(rows), 1) + 1.4)
    fig = Figure(figsize=(9.5, fig_h), dpi=150)
    ax = fig.add_subplot(111)

    if not rows:
        ax.text(0.5, 0.5, "No runnable hardware benchmark results", ha="center", va="center")
        ax.axis("off")
    else:
        ys = list(range(len(rows)))
        # Normalized deviation: (sim - meas) / uncertainty -> [-1, +1] is inside ±1 error bar!
        ax.axvspan(-1.0, 1.0, color="#22c55e", alpha=0.14, label="Published ± error bar")
        ax.axvline(0.0, color="#64748b", lw=1.0, ls="--")
        ax.axvline(-1.0, color="#16a34a", lw=0.8, ls=":")
        ax.axvline(1.0, color="#16a34a", lw=0.8, ls=":")

        sim_z = [(o.simulated - o.measured) / o.uncertainty for _, o in rows]
        ax.scatter(
            sim_z,
            ys,
            s=56,
            color="#2563eb",
            zorder=4,
            label="EMFieldBench (native FP64 MoM)",
        )
        cs_x, cs_y = [], []
        for idx, (_, o) in enumerate(rows):
            if o.cross_solver_value is not None:
                cs_x.append((o.cross_solver_value - o.measured) / o.uncertainty)
                cs_y.append(idx)
        if cs_x:
            ax.scatter(
                cs_x,
                cs_y,
                s=44,
                marker="D",
                color="#f59e0b",
                zorder=3,
                label="Cross-solver (nec2c)",
            )

        ax.set_yticks(ys)
        ax.set_yticklabels([lbl for lbl, _ in rows], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("Normalized residual: (Simulated − Measured) / Uncertainty  [±1 = error bar]")
        ax.set_title("EMFieldBench Measured-Hardware & Cross-Solver Benchmark Overlay")
        ax.grid(axis="x", alpha=0.25)
        ax.legend(loc="lower right", fontsize=8)
        fig.tight_layout()

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    return out


__all__ = [
    "AVAILABLE_CAPABILITIES",
    "DEFAULT_HARDWARE_DIR",
    "HARDWARE_CARD_SCHEMA",
    "HardwareBenchmarkResult",
    "HardwareCard",
    "HardwareObservable",
    "HardwareObservableResult",
    "discover_hardware_cards",
    "format_hardware_benchmark_markdown",
    "load_hardware_card",
    "run_hardware_benchmarks",
    "run_hardware_card",
    "write_hardware_benchmark_plot",
]
