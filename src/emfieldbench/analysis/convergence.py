"""1-Click Automated Mesh Convergence Verification (AFB-14).

Pure headless module (zero Qt/VTK/PyVista imports). Refines the active antenna
discretization (thin-wire segments, 3D parametric RWG templates, or imported
CAD meshes via conformal 1-to-4 midpoint subdivision preserving feed slits),
re-solves both baseline and refined models, and computes quantitative
convergence deltas: ``Δ|S11|``, ``|ΔΓ|``, ``ΔZin``, ``ΔSWR``, ``ΔGain``,
``ΔF/B``, ``ΔAR``, and power-balance closure alongside the
:class:`~emfieldbench.analysis.trust.ValidityAudit`.
"""
from __future__ import annotations

import copy
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..discretization.segment import discretize_document
from ..fields.farfield import compute_far_field, compute_surface_far_field
from ..formulation.rwg_meshes import SURFACE_PARAM_SPECS, build_surface_mesh_from_spec
from ..model.document import AntennaDocument
from ..model.errors import ModelGuardError
from ..model.hashing import document_model_hash
from ..solver import get_backend
from ..solver.protocol import Solution, SolveProblem, SolverOptions
from .derived import swr_from_zin
from .trust import ValidityAudit, audit_validity_envelope

#: Per-template refinement parameters (ordered pairs of (param_key, parity_step)).
#: ``parity_step = 2`` keeps even parity (symmetry-preserving); ``1`` increments freely.
_SURFACE_REFINE_PARAMS: dict[str, tuple[tuple[str, int], ...]] = {
    "patch_ground": (("nx_patch", 2), ("ny_patch", 2)),
    "bowtie": (("n_radial", 1), ("n_across", 1)),
    "strip_dipole": (("n_along", 2), ("n_across", 1)),
    "corner_reflector": (("n_wall_r", 1), ("n_wall_z", 1)),
    "parabolic_dish": (("n_rings", 1), ("n_az", 2)),
    "hex_patch_aesa": (("mesh_subdiv", 1),),
    "stacked_patch_array": (("mesh_subdiv", 1),),
    "sotm_phased_array": (("mesh_subdiv", 1),),
    "isoflux_ttc": (("n_rings", 1), ("n_az", 2)),
    "cubesat_turnstile": (("n_rod_seg", 2), ("n_body_z", 1)),
    "offset_reflector_horn": (("n_rings", 1), ("n_az", 2)),
    "gnss_choke_patch": (("n_az", 2), ("n_patch", 2)),
    "vivaldi_tsa": (("n_axial", 1), ("n_fin", 1)),
    "patch_eshaped": (("mesh_subdiv", 1),),
    "patch_truncated_cp": (("n_patch", 1),),
    "patch_seq_rot_array": (("mesh_subdiv", 1),),
    "radar_series_patch": (("mesh_subdiv", 1),),
    "conformal_cyl_patch": (("mesh_subdiv", 1),),
    "vivaldi_eggcrate": (("n_axial", 1),),
    "adaptive_null_array": (("mesh_subdiv", 1),),
    "patch_corp_array": (("mesh_subdiv", 1),),
    "corporate_power_divider": (("mesh_subdiv", 1),),
    "patch_inset_substrate": (("nx_patch", 2), ("ny_patch", 2)),
    "patch_stacked_substrate": (("nx_patch", 2), ("ny_patch", 2)),
    "dielectric_dra": (("n_az", 2), ("n_z", 1)),
}


@dataclass(frozen=True)
class ConvergenceTolerances:
    """Engineering acceptance thresholds for mesh convergence verification."""

    s11_db: float = 0.50
    gamma_abs: float = 0.03
    zin_rel: float = 0.05
    gain_db: float = 0.25
    ar_db: float = 0.50
    power_balance_rel: float = 0.02

    def to_dict(self) -> dict[str, float]:
        return {
            "s11_db": self.s11_db,
            "gamma_abs": self.gamma_abs,
            "zin_rel": self.zin_rel,
            "gain_db": self.gain_db,
            "ar_db": self.ar_db,
            "power_balance_rel": self.power_balance_rel,
        }


@dataclass(frozen=True)
class MeshSolveSnapshot:
    """Key RF observables from one mesh level (baseline or refined)."""

    label: str
    model_hash: str
    backend: str
    formulation: str
    unknowns: int
    unknowns_label: str  # "segments" | "RWG edges"
    n_triangles: int | None
    zin_ohm: complex
    swr: float
    s11_db: float
    gamma: complex
    max_gain_dbi: float | None
    fb_db: float | None
    peak_ar_db: float | None
    power_balance_rel: float | None
    solve_residual_rel: float | None
    elapsed_s: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "model_hash": self.model_hash,
            "backend": self.backend,
            "formulation": self.formulation,
            "unknowns": self.unknowns,
            "unknowns_label": self.unknowns_label,
            "n_triangles": self.n_triangles,
            "zin_re": self.zin_ohm.real,
            "zin_im": self.zin_ohm.imag,
            "swr": self.swr,
            "s11_db": self.s11_db,
            "gamma_re": self.gamma.real,
            "gamma_im": self.gamma.imag,
            "max_gain_dbi": self.max_gain_dbi,
            "fb_db": self.fb_db,
            "peak_ar_db": self.peak_ar_db,
            "power_balance_rel": self.power_balance_rel,
            "solve_residual_rel": self.solve_residual_rel,
            "elapsed_s": round(self.elapsed_s, 3),
        }


@dataclass(frozen=True)
class MeshConvergenceReport:
    """Complete 1× vs refined mesh convergence verification report."""

    freq_hz: float
    zref_ohm: float
    requested_factor: float
    refinement_strategy: str
    refinement_details: dict[str, Any]
    baseline: MeshSolveSnapshot
    refined: MeshSolveSnapshot
    delta_s11_db: float
    delta_gamma: float
    delta_zin_ohm: float
    delta_zin_rel: float
    delta_swr: float
    delta_gain_db: float | None
    delta_fb_db: float | None
    delta_ar_db: float | None
    verdict: str  # "converged" | "marginal" | "not_converged"
    criteria_checks: dict[str, str]  # metric -> "pass" | "marginal" | "fail" | "na"
    tolerances: ConvergenceTolerances
    baseline_audit: ValidityAudit
    refined_audit: ValidityAudit
    total_elapsed_s: float
    source_model_hash: str = ""
    refined_document: AntennaDocument | None = None

    @property
    def passed(self) -> bool:
        return self.verdict == "converged"

    @property
    def active_model_hash(self) -> str:
        return self.source_model_hash or self.baseline.model_hash

    def compact_stamp(self, lang: str = "en") -> str:
        """One-line human summary for the Results card, banner, or PDF dossier."""
        is_ru = str(lang).lower().startswith("ru")
        tag_map = (
            {"converged": "СХОДИТСЯ", "marginal": "НА ГРАНИ", "not_converged": "НЕ СХОДИТСЯ"}
            if is_ru
            else {
                "converged": "CONVERGED",
                "marginal": "MARGINAL",
                "not_converged": "NOT CONVERGED",
            }
        )
        parts = [
            f"{tag_map.get(self.verdict, self.verdict.upper())}",
            f"{self.baseline.unknowns}→{self.refined.unknowns}",
            f"Δ|S11| {self.delta_s11_db:.2f} dB",
            f"ΔZin {self.delta_zin_rel * 100:.1f}%",
        ]
        if self.delta_gain_db is not None:
            parts.append(f"ΔG {self.delta_gain_db:.2f} dB")
        if self.delta_ar_db is not None:
            parts.append(f"ΔAR {self.delta_ar_db:.2f} dB")
        if self.refined.power_balance_rel is not None:
            parts.append(f"PB {self.refined.power_balance_rel * 100:.2f}%")
        return " · ".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "mesh_convergence",
            "freq_hz": self.freq_hz,
            "zref_ohm": self.zref_ohm,
            "requested_factor": self.requested_factor,
            "refinement_strategy": self.refinement_strategy,
            "refinement_details": dict(self.refinement_details),
            "verdict": self.verdict,
            "passed": self.passed,
            "stamp": self.compact_stamp("en"),
            "baseline": self.baseline.to_dict(),
            "refined": self.refined.to_dict(),
            "deltas": {
                "delta_s11_db": self.delta_s11_db,
                "delta_gamma": self.delta_gamma,
                "delta_zin_ohm": self.delta_zin_ohm,
                "delta_zin_rel": self.delta_zin_rel,
                "delta_swr": self.delta_swr,
                "delta_gain_db": self.delta_gain_db,
                "delta_fb_db": self.delta_fb_db,
                "delta_ar_db": self.delta_ar_db,
            },
            "criteria_checks": dict(self.criteria_checks),
            "tolerances": self.tolerances.to_dict(),
            "baseline_audit": self.baseline_audit.to_dict(),
            "refined_audit": self.refined_audit.to_dict(),
            "total_elapsed_s": round(self.total_elapsed_s, 3),
        }


def _subdivide_rwg_mesh_1to4(
    verts: np.ndarray,
    tris: np.ndarray,
    feeds: list[tuple[int, complex]],
    *,
    design_freq_hz: float,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, float | int]]]:
    """Conformal 1-to-4 midpoint subdivision preserving winding and feed slits.

    Every triangle ``(a, b, c)`` splits into 4 sub-triangles using edge midpoints
    ``m_ab, m_bc, m_ca`` with identical outward orientation. Each excited feed
    edge ``(u, v)`` splits into its two half-edges ``(u, m_uv)`` and ``(m_uv, v)``
    carrying the same voltage/phase; because they share ``m_uv``, EMFieldBench's
    connected-slit port grouping automatically unites them into the exact same
    physical feed port.
    """
    from ..formulation.rwg import build_rwg_basis

    base_edges = build_rwg_basis(verts, tris)
    feed_uv: dict[tuple[int, int], complex] = {}
    for ei, v_c in feeds:
        e = base_edges[int(ei)]
        key = (int(e.u), int(e.v)) if int(e.u) < int(e.v) else (int(e.v), int(e.u))
        feed_uv[key] = complex(v_c)

    new_verts: list[np.ndarray] = [verts[i].copy() for i in range(verts.shape[0])]
    mid_map: dict[tuple[int, int], int] = {}

    def _mid(u: int, v: int) -> int:
        key = (u, v) if u < v else (v, u)
        idx = mid_map.get(key)
        if idx is None:
            idx = len(new_verts)
            new_verts.append(0.5 * (verts[u] + verts[v]))
            mid_map[key] = idx
        return idx

    new_tris = np.empty((tris.shape[0] * 4, 3), dtype=np.int64)
    for ti in range(tris.shape[0]):
        a, b, c = int(tris[ti, 0]), int(tris[ti, 1]), int(tris[ti, 2])
        mab = _mid(a, b)
        mbc = _mid(b, c)
        mca = _mid(c, a)
        base = 4 * ti
        new_tris[base + 0] = (a, mab, mca)
        new_tris[base + 1] = (mab, b, mbc)
        new_tris[base + 2] = (mca, mbc, c)
        new_tris[base + 3] = (mab, mbc, mca)

    verts_ref = np.asarray(new_verts, dtype=np.float64)
    ref_edges = build_rwg_basis(verts_ref, new_tris)
    ref_edge_idx: dict[tuple[int, int], int] = {}
    for idx, e in enumerate(ref_edges):
        key = (int(e.u), int(e.v)) if int(e.u) < int(e.v) else (int(e.v), int(e.u))
        ref_edge_idx[key] = idx

    # Map every original feed edge (u, v) -> half-edges (u, m) and (m, v)
    new_feeds: list[dict[str, float | int]] = []
    for (u, v), v_c in feed_uv.items():
        m = mid_map[(u, v)]
        mag = abs(v_c)
        ph_deg = math.degrees(math.atan2(v_c.imag, v_c.real))
        for p, q in ((u, m), (m, v)):
            hkey = (p, q) if p < q else (q, p)
            if hkey in ref_edge_idx:
                new_feeds.append(
                    {
                        "edge_idx": int(ref_edge_idx[hkey]),
                        "voltage_v": float(mag),
                        "phase_deg": float(ph_deg),
                    }
                )
    if feeds and not new_feeds:
        raise ModelGuardError(
            "conformal 1-to-4 subdivision could not relocate feed edges on refined mesh"
        )
    return verts_ref, new_tris, new_feeds


def refine_document_for_convergence(
    doc: AntennaDocument,
    factor: float = 1.4,
    *,
    freq_hz: float | None = None,
) -> tuple[AntennaDocument, dict[str, Any]]:
    """Return a refined copy of ``doc`` (~``factor`` denser discretization) + metadata.

    Handles:
    - Thin-wire documents (uniform positive ``seg`` and tapered ``seg == -1``),
      preserving odd parity on ``C``-pulse and odd-segmented wires;
    - Parametric 3D RWG surface templates (incrementing native discretization
      parameters within ``SURFACE_PARAM_SPECS`` bounds);
    - Imported CAD meshes (``imported_mesh``) and surface templates already at
      their parameter ceiling (conformal 1-to-4 triangle midpoint subdivision
      preserving connected feed slits).
    """
    fac = float(factor)
    if not math.isfinite(fac) or fac <= 1.05 or fac > 3.0:
        raise ValueError(f"convergence refinement factor must be in (1.05, 3.0], got {factor!r}")

    f = float(doc.meta.freq_hz if freq_hz is None else freq_hz)
    dd = copy.deepcopy(doc.to_dict())
    is_surface = bool(doc.has_surface and not any(a.wires for a in doc.antennas))

    if not is_surface:
        # Thin-wire refinement (preserve odd parity for C-pulses & existing odd wires)
        odd_wires: set[tuple[int, int]] = set()
        for ai, ant in enumerate(dd.get("antennas", [])):
            for src in ant.get("sources", []):
                if str(src.get("pulse", "")).startswith("C"):
                    odd_wires.add((ai, int(src["wire"])))
            for ld in ant.get("loads", []):
                if str(ld.get("pulse", "")).startswith("C"):
                    odd_wires.add((ai, int(ld["wire"])))

        # Resolve baseline per-wire actual segment counts, lengths, and radii
        # (for seg == -1 tapered wires and MIN_DELTA_OVER_A clamping on short stubs).
        from ..discretization.segment import MIN_DELTA_OVER_A

        base_model = discretize_document(doc, f)
        wire_base_info: dict[tuple[int, int], tuple[int, float, float]] = {
            (int(ws.antenna), int(ws.wire_id)): (
                int(ws.seg_count),
                float(ws.length),
                float(ws.radius),
            )
            for ws in base_model.wires
        }

        seg_before = 0
        seg_after = 0
        tapered_converted = 0
        clamped_wires: list[int] = []
        for ai, ant in enumerate(dd.get("antennas", [])):
            for w in ant.get("wires", []):
                wid = int(w["id"])
                raw_seg = int(w.get("seg", 0))
                if raw_seg == 0:
                    continue
                base_n_m, w_len_m, w_rad_m = wire_base_info.get(
                    (ai, wid), (max(raw_seg, 1), 0.0, 0.0)
                )
                if raw_seg < 0:
                    base_n = base_n_m
                    tapered_converted += 1
                else:
                    base_n = raw_seg
                seg_before += base_n
                needs_odd = (ai, wid) in odd_wires or base_n % 2 == 1
                new_seg = max(int(round(base_n * fac)), base_n + 2)
                if needs_odd and new_seg % 2 == 0:
                    new_seg += 1

                # Respect thin-wire kernel guard Δ >= MIN_DELTA_OVER_A * a
                # so short stub/bridge wires (e.g. J-Pole, Folded Dipole) stay valid
                # while longer radiating wires still refine cleanly.
                if w_len_m > 0.0 and w_rad_m > 0.0:
                    max_safe = int(math.floor(w_len_m / (MIN_DELTA_OVER_A * w_rad_m)))
                    if needs_odd and max_safe % 2 == 0:
                        max_safe -= 1
                    max_safe = max(base_n, max_safe)
                    if new_seg > max_safe:
                        new_seg = max_safe
                        clamped_wires.append(wid)

                w["seg"] = new_seg
                seg_after += new_seg

        if seg_after <= seg_before:
            raise ModelGuardError(
                "all wires are already at the thin-wire Δ/a ≥ 8 discretization limit; "
                "use a 3D RWG surface model for finer resolution"
            )

        return AntennaDocument.from_dict(dd), {
            "strategy": "wire_segment_scale",
            "factor": fac,
            "segments_before": seg_before,
            "segments_after": seg_after,
            "tapered_converted": tapered_converted,
            "clamped_wires": clamped_wires,
        }

    # 3D Surface RWG refinement
    param_changes: dict[str, tuple[float, float]] = {}
    used_subdiv_1to4 = False
    used_coarsen_check = False
    for ai, ant_dict in enumerate(dd.get("antennas", [])):
        surf_dict = ant_dict.get("surface")
        if not isinstance(surf_dict, dict):
            continue
        tpl = str(surf_dict.get("template", ""))
        if tpl != "imported_mesh" and tpl in _SURFACE_REFINE_PARAMS:
            specs_by_key = {row[0]: row for row in SURFACE_PARAM_SPECS.get(tpl, ())}
            params = dict(surf_dict.get("params") or {})
            changed_any = False
            resolved_specs: list[tuple[str, int, int, int, int]] = []
            for pkey, parity_step in _SURFACE_REFINE_PARAMS[tpl]:
                spec_row = specs_by_key.get(pkey)
                if spec_row is not None:
                    hi_val = int(round(spec_row[4]))
                    lo_val = int(round(spec_row[3]))
                    if pkey in params:
                        cur = int(round(float(params[pkey])))
                    else:
                        lam = 299792458.0 / float(doc.meta.freq_hz)
                        cur = int(round(float(spec_row[7](lam))))
                elif tpl == "radar_series_patch" and pkey == "mesh_subdiv":
                    lo_val, hi_val = 1, 3
                    cur = int(round(float(params.get(pkey, 1.0))))
                else:
                    continue
                cur = max(lo_val, min(hi_val, cur))
                resolved_specs.append((pkey, parity_step, lo_val, hi_val, cur))
                if pkey == "mesh_subdiv":
                    nxt = min(hi_val, cur + 1)
                else:
                    target = max(int(round(cur * fac)), cur + parity_step)
                    if parity_step == 2 and target % 2 != cur % 2:
                        target += 1
                    nxt = min(hi_val, target)
                if nxt > cur:
                    params[pkey] = float(nxt)
                    param_changes[pkey] = (float(cur), float(nxt))
                    changed_any = True
            if changed_any:
                surf_dict["params"] = params
                continue

            # Already at maximum parametric discretization ceiling (e.g. subdiv=4):
            # perform a Richardson step-back check (subdiv-1 vs current finest)
            # instead of converting parametric probe T-junctions to imported_mesh.
            coarsened_any = False
            for pkey, parity_step, lo_val, _hi_val, cur in resolved_specs:
                if pkey == "mesh_subdiv":
                    prv = max(lo_val, cur - 1)
                else:
                    target = min(int(round(cur / fac)), cur - parity_step)
                    if parity_step == 2 and target % 2 != cur % 2:
                        target -= 1
                    prv = max(lo_val, target)
                if prv < cur:
                    params[pkey] = float(prv)
                    param_changes[pkey] = (float(prv), float(cur))
                    coarsened_any = True
            if coarsened_any:
                surf_dict["params"] = params
                used_coarsen_check = True
                continue
            raise ModelGuardError(
                f"surface template {tpl!r} cannot be refined or coarsened further"
            )

        # Imported CAD mesh (manifold by validate_rwg_mesh): conformal 1-to-4 midpoint split
        from ..io.cad_mesh import encode_mesh_arrays_b64

        ant_obj = doc.antennas[ai]
        assert ant_obj.surface is not None
        verts, tris, _edges, feeds, _meta = build_surface_mesh_from_spec(
            ant_obj.surface, float(doc.meta.freq_hz)
        )
        verts_ref, tris_ref, new_feeds = _subdivide_rwg_mesh_1to4(
            verts, tris, feeds, design_freq_hz=float(doc.meta.freq_hz)
        )
        src_fmt = str(getattr(ant_obj.surface, "source_format", None) or "stl")
        if src_fmt not in ("stl", "obj"):
            src_fmt = "stl"
        new_surf: dict[str, Any] = {
            "template": "imported_mesh",
            "params": {},
            "offset_m": [0.0, 0.0, 0.0],
            "rotation_deg": [0.0, 0.0, 0.0],
            "feeds": new_feeds,
            "source_format": src_fmt,
            "unit_scale_m": 1.0,
        }
        if tris_ref.shape[0] > 5000:
            vb64, tb64 = encode_mesh_arrays_b64(verts_ref, tris_ref)
            new_surf["vertices_b64"] = vb64
            new_surf["triangles_b64"] = tb64
        else:
            new_surf["vertices_m"] = verts_ref.tolist()
            new_surf["triangles"] = tris_ref.tolist()
        ant_dict["surface"] = new_surf
        used_subdiv_1to4 = True
        param_changes["triangles"] = (float(tris.shape[0]), float(tris_ref.shape[0]))

    if used_coarsen_check:
        strategy = "surface_param_coarsen_check"
    elif used_subdiv_1to4:
        strategy = "surface_1to4_subdivision"
    else:
        strategy = "surface_param_refinement"
    return AntennaDocument.from_dict(dd), {
        "strategy": strategy,
        "direction": "coarsen" if used_coarsen_check else "refine",
        "factor": fac,
        "param_changes": {k: [v[0], v[1]] for k, v in param_changes.items()},
    }


def _gamma_and_s11_db(zin: complex, zref_ohm: float) -> tuple[complex, float]:
    denom = zin + zref_ohm
    if abs(denom) < 1e-18:
        return complex(1.0, 0.0), 0.0
    gamma = (zin - zref_ohm) / denom
    mag = max(abs(gamma), 1e-12)
    return gamma, float(20.0 * math.log10(mag))


def _solve_snapshot(
    doc: AntennaDocument,
    freq_hz: float,
    zref_ohm: float,
    *,
    backend_name: str,
    label: str,
) -> tuple[MeshSolveSnapshot, Solution, dict[str, Any]]:
    is_surface = bool(doc.has_surface and not any(a.wires for a in doc.antennas))
    t0 = time.perf_counter()
    used_backend = backend_name

    # If the user asked for a dense surface backend and the refined mesh exceeds
    # the dense RWG edge cap, transparently route the refined solve to ``hmat``
    # (recording the exact backend in provenance & snapshot — never silent).
    try:
        sol = get_backend(used_backend).solve(
            SolveProblem(document=doc, freq_hz=freq_hz),
            SolverOptions(backend=used_backend, precision="fp64"),
        )
    except ModelGuardError as exc:
        msg_l = str(exc).lower()
        if (
            is_surface
            and used_backend in ("rwg_surface", "gpu_metal", "gpu_dense")
            and ("max_surface_rwg_edges" in msg_l or "rwg edge" in msg_l or "cap" in msg_l)
        ):
            used_backend = "hmat"
            sol = get_backend("hmat").solve(
                SolveProblem(document=doc, freq_hz=freq_hz),
                SolverOptions(backend="hmat", precision="fp64"),
            )
        else:
            raise

    eff_cur = sol.effective_currents()
    if is_surface:
        ff = compute_surface_far_field(
            doc,
            eff_cur,
            sol.provenance,
            freq_hz=freq_hz,
            p_acc_w=float(sol.diagnostics.get("p_acc_w", 0.0)),
            rear_sector_deg=float(doc.setup.fb_rear_sector_deg),
        )
        unknowns = int(
            sol.diagnostics.get(
                "n_edges",
                sol.diagnostics.get("n_rwg_edges", len(sol.currents)),
            )
        )
        unk_label = "RWG edges"
        n_tris = int(sol.diagnostics.get("n_triangles", 0)) or None
    else:
        model = discretize_document(doc, freq_hz)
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
        unknowns = int(sol.diagnostics.get("n_segments", model.n_segments))
        unk_label = "segments"
        n_tris = None

    elapsed = time.perf_counter() - t0
    zin = complex(sol.zin)
    gamma, s11_db = _gamma_and_s11_db(zin, zref_ohm)
    swr = float(swr_from_zin(zin, zref_ohm))
    extras = dict(ff.extras)
    prov = sol.provenance
    res = sol.diagnostics.get("solve_residual_rel", sol.diagnostics.get("hmat_residual_rel"))

    snap = MeshSolveSnapshot(
        label=label,
        model_hash=document_model_hash(doc),
        backend=prov.backend if prov is not None else used_backend,
        formulation=prov.formulation if prov is not None else "",
        unknowns=unknowns,
        unknowns_label=unk_label,
        n_triangles=n_tris,
        zin_ohm=zin,
        swr=swr,
        s11_db=s11_db,
        gamma=gamma,
        max_gain_dbi=(
            float(extras["max_gain_dbi"])
            if extras.get("max_gain_dbi") is not None
            and math.isfinite(float(extras["max_gain_dbi"]))
            else None
        ),
        fb_db=(
            float(extras["fb_db"])
            if extras.get("fb_db") is not None and math.isfinite(float(extras["fb_db"]))
            else None
        ),
        peak_ar_db=(
            float(extras["peak_ar_db"])
            if extras.get("peak_ar_db") is not None
            and math.isfinite(float(extras["peak_ar_db"]))
            else None
        ),
        power_balance_rel=(
            float(extras["power_balance_rel"])
            if extras.get("power_balance_rel") is not None
            and math.isfinite(float(extras["power_balance_rel"]))
            else None
        ),
        solve_residual_rel=float(res) if res is not None and math.isfinite(float(res)) else None,
        elapsed_s=elapsed,
    )
    return snap, sol, extras


def _grade(value: float | None, tol: float) -> str:
    if value is None or not math.isfinite(value):
        return "na"
    if value <= tol:
        return "pass"
    if value <= 2.0 * tol:
        return "marginal"
    return "fail"


def verify_mesh_convergence(
    doc: AntennaDocument,
    freq_hz: float | None = None,
    *,
    backend: str = "auto",
    factor: float = 1.4,
    tolerances: ConvergenceTolerances | None = None,
    progress_cb: Callable[[int, str], None] | None = None,
) -> MeshConvergenceReport:
    """Run 1-click baseline vs refined mesh convergence verification."""
    t_total = time.perf_counter()
    f = float(doc.meta.freq_hz if freq_hz is None else freq_hz)
    if not math.isfinite(f) or f <= 0.0:
        raise ValueError(f"freq_hz must be finite and > 0, got {freq_hz!r}")
    zref = float(doc.setup.zref_ohm)
    tol = tolerances if tolerances is not None else ConvergenceTolerances()

    # Resolve concrete starting backend cleanly when "auto" is selected
    is_surface = bool(doc.has_surface and not any(a.wires for a in doc.antennas))
    start_backend = backend
    if not start_backend or start_backend == "auto":
        start_backend = "auto"

    if progress_cb is not None:
        progress_cb(5, f"Preparing comparison mesh (~{factor:.2g}×)…")
    alt_doc, ref_meta = refine_document_for_convergence(doc, factor=factor, freq_hz=f)
    is_coarsen = ref_meta.get("direction") == "coarsen"

    coarse_doc = alt_doc if is_coarsen else doc
    fine_doc = doc if is_coarsen else alt_doc
    coarse_lbl = "coarse (subdiv−1)" if is_coarsen else "baseline (1×)"
    fine_lbl = "current (finest)" if is_coarsen else f"refined (~{factor:.2g}×)"

    if progress_cb is not None:
        progress_cb(
            15,
            "Solving coarser (subdiv−1) mesh…" if is_coarsen else "Solving baseline (1×) mesh…",
        )
    base_snap, base_sol, base_extras = _solve_snapshot(
        coarse_doc, f, zref, backend_name=start_backend, label=coarse_lbl
    )
    base_audit = audit_validity_envelope(
        coarse_doc, f, solution=base_sol, farfield_extras=base_extras
    )

    # Use the same resolved solver family for apples-to-apples convergence comparison
    # (except auto overflow to hmat handled inside _solve_snapshot).
    ref_backend = base_snap.backend if backend == "auto" else backend
    if is_surface and ref_backend not in (
        "rwg_surface",
        "gpu_metal",
        "gpu_dense",
        "hmat",
        "multilayer_25d_mom",
        "pmchwt_rwg",
        "auto",
    ):
        ref_backend = "rwg_surface"

    if progress_cb is not None:
        progress_cb(
            55,
            "Solving current (finest) mesh…" if is_coarsen else "Solving refined mesh…",
        )
    ref_snap, ref_sol, ref_extras = _solve_snapshot(
        fine_doc, f, zref, backend_name=ref_backend, label=fine_lbl
    )
    ref_audit = audit_validity_envelope(
        fine_doc, f, solution=ref_sol, farfield_extras=ref_extras
    )

    if progress_cb is not None:
        progress_cb(95, "Evaluating convergence deltas…")

    delta_s11_db = abs(ref_snap.s11_db - base_snap.s11_db)
    delta_gamma = abs(ref_snap.gamma - base_snap.gamma)
    delta_zin_ohm = abs(ref_snap.zin_ohm - base_snap.zin_ohm)
    delta_zin_rel = delta_zin_ohm / max(abs(base_snap.zin_ohm), 1.0)
    delta_swr = (
        abs(ref_snap.swr - base_snap.swr)
        if (math.isfinite(ref_snap.swr) and math.isfinite(base_snap.swr))
        else float("nan")
    )
    delta_gain_db = (
        abs(ref_snap.max_gain_dbi - base_snap.max_gain_dbi)
        if (ref_snap.max_gain_dbi is not None and base_snap.max_gain_dbi is not None)
        else None
    )
    delta_fb_db = (
        abs(ref_snap.fb_db - base_snap.fb_db)
        if (ref_snap.fb_db is not None and base_snap.fb_db is not None)
        else None
    )
    # Only gate Axial Ratio on circularly/elliptically polarized radiators (AR < 10 dB)
    is_cp = (
        base_snap.peak_ar_db is not None
        and ref_snap.peak_ar_db is not None
        and min(base_snap.peak_ar_db, ref_snap.peak_ar_db) < 10.0
    )
    delta_ar_db = (
        abs(ref_snap.peak_ar_db - base_snap.peak_ar_db) if is_cp else None
    )

    # Complex reflection gate:
    # - In deep match nulls (< -20 dB), dB deltas blow up near |Γ| -> 0, so
    #   grade directly on complex |ΔΓ|.
    # - Elsewhere (including high-SWR regions where a large phase jump barely
    #   moves |S11| in dB), require BOTH Δ|S11|_dB AND |ΔΓ| to meet tolerance.
    deep_null = max(base_snap.s11_db, ref_snap.s11_db) < -20.0
    if deep_null:
        s11_grade = _grade(delta_gamma, tol.gamma_abs)
    elif delta_s11_db <= tol.s11_db and delta_gamma <= tol.gamma_abs:
        s11_grade = "pass"
    elif delta_s11_db <= 2.0 * tol.s11_db and delta_gamma <= 2.0 * tol.gamma_abs:
        s11_grade = "marginal"
    else:
        s11_grade = "fail"

    checks = {
        "s11": s11_grade,
        "zin_rel": _grade(delta_zin_rel, tol.zin_rel),
        "gain_db": _grade(delta_gain_db, tol.gain_db),
        "ar_db": _grade(delta_ar_db, tol.ar_db),
    }
    grades = [v for v in checks.values() if v != "na"]
    if any(g == "fail" for g in grades):
        verdict = "not_converged"
    elif any(g == "marginal" for g in grades):
        verdict = "marginal"
    else:
        verdict = "converged"

    if progress_cb is not None:
        progress_cb(100, "Done")

    return MeshConvergenceReport(
        freq_hz=f,
        zref_ohm=zref,
        requested_factor=float(factor),
        refinement_strategy=str(ref_meta.get("strategy", "")),
        refinement_details=ref_meta,
        baseline=base_snap,
        refined=ref_snap,
        delta_s11_db=delta_s11_db,
        delta_gamma=delta_gamma,
        delta_zin_ohm=delta_zin_ohm,
        delta_zin_rel=delta_zin_rel,
        delta_swr=delta_swr,
        delta_gain_db=delta_gain_db,
        delta_fb_db=delta_fb_db,
        delta_ar_db=delta_ar_db,
        verdict=verdict,
        criteria_checks=checks,
        tolerances=tol,
        baseline_audit=base_audit,
        refined_audit=ref_audit,
        total_elapsed_s=time.perf_counter() - t_total,
        source_model_hash=document_model_hash(doc),
        refined_document=None if is_coarsen else fine_doc,
    )


__all__ = [
    "ConvergenceTolerances",
    "MeshConvergenceReport",
    "MeshSolveSnapshot",
    "refine_document_for_convergence",
    "verify_mesh_convergence",
]
