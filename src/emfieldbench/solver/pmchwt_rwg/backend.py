"""Full-Wave 3D Homogeneous Dielectric PMCHWT RWG MoM Backend (AFB-15 Track A).

Solves coupled metallic PEC feeds/radiators + homogeneous 3D dielectric bodies
(e.g. cylindrical/rectangular Dielectric Resonator Antennas over PEC ground)
using ``AFB-PMCHWT-RWG-3D-1.0``. Pure-dielectric plane-wave scattering (Mie
sphere, radome RCS) is exposed via :func:`~emfieldbench.formulation.pmchwt.solve_pmchwt_scattering`.
"""
from __future__ import annotations

import math
import time

import numpy as np

from ... import __version__
from ...constants import C0
from ...formulation.pmchwt import (
    FORMULATION_PMCHWT_ID,
    assemble_pmchwt_pec_coupled,
    build_dra_over_ground_mesh,
    pmchwt_absorbed_power,
)
from ...formulation.rwg import get_max_surface_rwg_edges, rwg_port_impedance
from ...model.errors import ModelGuardError
from ...model.hashing import document_model_hash
from ..protocol import Provenance, Solution, SolveProblem, SolverOptions

RESIDUAL_GATE = 1.0e-8


class PmchwtRwgBackend:
    """Full-wave 3D homogeneous dielectric PMCHWT + coupled PEC RWG MoM solver."""

    name = "pmchwt_rwg"

    def solve(self, problem: SolveProblem, options: SolverOptions) -> Solution:
        if options.precision != "fp64":
            raise NotImplementedError(
                f"pmchwt_rwg: precision {options.precision!r} is not supported — "
                "PMCHWT dielectric MoM is CPU FP64 only"
            )
        doc = problem.document
        freq_hz = float(problem.freq_hz)
        if not math.isfinite(freq_hz) or freq_hz <= 0.0:
            raise ModelGuardError(
                f"frequency must be finite and > 0, got {problem.freq_hz!r}"
            )
        spec = doc.primary_surface
        if spec is None or any(a.wires for a in doc.antennas):
            raise ModelGuardError(
                "pmchwt_rwg requires a 3D dielectric surface model (e.g. template "
                "'dielectric_dra' or a SurfaceSpec with substrate.model == 'pmchwt_3d')"
            )

        sub = spec.substrate
        if sub is None:
            eps_r, tan_delta, mu_r = 9.8, 0.0001, 1.0
        else:
            if sub.model != "pmchwt_3d":
                raise ModelGuardError(
                    f"pmchwt_rwg requires substrate.model == 'pmchwt_3d', got {sub.model!r}"
                )
            layer0 = sub.layers[0]
            eps_r = float(layer0["eps_r"])
            tan_delta = float(layer0.get("tan_delta", 0.0))
            mu_r = float(layer0.get("mu_r", 1.0))

        if spec.template != "dielectric_dra":
            raise NotImplementedError(
                f"pmchwt_rwg antenna port solve currently supports template 'dielectric_dra' "
                f"(got {spec.template!r}); for planar PCB substrates use 'multilayer_25d_mom', "
                "or call solve_pmchwt_scattering() for closed-mesh plane-wave RCS"
            )

        t0 = time.perf_counter()
        p = dict(spec.params)
        design_f = float(doc.meta.freq_hz)
        vd, td, ed, vp, tp, ep, feeds, meta = build_dra_over_ground_mesh(
            design_f,
            dra_radius_m=p.get("dra_radius_m"),
            dra_height_m=p.get("dra_height_m"),
            probe_height_m=p.get("probe_height_m"),
            probe_gap_m=p.get("probe_gap_m"),
            probe_width_m=p.get("probe_width_m"),
            n_az=int(round(p.get("n_az", 12))),
            n_z=int(round(p.get("n_z", 3))),
        )
        t_disc = time.perf_counter() - t0

        mp, md = len(ep), len(ed)
        n_unk = mp + 2 * md
        max_edges = get_max_surface_rwg_edges()
        if n_unk > max_edges:
            raise ModelGuardError(
                f"pmchwt_rwg: coupled system has {n_unk} unknowns (exceeds cap {max_edges})"
            )

        gmode = "perfect" if doc.ground.mode in ("perfect", "real") else "free"
        if gmode == "free":
            # DRA over PEC ground is canonical; perfect ground uses exterior PEC images.
            pass

        t0 = time.perf_counter()
        z_full, sym_diag = assemble_pmchwt_pec_coupled(
            vd, td, ed, vp, tp, ep, freq_hz,
            eps_r=eps_r, tan_delta=tan_delta, mu_r=mu_r, ground_mode=gmode,
        )
        t_asm = time.perf_counter() - t0

        rhs = np.zeros(n_unk, dtype=np.complex128)
        for ei, v_eff in feeds:
            rhs[ei] += ep[ei].length * complex(v_eff)

        t0 = time.perf_counter()
        try:
            sol_vec = np.linalg.solve(z_full, rhs)
        except np.linalg.LinAlgError as exc:
            raise ModelGuardError(f"pmchwt_rwg matrix singular or ill-conditioned: {exc}") from exc
        t_solve = time.perf_counter() - t0

        if not np.all(np.isfinite(sol_vec.view(np.float64))):
            raise ModelGuardError("pmchwt_rwg produced non-finite currents")

        rhs_scale = float(np.max(np.abs(rhs)))
        residual = (
            float(np.max(np.abs(z_full @ sol_vec - rhs))) / rhs_scale
            if rhs_scale > 0.0
            else 0.0
        )
        if residual > RESIDUAL_GATE:
            raise ModelGuardError(
                f"pmchwt_rwg residual {residual:.3e} exceeds {RESIDUAL_GATE:.1e}"
            )

        i_pec = sol_vec[:mp]
        i_j = sol_vec[mp : mp + md]
        i_m_scaled = sol_vec[mp + md :]

        zin, p_acc, zin_per_source, feed_segments = rwg_port_impedance(
            ep, feeds, i_pec, rhs[:mp], meta=meta
        )
        p_abs = pmchwt_absorbed_power(vd, td, ed, i_j, i_m_scaled)

        return Solution(
            zin=complex(zin),
            currents=sol_vec,
            diagnostics={
                "formulation": FORMULATION_PMCHWT_ID,
                "is_surface": True,
                "surface_mode": True,
                "surface_template": spec.template,
                "surface_meta": meta,
                "pmchwt_mode": True,
                "dielectric_eps_r": eps_r,
                "dielectric_tan_delta": tan_delta,
                "dielectric_mu_r": mu_r,
                "n_segments": int(md + mp),
                "n_triangles": int(len(td) + len(tp)),
                "n_edges": int(md + mp),
                "n_rwg_edges": int(md + mp),
                "n_pmchwt_unknowns": int(n_unk),
                "n_wires": 0,
                "n_sources": len(zin_per_source),
                "n_loads": 0,
                "wire_conductivity_s_per_m": doc.setup.wire_conductivity_s_per_m,
                "warnings": [],
                "p_acc_w": float(p_acc),
                "p_abs_w": float(max(0.0, p_abs)),
                "solve_residual_rel": float(residual),
                "symmetry_diag": sym_diag,
                "zin_per_source": zin_per_source,
                "feed_segments": feed_segments,
                "wavelength_m": C0 / freq_hz,
                "vis_edge_currents": np.concatenate([i_j, i_pec]),
                "pmchwt_solution": {
                    "verts_d": vd,
                    "tris_d": td,
                    "edges_d": ed,
                    "i_j": i_j,
                    "i_m_scaled": i_m_scaled,
                    "verts_p": vp,
                    "tris_p": tp,
                    "edges_p": ep,
                    "i_pec": i_pec,
                    "ground_mode": gmode,
                    "p_abs_w": float(max(0.0, p_abs)),
                },
                "timings_s": {
                    "discretize": t_disc,
                    "assemble": t_asm,
                    "loads": 0.0,
                    "solve": t_solve,
                },
            },
            provenance=Provenance(
                solver="pmchwt_rwg_3d",
                precision="fp64",
                backend=self.name,
                model_hash=f"sha256:{document_model_hash(doc)}",
                emfieldbench_version=__version__,
                formulation=FORMULATION_PMCHWT_ID,
            ),
        )
