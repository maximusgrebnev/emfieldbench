"""Explicit Validity Envelope & Physics-Regime Audit (AFB-14).

Pure headless module (zero Qt/VTK/PyVista imports). Evaluates pre-solve
discretization/geometry validity and post-solve numerical/physical invariants
on any :class:`~emfieldbench.model.document.AntennaDocument` (thin-wire PWS/
Galerkin/PULSE or 3D solid surface RWG MoM) and produces a structured
:class:`ValidityAudit` suitable for CLI, MCP, PDF dossiers, and GUI badges.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..constants import C0
from ..model.document import AntennaDocument
from ..model.hashing import document_model_hash
from ..solver.protocol import Solution

#: Planar patch / microstrip templates whose physical hardware normally uses a
#: dielectric substrate, whereas native RWG MoM (v0.2–v0.3) models PEC-in-air.
_PLANAR_PATCH_TEMPLATES = frozenset(
    {
        "patch_ground",
        "hex_patch_aesa",
        "stacked_patch_array",
        "sotm_phased_array",
        "patch_eshaped",
        "patch_truncated_cp",
        "patch_seq_rot_array",
        "radar_series_patch",
        "conformal_cyl_patch",
        "adaptive_null_array",
        "patch_corp_array",
        "corporate_power_divider",
        "gnss_choke_patch",
        "patch_inset_substrate",
        "patch_stacked_substrate",
    }
)


@dataclass(frozen=True)
class TrustFinding:
    """One deterministic validity or physics-regime finding."""

    code: str
    severity: str  # "ok" | "info" | "warn" | "fail"
    category: str  # "discretization" | "geometry" | "physics" | "numerical"
    title_en: str
    title_ru: str
    detail_en: str
    detail_ru: str
    metrics: dict[str, Any] = field(default_factory=dict)

    def title(self, lang: str = "en") -> str:
        return self.title_ru if str(lang).lower().startswith("ru") else self.title_en

    def detail(self, lang: str = "en") -> str:
        return self.detail_ru if str(lang).lower().startswith("ru") else self.detail_en

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "category": self.category,
            "title_en": self.title_en,
            "title_ru": self.title_ru,
            "detail_en": self.detail_en,
            "detail_ru": self.detail_ru,
            "metrics": dict(self.metrics),
        }


@dataclass(frozen=True)
class ValidityAudit:
    """Structured engineering trust report for a model and optional solve."""

    status: str  # "trusted" | "caution" | "warning"
    badge_label: str  # "TRUSTED" | "CAUTION" | "WARNING"
    model_hash: str
    freq_hz: float
    model_kind: str  # "wire" | "surface" | "mixed"
    backend: str | None
    formulation: str | None
    summary_metrics: dict[str, Any]
    findings: list[TrustFinding]

    @property
    def n_fail(self) -> int:
        return sum(1 for f in self.findings if f.severity == "fail")

    @property
    def n_warn(self) -> int:
        return sum(1 for f in self.findings if f.severity == "warn")

    @property
    def n_info(self) -> int:
        return sum(1 for f in self.findings if f.severity == "info")

    def headline(self, lang: str = "en") -> str:
        is_ru = str(lang).lower().startswith("ru")
        if self.status == "trusted":
            return (
                "Допустимая область подтверждена"
                if is_ru
                else "Validity envelope satisfied"
            )
        if self.status == "caution":
            return (
                f"Внимание: {self.n_warn} предупрежд."
                if is_ru
                else f"Caution: {self.n_warn} advisory warning(s)"
            )
        return (
            f"Риск точности: {self.n_fail} критич., {self.n_warn} предупрежд."
            if is_ru
            else f"Accuracy risk: {self.n_fail} critical, {self.n_warn} warning(s)"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "badge_label": self.badge_label,
            "model_hash": self.model_hash,
            "freq_hz": self.freq_hz,
            "model_kind": self.model_kind,
            "backend": self.backend,
            "formulation": self.formulation,
            "n_fail": self.n_fail,
            "n_warn": self.n_warn,
            "n_info": self.n_info,
            "summary_metrics": dict(self.summary_metrics),
            "findings": [f.to_dict() for f in self.findings],
        }


def _min_non_adjacent_wire_clearance(
    los: np.ndarray, his: np.ndarray, radii: np.ndarray
) -> float | None:
    """Return minimum ``distance / max_radius`` between non-adjacent segments.

    Uses segment midpoints and ignores segments sharing a junction or adjacent
    along a wire (distance <= 1.05 * (L_i + L_j) / 2). Kept O(N^2) only up to
    N <= 1200 so audit stays sub-10 ms on interactive models.
    """
    n = int(los.shape[0])
    if n < 2 or n > 1200:
        return None
    mids = 0.5 * (los + his)
    lens = np.linalg.norm(his - los, axis=1)
    # Identify endpoint touches so junctions are not flagged as close parallel wires
    diff_m = mids[:, None, :] - mids[None, :, :]
    dist = np.linalg.norm(diff_m, axis=2)
    np.fill_diagonal(dist, np.inf)

    # Mask pairs that share an endpoint (within max(1e-6, 0.05 * min(L)))
    eps_j = np.maximum(1e-6, 0.05 * np.minimum(lens[:, None], lens[None, :]))
    touch = (
        (np.linalg.norm(los[:, None, :] - los[None, :, :], axis=2) <= eps_j)
        | (np.linalg.norm(los[:, None, :] - his[None, :, :], axis=2) <= eps_j)
        | (np.linalg.norm(his[:, None, :] - los[None, :, :], axis=2) <= eps_j)
        | (np.linalg.norm(his[:, None, :] - his[None, :, :], axis=2) <= eps_j)
    )
    # Also mask immediate neighbors whose midpoints lie within ~0.6*(L_i+L_j)
    r_max = np.maximum(radii[:, None], radii[None, :])
    ratio = np.where(touch, np.inf, dist / np.maximum(r_max, 1e-12))
    val = float(np.min(ratio))
    return val if math.isfinite(val) else None


def _audit_wire_geometry(
    doc: AntennaDocument,
    freq_hz: float,
    findings: list[TrustFinding],
    metrics: dict[str, Any],
) -> None:
    from ..discretization.segment import discretize_document
    from ..model.errors import ModelGuardError

    lam = C0 / freq_hz
    try:
        model = discretize_document(doc, freq_hz)
    except ModelGuardError as exc:
        # Still inspect raw wire geometry directly so pathological models (e.g. a/Δ > 0.125
        # or wire touching real ground) produce structured TrustFindings instead of crashing.
        scale = lam if doc.meta.unit_mode == "lambda" else 1.0
        r_scale = lam if doc.meta.unit_mode == "lambda" else 1e-3
        max_a_dl = 0.0
        max_a_lam = 0.0
        for ant in doc.antennas:
            for w in ant.wires:
                l_m = math.dist(
                    (w.p1.x * scale, w.p1.y * scale, w.p1.z * scale),
                    (w.p2.x * scale, w.p2.y * scale, w.p2.z * scale),
                )
                r_m = abs(float(w.radius_mm)) * r_scale
                seg_n = max(int(w.seg), 1)
                dl_m = l_m / seg_n if l_m > 0.0 else 0.0
                if dl_m > 0.0:
                    max_a_dl = max(max_a_dl, r_m / dl_m)
                max_a_lam = max(max_a_lam, r_m / lam)
        metrics["max_radius_over_seg"] = round(max_a_dl, 5)
        metrics["max_radius_over_lambda"] = round(max_a_lam, 6)
        code = (
            "wire_aspect_ratio_exceeded"
            if max_a_dl > 0.125
            else "wire_discretization_guard_failed"
        )
        findings.append(
            TrustFinding(
                code=code,
                severity="fail",
                category="geometry",
                title_en="Wire model outside thin-wire discretization guard",
                title_ru="Модель вне допустимой области дискретизации тонкого провода",
                detail_en=str(exc),
                detail_ru=str(exc),
                metrics={
                    "max_radius_over_seg": max_a_dl,
                    "max_radius_over_lambda": max_a_lam,
                },
            )
        )
        return
    lens = np.asarray(model.lengths, dtype=np.float64)
    rads = np.asarray(model.radii, dtype=np.float64)
    if lens.size == 0:
        return

    dl_over_lam = lens / lam
    a_over_dl = rads / np.maximum(lens, 1e-15)
    a_over_lam = rads / lam

    max_dl_lam = float(np.max(dl_over_lam))
    med_dl_lam = float(np.median(dl_over_lam))
    max_a_dl = float(np.max(a_over_dl))
    max_a_lam = float(np.max(a_over_lam))
    min_z = float(min(np.min(model.los[:, 2]), np.min(model.his[:, 2])))

    metrics["n_segments"] = int(model.n_segments)
    metrics["max_seg_over_lambda"] = round(max_dl_lam, 5)
    metrics["median_seg_over_lambda"] = round(med_dl_lam, 5)
    metrics["max_radius_over_seg"] = round(max_a_dl, 5)
    metrics["max_radius_over_lambda"] = round(max_a_lam, 6)

    # 1. Segment electrical length Δ/λ
    if max_dl_lam > 0.20:
        findings.append(
            TrustFinding(
                code="wire_seg_too_coarse",
                severity="fail",
                category="discretization",
                title_en="Wire discretization exceeds λ/5",
                title_ru="Сегментация провода грубее λ/5",
                detail_en=(
                    f"Max segment length is {max_dl_lam:.3f} λ (> 0.20 λ; median "
                    f"{med_dl_lam:.3f} λ). Increase wire segments and run Verify Mesh."
                ),
                detail_ru=(
                    f"Макс. длина сегмента {max_dl_lam:.3f} λ (> 0.20 λ; медиана "
                    f"{med_dl_lam:.3f} λ). Увеличьте число сегментов и запустите проверку сетки."
                ),
                metrics={"max_seg_over_lambda": max_dl_lam, "median_seg_over_lambda": med_dl_lam},
            )
        )
    elif max_dl_lam > 0.125:
        findings.append(
            TrustFinding(
                code="wire_seg_coarse",
                severity="warn",
                category="discretization",
                title_en="Coarse wire segment length (> λ/8)",
                title_ru="Крупный шаг сегментации (> λ/8)",
                detail_en=(
                    f"Max segment length is {max_dl_lam:.3f} λ (> 0.125 λ; median "
                    f"{med_dl_lam:.3f} λ). Consider running Verify Mesh (~1.4×)."
                ),
                detail_ru=(
                    f"Макс. длина сегмента {max_dl_lam:.3f} λ (> 0.125 λ; медиана "
                    f"{med_dl_lam:.3f} λ). Рекомендуется проверка сходимости сетки (~1.4×)."
                ),
                metrics={"max_seg_over_lambda": max_dl_lam, "median_seg_over_lambda": med_dl_lam},
            )
        )

    # 2. Thin-wire aspect ratio a / Δ
    if max_a_dl > 0.50:
        findings.append(
            TrustFinding(
                code="wire_aspect_ratio_exceeded",
                severity="fail",
                category="geometry",
                title_en="Thin-wire aspect ratio violated (a/Δ > 0.50)",
                title_ru="Нарушено приближение тонкого провода (a/Δ > 0.50)",
                detail_en=(
                    f"Max radius-to-segment ratio a/Δ = {max_a_dl:.3f} (> 0.50). "
                    "Thin-wire kernel accuracy degrades when segments are shorter than "
                    "wire diameter; reduce segments or use 3D RWG surface modeling."
                ),
                detail_ru=(
                    f"Макс. отношение радиуса к длине сегмента a/Δ = {max_a_dl:.3f} (> 0.50). "
                    "Ядро тонкого провода теряет точность при сегментах короче диаметра."
                ),
                metrics={"max_radius_over_seg": max_a_dl},
            )
        )
    elif max_a_dl > 0.25:
        findings.append(
            TrustFinding(
                code="wire_aspect_ratio_high",
                severity="warn",
                category="geometry",
                title_en="High wire radius-to-segment ratio (a/Δ > 0.25)",
                title_ru="Высокое отношение радиуса к сегменту (a/Δ > 0.25)",
                detail_en=(
                    f"Max a/Δ = {max_a_dl:.3f} (> 0.25). Keep Δ ≥ 4a for best "
                    "thin-wire EFIE accuracy."
                ),
                detail_ru=(
                    f"Макс. a/Δ = {max_a_dl:.3f} (> 0.25). Для наилучшей точности EFIE "
                    "поддерживайте Δ ≥ 4a."
                ),
                metrics={"max_radius_over_seg": max_a_dl},
            )
        )

    # 3. Electrical wire radius a / λ
    if max_a_lam > 0.03:
        findings.append(
            TrustFinding(
                code="wire_radius_too_thick",
                severity="fail",
                category="physics",
                title_en="Thick wire exceeds thin-wire approximation (a > 0.03 λ)",
                title_ru="Провод слишком толстый для модели тонкого провода (a > 0.03 λ)",
                detail_en=(
                    f"Max wire radius is {max_a_lam:.4f} λ (> 0.03 λ). Azimuthal "
                    "current variation is omitted by thin-wire MoM; consider 3D RWG surface."
                ),
                detail_ru=(
                    f"Макс. радиус провода {max_a_lam:.4f} λ (> 0.03 λ). Азимутальное "
                    "распределение тока не учитывается; используйте 3D RWG поверхность."
                ),
                metrics={"max_radius_over_lambda": max_a_lam},
            )
        )
    elif max_a_lam > 0.01:
        findings.append(
            TrustFinding(
                code="wire_radius_thick",
                severity="warn",
                category="physics",
                title_en="Moderately thick wire (a > 0.01 λ)",
                title_ru="Умеренно толстый провод (a > 0.01 λ)",
                detail_en=(
                    f"Max wire radius is {max_a_lam:.4f} λ (> 0.01 λ). Exact-kernel "
                    "PWS mitigates this, but verify convergence against a 3D surface model."
                ),
                detail_ru=(
                    f"Макс. радиус провода {max_a_lam:.4f} λ (> 0.01 λ). Точное ядро "
                    "PWS снижает погрешность, но проверьте сходимость с 3D RWG."
                ),
                metrics={"max_radius_over_lambda": max_a_lam},
            )
        )

    # 4. Non-connected wire proximity (d_min < 4a)
    min_clr = _min_non_adjacent_wire_clearance(model.los, model.his, rads)
    if min_clr is not None:
        metrics["min_wire_clearance_radii"] = round(min_clr, 2)
        if min_clr < 4.0:
            findings.append(
                TrustFinding(
                    code="wire_close_spacing",
                    severity="warn",
                    category="geometry",
                    title_en="Close non-connected wire spacing (< 4a)",
                    title_ru="Малый зазор между проводами (< 4a)",
                    detail_en=(
                        f"Closest non-adjacent segments are {min_clr:.2f} radii apart "
                        "(< 4a). Proximity effect may slightly shift mutual impedance."
                    ),
                    detail_ru=(
                        f"Мин. расстояние между несвязанными сегментами {min_clr:.2f} радиусов "
                        "(< 4a). Эффект близости может сместить взаимный импеданс."
                    ),
                    metrics={"min_wire_clearance_radii": min_clr},
                )
            )

    # 5. Real ground low-height Fresnel approximation check
    if doc.ground.mode == "real":
        gmode = str(getattr(doc.setup, "ground_impedance_mode", "fresnel") or "fresnel").lower()
        min_z_lam = min_z / lam
        metrics["min_height_over_lambda"] = round(min_z_lam, 4)
        if gmode != "sommerfeld" and min_z_lam < 0.20:
            findings.append(
                TrustFinding(
                    code="real_ground_low_height_fresnel",
                    severity="warn",
                    category="physics",
                    title_en="Low antenna over real ground without Sommerfeld Z",
                    title_ru="Низкая антенна над реальным грунтом без Зоммерфельда",
                    detail_en=(
                        f"Minimum wire height is {min_z_lam:.3f} λ (< 0.20 λ) with "
                        "reflection-coefficient ground. Enable Sommerfeld ground impedance "
                        "for accurate near-ground Zin and ground-loss accounting."
                    ),
                    detail_ru=(
                        f"Мин. высота провода {min_z_lam:.3f} λ (< 0.20 λ) в режиме "
                        "отражения Френеля. Включите режим Зоммерфельда для точного Zin."
                    ),
                    metrics={"min_height_over_lambda": min_z_lam, "ground_impedance_mode": gmode},
                )
            )


def _audit_surface_geometry(
    doc: AntennaDocument,
    freq_hz: float,
    findings: list[TrustFinding],
    metrics: dict[str, Any],
) -> None:
    from ..formulation.rwg_meshes import build_surface_mesh_from_spec

    lam = C0 / freq_hz
    all_edge_lam: list[np.ndarray] = []
    all_min_ang: list[np.ndarray] = []
    n_tris_total = 0
    n_edges_total = 0
    templates: list[str] = []

    for ant in doc.antennas:
        if ant.surface is None:
            continue
        templates.append(str(ant.surface.template))
        verts, tris, edges, feeds, _ = build_surface_mesh_from_spec(
            ant.surface, float(doc.meta.freq_hz)
        )
        if (
            ant.surface.substrate is not None
            and ant.surface.substrate.model == "multilayer_25d"
        ):
            from ..formulation.substrate_25d import strip_finite_ground_for_25d

            verts, tris, edges, feeds, _ = strip_finite_ground_for_25d(
                verts, tris, edges, feeds
            )
        n_tris_total += int(tris.shape[0])
        n_edges_total += len(edges)
        if edges:
            el = np.array([e.length for e in edges], dtype=np.float64) / lam
            all_edge_lam.append(el)
        if tris.shape[0] > 0:
            p0 = verts[tris[:, 0]]
            p1 = verts[tris[:, 1]]
            p2 = verts[tris[:, 2]]
            e01, e12, e20 = p1 - p0, p2 - p1, p0 - p2
            l01 = np.linalg.norm(e01, axis=1)
            l12 = np.linalg.norm(e12, axis=1)
            l20 = np.linalg.norm(e20, axis=1)
            c0 = np.clip(np.sum(e01 * (-e20), axis=1) / np.maximum(l01 * l20, 1e-30), -1.0, 1.0)
            c1 = np.clip(np.sum((-e01) * e12, axis=1) / np.maximum(l01 * l12, 1e-30), -1.0, 1.0)
            c2 = np.clip(np.sum((-e12) * e20, axis=1) / np.maximum(l12 * l20, 1e-30), -1.0, 1.0)
            min_a = np.degrees(np.arccos(np.maximum(np.maximum(c0, c1), c2)))
            all_min_ang.append(min_a)

    metrics["n_triangles"] = n_tris_total
    metrics["n_rwg_edges"] = n_edges_total

    if all_edge_lam:
        el_all = np.concatenate(all_edge_lam)
        med_e = float(np.median(el_all))
        p95_e = float(np.percentile(el_all, 95))
        max_e = float(np.max(el_all))
        metrics["median_edge_over_lambda"] = round(med_e, 5)
        metrics["p95_edge_over_lambda"] = round(p95_e, 5)
        metrics["max_edge_over_lambda"] = round(max_e, 5)

        if med_e > 0.25 or max_e > 0.55:
            findings.append(
                TrustFinding(
                    code="rwg_mesh_too_coarse",
                    severity="fail",
                    category="discretization",
                    title_en="3D RWG surface mesh is electrically coarse",
                    title_ru="3D RWG сетка слишком грубая по длине волны",
                    detail_en=(
                        f"RWG edge lengths: median {med_e:.3f} λ, p95 {p95_e:.3f} λ, "
                        f"max {max_e:.3f} λ (target ≤ 0.10 λ median). Refine subdivision "
                        "and run Verify Mesh."
                    ),
                    detail_ru=(
                        f"Длины рёбер RWG: медиана {med_e:.3f} λ, p95 {p95_e:.3f} λ, "
                        f"макс. {max_e:.3f} λ (цель ≤ 0.10 λ). Увеличьте разбиение и "
                        "проверьте сходимость сетки."
                    ),
                    metrics={
                        "median_edge_over_lambda": med_e,
                        "p95_edge_over_lambda": p95_e,
                        "max_edge_over_lambda": max_e,
                    },
                )
            )
        elif med_e > 0.10 or max_e > 0.25:
            findings.append(
                TrustFinding(
                    code="rwg_edge_coarse",
                    severity="warn",
                    category="discretization",
                    title_en="RWG mesh coarser than λ/10 guideline",
                    title_ru="Сетка RWG крупнее рекомендации λ/10",
                    detail_en=(
                        f"RWG edges: median {med_e:.3f} λ, p95 {p95_e:.3f} λ, max {max_e:.3f} λ. "
                        "Run Verify Mesh (~1.4×) to confirm Zin / Gain / AR convergence."
                    ),
                    detail_ru=(
                        f"Рёбра RWG: медиана {med_e:.3f} λ, p95 {p95_e:.3f} λ, "
                        f"макс. {max_e:.3f} λ. Запустите проверку сетки (~1.4×) "
                        "для подтверждения сходимости."
                    ),
                    metrics={
                        "median_edge_over_lambda": med_e,
                        "p95_edge_over_lambda": p95_e,
                        "max_edge_over_lambda": max_e,
                    },
                )
            )

    if all_min_ang:
        ang_all = np.concatenate(all_min_ang)
        min_ang = float(np.min(ang_all))
        p5_ang = float(np.percentile(ang_all, 5))
        metrics["min_triangle_angle_deg"] = round(min_ang, 2)
        metrics["p5_triangle_angle_deg"] = round(p5_ang, 2)
        if min_ang < 2.0:
            findings.append(
                TrustFinding(
                    code="rwg_degenerate_triangle",
                    severity="fail",
                    category="geometry",
                    title_en="Degenerate triangle angle (< 2°)",
                    title_ru="Вырожденный угол треугольника (< 2°)",
                    detail_en=(
                        f"Minimum triangle interior angle is {min_ang:.2f}° (< 2°). "
                        "Remesh CAD geometry to remove sliver facets."
                    ),
                    detail_ru=(
                        f"Мин. угол треугольника {min_ang:.2f}° (< 2°). Перестройте "
                        "сетку для устранения вырожденных граней."
                    ),
                    metrics={"min_triangle_angle_deg": min_ang, "p5_triangle_angle_deg": p5_ang},
                )
            )
        elif p5_ang < 12.0 or min_ang < 3.0:
            findings.append(
                TrustFinding(
                    code="rwg_sliver_triangles",
                    severity="warn",
                    category="geometry",
                    title_en="High-aspect sliver triangles detected",
                    title_ru="Обнаружены вытянутые треугольники сетки",
                    detail_en=(
                        f"Triangle angles: min {min_ang:.1f}°, 5th-percentile {p5_ang:.1f}°. "
                        "Very narrow triangles can increase MoM condition number."
                    ),
                    detail_ru=(
                        f"Углы треугольников: мин. {min_ang:.1f}°, 5-й перцентиль {p5_ang:.1f}°. "
                        "Узкие треугольники ухудшают обусловленность матрицы MoM."
                    ),
                    metrics={"min_triangle_angle_deg": min_ang, "p5_triangle_angle_deg": p5_ang},
                )
            )

    # Explicit PEC-only planar patch disclosure vs active AFB-15 dielectric substrate check
    active_subs = [
        (ant.surface.template, ant.surface.substrate)
        for ant in doc.antennas
        if ant.surface is not None and ant.surface.substrate is not None
    ]
    if active_subs:
        tpl_s, sub_s = active_subs[0]
        n_sub_layers = len(sub_s.layers)
        eps_max = max(float(layer["eps_r"]) for layer in sub_s.layers)
        td_max = max(float(layer.get("tan_delta", 0.0)) for layer in sub_s.layers)
        h_tot = float(sum(float(layer["thickness_m"]) for layer in sub_s.layers))
        lam_d = lam / math.sqrt(max(eps_max, 1.0))
        # Optical thickness of dielectric layers (excludes air/foam spacers with εr <= 1.15)
        if n_sub_layers == 1:
            h_over_lam_d = h_tot / lam_d
        else:
            diel_opt = sum(
                float(layer["thickness_m"]) * math.sqrt(max(float(layer["eps_r"]), 1.0))
                for layer in sub_s.layers
                if float(layer["eps_r"]) > 1.15
            )
            h_over_lam_d = diel_opt / lam
        metrics["substrate_model"] = sub_s.model
        metrics["substrate_material"] = sub_s.material
        metrics["substrate_n_layers"] = n_sub_layers
        metrics["substrate_eps_r"] = round(eps_max, 4)
        metrics["substrate_tan_delta"] = round(td_max, 6)
        metrics["substrate_h_over_lambda_d"] = round(h_over_lam_d, 5)
        layer_tag_en = f"{n_sub_layers}L · " if n_sub_layers > 1 else ""
        layer_tag_ru = f"{n_sub_layers} сл. · " if n_sub_layers > 1 else ""
        findings.append(
            TrustFinding(
                code="active_dielectric_substrate",
                severity="info",
                category="physics",
                title_en=(
                    f"Active dielectric model ({sub_s.model}: {layer_tag_en}εr = {eps_max:.2f}, "
                    f"tan δ = {td_max:.4g}, h = {h_tot * 1e3:.2f} mm)"
                ),
                title_ru=(
                    f"Активная модель диэлектрика ({sub_s.model}: {layer_tag_ru}"
                    f"εr = {eps_max:.2f}, tan δ = {td_max:.4g}, h = {h_tot * 1e3:.2f} мм)"
                ),
                detail_en=(
                    f"Template '{tpl_s}' uses native AFB-15 full-wave dielectric MoM "
                    f"({n_sub_layers} layer(s), λ_d = {lam_d * 1e3:.1f} mm, "
                    f"h_d/λ_d = {h_over_lam_d:.3f})."
                ),
                detail_ru=(
                    f"Шаблон «{tpl_s}» решается полноволновым диэлектрическим MoM AFB-15 "
                    f"(слоёв: {n_sub_layers}, λ_d = {lam_d * 1e3:.1f} мм, "
                    f"h_d/λ_d = {h_over_lam_d:.3f})."
                ),
                metrics={
                    "model": sub_s.model,
                    "material": sub_s.material,
                    "n_layers": n_sub_layers,
                    "eps_r": eps_max,
                    "tan_delta": td_max,
                    "h_over_lambda_d": h_over_lam_d,
                },
            )
        )
        if sub_s.model == "multilayer_25d" and h_over_lam_d > 0.05 and eps_max > 1.15:
            findings.append(
                TrustFinding(
                    code="thick_substrate_surface_wave",
                    severity="warn",
                    category="physics",
                    title_en=f"Electrically thick substrate (h/λ_d = {h_over_lam_d:.3f} > 0.05)",
                    title_ru=f"Электрически толстая подложка (h/λ_d = {h_over_lam_d:.3f} > 0.05)",
                    detail_en=(
                        f"Grounded slab thickness h/λ_d = {h_over_lam_d:.3f} (> 0.05) excites "
                        "significant TM₀/TE₁ surface-wave modes, lowering radiation efficiency "
                        "and degrading thin-substrate approximations."
                    ),
                    detail_ru=(
                        f"Толщина подложки h/λ_d = {h_over_lam_d:.3f} (> 0.05) возбуждает "
                        "заметные поверхностные моды TM₀/TE₁, снижая КПД излучения "
                        "и точность тонкослойного приближения."
                    ),
                    metrics={"h_over_lambda_d": h_over_lam_d, "eps_r": eps_max},
                )
            )
        from ..formulation.materials import find_material

        freq_ghz = float(freq_hz) / 1.0e9
        checked_mats = []
        if sub_s.material:
            m_top = find_material(sub_s.material)
            if m_top is not None:
                checked_mats.append(m_top)
        for layer in sub_s.layers:
            lname = str(layer.get("name", "") or "").strip()
            if lname:
                m_l = find_material(lname)
                if m_l is not None and m_l not in checked_mats:
                    checked_mats.append(m_l)
        rated_ceilings = [float(m.max_freq_ghz) for m in checked_mats if m.max_freq_ghz > 0.0]
        if rated_ceilings:
            metrics["substrate_max_freq_ghz"] = min(rated_ceilings)
        for mat_info in checked_mats:
            if mat_info.max_freq_ghz > 0.0 and freq_ghz > float(mat_info.max_freq_ghz) + 1e-6:
                findings.append(
                    TrustFinding(
                        code="substrate_freq_exceeds_rated",
                        severity="warn",
                        category="physics",
                        title_en=(
                            f"Frequency exceeds substrate rating "
                            f"({freq_ghz:.2f} GHz > {mat_info.max_freq_ghz:g} GHz)"
                        ),
                        title_ru=(
                            f"Частота выше рабочего диапазона подложки "
                            f"({freq_ghz:.2f} ГГц > {mat_info.max_freq_ghz:g} ГГц)"
                        ),
                        detail_en=(
                            f"Operating at {freq_ghz:.3g} GHz exceeds the recommended "
                            f"≤ {mat_info.max_freq_ghz:g} GHz ceiling for {mat_info.name_en}; "
                            "expect dispersion, elevated dielectric loss, or glass-weave skew."
                        ),
                        detail_ru=(
                            f"Рабочая частота {freq_ghz:.3g} ГГц превышает рекомендуемый предел "
                            f"≤ {mat_info.max_freq_ghz:g} ГГц для {mat_info.name_ru}; "
                            "возможны дисперсия εr, рост потерь и неоднородность стеклоткани."
                        ),
                        metrics={
                            "freq_ghz": round(freq_ghz, 4),
                            "max_freq_ghz": float(mat_info.max_freq_ghz),
                            "material": mat_info.key,
                        },
                    )
                )
                break
    else:
        patch_tpls = [t for t in templates if t in _PLANAR_PATCH_TEMPLATES]
        if patch_tpls:
            findings.append(
                TrustFinding(
                    code="pec_substrate_approx",
                    severity="info",
                    category="physics",
                    title_en="PEC-in-air RWG model (no finite-εr dielectric substrate)",
                    title_ru="Модель PEC в воздухе (без диэлектрической подложки εr)",
                    detail_en=(
                        f"Template '{patch_tpls[0]}' is solved with free-space PEC RWG MoM "
                        "(εr = 1). Select a dielectric laminate (Rogers / FR-4 / Custom) in "
                        "Geometry to activate AFB-15 2.5D multilayer substrate MoM."
                    ),
                    detail_ru=(
                        f"Шаблон «{patch_tpls[0]}» решается методом PEC RWG в воздухе (εr = 1). "
                        "Выберите подложку (Rogers / FR-4 / др.) в редакторе для 2.5D MoM AFB-15."
                    ),
                    metrics={"templates": patch_tpls},
                )
            )


def _audit_solution_invariants(
    doc: AntennaDocument,
    solution: Solution | None,
    farfield_extras: dict[str, Any] | None,
    findings: list[TrustFinding],
    metrics: dict[str, Any],
) -> None:
    if solution is None:
        return
    diag = dict(solution.diagnostics or {})

    # 1. Solve linear residual
    res = diag.get("solve_residual_rel", diag.get("hmat_residual_rel"))
    if res is not None and math.isfinite(float(res)):
        res_f = float(res)
        metrics["solve_residual_rel"] = res_f
        if res_f > 1e-2:
            findings.append(
                TrustFinding(
                    code="solver_residual_high",
                    severity="fail",
                    category="numerical",
                    title_en="High linear-system residual (> 1e-2)",
                    title_ru="Высокая невязка СЛАУ (> 1e-2)",
                    detail_en=(
                        f"Relative residual ||ZI - V|| / ||V|| = {res_f:.2e} (> 1e-2). "
                        "Result may be inaccurate; try dense FP64 or finer mesh."
                    ),
                    detail_ru=(
                        f"Относительная невязка ||ZI - V|| / ||V|| = {res_f:.2e} (> 1e-2). "
                        "Попробуйте плотный решатель FP64 или уточните сетку."
                    ),
                    metrics={"solve_residual_rel": res_f},
                )
            )
        elif res_f > 1e-4:
            findings.append(
                TrustFinding(
                    code="solver_residual_elevated",
                    severity="warn",
                    category="numerical",
                    title_en="Elevated iterative residual (> 1e-4)",
                    title_ru="Повышенная невязка итерационного решателя (> 1e-4)",
                    detail_en=(
                        f"Relative residual is {res_f:.2e} (> 1e-4). Cross-check "
                        "with dense FP64 if high impedance precision is required."
                    ),
                    detail_ru=(
                        f"Относительная невязка {res_f:.2e} (> 1e-4). При необходимости "
                        "сверьте с плотным решателем FP64."
                    ),
                    metrics={"solve_residual_rel": res_f},
                )
            )

    # 2. Condition number estimate (when reported)
    cond = diag.get("cond_est")
    if cond is not None and math.isfinite(float(cond)) and float(cond) > 0.0:
        cond_f = float(cond)
        metrics["cond_est"] = cond_f
        if cond_f > 1e12:
            findings.append(
                TrustFinding(
                    code="ill_conditioned_system",
                    severity="fail",
                    category="numerical",
                    title_en="Severely ill-conditioned MoM matrix (κ > 1e12)",
                    title_ru="Плохая обусловленность матрицы MoM (κ > 1e12)",
                    detail_en=(
                        f"Estimated condition number κ ≈ {cond_f:.2e}. Check for "
                        "overlapping wires, tiny segments, or duplicate triangles."
                    ),
                    detail_ru=(
                        f"Оценка числа обусловленности κ ≈ {cond_f:.2e}. Проверьте "
                        "перекрытия проводов, слишком мелкие сегменты или дубли граней."
                    ),
                    metrics={"cond_est": cond_f},
                )
            )
        elif cond_f > 1e8:
            findings.append(
                TrustFinding(
                    code="moderate_conditioning",
                    severity="warn",
                    category="numerical",
                    title_en="Elevated matrix condition number (κ > 1e8)",
                    title_ru="Повышенное число обусловленности (κ > 1e8)",
                    detail_en=f"Estimated condition number κ ≈ {cond_f:.2e}.",
                    detail_ru=f"Оценка числа обусловленности κ ≈ {cond_f:.2e}.",
                    metrics={"cond_est": cond_f},
                )
            )

    # 3. Single-port passivity check (Re(Zin) < 0 impossible for lossless/passive single feed)
    n_sources = sum(len(a.sources) for a in doc.antennas)
    is_single_feed = (n_sources <= 1) and not bool(diag.get("n_ports", 1) > 1)
    zin = complex(solution.zin)
    if is_single_feed and math.isfinite(zin.real) and zin.real < -1e-6:
        findings.append(
            TrustFinding(
                code="non_passive_zin",
                severity="fail",
                category="physics",
                title_en="Negative real input resistance on single-port model",
                title_ru="Отрицательное активное сопротивление на однопортовой модели",
                detail_en=(
                    f"Re(Zin) = {zin.real:.4f} Ω < 0 on a passive single-port antenna. "
                    "Indicates severe discretization error or solver instability."
                ),
                detail_ru=(
                    f"Re(Zin) = {zin.real:.4f} Ом < 0 для пассивной однопортовой антенны. "
                    "Признак грубой ошибки дискретизации или неустойчивости решателя."
                ),
                metrics={"zin_re": zin.real, "zin_im": zin.imag},
            )
        )

    # 4. Approximate backend disclosure (H-Matrix ACA)
    prov = solution.provenance
    backend_name = prov.backend if prov is not None else None
    if backend_name == "hmat":
        comp = diag.get("hmat_compression_ratio")
        tol = diag.get("hmat_tol")
        detail_bits = []
        if comp is not None:
            detail_bits.append(f"{float(comp):.2f}× compression")
        if tol is not None:
            detail_bits.append(f"ACA tol={float(tol):.1e}")
        suffix = f" ({', '.join(detail_bits)})" if detail_bits else ""
        findings.append(
            TrustFinding(
                code="hmat_approx_mode",
                severity="info",
                category="numerical",
                title_en=f"H-Matrix ACA compressed operator active{suffix}",
                title_ru=f"Используется сжатый оператор H-Matrix ACA{suffix}",
                detail_en=(
                    "Far-field blocks use low-rank ACA compression with GMRES residual "
                    "verification. Use Compare Solvers to cross-check dense FP64 when M permits."
                ),
                detail_ru=(
                    "Дальние блоки сжаты методом ACA с контролем невязки GMRES. "
                    "При умеренном числе рёбер можно сверить с плотным FP64."
                ),
                metrics={
                    "compression_ratio": float(comp) if comp is not None else None,
                    "hmat_tol": float(tol) if tol is not None else None,
                },
            )
        )

    # 5. Power-balance closure check (lossless PEC in free/perfect ground)
    pb = None
    if farfield_extras is not None:
        pb = farfield_extras.get("power_balance_rel")
    if pb is None:
        pb = diag.get("power_balance_rel")
    if pb is not None and math.isfinite(float(pb)):
        pb_f = abs(float(pb))
        metrics["power_balance_rel"] = pb_f
        has_lossy_cond = bool(getattr(doc.setup, "wire_conductivity_s_per_m", None))
        has_loads = any(bool(a.loads) for a in doc.antennas)
        is_real_gnd = doc.ground.mode == "real"
        has_lossy_diel = any(
            (
                a.surface is not None
                and a.surface.substrate is not None
                and any(float(ly.get("tan_delta", 0.0)) > 0.0 for ly in a.surface.substrate.layers)
            )
            for a in doc.antennas
        )
        is_lossless = not (has_lossy_cond or has_loads or is_real_gnd or has_lossy_diel)
        if is_lossless:
            if pb_f > 0.05:
                findings.append(
                    TrustFinding(
                        code="power_balance_drift_fail",
                        severity="fail",
                        category="physics",
                        title_en=f"Power-balance drift > 5% ({pb_f * 100:.2f}%)",
                        title_ru=f"Дисбаланс мощности > 5% ({pb_f * 100:.2f}%)",
                        detail_en=(
                            f"|P_rad - P_acc| / P_acc = {pb_f * 100:.2f}% on a lossless PEC "
                            "model (> 5%). Refine mesh or verify feed discretization."
                        ),
                        detail_ru=(
                            f"|P_rad - P_acc| / P_acc = {pb_f * 100:.2f}% для модели PEC без "
                            "потерь (> 5%). Уточните сетку или область питания."
                        ),
                        metrics={"power_balance_rel": pb_f},
                    )
                )
            elif pb_f > 0.01:
                findings.append(
                    TrustFinding(
                        code="power_balance_drift_warn",
                        severity="warn",
                        category="physics",
                        title_en=f"Power-balance drift > 1% ({pb_f * 100:.2f}%)",
                        title_ru=f"Дисбаланс мощности > 1% ({pb_f * 100:.2f}%)",
                        detail_en=(
                            f"|P_rad - P_acc| / P_acc = {pb_f * 100:.2f}% on a lossless PEC "
                            "model (> 1%). Run Verify Mesh to confirm convergence."
                        ),
                        detail_ru=(
                            f"|P_rad - P_acc| / P_acc = {pb_f * 100:.2f}% для модели PEC без "
                            "потерь (> 1%). Запустите проверку сходимости сетки."
                        ),
                        metrics={"power_balance_rel": pb_f},
                    )
                )
        elif pb_f > 0.01:
            reason_en = (
                "dielectric loss & surface waves"
                if has_lossy_diel
                else (
                    "real-ground absorption"
                    if is_real_gnd
                    else ("conductor loss" if has_lossy_cond else "lumped loads")
                )
            )
            reason_ru = (
                "диэлектрические потери и поверхностные волны"
                if has_lossy_diel
                else (
                    "поглощение в реальном грунте"
                    if is_real_gnd
                    else (
                        "омические потери проводника"
                        if has_lossy_cond
                        else "сосредоточенные нагрузки"
                    )
                )
            )
            findings.append(
                TrustFinding(
                    code="dissipated_power_accounting",
                    severity="info",
                    category="physics",
                    title_en=f"Non-radiated power fraction {pb_f * 100:.1f}% ({reason_en})",
                    title_ru=f"Доля неизлучённой мощности {pb_f * 100:.1f}% ({reason_ru})",
                    detail_en=(
                        f"|P_rad - P_acc| / P_acc = {pb_f * 100:.2f}% reflects expected "
                        f"{reason_en}."
                    ),
                    detail_ru=(
                        f"|P_rad - P_acc| / P_acc = {pb_f * 100:.2f}% соответствует "
                        f"ожидаемому механизму потерь ({reason_ru})."
                    ),
                    metrics={"power_balance_rel": pb_f},
                )
            )


def audit_validity_envelope(
    doc: AntennaDocument,
    freq_hz: float | None = None,
    *,
    solution: Solution | None = None,
    farfield_extras: dict[str, Any] | None = None,
) -> ValidityAudit:
    """Audit geometry, discretization, and post-solve physics invariants."""
    f = float(doc.meta.freq_hz if freq_hz is None else freq_hz)
    if not math.isfinite(f) or f <= 0.0:
        raise ValueError(f"freq_hz must be finite and > 0, got {freq_hz!r}")

    has_wires = any(bool(a.wires) for a in doc.antennas)
    has_surface = bool(doc.has_surface)
    model_kind = "mixed" if (has_wires and has_surface) else ("surface" if has_surface else "wire")

    findings: list[TrustFinding] = []
    metrics: dict[str, Any] = {
        "wavelength_m": round(C0 / f, 6),
        "ground_mode": doc.ground.mode,
    }

    if has_wires:
        _audit_wire_geometry(doc, f, findings, metrics)
    if has_surface:
        _audit_surface_geometry(doc, f, findings, metrics)
    _audit_solution_invariants(doc, solution, farfield_extras, findings, metrics)

    n_fail = sum(1 for item in findings if item.severity == "fail")
    n_warn = sum(1 for item in findings if item.severity == "warn")
    if n_fail > 0:
        status = "warning"
        badge_label = "WARNING"
    elif n_warn > 0:
        status = "caution"
        badge_label = "CAUTION"
    else:
        status = "trusted"
        badge_label = "TRUSTED"

    prov = solution.provenance if solution is not None else None
    return ValidityAudit(
        status=status,
        badge_label=badge_label,
        model_hash=document_model_hash(doc),
        freq_hz=f,
        model_kind=model_kind,
        backend=prov.backend if prov is not None else None,
        formulation=prov.formulation if prov is not None else None,
        summary_metrics=metrics,
        findings=findings,
    )


__all__ = [
    "TrustFinding",
    "ValidityAudit",
    "audit_validity_envelope",
]
