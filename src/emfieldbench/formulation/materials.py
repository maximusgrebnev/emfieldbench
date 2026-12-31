"""Curated RF Dielectric & Planar Substrate Material Library (AFB-15).

Pure Python/NumPy headless module (zero Qt/VTK/PyVista imports). Provides
citation-backed electromagnetic material constants (ε_r, tan δ, μ_r, nominal
laminate thickness) and exact complex medium parameters under EMFieldBench's
frozen ``e^{+jωt}`` time-harmonic convention (``docs/NUMERICAL_CONVENTIONS.md``):

    ε̃ = ε₀ · ε_r · (1 - j · tan δ),   Im(ε̃) ≤ 0 (passive loss)
    μ̃ = μ₀ · μ_r,
    k = ω · sqrt(μ̃ · ε̃)               with Re(k) > 0, Im(k) ≤ 0
    η = sqrt(μ̃ / ε̃)                   with Re(η) > 0
"""
from __future__ import annotations

import cmath
import math
from dataclasses import dataclass
from typing import Any

from ..constants import EPS0, ETA0, MU0

__all__ = [
    "DIELECTRIC_MATERIALS",
    "DielectricMaterial",
    "SUBSTRATES_SCHEMA_VERSION",
    "SubstrateLayerSpec",
    "complex_medium_params",
    "find_material",
    "list_materials",
    "substrates_catalog_dict",
]

SUBSTRATES_SCHEMA_VERSION = "1.0.0"


@dataclass(frozen=True)
class DielectricMaterial:
    """One curated, datasheet-cited RF dielectric / PCB laminate material."""

    key: str
    name_en: str
    name_ru: str
    category: str  # "free_space" | "pcb_laminate" | "ceramic" | "radome"
    eps_r: float
    tan_delta: float
    mu_r: float = 1.0
    default_thickness_mm: float = 1.575
    standard_thicknesses_mm: tuple[float, ...] = ()
    max_freq_ghz: float = 40.0
    ref_freq_ghz: float = 10.0
    applications: str = ""
    citation: str = ""

    def label(self, lang: str = "en") -> str:
        return self.name_ru if str(lang).lower().startswith("ru") else self.name_en

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "id": self.key,
            "name_en": self.name_en,
            "name_ru": self.name_ru,
            "category": self.category,
            "eps_r": float(self.eps_r),
            "er": float(self.eps_r),
            "tan_delta": float(self.tan_delta),
            "mu_r": float(self.mu_r),
            "standard_thicknesses_mm": [float(t) for t in self.standard_thicknesses_mm],
            "default_thickness_mm": float(self.default_thickness_mm),
            "max_freq_ghz": float(self.max_freq_ghz),
            "ref_freq_ghz": float(self.ref_freq_ghz),
            "applications": self.applications,
            "citation": self.citation,
        }


@dataclass(frozen=True)
class SubstrateLayerSpec:
    """One homogeneous isotropic dielectric layer in a planar stackup or 3D body."""

    thickness_m: float
    eps_r: float
    tan_delta: float = 0.0
    mu_r: float = 1.0
    name: str = ""

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "thickness_m": float(self.thickness_m),
            "eps_r": float(self.eps_r),
            "tan_delta": float(self.tan_delta),
            "mu_r": float(self.mu_r),
        }
        if self.name:
            out["name"] = str(self.name)
        return out


#: Curated RF laminate, GOST PTFE, ceramic DRA, and radome material catalog.
DIELECTRIC_MATERIALS: tuple[DielectricMaterial, ...] = (
    DielectricMaterial(
        key="air",
        name_en="Air / Free Space (PEC only)",
        name_ru="Воздух / Свободное пространство (только PEC)",
        category="free_space",
        eps_r=1.0,
        tan_delta=0.0,
        mu_r=1.0,
        default_thickness_mm=1.600,
        standard_thicknesses_mm=(),
        max_freq_ghz=100.0,
        ref_freq_ghz=10.0,
        applications="Lossless air-dielectric baseline (PEC only)",
        citation="Vacuum / air baseline (εr = 1.0, tan δ = 0)",
    ),
    DielectricMaterial(
        key="rogers_rt5880",
        name_en="Rogers RT/duroid 5880 (εr=2.20)",
        name_ru="Rogers RT/duroid 5880 (εr=2.20)",
        category="pcb_laminate",
        eps_r=2.20,
        tan_delta=0.0009,
        mu_r=1.0,
        default_thickness_mm=1.575,
        standard_thicknesses_mm=(0.127, 0.254, 0.381, 0.508, 0.787, 1.575),
        max_freq_ghz=40.0,
        ref_freq_ghz=10.0,
        applications="Aerospace, satellite, low-loss patch arrays",
        citation="Rogers Corp. RT/duroid 5880 Data Sheet (PTFE / Microfiber, 10 GHz)",
    ),
    DielectricMaterial(
        key="taconic_tly5",
        name_en="Taconic TLY-5 (εr=2.20)",
        name_ru="Taconic TLY-5 (εr=2.20)",
        category="pcb_laminate",
        eps_r=2.20,
        tan_delta=0.0009,
        mu_r=1.0,
        default_thickness_mm=0.508,
        standard_thicknesses_mm=(0.127, 0.254, 0.508, 0.787, 1.575),
        max_freq_ghz=40.0,
        ref_freq_ghz=10.0,
        applications="Radar arrays, aviation, cost-effective RT5880 alternative",
        citation="Taconic TLY-5 Data Sheet (PTFE / Woven Glass, 10 GHz)",
    ),
    DielectricMaterial(
        key="rogers_ro4003c",
        name_en="Rogers RO4003C (εr=3.55)",
        name_ru="Rogers RO4003C (εr=3.55)",
        category="pcb_laminate",
        eps_r=3.55,
        tan_delta=0.0027,
        mu_r=1.0,
        default_thickness_mm=0.508,
        standard_thicknesses_mm=(0.203, 0.305, 0.406, 0.508, 0.813, 1.524),
        max_freq_ghz=20.0,
        ref_freq_ghz=10.0,
        applications="5G base stations, UAVs, power amplifiers, standard FR-4 process",
        citation="Rogers Corp. RO4003C Design Dk Data Sheet (Hydrocarbon / Ceramic, 10 GHz)",
    ),
    DielectricMaterial(
        key="rogers_ro4350b",
        name_en="Rogers RO4350B (εr=3.66)",
        name_ru="Rogers RO4350B (εr=3.66)",
        category="pcb_laminate",
        eps_r=3.66,
        tan_delta=0.0037,
        mu_r=1.0,
        default_thickness_mm=0.508,
        standard_thicknesses_mm=(0.101, 0.168, 0.254, 0.508, 0.762, 1.524),
        max_freq_ghz=20.0,
        ref_freq_ghz=10.0,
        applications="Commercial RF PCBs, Wi-Fi 6E/7, UWB, satellite modems",
        citation=(
            "Rogers Corp. RO4350B Design Dk Data Sheet "
            "(Hydrocarbon / Ceramic UL 94V-0, 10 GHz)"
        ),
    ),
    DielectricMaterial(
        key="isola_itera_mt40",
        name_en="Isola I-Tera MT40 (εr=3.45)",
        name_ru="Isola I-Tera MT40 (εr=3.45)",
        category="pcb_laminate",
        eps_r=3.45,
        tan_delta=0.0031,
        mu_r=1.0,
        default_thickness_mm=0.508,
        standard_thicknesses_mm=(0.127, 0.254, 0.508, 0.762, 1.524),
        max_freq_ghz=25.0,
        ref_freq_ghz=10.0,
        applications="Multilayer telecom boards, high-speed digital/RF hybrids",
        citation="Isola Group I-Tera MT40 High-Speed / RF Laminate Data Sheet (10 GHz)",
    ),
    DielectricMaterial(
        key="panasonic_megtron6",
        name_en="Panasonic Megtron 6 (R-5775, εr=3.40)",
        name_ru="Panasonic Megtron 6 (R-5775, εr=3.40)",
        category="pcb_laminate",
        eps_r=3.40,
        tan_delta=0.0020,
        mu_r=1.0,
        default_thickness_mm=0.400,
        standard_thicknesses_mm=(0.100, 0.200, 0.400, 0.800, 1.600),
        max_freq_ghz=30.0,
        ref_freq_ghz=10.0,
        applications="Server interconnects, mmWave backplanes, RF modules",
        citation="Panasonic R-5775 Megtron 6 Low-Loss Multilayer Laminate Data Sheet (10 GHz)",
    ),
    DielectricMaterial(
        key="rogers_ro3003",
        name_en="Rogers RO3003 (εr=3.00)",
        name_ru="Rogers RO3003 (εr=3.00)",
        category="pcb_laminate",
        eps_r=3.00,
        tan_delta=0.0010,
        mu_r=1.0,
        default_thickness_mm=0.127,
        standard_thicknesses_mm=(0.127, 0.254, 0.508, 0.762, 1.524),
        max_freq_ghz=80.0,
        ref_freq_ghz=10.0,
        applications="77 GHz automotive radar, 5G mmWave (28/39 GHz)",
        citation="Rogers Corp. RO3003 Data Sheet (PTFE / Ceramic, 10–77 GHz)",
    ),
    DielectricMaterial(
        key="rogers_ro3006",
        name_en="Rogers RO3006 (εr=6.15)",
        name_ru="Rogers RO3006 (εr=6.15)",
        category="pcb_laminate",
        eps_r=6.15,
        tan_delta=0.0020,
        mu_r=1.0,
        default_thickness_mm=0.635,
        standard_thicknesses_mm=(0.127, 0.254, 0.635, 1.270),
        max_freq_ghz=20.0,
        ref_freq_ghz=10.0,
        applications="Compact L/S/C-band patch antennas, filters",
        citation="Rogers Corp. RO3006 Data Sheet (PTFE / Ceramic Mid-Dk, 10 GHz)",
    ),
    DielectricMaterial(
        key="rogers_ro3010",
        name_en="Rogers RO3010 (εr=10.20)",
        name_ru="Rogers RO3010 (εr=10.20)",
        category="pcb_laminate",
        eps_r=10.20,
        tan_delta=0.0022,
        mu_r=1.0,
        default_thickness_mm=0.635,
        standard_thicknesses_mm=(0.127, 0.254, 0.635, 1.270),
        max_freq_ghz=15.0,
        ref_freq_ghz=10.0,
        applications="Miniaturized GNSS/GPS patches, wearable antennas",
        citation="Rogers Corp. RO3010 Data Sheet (PTFE / Ceramic High-Dk, 10 GHz)",
    ),
    DielectricMaterial(
        key="rogers_tmm10i",
        name_en="Rogers TMM10i (εr=9.80)",
        name_ru="Rogers TMM10i (εr=9.80)",
        category="pcb_laminate",
        eps_r=9.80,
        tan_delta=0.0020,
        mu_r=1.0,
        default_thickness_mm=1.270,
        standard_thicknesses_mm=(0.381, 0.635, 1.270, 1.905, 2.540),
        max_freq_ghz=15.0,
        ref_freq_ghz=10.0,
        applications="Temperature-stable GPS/GLONASS patches, dielectric resonators",
        citation="Rogers Corp. TMM10i Data Sheet (Thermoset / Ceramic, 10 GHz)",
    ),
    DielectricMaterial(
        key="fr4_standard",
        name_en="FR-4 Standard (< 2.5 GHz, εr=4.40)",
        name_ru="FR-4 стандартный (< 2.5 ГГц, εr=4.40)",
        category="pcb_laminate",
        eps_r=4.40,
        tan_delta=0.0200,
        mu_r=1.0,
        default_thickness_mm=1.600,
        standard_thicknesses_mm=(0.400, 0.800, 1.000, 1.200, 1.600),
        max_freq_ghz=2.5,
        ref_freq_ghz=2.45,
        applications="Low-cost IoT, BLE/Wi-Fi 2.4 GHz, Sub-GHz LoRa/RFID",
        citation="IPC-4101/21 & Balanis Ch. 14 standard Epoxy/Woven-Glass FR-4 (< 2.5 GHz)",
    ),
    DielectricMaterial(
        key="fr4_high_freq",
        name_en="FR-4 High-Freq (5–6 GHz, εr=4.20)",
        name_ru="FR-4 высокочаст. (5–6 ГГц, εr=4.20)",
        category="pcb_laminate",
        eps_r=4.20,
        tan_delta=0.0250,
        mu_r=1.0,
        default_thickness_mm=0.800,
        standard_thicknesses_mm=(0.400, 0.800, 1.000, 1.600),
        max_freq_ghz=6.0,
        ref_freq_ghz=5.8,
        applications="Budget 5.8 GHz FPV/Wi-Fi patches (high dielectric loss)",
        citation="IPC-4101 Epoxy/Woven-Glass FR-4 dispersive high-frequency model (5–6 GHz)",
    ),
    DielectricMaterial(
        key="faf_4d",
        name_en="FAF-4D (GOST PTFE, εr=2.50)",
        name_ru="ФАФ-4Д (ГОСТ PTFE, εr=2.50)",
        category="pcb_laminate",
        eps_r=2.50,
        tan_delta=0.0010,
        mu_r=1.0,
        default_thickness_mm=1.500,
        standard_thicknesses_mm=(0.500, 1.000, 1.500, 2.000, 3.000),
        max_freq_ghz=30.0,
        ref_freq_ghz=10.0,
        applications="CIS aerospace/defense RF boards, low-loss antennas",
        citation="GOST Foil-Clad Fluoroplastic FAF-4D microwave laminate",
    ),
    DielectricMaterial(
        key="flan_5",
        name_en="FLAN-5 (Filled PTFE, εr=5.00)",
        name_ru="ФЛАН-5 (наполн. PTFE, εr=5.00)",
        category="pcb_laminate",
        eps_r=5.00,
        tan_delta=0.0015,
        mu_r=1.0,
        default_thickness_mm=1.000,
        standard_thicknesses_mm=(0.500, 1.000, 1.500, 2.000),
        max_freq_ghz=20.0,
        ref_freq_ghz=10.0,
        applications="Phased arrays, compact microstrip circuits",
        citation="Ceramic-Filled Fluoroplastic FLAN-5 microwave laminate",
    ),
    DielectricMaterial(
        key="flan_10",
        name_en="FLAN-10 (High-Dk PTFE, εr=10.00)",
        name_ru="ФЛАН-10 (выс. εr PTFE, εr=10.00)",
        category="pcb_laminate",
        eps_r=10.00,
        tan_delta=0.0018,
        mu_r=1.0,
        default_thickness_mm=1.000,
        standard_thicknesses_mm=(0.500, 1.000, 1.500, 2.000),
        max_freq_ghz=15.0,
        ref_freq_ghz=10.0,
        applications="Miniaturized GNSS/navigational antennas",
        citation="High-Dk Ceramic-Filled Fluoroplastic FLAN-10 microwave laminate",
    ),
    DielectricMaterial(
        key="ptfe",
        name_en="PTFE / Teflon (εr=2.10)",
        name_ru="Фторопласт PTFE / Teflon (εr=2.10)",
        category="pcb_laminate",
        eps_r=2.10,
        tan_delta=0.0002,
        mu_r=1.0,
        default_thickness_mm=1.575,
        standard_thicknesses_mm=(0.254, 0.508, 0.787, 1.575),
        max_freq_ghz=40.0,
        ref_freq_ghz=10.0,
        applications="Low-loss millimeter-wave substrates and coaxial insulators",
        citation="Pozar, Microwave Engineering 4th Ed., Appendix G (PTFE)",
    ),
    DielectricMaterial(
        key="alumina_996",
        name_en="Alumina Ceramic (99.6% Al₂O₃, εr=9.80)",
        name_ru="Алунд Al₂O₃ 99.6% (εr=9.80)",
        category="ceramic",
        eps_r=9.80,
        tan_delta=0.0001,
        mu_r=1.0,
        default_thickness_mm=0.635,
        standard_thicknesses_mm=(0.127, 0.254, 0.381, 0.508, 0.635, 1.016),
        max_freq_ghz=100.0,
        ref_freq_ghz=10.0,
        applications="Hybrid MICs, spacecraft electronics, DRA modules",
        citation="Pozar Appendix G / Petosa, Dielectric Resonator Antenna Handbook (99.6% Al₂O₃)",
    ),
    DielectricMaterial(
        key="polycor_al2o3",
        name_en="Polycor (99.7% Al₂O₃ Ceramic, εr=9.60)",
        name_ru="Поликор (99.7% Al₂O₃, εr=9.60)",
        category="ceramic",
        eps_r=9.60,
        tan_delta=0.0001,
        mu_r=1.0,
        default_thickness_mm=0.500,
        standard_thicknesses_mm=(0.250, 0.500, 1.000),
        max_freq_ghz=100.0,
        ref_freq_ghz=10.0,
        applications="Thin-film microwave ICs, precision resonators",
        citation="Sintered Corundum Polycor (99.7% Al₂O₃) microwave ceramic substrate",
    ),
    DielectricMaterial(
        key="quartz",
        name_en="Fused Quartz / Silica (εr=3.78)",
        name_ru="Кварцевое стекло (εr=3.78)",
        category="ceramic",
        eps_r=3.78,
        tan_delta=0.0001,
        mu_r=1.0,
        default_thickness_mm=1.000,
        standard_thicknesses_mm=(0.254, 0.508, 1.000),
        max_freq_ghz=100.0,
        ref_freq_ghz=10.0,
        applications="mmWave / THz microstrip circuits and precision resonators",
        citation="Pozar, Microwave Engineering 4th Ed., Appendix G (Fused Quartz)",
    ),
    DielectricMaterial(
        key="high_k_dra",
        name_en="High-K Ceramic DRA (εr=20.0)",
        name_ru="Высокопроницаемая керамика DRA (εr=20.0)",
        category="ceramic",
        eps_r=20.0,
        tan_delta=0.0005,
        mu_r=1.0,
        default_thickness_mm=8.000,
        standard_thicknesses_mm=(4.000, 6.000, 8.000, 10.000),
        max_freq_ghz=15.0,
        ref_freq_ghz=5.0,
        applications="Compact high-permittivity Dielectric Resonator Antennas",
        citation="Petosa, Dielectric Resonator Antenna Handbook (Ba-Ti ceramic)",
    ),
    DielectricMaterial(
        key="abs_radome",
        name_en="ABS / Polycarbonate Radome (εr=2.75)",
        name_ru="ABS / Поликарбонат обтекателя (εr=2.75)",
        category="radome",
        eps_r=2.75,
        tan_delta=0.0080,
        mu_r=1.0,
        default_thickness_mm=2.500,
        standard_thicknesses_mm=(1.500, 2.000, 2.500, 3.000),
        max_freq_ghz=15.0,
        ref_freq_ghz=10.0,
        applications="Protective antenna radomes and enclosures",
        citation="Kozakoff, Analysis of Radome-Enclosed Antennas, 2nd Ed.",
    ),
)

_MATERIAL_BY_KEY: dict[str, DielectricMaterial] = {m.key: m for m in DIELECTRIC_MATERIALS}


def find_material(key: str) -> DielectricMaterial | None:
    """Look up a curated dielectric material by canonical key or alias (case-insensitive)."""
    k = str(key or "").strip().lower()
    if k in _MATERIAL_BY_KEY:
        return _MATERIAL_BY_KEY[k]
    aliases = {
        "rogers5880": "rogers_rt5880",
        "rt5880": "rogers_rt5880",
        "rt/duroid 5880": "rogers_rt5880",
        "rogers rt/duroid 5880": "rogers_rt5880",
        "tly5": "taconic_tly5",
        "tly-5": "taconic_tly5",
        "ro4003c": "rogers_ro4003c",
        "ro4350b": "rogers_ro4350b",
        "itera": "isola_itera_mt40",
        "itera_mt40": "isola_itera_mt40",
        "megtron6": "panasonic_megtron6",
        "megtron_6": "panasonic_megtron6",
        "r5775": "panasonic_megtron6",
        "ro3003": "rogers_ro3003",
        "ro3006": "rogers_ro3006",
        "ro3010": "rogers_ro3010",
        "tmm10i": "rogers_tmm10i",
        "fr4": "fr4_standard",
        "fr-4": "fr4_standard",
        "fr4_hf": "fr4_high_freq",
        "fr4_5g": "fr4_high_freq",
        "fr-4_high_freq": "fr4_high_freq",
        "faf4d": "faf_4d",
        "faf-4d": "faf_4d",
        "flan5": "flan_5",
        "flan-5": "flan_5",
        "flan10": "flan_10",
        "flan-10": "flan_10",
        "alumina": "alumina_996",
        "alumina_995": "alumina_996",
        "al2o3": "alumina_996",
        "polycor": "polycor_al2o3",
        "teflon": "ptfe",
        "free_space": "air",
    }
    mapped = aliases.get(k)
    return _MATERIAL_BY_KEY.get(mapped) if mapped is not None else None


def list_materials() -> list[DielectricMaterial]:
    """Return all curated RF dielectric & substrate materials."""
    return list(DIELECTRIC_MATERIALS)


def substrates_catalog_dict() -> dict[str, Any]:
    """Return the JSON-ready RF substrate catalog payload (``schema_version`` + ``substrates``)."""
    return {
        "schema_version": SUBSTRATES_SCHEMA_VERSION,
        "substrates": [
            {
                "id": m.key,
                "name": m.name_en,
                "category": m.category,
                "er": float(m.eps_r),
                "tan_delta": float(m.tan_delta),
                "standard_thicknesses_mm": [float(t) for t in m.standard_thicknesses_mm],
                "default_thickness_mm": float(m.default_thickness_mm),
                "max_freq_ghz": float(m.max_freq_ghz),
                "notes": m.applications or m.citation,
            }
            for m in DIELECTRIC_MATERIALS
            if m.key != "air"
        ],
    }


def complex_medium_params(
    freq_hz: float,
    eps_r: float,
    tan_delta: float = 0.0,
    mu_r: float = 1.0,
) -> tuple[complex, complex, complex, complex]:
    """Return ``(eps_complex, mu_complex, k_complex, eta_complex)`` under ``e^{+jωt}``.

    Guarantees passive causal branches: ``Im(eps_c) <= 0``, ``Re(k) > 0``,
    ``Im(k) <= 0``, and ``Re(eta) > 0``.
    """
    f = float(freq_hz)
    er = float(eps_r)
    td = float(tan_delta)
    mr = float(mu_r)
    if not (math.isfinite(f) and f > 0.0):
        raise ValueError(f"freq_hz must be finite and > 0, got {freq_hz!r}")
    if not (math.isfinite(er) and er >= 1.0):
        raise ValueError(f"eps_r must be finite and >= 1.0, got {eps_r!r}")
    if not (math.isfinite(td) and td >= 0.0):
        raise ValueError(f"tan_delta must be finite and >= 0.0, got {tan_delta!r}")
    if not (math.isfinite(mr) and mr >= 1.0):
        raise ValueError(f"mu_r must be finite and >= 1.0, got {mu_r!r}")

    omega = 2.0 * math.pi * f
    eps_c = EPS0 * er * complex(1.0, -td)
    mu_c = complex(MU0 * mr, 0.0)
    k_c = omega * cmath.sqrt(mu_c * eps_c)
    if k_c.real < 0.0:
        k_c = -k_c
    if k_c.imag > 0.0:
        k_c = complex(k_c.real, -abs(k_c.imag))
    is_vac = er == 1.0 and td == 0.0 and mr == 1.0
    eta_c = complex(ETA0, 0.0) if is_vac else cmath.sqrt(mu_c / eps_c)
    if eta_c.real < 0.0:
        eta_c = -eta_c
    return eps_c, mu_c, k_c, eta_c
