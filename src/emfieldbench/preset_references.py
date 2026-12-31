"""Textbook and datasheet reference target values for built-in presets.

Pure-Python headless catalog used by ``CompareSolversDialog`` (and available
to scripts/CLI) so every built-in preset displays expected literature ranges
for ``Zin``, ``SWR``, ``Max Gain``, and ``F/B`` alongside live solver runs.
"""
from __future__ import annotations

from typing import Any

PRESET_REFERENCE_SPECS: dict[str, dict[str, str]] = {
    # -- Dipoles & fans ------------------------------------------------------
    "dipole_20m": {
        "zin": "68–73 + 0j",
        "swr": "1.36–1.46 (50 Ω)",
        "gain_dbi": "2.15",
        "fb_db": "0.0 (bidir)",
        "source": "Balanis §4.6 / ARRL Antenna Book",
        "note": "Free-space thin half-wave resonant dipole.",
    },
    "dipole_40m": {
        "zin": "65–95",
        "swr": "1.3–2.0 (50 Ω)",
        "gain_dbi": "5.5–8.0",
        "fb_db": "0.0 (bidir)",
        "source": "Balanis §4.6 / ARRL Antenna Book",
        "note": "λ/2 dipole 12 m (~0.28 λ) over Real Ground (NVIS / high-angle HF).",
    },
    "dipole_10m": {
        "zin": "60–85",
        "swr": "1.2–1.8 (50 Ω)",
        "gain_dbi": "6.5–8.5",
        "fb_db": "0.0 (bidir)",
        "source": "Balanis §4.6 / ARRL Antenna Book",
        "note": "λ/2 dipole 10 m (~0.95 λ) over Real Ground (low-angle DX).",
    },
    "folded_dipole_2m": {
        "zin": "275–300 + 0j",
        "swr": "1.0–1.1 (300 Ω)",
        "gain_dbi": "2.15",
        "fb_db": "0.0 (bidir)",
        "source": "Balanis §9.5 / Kraus §14",
        "note": "4:1 step-up impedance transformation of a λ/2 dipole.",
    },
    "ocfd_40_20_10m": {
        "zin": "180–220",
        "swr": "1.0–1.3 (200 Ω)",
        "gain_dbi": "5.5–7.5",
        "fb_db": "0.0 (bidir)",
        "source": "ARRL Antenna Book (Windom / OCFD)",
        "note": "22/78% off-center-fed dipole over Real Ground; 4:1 balun target.",
    },
    "fan_80_20m": {
        "zin": "50–80",
        "swr": "1.1–1.7 (50 Ω)",
        "gain_dbi": "4.0–7.5",
        "fb_db": "0.0 (bidir)",
        "source": "ARRL Antenna Book (Fan Dipoles)",
        "note": "Coupled 2-band dipole 12 m above Real Ground.",
    },
    "fan_40_20_10m": {
        "zin": "50–85",
        "swr": "1.1–1.8 (50 Ω)",
        "gain_dbi": "5.5–8.0",
        "fb_db": "0.0 (bidir)",
        "source": "ARRL Antenna Book (Fan Dipoles)",
        "note": "Coupled 3-band HF fan 10 m above Real Ground (at 14.05 MHz).",
    },
    # -- Real-World Applications (Sat / FPV / IoT / Air) ---------------------
    "qfh_noaa_137": {
        "zin": "35–55 + 0j",
        "swr": "1.0–1.5 (50 Ω)",
        "gain_dbi": "4.0–5.5",
        "fb_db": "10–15",
        "source": "Kilgus (1969) IEEE TAP / NOAA APT",
        "note": "RHCP hemispheric quadrifilar helix for 137.5 MHz LEO weather sats.",
    },
    "cloverleaf_5800": {
        "zin": "40–60",
        "swr": "1.1–1.4 (50 Ω)",
        "gain_dbi": "1.0–1.8",
        "fb_db": "0.0 (omni)",
        "source": "IBCrazy / FPV RHCP Antenna Standard",
        "note": "3-lobe skew-balanced circularly polarized omnidirectional TX antenna.",
    },
    "spw_5800": {
        "zin": "40–60",
        "swr": "1.1–1.4 (50 Ω)",
        "gain_dbi": "1.0–1.8",
        "fb_db": "0.0 (omni)",
        "source": "IBCrazy / FPV RHCP Antenna Standard",
        "note": "4-lobe skew-planar wheel RHCP omnidirectional RX antenna.",
    },
    "gps_l1_helix": {
        "zin": "140–260",
        "swr": "1.2–1.9 (140 Ω)",
        "gain_dbi": "8.5–10.5",
        "fb_db": "6–12",
        "source": "Kraus Ch. 7 (Axial-Mode Helix)",
        "note": "6-turn RHCP axial helix in Free Space over 0.96 λ 3-ring wire-grid screen.",
    },
    "adsb_1090": {
        "zin": "40–55",
        "swr": "1.1–1.4 (50 Ω)",
        "gain_dbi": "2.0–5.0",
        "fb_db": "0.0 (omni)",
        "source": "ARRL / 1090 MHz Spider GP Spec",
        "note": "λ/4 monopole with 45°-drooped 8-radial spider counterpoise.",
    },
    "lora_868": {
        "zin": "40–55",
        "swr": "1.1–1.4 (50 Ω)",
        "gain_dbi": "2.0–5.0",
        "fb_db": "0.0 (omni)",
        "source": "Semtech / EU868 LoRaWAN GP Spec",
        "note": "868.1 MHz λ/4 vertical ground-plane over real ground.",
    },
    "lpda_uhf": {
        "zin": "45–75",
        "swr": "1.1–1.8 (50 Ω)",
        "gain_dbi": "6.5–8.0",
        "fb_db": "14–22",
        "source": "Carrel (1961) / Balanis §11.4",
        "note": "6-element twin-boom UHF log-periodic dipole array.",
    },
    # -- Verticals & ground-plane --------------------------------------------
    "jpole_2m": {
        "zin": "45–55 + 0j",
        "swr": "1.0–1.2 (50 Ω)",
        "gain_dbi": "2.0–2.3",
        "fb_db": "0.0 (omni)",
        "source": "ARRL Antenna Book (J-Pole)",
        "note": "End-fed λ/2 vertical matched via λ/4 shorted twin-line stub.",
    },
    "slim_jim_2m": {
        "zin": "45–55 + 0j",
        "swr": "1.0–1.2 (50 Ω)",
        "gain_dbi": "2.0–2.5",
        "fb_db": "0.0 (omni)",
        "source": "G2BCX (1978) / ARRL Antenna Book",
        "note": "Folded end-fed λ/2 element with λ/4 matching stub.",
    },
    "vertical_20m": {
        "zin": "34–37 + 0j",
        "swr": "1.35–1.47 (50 Ω)",
        "gain_dbi": "5.15",
        "fb_db": "0.0 (omni)",
        "source": "Balanis §4.7 (Image Theory)",
        "note": "Thin λ/4 monopole over infinite PEC plane (half of λ/2 dipole Z).",
    },
    "gp_40m": {
        "zin": "35–55",
        "swr": "1.1–1.5 (50 Ω)",
        "gain_dbi": "0.0–2.5",
        "fb_db": "0.0 (omni)",
        "source": "ARRL Antenna Book (Elevated GP)",
        "note": "40 m λ/4 ground-plane vertical with elevated radials over Real Ground.",
    },
    "collinear_5bay_2m": {
        "zin": "45–75",
        "swr": "1.1–1.6 (50 Ω)",
        "gain_dbi": "6.5–8.5",
        "fb_db": "0.0 (omni)",
        "source": "ARRL Antenna Book (Franklin Array)",
        "note": "5-bay stacked in-phase collinear vertical with phasing hairpins.",
    },
    # -- Loops (validated envelope) ------------------------------------------
    "loop_20m": {
        "zin": "95–120",
        "swr": "1.9–2.4 (50 Ω)",
        "gain_dbi": "3.0–3.4",
        "fb_db": "0.0 (bidir)",
        "source": "ARRL Antenna Book (1λ Quad Loop)",
        "note": "Full-wave square loop; textbook radiation resistance ~100–120 Ω.",
    },
    "triangle_20m": {
        "zin": "90–125",
        "swr": "1.8–2.5 (50 Ω)",
        "gain_dbi": "2.8–3.3",
        "fb_db": "0.0 (bidir)",
        "source": "ARRL Antenna Book (Delta Loop)",
        "note": "Full-wave triangular loop in free space.",
    },
    "vquad_20m": {
        "zin": "95–130",
        "swr": "1.9–2.6 (50 Ω)",
        "gain_dbi": "3.0–3.5",
        "fb_db": "0.0 (bidir)",
        "source": "ARRL Antenna Book (Vertical Quad)",
        "note": "Vertical-plane full-wave square loop; ~1.1 dB over dipole.",
    },
    # -- Tilted / low-profile ------------------------------------------------
    "invv_20m": {
        "zin": "45–75",
        "swr": "1.1–1.6 (50 Ω)",
        "gain_dbi": "5.0–7.5",
        "fb_db": "0.0 (bidir)",
        "source": "ARRL Antenna Book (Inverted-V)",
        "note": "Inverted-V at 10 m apex over Real Ground (leg ends at 6.42 m).",
    },
    "invl_40m": {
        "zin": "20–40",
        "swr": "1.3–2.5 (50 Ω)",
        "gain_dbi": "3.5–5.0",
        "fb_db": "0.0–3.0",
        "source": "ARRL Antenna Book (Inverted-L)",
        "note": "λ/4 bent monopole over PEC ground; compact height with horizontal top.",
    },
    # -- Directional beams ---------------------------------------------------
    "moxon_20m": {
        "zin": "48–55 + 0j",
        "swr": "1.0–1.2 (50 Ω)",
        "gain_dbi": "5.8–6.2",
        "fb_db": "20–30",
        "source": "Moxon / Cebik (moxonantennaproject)",
        "note": "Compact 2-element folded beam with deep rear null and 50 Ω match.",
    },
    "quad_2el_10m": {
        "zin": "50–75",
        "swr": "1.1–1.6 (50 Ω)",
        "gain_dbi": "11–13.5",
        "fb_db": "14–20",
        "source": "ARRL Antenna Book (Cubical Quad)",
        "note": "2-el full-wave quad at 10.5 m (~1 λ boom) over Real Ground.",
    },
    "biquad_2450": {
        "zin": "45–70",
        "swr": "1.1–1.5 (50 Ω)",
        "gain_dbi": "10–12",
        "fb_db": "15–22",
        "source": "Marshall (2000) / IEEE 802.11 Biquad",
        "note": "2.45 GHz double-quad radiator over wire reflector grid.",
    },
    "vbeam_ground_20m": {
        "zin": "50–120",
        "swr": "1.2–2.5 (50 Ω)",
        "gain_dbi": "10–14",
        "fb_db": "0.0–3.0",
        "source": "ARRL Antenna Book (V-Beam)",
        "note": "2λ/leg V-Beam elevated 0.75λ over Real Ground.",
    },
    "rhombic_20m": {
        "zin": "550–700",
        "swr": "1.0–1.3 (600 Ω)",
        "gain_dbi": "12–16",
        "fb_db": "15–25",
        "source": "Bruce (1931) / ARRL Antenna Book",
        "note": "Terminated traveling-wave rhombic beam matched to 600 Ω line.",
    },
    # -- Arrays --------------------------------------------------------------
    "yagi_3el_20m": {
        "zin": "25–40",
        "swr": "1.3–2.0 (50 Ω)",
        "gain_dbi": "7.5–8.5",
        "fb_db": "12–20",
        "source": "Balanis §10.3 / ARRL Antenna Book",
        "note": "Textbook 3-element Yagi-Uda in free space.",
    },
    "yagi_5el_20m": {
        "zin": "25–40",
        "swr": "1.3–2.0 (50 Ω)",
        "gain_dbi": "10.0–11.2",
        "fb_db": "16–24",
        "source": "NBS TN-688 / ARRL Antenna Book",
        "note": "Long-boom 5-element HF Yagi-Uda in free space.",
    },
    "yagi_5el_20m_ground": {
        "zin": "25–45",
        "swr": "1.2–2.0 (50 Ω)",
        "gain_dbi": "14–16.5",
        "fb_db": "16–25",
        "source": "NBS TN-688 / ARRL Antenna Book",
        "note": "5-element Yagi at 1λ height over Real Ground (~+4–5 dB ground gain).",
    },
    "yagi_7el_2m": {
        "zin": "25–40",
        "swr": "1.3–2.0 (50 Ω)",
        "gain_dbi": "11.5–13.0",
        "fb_db": "17–24",
        "source": "NBS TN-688 / DL6WU Design",
        "note": "7-element 2 m VHF Yagi-Uda beam in free space.",
    },
    # -- High-gain & complex arrays ------------------------------------------
    "corner_ref_70cm": {
        "zin": "45–75",
        "swr": "1.1–1.6 (50 Ω)",
        "gain_dbi": "10–12.5",
        "fb_db": "20–30",
        "source": "Kraus (1940) / Balanis §10.4",
        "note": "90° wire-grid corner reflector at 432.1 MHz.",
    },
    "yagi_10el_70cm": {
        "zin": "25–45",
        "swr": "1.2–1.9 (50 Ω)",
        "gain_dbi": "13.0–14.5",
        "fb_db": "18–25",
        "source": "NBS TN-688 / DL6WU (2.8λ boom)",
        "note": "10-element long-boom 70 cm Yagi-Uda beam in free space.",
    },
    # -- Wideband & 3D Practical ---------------------------------------------
    "circle_loop_2m": {
        "zin": "95–125 + 0j",
        "swr": "1.9–2.5 (50 Ω)",
        "gain_dbi": "3.0–3.5",
        "fb_db": "0.0 (bidir)",
        "source": "Balanis §5.3 (Large Circular Loop)",
        "note": "Resonant 1λ circumference circular loop (~100–120 Ω, 3.1 dBi).",
    },
    "star_5pt_2m": {
        "zin": "45–80",
        "swr": "1.2–1.8 (50 Ω)",
        "gain_dbi": "2.0–3.0",
        "fb_db": "0.0 (omni)",
        "source": "Open-Center Radial Fan Dipole",
        "note": "6-arm wideband radial fan dipole array at 144.2 MHz.",
    },
    "turnstile_2m": {
        "zin": "35–60",
        "swr": "1.1–1.5 (50 Ω)",
        "gain_dbi": "2.0–2.5",
        "fb_db": "0.0 (bidir)",
        "source": "Kraus Ch. 14 / ARRL Satellite",
        "note": "90°-phased crossed λ/2 dipoles for zenith/nadir circular polarization.",
    },
    "planar_spiral_70cm": {
        "zin": "120–190",
        "swr": "1.0–1.4 (150 Ω)",
        "gain_dbi": "4.0–6.0",
        "fb_db": "0.0 (bidir)",
        "source": "Balanis §11.3 (Archimedean Spiral)",
        "note": "Frequency-independent 2-arm planar spiral; R_in ≈ 120–188 Ω.",
    },
    "conical_spiral_70cm": {
        "zin": "120–190",
        "swr": "1.0–1.4 (150 Ω)",
        "gain_dbi": "5.0–7.5",
        "fb_db": "8–15",
        "source": "Dyson (1965) / Balanis §11.3.2",
        "note": "Unidirectional 2-arm conical log-spiral at 432.1 MHz.",
    },
    "helix_6turn_2450": {
        "zin": "140–280",
        "swr": "1.2–2.0 (140 Ω)",
        "gain_dbi": "8.0–10.0",
        "fb_db": "5–11",
        "source": "Kraus Ch. 7 (Axial-Mode Helix)",
        "note": "6-turn RHCP axial helix in Free Space over 0.96 λ 3-ring wire-grid screen.",
    },
    "parabolic_dish_2450": {
        "zin": "40–80",
        "swr": "1.1–1.7 (50 Ω)",
        "gain_dbi": "13–17",
        "fb_db": "15–25",
        "source": "Balanis §15.4 (2λ Reflector Dish)",
        "note": "2λ wire-grid parabolic dish with focal λ/2 dipole; η ≈ 50–65%.",
    },
    "discone_vhf": {
        "zin": "45–75",
        "swr": "1.1–1.6 (50 Ω)",
        "gain_dbi": "1.8–3.0",
        "fb_db": "0.0 (omni)",
        "source": "Kandoian (1945) / ARRL Antenna Book",
        "note": "Ultra-wideband vertically polarized omnidirectional discone cage.",
    },
    "biconical_uhf": {
        "zin": "45–120",
        "swr": "1.1–2.4 (50 Ω)",
        "gain_dbi": "1.8–2.8",
        "fb_db": "0.0 (omni)",
        "source": "Balanis §9.2 (Biconical Antenna)",
        "note": "Symmetric broadband biconical wire cage at 432.1 MHz.",
    },
    "monocone_2m": {
        "zin": "35–65",
        "swr": "1.1–1.5 (50 Ω)",
        "gain_dbi": "4.5–5.5",
        "fb_db": "0.0 (omni)",
        "source": "Balanis §9.2 (Monocone / PEC)",
        "note": "Broadband inverted cone over infinite PEC ground plane.",
    },
    # -- Theory & Reference Shapes -------------------------------------------
    "ellipse_loop_20m": {
        "zin": "75–120",
        "swr": "1.5–2.4 (50 Ω)",
        "gain_dbi": "2.8–3.4",
        "fb_db": "0.0 (bidir)",
        "source": "Balanis Ch. 5 (Loop Theory)",
        "note": "1.8:1 aspect resonant elliptical wire loop in free space.",
    },
    "dipole_35wl_20m": {
        "zin": "80–150",
        "swr": "1.6–3.0 (50 Ω)",
        "gain_dbi": "4.5–6.0",
        "fb_db": "0.0 (bidir)",
        "source": "Balanis §4.6 (Harmonic Dipoles)",
        "note": "3.5λ center-fed long-wire harmonic dipole; multi-lobed pattern.",
    },
    "circle_2wl_clover_2m": {
        "zin": "120–250",
        "swr": "2.4–5.0 (50 Ω)",
        "gain_dbi": "4.0–6.0",
        "fb_db": "0.0 (sym)",
        "source": "Balanis §5.3 (2λ Circular Loop)",
        "note": "Overmoded 2λ circumference loop forming a 4-petal cloverleaf.",
    },
    "vbeam_25wl_20m": {
        "zin": "70–150",
        "swr": "1.4–3.0 (50 Ω)",
        "gain_dbi": "7.5–10.0",
        "fb_db": "0.0–3.0",
        "source": "ARRL Antenna Book (Long-Wire V)",
        "note": "2.5λ/leg free-space V-Beam producing multi-lobe 3D rosette.",
    },
    "spherical_cage_2m": {
        "zin": "40–100",
        "swr": "1.1–2.0 (50 Ω)",
        "gain_dbi": "1.8–2.5",
        "fb_db": "0.0 (omni)",
        "source": "Wheeler / Chu Limit Cage Model",
        "note": "Split-equatorial 3D spherical dipole cage for broadband Q studies.",
    },
    "spherical_harmonic_70cm": {
        "zin": "30–120",
        "swr": "1.2–2.5 (50 Ω)",
        "gain_dbi": "4.0–7.0",
        "fb_db": "0.0–4.0",
        "source": "Spherical Mode Theory (0.9λ Cage)",
        "note": "Higher-order multi-lobe resonant 0.9λ spherical wire cage.",
    },
    # -- 3D Solid Surfaces & Patch Antennas (RWG) ----------------------------
    "surface_patch_2450": {
        "zin": "40–58",
        "swr": "1.05–1.35 (50 Ω)",
        "gain_dbi": "7.5–9.2",
        "fb_db": "12–20",
        "source": "Balanis §14.2 (Air Microstrip Patch)",
        "note": "Air-dielectric λ/2 inset-fed patch over finite ground plane (3D RWG).",
    },
    "surface_bowtie_2450": {
        "zin": "120–220",
        "swr": "2.4–4.5 (50 Ω)",
        "gain_dbi": "2.0–3.5",
        "fb_db": "0.0 (bidir)",
        "source": "Balanis §9.2 / Broadband Bowtie",
        "note": "Solid planar metallic bowtie plate in free space (3D RWG).",
    },
    "surface_strip_2m": {
        "zin": "60–80",
        "swr": "1.2–1.6 (50 Ω)",
        "gain_dbi": "2.1–2.3",
        "fb_db": "0.0 (bidir)",
        "source": "Balanis §4.6 (Equivalent Radius)",
        "note": "Solid flat strip/blade λ/2 dipole (a_eq ≈ W/4).",
    },
    "surface_corner_70cm": {
        "zin": "45–80",
        "swr": "1.1–1.7 (50 Ω)",
        "gain_dbi": "10–13",
        "fb_db": "18–28",
        "source": "Kraus (1940) / Balanis §10.4",
        "note": "Solid 90° sheet corner reflector + driven blade dipole (3D RWG).",
    },
    "surface_dish_2450": {
        "zin": "40–80",
        "swr": "1.1–1.7 (50 Ω)",
        "gain_dbi": "10–13",
        "fb_db": "16–26",
        "source": "Balanis §15.4 (1.5λ Solid Dish)",
        "note": "Curved solid parabolic reflector dish solved via 3D RWG MoM.",
    },
    # -- Expanded Real-World Applications (Arrays) ---------------------------
    "starlink_ka_array": {
        "zin": "65–95",
        "swr": "1.3–2.0 (50 Ω)",
        "gain_dbi": "12–15",
        "fb_db": "22–32",
        "source": "Mailloux Ch. 1 / Ku-Band LEO AESA",
        "note": "4×4 flat-panel XY planar AESA over screen, steered 25° az / 65° el.",
    },
    "fiveg_mmwave_hybrid": {
        "zin": "75–115",
        "swr": "1.5–2.3 (50 Ω)",
        "gain_dbi": "11–14",
        "fb_db": "14–22",
        "source": "3GPP NR n257 / Molisch Hybrid Arrays",
        "note": "4×2 hybrid analog-azimuth / digital-elevation subarray steered +20°.",
    },
    "wifi6e_sector_4el": {
        "zin": "75–115",
        "swr": "1.5–2.4 (50 Ω)",
        "gain_dbi": "8.5–11.5",
        "fb_db": "5–14",
        "source": "WISP / Balanis §6.3 (Sector Array)",
        "note": "4-bay vertical collinear sector panel (0.65 λ pitch, cosine taper).",
    },
    "radar_77ghz_auto": {
        "zin": "85–125",
        "swr": "1.7–2.5 (50 Ω)",
        "gain_dbi": "12–15",
        "fb_db": "28–40",
        "source": "Hasch et al. IEEE MTT / ADAS 77 GHz",
        "note": "8-element linear array with Taylor taper steered +15° azimuth.",
    },
    "iss_cross_yagi_2m": {
        "zin": "30–50",
        "swr": "1.1–1.8 (50 Ω)",
        "gain_dbi": "7.0–9.0",
        "fb_db": "18–25",
        "source": "ARRL Satellite Handbook (Cross-Yagi)",
        "note": "Orthogonal 2×3-element VHF Yagi fed 0°/+90° for RHCP (AR ~1.4 dB).",
    },
    # -- High-Gain & Complex Arrays (Architecture Taxonomy) ------------------
    "pesa_linear_8el": {
        "zin": "85–120",
        "swr": "1.7–2.4 (50 Ω)",
        "gain_dbi": "12–15",
        "fb_db": "22–32",
        "source": "Balanis §6.4 / Mailloux (PESA)",
        "note": "8-element uniform linear phased array steered to +30° azimuth.",
    },
    "aesa_planar_4x4": {
        "zin": "60–95",
        "swr": "1.3–1.9 (50 Ω)",
        "gain_dbi": "12–15",
        "fb_db": "22–32",
        "source": "Skolnik / Mailloux (Planar AESA)",
        "note": "4×4 2D planar array with cosine taper steered +20° az / +15° el.",
    },
    "dbf_dual_beam_8el": {
        "zin": "85–120",
        "swr": "1.7–2.4 (50 Ω)",
        "gain_dbi": "9.5–12.0",
        "fb_db": "5–12",
        "source": "Steyskal / DBF Multi-Beam Synthesis",
        "note": "8-element complex superposition producing simultaneous ±25° beams.",
    },
    "adaptive_null_6el": {
        "zin": "85–120",
        "swr": "1.7–2.4 (50 Ω)",
        "gain_dbi": "11–14",
        "fb_db": "4–12",
        "source": "Van Trees Ch. 6 (Orthogonal Nulling)",
        "note": "6-element smart array keeping broadside peak with >20 dB null at +35°.",
    },
    "butler_switched_4el": {
        "zin": "85–120",
        "swr": "1.7–2.4 (50 Ω)",
        "gain_dbi": "9.5–12.0",
        "fb_db": "20–28",
        "source": "Butler & Lowe (1961) / Port 2R",
        "note": "4-element switched-beam array with fixed −45° step (+14.5° squint).",
    },
    "conformal_circular_8el": {
        "zin": "60–100",
        "swr": "1.5–2.5 (50 Ω)",
        "gain_dbi": "8.0–10.5",
        "fb_db": "3–8",
        "source": "Josefsson & Persson (Circular Ring)",
        "note": "8-element conformal cylindrical ring (R = 0.65 λ) cophased to 0°.",
    },
    "sparse_thinned_8el": {
        "zin": "65–100",
        "swr": "1.3–2.0 (50 Ω)",
        "gain_dbi": "14–16.5",
        "fb_db": "4–12",
        "source": "Skolnik / Aperiodic Thinned Arrays",
        "note": "8-element sparse array spanning 6.5 λ for narrow main beamwidth.",
    },
    "curtain_broadside_4x2": {
        "zin": "60–95",
        "swr": "1.5–2.4 (50 Ω)",
        "gain_dbi": "11–14",
        "fb_db": "2–10",
        "source": "ITU-R BS.705 / HR 4/2 Curtain",
        "note": "4×2 driven collinear broadside curtain array over reflector wires.",
    },
    "endfire_hansen_6el": {
        "zin": "40–75",
        "swr": "1.3–2.2 (50 Ω)",
        "gain_dbi": "9.5–12.5",
        "fb_db": "6–14",
        "source": "Balanis §6.3.4 (Hansen-Woodyard)",
        "note": "6-element 0.25 λ-spaced end-fire array with −(kd + π/N) phase lag.",
    },
    "tcda_wideband_6el": {
        "zin": "50–100",
        "swr": "1.5–3.8 (50 Ω)",
        "gain_dbi": "9.5–12.5",
        "fb_db": "8–15",
        "source": "Munk (2003) / Tightly Coupled Arrays",
        "note": "6-element collinear dipoles with 0.03 λ tip gap over λ/4 screen.",
    },
    "phased_yagi_2x4": {
        "zin": "40–65",
        "swr": "1.0–1.5 (50 Ω)",
        "gain_dbi": "10.5–13.0",
        "fb_db": "14–22",
        "source": "ARRL Antenna Book (Phased Yagi Stack)",
        "note": "2 parallel 4-element Yagi bays (0.65 λ pitch) phased to +10° az.",
    },
    "reflectarray_5x5": {
        "zin": "45–75",
        "swr": "1.2–1.9 (50 Ω)",
        "gain_dbi": "11–14",
        "fb_db": "7–14",
        "source": "Huang & Encinar (2008) Reflectarray",
        "note": "5×5 reactively phase-loaded cells illuminated by focal dipole feed.",
    },
    # -- Satellite User Terminals & Spacecraft Onboard Antennas --------------
    "leo_ku_hex_aesa_19el": {
        "zin": "42–78",
        "swr": "1.05–1.65 (50 Ω)",
        "gain_dbi": "17.5–19",
        "fb_db": "18–26",
        "source": "Mailloux Phased Array / LEO Flat-Panel Terminal",
        "note": "19-element hexagonal Ku-band RHCP AESA (0.566 λ pitch, 50 Ω inset feed).",
    },
    "stacked_satcom_patch_4x4": {
        "zin": "42–65",
        "swr": "1.1–1.85 (50 Ω, 12–13 GHz)",
        "gain_dbi": "18.5–20",
        "fb_db": "20–28",
        "source": "Garg et al. Microstrip Antenna Design (Stacked Patches)",
        "note": "4×4 dual-layer electromagnetically coupled wideband RHCP satcom subarray.",
    },
    "ka_sotm_array_tapered": {
        "zin": "42–72",
        "swr": "1.15–1.75 (50 Ω, 19.7–20.2 GHz)",
        "gain_dbi": "19.0–21.5",
        "fb_db": "22–34",
        "source": "Balanis §7.6 (Taylor Taper) / ITU-R S.524 / FCC 25.209",
        "note": "6×6 Ka-band SOTM RHCP array with Taylor n̄=4 (−28 dB) taper + AFB-02 limits.",
    },
    "spacecraft_leo_dra_37el": {
        "zin": "42–78",
        "swr": "1.05–1.60 (50 Ω)",
        "gain_dbi": "15.5–18",
        "fb_db": "24–38",
        "source": "ESA / LEO Multi-Beam Direct Radiating Array (DBF)",
        "note": "37-element hexagonal Ka-band payload DRA with ±18° dual DBF spot beams.",
    },
    "spacecraft_sband_isoflux_ttc": {
        "zin": "75–120",
        "swr": "1.5–2.2 (50 Ω)",
        "gain_dbi": "6.5–9.5 (off-nadir)",
        "fb_db": "12–20",
        "source": "ESA/NASA S-Band Spacecraft Isoflux TT&C Handbook",
        "note": "Choke-cup shaped-beam RHCP batwing pattern with shallow nadir dip.",
    },
    "cubesat_3u_uhf_turnstile": {
        "zin": "42–62",
        "swr": "1.1–1.5 (50 Ω)",
        "gain_dbi": "1.0–3.0",
        "fb_db": "0–3 (chassis-tilted)",
        "source": "AMSAT / CubeSat 3U Deployable Tape-Spring Turnstile",
        "note": "Conductive 3U CubeSat chassis + 4 canted 45° RHCP tape-spring monopoles.",
    },
    "spacecraft_sband_qfh_2250": {
        "zin": "38–55",
        "swr": "1.1–1.5 (50 Ω)",
        "gain_dbi": "3.5–5.0",
        "fb_db": "10–16",
        "source": "Kilgus (1969) IEEE TAP / Spacecraft S-Band Telemetry QFH",
        "note": "Wide-beamwidth RHCP quadrifilar helix for LEO nadir Earth coverage.",
    },
    "spacecraft_x_offset_dish_horn": {
        "zin": "160–225",
        "swr": "1.1–1.5 (200 Ω)",
        "gain_dbi": "13.5–15.5",
        "fb_db": "16–24",
        "source": "Rudge & Adatia / Balanis §15 (Offset Parabolic Reflector)",
        "note": "Unblocked offset paraboloid + 3D pyramidal CP horn (XPD > 25 dB on +X).",
    },
    "spacecraft_gnss_choke_ring": {
        "zin": "45–65",
        "swr": "1.05–1.4 (50 Ω)",
        "gain_dbi": "9.0–11.5",
        "fb_db": "16–26",
        "source": "JPL / Tranquilla GNSS Choke-Ring POD Antenna",
        "note": "GPS L1 zenith RHCP patch inside two λ/4 multipath-suppressing choke rings.",
    },
    # -- Driven Arrays & Microstrip/Patch Expansion (+8 Built-In Models) -----
    "phased_verticals_2el_40m": {
        "zin": "30–55",
        "swr": "1.3–2.1 (50 Ω)",
        "gain_dbi": "7.8–8.8",
        "fb_db": "22–35",
        "source": "Devoldere ON4UN Low-Band DXing Ch. 11 / Christman (1985)",
        "note": (
            "2-el λ/4 verticals spaced 0.25 λ over PEC ground "
            "with Christman quadrature phasing."
        ),
    },
    "four_square_20m": {
        "zin": "35–65",
        "swr": "1.3–2.1 (50 Ω)",
        "gain_dbi": "10.2–11.2",
        "fb_db": "20–34",
        "source": "Devoldere ON4UN Low-Band DXing Ch. 11 (Comtek 4-Square)",
        "note": (
            "4-square λ/4 verticals over PEC ground; rear port "
            "exhibits negative active R in AFB-05."
        ),
    },
    "collinear_4el_uhf": {
        "zin": "60–90",
        "swr": "1.3–1.9 (50 Ω)",
        "gain_dbi": "7.5–8.6",
        "fb_db": "0–0.2 (omni)",
        "source": "Balanis §6.3 / ARRL Antenna Book (Collinear Dipole Array)",
        "note": (
            "4 co-phased vertical λ/2 dipoles at 0.75 λ pitch — "
            "omni azimuth, ~16° elevation HPBW."
        ),
    },
    "vivaldi_tsa_4el_uwb": {
        "zin": "70–140",
        "swr": "1.2–2.2 (100 Ω, 3.5–8.5 GHz)",
        "gain_dbi": "9.0–11.5",
        "fb_db": "6–14 (end-fire)",
        "source": "Gibson (1979) / Schaubert IEEE TAP (Vivaldi TSA Array)",
        "note": "4-element exponentially tapered solid Vivaldi slot array (>2.4:1 UWB match).",
    },
    "patch_eshaped_5800": {
        "zin": "42–65",
        "swr": "1.05–2.0 (50 Ω, 5.2–6.4 GHz)",
        "gain_dbi": "9.0–10.5",
        "fb_db": "14–22",
        "source": "Yang, Zhang, Ye & Rahmat-Samii (2001) IEEE TAP (E-Shaped Patch)",
        "note": (
            "Twin-slot dual-mode air-dielectric patch achieving "
            ">20% fractional VSWR < 2 bandwidth."
        ),
    },
    "patch_truncated_cp_915": {
        "zin": "42–70",
        "swr": "1.2–1.9 (50 Ω)",
        "gain_dbi": "8.5–9.8 (RHCP)",
        "fb_db": "14–22",
        "source": "Carver & Mink (1981) / Garg et al. (Truncated-Corner CP Patch)",
        "note": (
            "Single-feed chamfered square patch radiating boresight "
            "RHCP (AR < 1 dB, XPD > 25 dB)."
        ),
    },
    "patch_seq_rot_2x2_5800": {
        "zin": "35–60",
        "swr": "1.1–1.6 (50 Ω)",
        "gain_dbi": "13.0–14.5 (RHCP)",
        "fb_db": "20–30",
        "source": "Hall, Dahele & James (1989) IEE Proc. (Sequential Rotation Array)",
        "note": (
            "2×2 sequentially rotated CP patches (0°/90°/180°/270°) "
            "with broadband AR < 0.2 dB."
        ),
    },
    "radar_series_patch_1x8_77g": {
        "zin": "42–70",
        "swr": "1.1–1.7 (50 Ω)",
        "gain_dbi": "14.0–16.0",
        "fb_db": "18–26",
        "source": "Balanis §14 / Metzler (77 GHz Automotive Series-Fed Patch Comb)",
        "note": (
            "8-el Taylor width-tapered series-fed patch comb "
            "(~11° fan-beam, first SLL < −20 dB)."
        ),
    },
    "airborne_wx_radar_xband": {
        "zin": "42–75",
        "swr": "1.05–1.55 (50 Ω)",
        "gain_dbi": "18.5–21.0",
        "fb_db": "22–38",
        "source": "Mailloux §3.1.4 / Skolnik (X-Band Airborne Weather Radar AESA)",
        "note": (
            "37-el circular hex AESA with 2D circular Taylor −32 dB (n̄=5) "
            "ground-clutter sidelobe suppression."
        ),
    },
    "airborne_fuselage_satcom_ku": {
        "zin": "40–65 (0°); scan-dependent (60°)",
        "swr": "1.15–1.50 (0°); active drift at 60°",
        "gain_dbi": "17.5–20.5",
        "fb_db": "18–32",
        "source": "Mailloux §6 / Brookner (Airborne Ku-Band Fuselage Satcom AESA)",
        "note": (
            "37-el low-profile CP AESA over fuselage skirt scanned to θ₀=60° "
            "(cos^1.3 roll-off, grating-lobe-free)."
        ),
    },
    "uav_conformal_cyl_patch_5800": {
        "zin": "45–70",
        "swr": "1.1–1.5 (50 Ω)",
        "gain_dbi": "12.5–14.5",
        "fb_db": "15–25",
        "source": "Josefsson & Persson (Conformal Array Antenna Theory and Design)",
        "note": (
            "4-el curved patches on R=120 mm UAV cylinder; curvature path-length "
            "phase compensation recovers ~+4.8 dB broadside gain."
        ),
    },
    "radar_monopulse_xband_aesa": {
        "zin": "45–75",
        "swr": "1.05–1.55 (50 Ω)",
        "gain_dbi": "18.5–20.5 (Σ)",
        "fb_db": "24–38",
        "source": "Skolnik Radar Handbook / Mailloux (X-Band Monopulse AESA)",
        "note": (
            "37-el circular Taylor −35 dB (n̄=6) AESA with Σ sum beam and "
            "Δ_az / Δ_el difference nulls > 30 dB at boresight."
        ),
    },
    "vivaldi_eggcrate_dualpol_uwb": {
        "zin": "75–220 (6–18 GHz)",
        "swr": "1.5–3.2 (100 Ω, 3:1 UWB)",
        "gain_dbi": "9.0–17.5 (6–18 GHz)",
        "fb_db": "13–24",
        "source": "Schaubert & Holter / Kindt (Dual-Pol Egg-Crate Vivaldi Array)",
        "note": (
            "3×3 watertight intersecting dual-pol Vivaldi notch lattice "
            "(d=11.5 mm, V/H/±45°/CP) spanning 6–18 GHz."
        ),
    },
    "adaptive_null_steering_array": {
        "zin": "40–65",
        "swr": "1.1–1.6 (50 Ω)",
        "gain_dbi": "15.0–16.8",
        "fb_db": "18–28",
        "source": "Van Trees (Optimum Array Processing) / Mailloux §3.5 (LCMV)",
        "note": (
            "8-el linear 3D patch array with LCMV complex weights maintaining "
            "broadside peak (<0.5 dB loss) and >45 dB spatial null at +28°."
        ),
    },
    "patch_corp_1x4_5800": {
        "zin": "38–65",
        "swr": "1.1–1.7 (50 Ω)",
        "gain_dbi": "14.5–17.0",
        "fb_db": "18–28",
        "source": "Balanis §14 / Pozar §7.2 (Equal-Path Corporate-Fed Patch Array)",
        "note": (
            "Single-port 1×4 microstrip patch array driven by a full-wave 3D "
            "binary H-tree corporate feed network (50 Ω / 70.7 Ω / λ/4 transformers)."
        ),
    },
    "corp_divider_1to2_5800": {
        "zin": "42–60 (S11 < −15 dB)",
        "swr": "1.05–1.5 (50 Ω, 3-port S-params)",
        "gain_dbi": "−3.4 to −3.0 dB (S21/S31 split)",
        "fb_db": "N/A (3-port feed network)",
        "source": "Pozar §7.2 (Lossless Microstrip T-Junction + λ/4 Transformer Divider)",
        "note": (
            "Full-wave 3-port 1-to-2 microstrip corporate power divider "
            "(S11 ≈ −21 dB, S21 ≈ S31 ≈ −3.2 dB, S32 ≈ −6 dB)."
        ),
    },
    "corp_divider_1to4_5800": {
        "zin": "38–65 (S11 < −14 dB)",
        "swr": "1.1–1.6 (50 Ω, 5-port S-params)",
        "gain_dbi": "−6.8 to −6.0 dB (S21..S51 split)",
        "fb_db": "N/A (5-port feed network)",
        "source": "Pozar §7.2 (2-Stage Binary Microstrip Corporate Feed Network)",
        "note": (
            "Full-wave 5-port 1-to-4 binary corporate feed network "
            "(S11 ≈ −17 dB, S21..S51 ≈ −6.3 dB, <3° phase spread)."
        ),
    },
    "rogers5880_patch_2450": {
        "zin": "42–58 ± 10j",
        "swr": "1.05–1.35 (50 Ω)",
        "gain_dbi": "6.6–7.6",
        "fb_db": "∞ (infinite PEC ground)",
        "source": "Balanis §14.2 / Rogers RT/duroid 5880 Datasheet (εr = 2.20, tan δ = 0.0009)",
        "note": (
            "2.45 GHz inset-fed microstrip patch on 1.575 mm Rogers RT/duroid 5880 "
            "solved natively via 2.5D multilayer grounded-substrate MPIE MoM (AFB-15)."
        ),
    },
    "fr4_patch_5800": {
        "zin": "42–60 ± 12j",
        "swr": "1.02–1.35 (50 Ω)",
        "gain_dbi": "1.6–3.5 (dielectric lossy, η ≈ 32–42%)",
        "fb_db": "∞ (infinite PEC ground)",
        "source": "Balanis §14.2 / IPC-4101 FR-4 High-Freq (εr = 4.20, tan δ = 0.025)",
        "note": (
            "5.8 GHz inset-fed patch on 0.80 mm FR-4 High-Freq showing realistic "
            "substrate loss (η_rad ≈ 35%, G ≈ 1.9 dBi) and TM0 surface-wave excitation "
            "via 2.5D MoM (AFB-15)."
        ),
    },
    "alumina_dra_3500": {
        "zin": "42–62 ± 15j",
        "swr": "1.05–1.45 (50 Ω)",
        "gain_dbi": "5.2–6.2 (broadside HEM11δ)",
        "fb_db": "∞ (PEC ground image)",
        "source": "Long, McAllister & Shen, IEEE TAP 1983 / Petosa DRA Handbook (εr = 9.8)",
        "note": (
            "3.5 GHz probe-fed cylindrical Alumina (εr = 9.8) HEM11δ Dielectric "
            "Resonator Antenna solved via coupled PEC-probe + PMCHWT 3D MoM (AFB-15)."
        ),
    },
    "ro3003_mmwave_patch_28ghz": {
        "zin": "44–58 ± 10j",
        "swr": "1.01–1.30 (50 Ω)",
        "gain_dbi": "5.2–6.5 (broadside, η ≈ 65–72%)",
        "fb_db": "∞ (infinite PEC ground)",
        "source": "Rogers RO3003 Datasheet (0.254 mm, εr = 3.00, tan δ = 0.0010, ≤ 77 GHz)",
        "note": (
            "28 GHz 5G FR2 mmWave inset-fed microstrip patch on 10-mil Rogers RO3003 "
            "ceramic-PTFE laminate solved with 2.5D multilayer MPIE (AFB-15)."
        ),
    },
    "ro3010_gps_patch_1575": {
        "zin": "42–58 ± 10j",
        "swr": "1.05–1.35 (50 Ω)",
        "gain_dbi": "3.0–4.2 (miniaturized High-Dk, η ≈ 55–65%)",
        "fb_db": "∞ (infinite PEC ground)",
        "source": "Rogers RO3010 Datasheet (1.27 mm, εr = 10.2, tan δ = 0.0022) / Balanis §14.2",
        "note": (
            "1.57542 GHz GPS L1 ceramic-PTFE patch showing ~3× linear miniaturization "
            "(29.6 mm length) vs free-space patch and realistic High-Dk gain/efficiency."
        ),
    },
    "faf4d_xband_patch_10ghz": {
        "zin": "44–56 ± 10j",
        "swr": "1.01–1.25 (50 Ω)",
        "gain_dbi": "6.0–7.0 (broadside, η ≈ 78–84%)",
        "fb_db": "∞ (infinite PEC ground)",
        "source": "TU 6-05-051-177 / GOST FAF-4D PTFE (0.50 mm, εr = 2.50, tan δ = 0.0010)",
        "note": (
            "10 GHz X-Band inset-fed patch on 0.50 mm GOST FAF-4D low-loss PTFE laminate "
            "solved natively with 2.5D multilayer grounded-slab MPIE (AFB-15)."
        ),
    },
    "multilayer_radome_patch_2450": {
        "zin": "44–56 ± 10j",
        "swr": "1.01–1.25 (50 Ω)",
        "gain_dbi": "4.8–5.8 (embedded under ABS radome, η ≈ 65–72%)",
        "fb_db": "∞ (infinite PEC ground)",
        "source": "Pozar & Schaubert / Rogers RO4003C (1.524 mm) + ABS Radome (1.50 mm)",
        "note": (
            "2.45 GHz 2-layer embedded PCB patch (L1: RO4003C, L2: ABS radome superstrate) "
            "demonstrating exact embedded-elevation 2.5D multilayer MPIE radome loading."
        ),
    },
    "stacked_dual_pcb_patch_5800": {
        "zin": "45–60 ± 12j",
        "swr": "1.05–1.35 (50 Ω; ~3.6% 2:1 BW)",
        "gain_dbi": "7.5–8.4 (broadside dual-PCB, η ≈ 85–90%)",
        "fb_db": "∞ (infinite PEC ground)",
        "source": "Waterhouse Stacked Patch Design / RO4350B + Foam Spacer + RT/duroid 5880",
        "note": (
            "5.8 GHz 3-layer Dual-PCB stacked parasitic patch (bottom driven RO4350B PCB + "
            "2.4 mm foam spacer + inverted RT5880 parasitic radome PCB) solved via exact "
            "multi-elevation 2.5D multilayer MPIE."
        ),
    },
    "satcom_ku_dual_pcb_array_12ghz": {
        "zin": "42–58 ± 12j (active port)",
        "swr": "1.02–1.30 (50 Ω)",
        "gain_dbi": "12.2–13.4 dBic (2×2 RHCP, AR < 0.5 dB, η ≈ 93%)",
        "fb_db": "∞ (infinite PEC ground)",
        "source": "Waterhouse / Ku-Band LEO/GEO Dual-PCB Satcom Subarray (RO4350B + Air + RT5880)",
        "note": (
            "12.25 GHz 3-layer Dual-PCB 2×2 satcom terminal RHCP subarray solved via "
            "exact multi-elevation 2.5D multilayer MPIE with mirrored probe coupling cancellation."
        ),
    },
    "satcom_ka_sotm_pcb_array_20ghz": {
        "zin": "42–65 ± 15j (active port)",
        "swr": "1.05–1.35 (50 Ω)",
        "gain_dbi": "11.8–13.0 dBic (2×2 RHCP, AR < 0.5 dB, η ≈ 95%)",
        "fb_db": "∞ (infinite PEC ground)",
        "source": "Taconic TLY-5 (0.254 mm) + PTFE Radome (0.20 mm) / Ka-Band SOTM Satcom",
        "note": (
            "20 GHz Ka-Band Satcom-on-the-Move 2×2 flat-panel RHCP subarray under a "
            "weatherproof PTFE radome skin solved with 2-layer 2.5D multilayer MPIE."
        ),
    },
    "satcom_lband_iridium_dual_pcb_1620": {
        "zin": "42–58 ± 10j (active port)",
        "swr": "1.01–1.25 (50 Ω)",
        "gain_dbi": "7.0–8.2 dBic (RHCP, AR < 1.5 dB, η ≈ 89%)",
        "fb_db": "∞ (infinite PEC ground)",
        "source": (
            "Rogers RO3006 (2.54 mm) + Air (7.0 mm) + RT/duroid 5880 (1.575 mm) / Iridium L-Band"
        ),
        "note": (
            "1.62 GHz compact L-Band satcom Dual-PCB stacked RHCP terminal element combining "
            "High-Dk RO3006 miniaturization with an upper RT5880 air-cavity parasitic radiator."
        ),
    },
    "fpv_58ghz_dual_pcb_cp_array": {
        "zin": "42–58 ± 10j (active port)",
        "swr": "1.01–1.25 (50 Ω)",
        "gain_dbi": "10.0–11.2 dBic (2×2 Seq-Rot RHCP, AR < 0.3 dB, η ≈ 72%)",
        "fb_db": "∞ (infinite PEC ground)",
        "source": "Hall Sequential-Rotation 2×2 CP Array / Rogers RO4003C + 0.5 mm ABS Radome",
        "note": (
            "5.8 GHz FPV goggles 2×2 sequential-rotation RHCP array sealed under an ABS "
            "protective radome solved with embedded 2-layer 2.5D multilayer MPIE."
        ),
    },
    "fpv_58ghz_cp_radome_patch": {
        "zin": "42–62 ± 14j",
        "swr": "1.05–1.35 (50 Ω)",
        "gain_dbi": "6.3–7.4 dBic (RHCP, AR < 0.5 dB, η ≈ 83%)",
        "fb_db": "∞ (infinite PEC ground)",
        "source": "Balanis §14.7 Truncated-Corner CP Patch / RT/duroid 5880 + 0.75 mm ABS Radome",
        "note": (
            "5.8 GHz compact single-feed FPV goggles RHCP patch under a 0.75 mm ABS radome "
            "simultaneously matched for AR ≈ 0.01 dB and SWR 1.23 via 2-layer 2.5D MPIE."
        ),
    },
    "uav_915mhz_elrs_dual_pcb_cp": {
        "zin": "42–58 ± 10j (active port)",
        "swr": "1.01–1.65 across full 902–928 MHz ISM/ELRS band",
        "gain_dbi": "5.8–6.8 dBic (RHCP, AR < 1.5 dB, η ≈ 67%)",
        "fb_db": "∞ (infinite PEC ground)",
        "source": "Waterhouse Stacked Dual-PCB / FR-4 + 16 mm Air Cavity + FR-4 Radome (915 MHz)",
        "note": (
            "915 MHz UAV telemetry / ExpressLRS ground-station Dual-PCB RHCP patch using an "
            "air standoff cavity to overcome FR-4 loss and cover the entire 902–928 MHz band."
        ),
    },
}


def preset_reference_spec(
    key: str | None = None, *, title: str | None = None
) -> dict[str, Any] | None:
    """Look up textbook/datasheet target values for a built-in preset.

    Matches by canonical preset ``key`` first, falling back to exact
    case-insensitive match against built-in preset ``title`` or
    ``preset_label`` when ``key`` is unavailable.
    """
    from .presets import BUILTIN_PRESETS

    entry: dict[str, Any] | None = None
    if key and key in PRESET_REFERENCE_SPECS:
        for e in BUILTIN_PRESETS:
            if e["key"] == key:
                entry = e
                break
        spec = dict(PRESET_REFERENCE_SPECS[key])
        spec["key"] = key
        spec["title"] = str(entry["title"]) if entry is not None else key
        return spec

    if title:
        needle = str(title).strip().lower()
        for e in BUILTIN_PRESETS:
            k = e["key"]
            if k not in PRESET_REFERENCE_SPECS:
                continue
            if (
                str(e.get("title", "")).strip().lower() == needle
                or str(e.get("preset_label", "")).strip().lower() == needle
            ):
                spec = dict(PRESET_REFERENCE_SPECS[k])
                spec["key"] = k
                spec["title"] = str(e["title"])
                return spec
    return None


__all__ = ["PRESET_REFERENCE_SPECS", "preset_reference_spec"]
