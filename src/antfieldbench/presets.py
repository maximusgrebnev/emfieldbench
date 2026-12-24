"""M9s preset library (headless core — no Qt; CLI and GUI share it).

Built-in presets are BUILDER CALLS, not stored geometry: every design
regenerates through the same guarded builders the CLI uses, anchored
to the solver-measured resonance constants in model/builders.py (so
a preset is provably what its specs line says — physics, not a dead
JSON blob). User presets store FULL validated documents (from_dict
guards decide on save AND load). Chrome parity note: preset
labels/summaries are CONTENT (like the action log and deck names),
English in every language by the M9c decision.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

from .model import builders
from .model.document import AntennaDocument

PRESET_GROUPS: tuple[str, ...] = (
    "Dipoles & fans",
    "Real-World Applications (Sat / FPV / IoT / Air)",
    "3D Solid Surfaces & Patch Antennas",
    "Loops (validated envelope)",
    "Verticals & ground-plane",
    "Tilted / low-profile",
    "Directional beams",
    "Arrays",
    "Wideband & 3D Practical",
    "High-gain & complex arrays",
    "Theory & Reference Shapes",
    "Custom User Presets",
)

USER_GROUP = "Custom User Presets"


def _halfwave(f_mhz: float) -> float:
    """Resonant full half-wave length at the solver-measured anchor
    (builders.RESONANT_HALF_WAVE = 0.4745 λ is already the full dipole length)."""
    return builders.RESONANT_HALF_WAVE * builders.C_M_PER_S / (f_mhz * 1e6)


def _cli_for(tpl: str, freq: float, kw: dict[str, Any]) -> str:
    """REAL, re-runnable command line (gated: the CLI replays every
    built-in preset's printed command and must hit the same model
    hash). Flags mirror cli.py's build parser exactly; floats print
    via repr so the replay is EXACT, not a rounded approximation."""
    parts = [f"antfieldbench build {tpl} OUT --freq {freq!r}"]
    if "radius_mm" in kw:
        parts.append(f"--radius-mm {kw['radius_mm']!r}")
    if "zref_ohm" in kw:
        parts.append(f"--zref {kw['zref_ohm']!r}")
    if "seg" in kw:
        parts.append(f"--seg {kw['seg']}")
    if "length_m" in kw:
        parts.append(f"--length {kw['length_m']!r}")
    if "perimeter_lambda" in kw:
        parts.append(f"--perimeter-lambda {kw['perimeter_lambda']!r}")
    for a in kw.get("arms", []):
        parts.append(f'--arm={a["angle_deg"]!r}:{a["length"]!r}')
    if "n_radials" in kw:
        r_flag = "--n-radials" if tpl == "spiral" else "--radials"
        parts.append(f"{r_flag} {kw['n_radials']}")
    if "radial_length_m" in kw:
        parts.append(f"--radial-length {kw['radial_length_m']!r}")
    if "feed_height_m" in kw:
        parts.append(f"--feed-height {kw['feed_height_m']!r}")
    if "radial_tilt_deg" in kw:
        parts.append(f"--tilt {kw['radial_tilt_deg']!r}")
    if "height_m" in kw:
        parts.append(f"--height {kw['height_m']!r}")
    if "ground_mode" in kw:
        g_flag = "--rhombic-ground" if tpl == "rhombic" else "--ground-mode"
        parts.append(f"{g_flag} {kw['ground_mode']}")
    if "top_m" in kw:
        parts.append(f"--top {kw['top_m']!r}")
    if "leg_length_m" in kw:
        parts.append(f"--leg-length {kw['leg_length_m']!r}")
    if "spacing_lambda" in kw:
        parts.append(f"--spacing-lambda {kw['spacing_lambda']!r}")
    if "n_ref_wires" in kw:
        parts.append(f"--ref-wires {kw['n_ref_wires']}")
    if "n_wires_per_wing" in kw:
        parts.append(f"--ref-wires {kw['n_wires_per_wing']}")
    if "wing_angle_deg" in kw:
        parts.append(f"--wing-angle {kw['wing_angle_deg']!r}")
    if "radius_lambda" in kw:
        parts.append(f"--radius-lambda {kw['radius_lambda']!r}")
    if "rx_lambda" in kw:
        parts.append(f"--rx-lambda {kw['rx_lambda']!r}")
    if "ry_lambda" in kw:
        parts.append(f"--ry-lambda {kw['ry_lambda']!r}")
    if "sides" in kw:
        parts.append(f"--sides {kw['sides']}")
    if "plane" in kw:
        parts.append(f"--plane {kw['plane']}")
    if "points" in kw:
        parts.append(f"--points {kw['points']}")
    if kw.get("phased"):
        parts.append("--phased")
    if "r_inner_lambda" in kw:
        parts.append(f"--r-inner-lambda {kw['r_inner_lambda']!r}")
    if "r_outer_lambda" in kw:
        parts.append(f"--r-outer-lambda {kw['r_outer_lambda']!r}")
    if "turns" in kw:
        parts.append(f"--turns {kw['turns']!r}")
    if "height_lambda" in kw:
        parts.append(f"--height-lambda {kw['height_lambda']!r}")
    if "segs_per_turn" in kw:
        parts.append(f"--segs-per-turn {kw['segs_per_turn']}")
    if "arm_mode" in kw:
        parts.append(f"--arm-mode {kw['arm_mode']}")
    if "diameter_lambda" in kw:
        parts.append(f"--diameter-lambda {kw['diameter_lambda']!r}")
    if "focal_ratio" in kw:
        parts.append(f"--focal-ratio {kw['focal_ratio']!r}")
    if "n_ribs" in kw:
        parts.append(f"--ribs {kw['n_ribs']}")
    if "n_rings" in kw:
        parts.append(f"--rings {kw['n_rings']}")
    if "kind" in kw:
        k_flag = "--surface-kind" if tpl == "surface" else "--kind"
        parts.append(f"{k_flag} {kw['kind']}")
    if "params" in kw and tpl == "surface":
        for pk, pv in sorted(kw["params"].items()):
            parts.append(f"--surface-param {pk}={pv!r}")
    if "wire_conductivity_s_per_m" in kw and tpl == "surface":
        parts.append(f"--conductivity {kw['wire_conductivity_s_per_m']!r}")
    if "n_meridians" in kw:
        parts.append(f"--meridians {kw['n_meridians']}")
    if "leg_lambda" in kw:
        parts.append(f"--leg-lambda {kw['leg_lambda']!r}")
    if "apex_angle_deg" in kw:
        parts.append(f"--apex-angle {kw['apex_angle_deg']!r}")
    if "tilt_deg" in kw:
        parts.append(f"--tilt-deg {kw['tilt_deg']!r}")
    if "load_ohm" in kw:
        parts.append(f"--load-ohm {kw['load_ohm']!r}")
    if "n_bays" in kw:
        parts.append(f"--bays {kw['n_bays']}")
    if "stub_lambda" in kw:
        parts.append(f"--stub-lambda {kw['stub_lambda']!r}")
    if "stub_spacing_lambda" in kw:
        parts.append(f"--stub-spacing-lambda {kw['stub_spacing_lambda']!r}")
    if "tap_height_lambda" in kw:
        parts.append(f"--tap-height-lambda {kw['tap_height_lambda']!r}")
    if "stub_height_lambda" in kw:
        parts.append(f"--stub-height-lambda {kw['stub_height_lambda']!r}")
    if "radiator_height_lambda" in kw:
        parts.append(f"--radiator-height-lambda {kw['radiator_height_lambda']!r}")
    if "length_lambda" in kw:
        parts.append(f"--length-lambda {kw['length_lambda']!r}")
    if "feed_fraction" in kw:
        parts.append(f"--feed-fraction {kw['feed_fraction']!r}")
    if "n_elements" in kw:
        parts.append(f"--n-elements {kw['n_elements']}")
    if "tau" in kw:
        parts.append(f"--tau {kw['tau']!r}")
    if "sigma" in kw:
        parts.append(f"--sigma {kw['sigma']!r}")
    if "boom_spacing_lambda" in kw:
        parts.append(f"--boom-spacing-lambda {kw['boom_spacing_lambda']!r}")
    if "lead_lambda" in kw:
        parts.append(f"--lead-lambda {kw['lead_lambda']!r}")
    if "diameter_height_ratio" in kw:
        parts.append(f"--dh-ratio {kw['diameter_height_ratio']!r}")
    if "loop_length_lambda" in kw:
        parts.append(f"--loop-length-lambda {kw['loop_length_lambda']!r}")
    if "segs_per_helix" in kw:
        parts.append(f"--segs-per-helix {kw['segs_per_helix']}")
    if "wind_sense" in kw:
        parts.append(f"--wind-sense {kw['wind_sense']}")
    if "n_lobes" in kw:
        parts.append(f"--lobes {kw['n_lobes']}")
    if "lobe_perimeter_lambda" in kw:
        parts.append(f"--lobe-perimeter-lambda {kw['lobe_perimeter_lambda']!r}")
    if "alpha_deg" in kw:
        parts.append(f"--alpha-deg {kw['alpha_deg']!r}")
    if "gap_lambda" in kw:
        parts.append(f"--gap-lambda {kw['gap_lambda']!r}")
    if "segs_arc" in kw:
        parts.append(f"--segs-arc {kw['segs_arc']}")
    for e in kw.get("elements", []):
        if "seg" in e:
            parts.append(f'--element={e["x"]!r}:{e["length"]!r}:{e["seg"]}')
        else:
            parts.append(f'--element={e["x"]!r}:{e["length"]!r}')
    if "source_index" in kw:
        parts.append(f"--source-index {kw['source_index']}")
    if "architecture" in kw:
        parts.append(f"--architecture {kw['architecture']}")
    if "nx" in kw:
        parts.append(f"--nx {kw['nx']}")
    if "ny" in kw:
        parts.append(f"--ny {kw['ny']}")
    if "dx_lambda" in kw:
        parts.append(f"--dx-lambda {kw['dx_lambda']!r}")
    if "dy_lambda" in kw:
        parts.append(f"--dy-lambda {kw['dy_lambda']!r}")
    if "steer_az_deg" in kw:
        parts.append(f"--steer-az {kw['steer_az_deg']!r}")
    if "steer_el_deg" in kw:
        parts.append(f"--steer-el {kw['steer_el_deg']!r}")
    if "null_az_deg" in kw and kw["null_az_deg"] is not None:
        parts.append(f"--null-az {kw['null_az_deg']!r}")
    if "taper" in kw:
        parts.append(f"--taper {kw['taper']}")
    if kw.get("reflector") is False:
        parts.append("--no-reflector")
    if "element_length_lambda" in kw and kw["element_length_lambda"] is not None:
        parts.append(f"--element-length-lambda {kw['element_length_lambda']!r}")
    if "focal_lambda" in kw:
        parts.append(f"--focal-lambda {kw['focal_lambda']!r}")
    return " ".join(parts)


def _builtin(key: str, group: str, label: str, title: str, badge: str,
             summary: str, design: dict[str, Any], *,
             default_pol: str = "total") -> dict[str, Any]:
    tpl, freq = design["template"], design["freq_hz"]
    kw = design.get("kwargs", {})
    base = f"{tpl} @ {freq / 1e6:g} MHz"
    return {
        "key": key, "group": group, "preset_label": label, "title":
        title, "badge": badge, "summary": summary,
        "specs": (f"{base}, {json.dumps(kw, sort_keys=True)}" if kw
                  else f"{base} (template defaults)"),
        "cli": _cli_for(tpl, freq, kw),
        "design": design, "is_user": False,
        "default_pol": default_pol,
    }


_LAM20 = builders.C_M_PER_S / 14.05e6
_LAM20_DX = builders.C_M_PER_S / 14.15e6
_LAM2M = builders.C_M_PER_S / 144.2e6
_LAM70 = builders.C_M_PER_S / 432.1e6
_LAM868 = builders.C_M_PER_S / 868.1e6
_LAM1090 = builders.C_M_PER_S / 1090.0e6

BUILTIN_PRESETS: list[dict[str, Any]] = [
    _builtin(
        "dipole_20m", "Dipoles & fans", "20 m dipole · 14.05 MHz",
        "Half-wave dipole, 20 m band",
        "Resonant by construction",
        "Builder defaults sit at the solver-MEASURED resonance "
        "(0.4745 free-space wavelengths), not a textbook 0.5.",
        {"template": "dipole", "freq_hz": 14.05e6}),
    # -- Real-World Applications (Sat / FPV / IoT / Air) -----------------
    _builtin(
        "qfh_noaa_137", "Real-World Applications (Sat / FPV / IoT / Air)",
        "NOAA / Meteor APT QFH (RHCP) · 137.5 MHz",
        "137.5 MHz Weather-Satellite Quadrifilar Helix (RHCP)",
        "Sat · RHCP · AR 0.6 dB",
        "Iconic NOAA-15/18/19 & Meteor-M2 137.5 MHz weather satellite QFH: "
        "two orthogonal 0.5-turn bifilar helical loops (D/H = 0.52) fed in "
        "0° / -90° quadrature yielding a broad hemispherical RHCP cardioid "
        "(+4.1 dBi, AR ~0.6 dB, SWR ~1.09) from horizon to overhead pass.",
        {"template": "qfh", "freq_hz": 137.5e6,
         "kwargs": {"turns": 0.5, "diameter_height_ratio": 0.52,
                    "loop_length_lambda": 1.065, "segs_per_helix": 8,
                    "wind_sense": "rhcp", "radius_mm": 2.0, "seg": 5}},
        default_pol="rhcp"),
    _builtin(
        "cloverleaf_5800", "Real-World Applications (Sat / FPV / IoT / Air)",
        "5.8 GHz FPV Cloverleaf (3-Lobe RHCP)",
        "5.8 GHz FPV Video Transmitter 3-Lobe Cloverleaf (RHCP)",
        "FPV VTX · RHCP omni",
        "Classic 3-petal circularly polarized 5.8 GHz FPV drone VTX antenna: "
        "three tilted wire petals radiating around a central coax feed hub "
        "(~50 Ω, SWR ~1.1, +1.5 dBi horizon-omni RHCP rejecting multipath).",
        {"template": "cloverleaf", "freq_hz": 5800.0e6,
         "kwargs": {"n_lobes": 3, "lobe_perimeter_lambda": 0.765,
                    "tilt_deg": 17.0, "alpha_deg": 115.0,
                    "gap_lambda": 0.042, "segs_arc": 6,
                    "radius_mm": 0.25, "seg": 3}},
        default_pol="rhcp"),
    _builtin(
        "spw_5800", "Real-World Applications (Sat / FPV / IoT / Air)",
        "5.8 GHz FPV Skew-Planar Wheel (4-Lobe RHCP)",
        "5.8 GHz FPV Receiver 4-Lobe Skew-Planar Wheel (RHCP)",
        "FPV VRX · RHCP · AR 2.3 dB",
        "4-petal Skew-Planar Wheel (SPW) receiver partner for 5.8 GHz FPV "
        "links: tighter axial ratio (~2.3 dB RHCP) and smoother omnidirectional "
        "azimuth coverage across drone roll & bank maneuvers (~50 Ω match).",
        {"template": "cloverleaf", "freq_hz": 5800.0e6,
         "kwargs": {"n_lobes": 4, "lobe_perimeter_lambda": 0.700,
                    "tilt_deg": 18.0, "alpha_deg": 115.0,
                    "gap_lambda": 0.042, "segs_arc": 6,
                    "radius_mm": 0.25, "seg": 3}},
        default_pol="rhcp"),
    _builtin(
        "gps_l1_helix", "Real-World Applications (Sat / FPV / IoT / Air)",
        "1575.4 MHz GPS L1 Axial Helix (RHCP)",
        "GPS L1 (1575.42 MHz) 6-Turn Axial-Mode Helix (RHCP)",
        "GNSS · RHCP · +9.2 dBi",
        "6-turn Kraus axial-mode helical beam tuned to GPS L1 (1575.42 MHz) "
        "in Free Space over an explicit 0.96 λ 3-ring wire-grid reflector "
        "screen: +9.2 dBi zenith RHCP beam with 0.66 dB axial ratio (140 Ω nominal).",
        {"template": "spiral", "freq_hz": 1575.42e6,
         "kwargs": {"arm_mode": "helix", "turns": 6.0,
                    "r_inner_lambda": 0.165, "r_outer_lambda": 0.165,
                    "height_lambda": 1.44, "segs_per_turn": 8,
                    "n_radials": 8, "radius_mm": 0.5, "seg": 2,
                    "zref_ohm": 140.0}},
        default_pol="rhcp"),
    _builtin(
        "adsb_1090", "Real-World Applications (Sat / FPV / IoT / Air)",
        "1090 MHz ADS-B Spider GP (8-Radial, Real Ground)",
        "1090 MHz ADS-B Aircraft Radar 8-Radial Spider Ground-Plane (Real Ground)",
        "Aviation · 1090 MHz · V",
        "Famous DIY FlightAware / Flightradar24 1090 MHz Mode-S ADS-B Spider "
        "antenna: quarter-wave vertical radiator over 8 radials drooped 45° "
        "for crisp ~50 Ω match (SWR ~1.37) and omnidirectional horizon coverage.",
        {"template": "gp", "freq_hz": 1090.0e6,
         "kwargs": {"n_radials": 8,
                    "height_m": round(0.215 * _LAM1090, 5),
                    "radial_length_m": round(0.25 * _LAM1090, 5),
                    "feed_height_m": 0.4, "radial_tilt_deg": 45.0,
                    "radius_mm": 0.35, "seg": 7}}),
    _builtin(
        "lora_868", "Real-World Applications (Sat / FPV / IoT / Air)",
        "868 MHz LoRa / Meshtastic GP (Real Ground)",
        "868.1 MHz EU LoRaWAN / Meshtastic Quarter-Wave Ground-Plane (Real Ground)",
        "IoT · 868 MHz · SWR 1.24",
        "Practical EU 868 MHz LoRa / Meshtastic base vertical: tuned quarter-"
        "wave whip with 4 radials drooped 45° transforming the feed right to "
        "~58 Ω (SWR 1.24, +3.8 dBi low-angle vertical coverage).",
        {"template": "gp", "freq_hz": 868.1e6,
         "kwargs": {"n_radials": 4,
                    "height_m": round(0.215 * _LAM868, 5),
                    "radial_length_m": round(0.25 * _LAM868, 5),
                    "feed_height_m": 0.5, "radial_tilt_deg": 45.0,
                    "radius_mm": 0.4, "seg": 7}}),
    _builtin(
        "lpda_uhf", "Real-World Applications (Sat / FPV / IoT / Air)",
        "UHF Log-Periodic Array (LPDA 6-el) · 450 MHz",
        "6-Element Wideband UHF Log-Periodic Dipole Array (Carrel Twin-Boom)",
        "Wideband · +7.0 dBi · SWR 1.25",
        "Authentic Carrel twin-boom alternating-polarity Log-Periodic Dipole "
        "Array (τ = 0.87, σ = 0.145, 6 elements) used for wideband TV, "
        "EMC testing & spectrum DF — +7.0 dBi directional beam, SWR 1.25.",
        {"template": "lpda", "freq_hz": 450.0e6,
         "kwargs": {"n_elements": 6, "tau": 0.87, "sigma": 0.145,
                    "boom_spacing_lambda": 0.02, "lead_lambda": 0.053,
                    "radius_mm": 0.7, "seg": 7}}),
    # -- Additional practical Dipoles & Verticals ------------------------
    _builtin(
        "folded_dipole_2m", "Dipoles & fans",
        "FM / 2 m Folded Dipole (300 Ω) · 145 MHz",
        "Balanced 2-wire Half-Wave Folded Dipole (300 Ω), 2 m band",
        "300 Ω · SWR 1.10 · wideband",
        "Classic 2-wire half-wave Folded Dipole stepping feed impedance 4× to "
        "~300 Ω (SWR 1.10 on 300 Ω twin-lead) — staple of FM broadcast, "
        "commercial VHF repeaters, and wide-bandwidth Yagi driven elements.",
        {"template": "folded_dipole", "freq_hz": 145.0e6,
         "kwargs": {"length_lambda": 0.46, "spacing_lambda": 0.018,
                    "radius_mm": 2.0, "seg": 15, "zref_ohm": 300.0}}),
    _builtin(
        "ocfd_40_20_10m", "Dipoles & fans",
        "HF 40/20/10 m OCFD Windom (Real Ground) · 7.1 MHz",
        "Off-Center-Fed Dipole (22/78% Windom, 200 Ω 4:1 balun, Real Ground), 40/20/10 m",
        "Multi-band HF · 200 Ω",
        "Classic amateur HF Off-Center-Fed Dipole (Windom) mounted 10 m above "
        "real ground, fed at 22% of total span for a ~200 Ω (4:1 balun) match "
        "across fundamental 40 m plus 20 m and 10 m harmonic bands.",
        {"template": "ocfd", "freq_hz": 7.1e6,
         "kwargs": {"length_lambda": 0.483, "feed_fraction": 0.22,
                    "height_m": 10.0, "ground_mode": "real",
                    "radius_mm": 1.0, "seg": 25, "zref_ohm": 200.0}}),
    _builtin(
        "jpole_2m", "Verticals & ground-plane",
        "2 m J-Pole End-Fed Vertical · 145 MHz",
        "2 m VHF Copper-Pipe J-Pole End-Fed Half-Wave Vertical",
        "VHF FM · SWR 1.28 · +3.5 dBi",
        "Classic amateur 2 m J-Pole: end-fed half-wave vertical radiator "
        "impedance-matched by a shorted quarter-wave parallel stub tapped "
        "directly for 50 Ω coax (SWR 1.28, +3.5 dBi omni vertical).",
        {"template": "jpole", "freq_hz": 145.0e6,
         "kwargs": {"kind": "jpole", "stub_spacing_lambda": 0.035,
                    "tap_height_lambda": 0.025, "stub_height_lambda": 0.25,
                    "radiator_height_lambda": 0.74,
                    "radius_mm": 2.0, "seg": 7}}),
    _builtin(
        "slim_jim_2m", "Verticals & ground-plane",
        "2 m Slim Jim Folded Vertical · 145 MHz",
        "2 m VHF Folded-Element Slim Jim Vertical · 145 MHz",
        "VHF FM · Folded J · +3.2 dBi",
        "Fred Judd (G2BCX) Slim Jim folded J-Pole variant: upper half-wave "
        "radiator folded back across a top bar above a narrow feed-gap notch "
        "for crisp ~50 Ω match and low-angle horizon radiation.",
        {"template": "jpole", "freq_hz": 145.0e6,
         "kwargs": {"kind": "slim_jim", "stub_spacing_lambda": 0.03,
                    "tap_height_lambda": 0.048, "stub_height_lambda": 0.25,
                    "radiator_height_lambda": 0.755,
                    "radius_mm": 2.0, "seg": 7}}),
    _builtin(
        "dipole_40m", "Dipoles & fans", "40 m dipole (Real Ground) · 7.05 MHz",
        "Half-wave dipole, 40 m band (Real Ground)", "12 m height · NVIS/HF",
        "Resonant 40 m half-wave dipole elevated 12 m (~0.28 λ) above real "
        "Fresnel ground (εr=13, σ=5 mS/m) showing high-angle NVIS / regional lobes.",
        {"template": "dipole", "freq_hz": 7.05e6,
         "kwargs": {"height_m": 12.0, "ground_mode": "real"}}),
    _builtin(
        "dipole_10m", "Dipoles & fans", "10 m dipole (Real Ground) · 28.5 MHz",
        "Half-wave dipole, 10 m band (Real Ground)", "10 m height · DX",
        "Resonant 10 m half-wave dipole elevated 10 m (~0.95 λ) above real "
        "Fresnel ground (εr=13, σ=5 mS/m) showing clean low-angle DX lobes.",
        {"template": "dipole", "freq_hz": 28.5e6,
         "kwargs": {"height_m": 10.0, "ground_mode": "real"}}),
    _builtin(
        "fan_80_20m", "Dipoles & fans", "Fan dipole · 80 m + 20 m (Real Ground)",
        "Two-arm horizontal fan (3.7 + 14.05 MHz, Real Ground)",
        "12 m height · all arms real wires",
        "A fan is NOT a trap: every arm is a real wire elevated 12 m above "
        "real Fresnel ground and every arm couples — the sweep proves it.",
        {"template": "fan", "freq_hz": 3.7e6,
         "kwargs": {"height_m": 12.0, "ground_mode": "real", "arms": [
             {"angle_deg": 0.0, "length": round(_halfwave(3.7), 3)},
             {"angle_deg": 25.0, "length": round(_halfwave(14.05), 3)}]}}),
    _builtin(
        "fan_40_20_10m", "Dipoles & fans", "Tri-band Fan · 40 / 20 / 10 m (Real Ground)",
        "Three-arm coupled HF fan (7.05 + 14.05 + 28.1 MHz, Real Ground)",
        "10 m height · 7 coupled wires",
        "Three real dipole arms sharing a matched center feed bridge 10 m "
        "above real Fresnel ground covering 40 m, 20 m, and 10 m.",
        {"template": "fan", "freq_hz": 14.05e6,
         "kwargs": {"height_m": 10.0, "ground_mode": "real", "arms": [
             {"angle_deg": 0.0, "length": round(_halfwave(7.05), 3)},
             {"angle_deg": 18.0, "length": round(_halfwave(14.05), 3)},
             {"angle_deg": -18.0, "length": round(_halfwave(28.1), 3)}]}}),
    _builtin(
        "loop_20m", "Loops (validated envelope)",
        "Small loop · 0.1 λ perimeter",
        "Square small loop, 20 m band", "Validated envelope ≤ 0.3 λ",
        "Small-loop (magnetic dipole) class from bench-003; the "
        "builder REFUSES perimeters above 0.3 λ — no pretend "
        "full-size loops.",
        {"template": "loop", "freq_hz": 14.05e6,
         "kwargs": {"perimeter_lambda": 0.1}}),
    _builtin(
        "triangle_20m", "Loops (validated envelope)",
        "Delta loop · 0.1 λ perimeter",
        "Triangular small loop, 20 m band", "Validated envelope",
        "Same validated small-loop class, triangular geometry.",
        {"template": "triangle", "freq_hz": 14.05e6,
         "kwargs": {"perimeter_lambda": 0.1}}),
    _builtin(
        "vquad_20m", "Loops (validated envelope)",
        "Vertical loop · 0.1 λ perimeter",
        "Square loop in the vertical plane, 20 m band",
        "Validated envelope",
        "Small-loop class in the vertical plane (low takeoff "
        "pattern per the sweep, not claimed here).",
        {"template": "vquad", "freq_hz": 14.05e6,
         "kwargs": {"perimeter_lambda": 0.1}}),
    _builtin(
        "vertical_20m", "Verticals & ground-plane",
        "Quarter vertical · 14.05 MHz",
        "Monopole over perfect ground", "Template default height",
        "Perfect-ground monopole; radials are a modeling choice — "
        "see the GP preset for elevated radials.",
        {"template": "vertical", "freq_hz": 14.05e6}),
    _builtin(
        "gp_40m", "Verticals & ground-plane",
        "GP 40 m · 4 elevated radials (Real Ground)",
        "Ground-plane vertical, 40 m band (Real Ground)",
        "Elevated radials only",
        "Radials are ELEVATED: on-ground radial geometry is refused "
        "at build time (formulation-degenerate — documented M9j).",
        {"template": "gp", "freq_hz": 7.05e6,
         "kwargs": {"n_radials": 4}}),
    _builtin(
        "invv_20m", "Tilted / low-profile",
        "Inverted-V (Real Ground) · 14.05 MHz",
        "Inverted-V dipole, 20 m band (Real Ground)", "10 m apex · Real Ground",
        "Inverted-V apex at 10 m over real Fresnel ground (leg ends at 6.42 m / "
        "0.30 λ clearance); sweep shows the classic inverted-V impedance droop.",
        {"template": "inverted_v", "freq_hz": 14.05e6,
         "kwargs": {"height_m": 10.0, "ground_mode": "real"}}),
    _builtin(
        "invl_40m", "Tilted / low-profile",
        "Inverted-L · 40 m (7 + 13 m)",
        "Inverted-L, 40 m band", "≈ 0.47 λ total",
        "7 m riser + 13 m top ≈ 0.47 wavelengths: a starting "
        "model — re-tune with the editors, verify with sweeps.",
        {"template": "inverted_l", "freq_hz": 7.05e6,
         "kwargs": {"height_m": 7.0, "top_m": 13.0}}),
    _builtin(
        "yagi_3el_20m", "Arrays", "3-element Yagi · 14.05 MHz",
        "Textbook-spacing 3-element beam", "Model, not optimized",
        "Textbook lengths (reflector +5%, director −5%) at 0.15 λ "
        "/ 0.125 λ spacing: a STARTING model. The M9i array gate "
        "style proves every element matters — gain claims come "
        "from YOUR sweep, not this card.",
        {"template": "yagi", "freq_hz": 14.05e6,
         "kwargs": {
             "source_index": 1,
             "elements": [
                 {"x": -0.15 * _LAM20,
                  "length": 1.05 * builders.RESONANT_HALF_WAVE * _LAM20},
                 {"x": 0.0,
                  "length": builders.RESONANT_HALF_WAVE * _LAM20},
                 {"x": 0.125 * _LAM20,
                  "length": 0.95 * builders.RESONANT_HALF_WAVE * _LAM20}]}},
        ),
    _builtin(
        "moxon_20m", "Directional beams", "Moxon Rectangle · 14.1 MHz",
        "2-element folded Moxon beam, 20 m band",
        "Compact ~50 Ω DX beam",
        "Folded driven + parasitic reflector rectangle (~0.36 λ × 0.13 λ) "
        "yielding compact footprint, ~50 Ω feed, and deep F/B null.",
        {"template": "moxon", "freq_hz": 14.1e6}),
    _builtin(
        "quad_2el_10m", "Directional beams", "2-el Cubical Quad (Real Ground) · 28.5 MHz",
        "2-element full-wave Cubical Quad, 10 m band (Real Ground)",
        "1 λ boom · 3D loop beam",
        "Two vertical full-wave square wire loops (driven + reflector) "
        "at 0.16 λ spacing elevated 10.5 m (~1 λ boom) over real Fresnel ground.",
        {"template": "quad", "freq_hz": 28.5e6,
         "kwargs": {"spacing_lambda": 0.16, "height_m": 10.5,
                    "ground_mode": "real"}}),
    _builtin(
        "biquad_2450", "Directional beams", "2.45 GHz BiQuad + Reflector",
        "Double-Quad panel over 7-wire reflector (2.45 GHz)",
        "16 wires · ISM panel",
        "Classic 2.45 GHz Wi-Fi / ISM figure-8 biquad over a 7-wire "
        "reflector plane — ~9.5 dBi forward gain, SWR ~1.16, F/B ~17 dB.",
        {"template": "biquad", "freq_hz": 2450.0e6,
         "kwargs": {"n_ref_wires": 7, "radius_mm": 0.4, "seg": 7}}),
    # -- Wideband & 3D Practical -----------------------------------------
    _builtin(
        "circle_loop_2m", "Wideband & 3D Practical",
        "Circular Loop (1λ) · 144.2 MHz",
        "Resonant full-wave 16-gon circular wire loop, 2 m band",
        "16 wires · ~4.2 dBi",
        "Full-wave circular wire loop in the YZ plane tuned to its measured "
        "thin-wire resonance (radius 0.169 λ, Zin ~158 Ω, broadside ±X lobes).",
        {"template": "circle", "freq_hz": 144.2e6,
         "kwargs": {"radius_lambda": 0.169, "sides": 16, "plane": "YZ",
                    "radius_mm": 1.0, "seg": 3}}),
    _builtin(
        "star_5pt_2m", "Wideband & 3D Practical",
        "Radial Multi-Dipole Star (6-Arm) · 144.2 MHz",
        "Open-center radial 3-pair (6-arm) wideband fan-dipole star, 2 m band",
        "7 wires · wideband star",
        "Realistic center-fed multi-dipole star: 6 straight resonant radial "
        "legs fanning symmetrically from an open central feed bridge (broadband "
        "low-Q match, single 50 Ω coax feed).",
        {"template": "star", "freq_hz": 144.2e6,
         "kwargs": {"points": 3, "r_outer_lambda": 0.188,
                    "r_inner_lambda": 0.018, "plane": "XY",
                    "radius_mm": 1.0, "seg": 9}}),
    _builtin(
        "turnstile_2m", "Wideband & 3D Practical",
        "Crossed-Dipole Turnstile (RHCP) · 144.2 MHz",
        "90°-phased crossed half-wave Turnstile (RHCP), 2 m band",
        "RHCP · AR < 0.5 dB",
        "Classic 2-dipole orthogonal Turnstile driven in 0° / -90° phase "
        "quadrature across an insulated center hub — pure RHCP (+2.17 dBic, "
        "AR ~0.4 dB, >30 dB XPD) on boresight + omnidirectional horizon.",
        {"template": "star", "freq_hz": 144.2e6,
         "kwargs": {"points": 2, "r_outer_lambda": 0.226,
                    "r_inner_lambda": 0.008, "plane": "XY",
                    "phased": True, "radius_mm": 1.0, "seg": 15}},
        default_pol="rhcp"),
    _builtin(
        "planar_spiral_70cm", "Wideband & 3D Practical",
        "Planar Archimedean Spiral · 432 MHz",
        "2-arm planar Archimedean wire spiral, 70 cm band",
        "33 wires · broadside CP",
        "Balanced 2-arm planar Archimedean spiral (2 turns, outer radius "
        "0.28 λ) producing smooth bidirectional broadside ±Z CP lobes.",
        {"template": "spiral", "freq_hz": 432.1e6,
         "kwargs": {"arm_mode": "two_arm", "turns": 2.0,
                    "r_inner_lambda": 0.035, "r_outer_lambda": 0.28,
                    "height_lambda": 0.0, "segs_per_turn": 8,
                    "radius_mm": 0.4, "seg": 2, "zref_ohm": 150.0}},
        default_pol="rhcp"),
    _builtin(
        "conical_spiral_70cm", "Wideband & 3D Practical",
        "3D Conical Spiral · 432 MHz",
        "2-arm 3D rising conical wire spiral, 70 cm band",
        "41 wires · 3D cone CP",
        "Balanced 2-arm 3D conical spiral (2.5 turns, height 0.45 λ): cone "
        "elevation breaks front/back symmetry into a directional +6.5 dBi CP beam.",
        {"template": "spiral", "freq_hz": 432.1e6,
         "kwargs": {"arm_mode": "two_arm", "turns": 2.5,
                    "r_inner_lambda": 0.035, "r_outer_lambda": 0.28,
                    "height_lambda": 0.45, "segs_per_turn": 8,
                    "radius_mm": 0.4, "seg": 2, "zref_ohm": 150.0}},
        default_pol="lhcp"),
    _builtin(
        "helix_6turn_2450", "Wideband & 3D Practical",
        "6-Turn Axial Helix (RHCP) · 2.45 GHz",
        "Kraus 6-turn 3D axial-mode helical beam (2.45 GHz)",
        "RHCP · AR 0.65 dB · +8.7 dBi",
        "Classic Kraus axial-mode 3D helix (C ≈ 1.04 λ, pitch 0.24 λ, 6 turns) "
        "in Free Space over an explicit 0.96 λ 3-ring wire-grid reflector "
        "yielding a directional RHCP axial beam (AR ~0.65 dB).",
        {"template": "spiral", "freq_hz": 2450.0e6,
         "kwargs": {"arm_mode": "helix", "turns": 6.0,
                    "r_inner_lambda": 0.165, "r_outer_lambda": 0.165,
                    "height_lambda": 1.44, "segs_per_turn": 8,
                    "n_radials": 8, "radius_mm": 0.25, "seg": 2,
                    "zref_ohm": 140.0}},
        default_pol="rhcp"),
    _builtin(
        "parabolic_dish_2450", "Wideband & 3D Practical",
        "Parabolic Wire Dish · 2.45 GHz",
        "2λ 3D parabolic wire-grid dish reflector + focus dipole (2.45 GHz)",
        "81 wires · ~10 dBi",
        "True 3D paraboloid wire-grid dish (10 radial ribs × 4 rings, f/D=0.40) "
        "fed by a half-wave dipole at the focus — ~10 dBi pencil beam + diffraction rings.",
        {"template": "parabolic", "freq_hz": 2450.0e6,
         "kwargs": {"diameter_lambda": 2.0, "focal_ratio": 0.40,
                    "n_ribs": 10, "n_rings": 4, "radius_mm": 0.4, "seg": 2}}),
    _builtin(
        "discone_vhf", "Wideband & 3D Practical",
        "3D Discone Cage · 144.2 MHz",
        "Wideband 3D wire-cage Discone antenna, 2 m band",
        "33 wires · wideband omni",
        "8-rib top wire disc over an 8-rib inverted wire cone with closed "
        "rim rings — classic wideband omnidirectional horizon coverage.",
        {"template": "conical", "freq_hz": 144.2e6,
         "kwargs": {"kind": "discone", "n_ribs": 8, "height_lambda": 0.22,
                    "radius_lambda": 0.18, "radius_mm": 1.0, "seg": 5}}),
    _builtin(
        "biconical_uhf", "Wideband & 3D Practical",
        "3D Biconical Cage · 432 MHz",
        "Symmetric hourglass 3D biconical wire cage, 70 cm band",
        "33 wires · EMC bicone",
        "Symmetric upper & lower 8-rib wire cones excited across a center "
        "feed bridge — classic broadband measurement & EMC biconical radiator.",
        {"template": "conical", "freq_hz": 432.1e6,
         "kwargs": {"kind": "biconical", "n_ribs": 8, "height_lambda": 0.18,
                    "radius_lambda": 0.14, "radius_mm": 0.6, "seg": 5}}),
    _builtin(
        "monocone_2m", "Wideband & 3D Practical",
        "3D Conus / Monocone · 144.2 MHz",
        "Inverted 3D wire cone (conus) over perfect ground, 2 m band",
        "17 wires · ~5 dBi omni",
        "8-rib inverted wire conus over perfect ground: broadband monopole "
        "variant with SWR ~2.7 and ~4.9 dBi low-angle omnidirectional gain.",
        {"template": "conical", "freq_hz": 144.2e6,
         "kwargs": {"kind": "cone", "n_ribs": 8, "height_lambda": 0.20,
                    "radius_lambda": 0.16, "radius_mm": 1.0, "seg": 5}}),
    # -- Real Long-Wire & Stacked Vertical Antennas ----------------------
    _builtin(
        "vbeam_ground_20m", "Directional beams",
        "2λ V-Beam @ 0.75λ (Real Ground) · 14.15 MHz",
        "2 λ V-Beam elevated 0.75 λ over Real Ground (3D crown)",
        "+12.5 dBi · 3D crown",
        "Long-wire V-Beam over real soil: azimuth multi-lobes combine with "
        "ground-reflection elevation nulls to sculpt a high-gain HF DX beam.",
        {"template": "vbeam", "freq_hz": 14.15e6,
         "kwargs": {"leg_lambda": 2.0, "apex_angle_deg": 60.0,
                    "height_lambda": 0.75, "ground_mode": "real",
                    "radius_mm": 1.0, "seg": 61}}),
    _builtin(
        "rhombic_20m", "Directional beams",
        "Terminated Rhombic (Real Ground) · 14.15 MHz",
        "2 λ/leg terminated traveling-wave Rhombic beam (600 Ω, Real Ground)",
        "+11.8 dBi · F/B 15 dB",
        "4-wire diamond over real ground terminated in a real 600 Ω lumped "
        "resistor at the far apex — SWR ~1.6, high forward gain + traveling wave.",
        {"template": "rhombic", "freq_hz": 14.15e6,
         "kwargs": {"leg_lambda": 2.0, "tilt_deg": 65.0,
                    "height_lambda": 0.5, "ground_mode": "real",
                    "load_ohm": 600.0, "radius_mm": 1.0, "seg": 25,
                    "zref_ohm": 600.0}}),
    _builtin(
        "collinear_5bay_2m", "Verticals & ground-plane",
        "5-Bay Franklin Collinear · 144.2 MHz",
        "5-bay stacked vertical Franklin collinear with hairpin stubs",
        "Stacked vertical omni",
        "Five stacked half-wave vertical radiators joined by quarter-wave "
        "hairpin phasing stubs — pancake main disk + low-angle vertical gain.",
        {"template": "collinear", "freq_hz": 144.2e6,
         "kwargs": {"n_bays": 5, "stub_lambda": 0.24,
                    "radius_mm": 1.0, "seg": 11}}),
    # -- Theory & Reference Shapes ---------------------------------
    _builtin(
        "ellipse_loop_20m", "Theory & Reference Shapes",
        "Elliptical Loop · 14.05 MHz",
        "Resonant elliptical wire loop (1.8:1 aspect), 20 m band",
        "Study · elliptic loop",
        "Classroom eccentricity study: elongated elliptic full-wave loop "
        "(rx=0.208 λ, ry=0.115 λ) showing how aspect ratio reshapes Zin and beamwidth.",
        {"template": "ellipse", "freq_hz": 14.05e6,
         "kwargs": {"rx_lambda": 0.208, "ry_lambda": 0.115, "sides": 16,
                    "plane": "YZ", "radius_mm": 1.0, "seg": 3}}),
    _builtin(
        "dipole_35wl_20m", "Theory & Reference Shapes",
        "3.5λ Harmonic Long-Wire · 14.05 MHz",
        "3.5-wavelength center-fed harmonic long-wire dipole",
        "Study · 7-lobe harmonic",
        "Textbook standing-wave harmonic study (Balanis Ch. 4): 3.5 λ wire "
        "exciting the 7th harmonic with seven concentric conical 3D lobes.",
        {"template": "dipole", "freq_hz": 14.05e6,
         "kwargs": {"length_m": round(3.5 * _LAM20, 3), "seg": 105}}),
    _builtin(
        "circle_2wl_clover_2m", "Theory & Reference Shapes",
        "2λ Circular Cloverleaf · 144.2 MHz",
        "2-wavelength horizontal circular loop (4-petal cloverleaf)",
        "Study · 4-petal loop",
        "Textbook standing-wave loop mode study: double-wavelength circular "
        "loop (radius 0.34 λ) carving a four-lobed 3D cloverleaf pattern.",
        {"template": "circle", "freq_hz": 144.2e6,
         "kwargs": {"radius_lambda": 0.34, "sides": 20, "plane": "XY",
                    "radius_mm": 1.0, "seg": 3}}),
    _builtin(
        "vbeam_25wl_20m", "Theory & Reference Shapes",
        "2.5λ V-Beam Rosette · 14.15 MHz",
        "2.5 λ per leg horizontal V-Beam (multi-petal 3D rosette)",
        "Study · multi-lobe rosette",
        "Free-space standing-wave interference study: two 2.5 λ legs at 55° "
        "apex forming a +9.1 dBi main beam flanked by intricate 3D side petals.",
        {"template": "vbeam", "freq_hz": 14.15e6,
         "kwargs": {"leg_lambda": 2.5, "apex_angle_deg": 55.0,
                    "height_lambda": 0.0, "ground_mode": "free",
                    "radius_mm": 1.0, "seg": 75}}),
    _builtin(
        "spherical_cage_2m", "Theory & Reference Shapes",
        "3D Spherical Wire Cage · 144.2 MHz",
        "Split-equatorial 3D spherical dipole wire cage, 2 m band",
        "Study · Chu sphere",
        "Academic Chu-Harrington small-antenna Q-limit model: upper and lower "
        "6-meridian hemisphere wire domes driven across an equatorial feed.",
        {"template": "spherical", "freq_hz": 144.2e6,
         "kwargs": {"radius_lambda": 0.24, "n_meridians": 6, "n_rings": 2,
                    "radius_mm": 1.0, "seg": 2}}),
    _builtin(
        "spherical_harmonic_70cm", "Theory & Reference Shapes",
        "Harmonic 3D Sphere Cage · 432 MHz",
        "0.9 λ diameter spherical wire cage (multi-lobe harmonic)",
        "Study · 183 segs",
        "Electrically large spherical wire cage (radius 0.45 λ) demonstrating "
        "higher-order spherical-harmonic Y_lm modes in 3D.",
        {"template": "spherical", "freq_hz": 432.1e6,
         "kwargs": {"radius_lambda": 0.45, "n_meridians": 6, "n_rings": 2,
                    "radius_mm": 0.6, "seg": 3}}),
    _builtin(
        "yagi_5el_20m", "Arrays", "5-element DX Yagi · 14.15 MHz",
        "5-element long-boom Yagi-Uda, 20 m band",
        "5 elements · high gain",
        "Reflector + driven + 3 directors spanning 0.95 λ boom: sharp "
        "forward main lobe with clear side and rear lobes.",
        {"template": "yagi", "freq_hz": 14.15e6,
         "kwargs": {
             "source_index": 1, "seg": 19,
             "elements": [
                 {"x": -0.18 * _LAM20_DX, "length": 0.495 * _LAM20_DX},
                 {"x": 0.0, "length": 0.472 * _LAM20_DX},
                 {"x": 0.14 * _LAM20_DX, "length": 0.448 * _LAM20_DX},
                 {"x": 0.38 * _LAM20_DX, "length": 0.438 * _LAM20_DX},
                 {"x": 0.72 * _LAM20_DX, "length": 0.428 * _LAM20_DX},
             ]}}),
    _builtin(
        "yagi_5el_20m_ground", "Arrays",
        "5-el Yagi @ 1λ (Real Ground) · 14.15 MHz",
        "5-element Yagi elevated 1 λ over Real Ground",
        "5 elements · Real Ground",
        "Elevated 1 λ above real soil (εr = 13, σ = 5 mS/m): ground "
        "reflection interference carves dramatic stacked 3D elevation "
        "petals with low-angle DX takeoff.",
        {"template": "yagi", "freq_hz": 14.15e6,
         "kwargs": {
             "source_index": 1, "seg": 19,
             "height_m": round(_LAM20_DX, 3), "ground_mode": "real",
             "elements": [
                 {"x": -0.18 * _LAM20_DX, "length": 0.495 * _LAM20_DX},
                 {"x": 0.0, "length": 0.472 * _LAM20_DX},
                 {"x": 0.14 * _LAM20_DX, "length": 0.448 * _LAM20_DX},
                 {"x": 0.38 * _LAM20_DX, "length": 0.438 * _LAM20_DX},
                 {"x": 0.72 * _LAM20_DX, "length": 0.428 * _LAM20_DX},
             ]}}),
    _builtin(
        "yagi_7el_2m", "Arrays", "7-element VHF Yagi · 144.2 MHz",
        "7-element 2 m VHF Yagi-Uda beam",
        "7 elements · narrow beam",
        "1.65 λ boom 7-element VHF Yagi producing a narrow main pencil "
        "beam surrounded by distinct 3D sidelobe rings.",
        {"template": "yagi", "freq_hz": 144.2e6,
         "kwargs": {
             "source_index": 1, "radius_mm": 2.0, "seg": 15,
             "elements": [
                 {"x": -0.18 * _LAM2M, "length": 0.495 * _LAM2M},
                 {"x": 0.0, "length": 0.470 * _LAM2M},
                 {"x": 0.13 * _LAM2M, "length": 0.446 * _LAM2M},
                 {"x": 0.34 * _LAM2M, "length": 0.436 * _LAM2M},
                 {"x": 0.62 * _LAM2M, "length": 0.428 * _LAM2M},
                 {"x": 0.96 * _LAM2M, "length": 0.420 * _LAM2M},
                 {"x": 1.35 * _LAM2M, "length": 0.412 * _LAM2M},
             ]}}),
    _builtin(
        "corner_ref_70cm", "High-gain & complex arrays",
        "90° Corner Reflector · 432 MHz",
        "14-wire 90° Corner Reflector, 70 cm band",
        "14 wires · 210 segs",
        "Driven dipole inside a 90° 13-wire reflector V-grid (210 segs): "
        "volumetric 3D structure with high gain and clean front/back.",
        {"template": "corner_reflector", "freq_hz": 432.1e6,
         "kwargs": {"wing_angle_deg": 90.0, "n_wires_per_wing": 6,
                    "radius_mm": 1.0, "seg": 15}}),
    _builtin(
        "yagi_10el_70cm", "High-gain & complex arrays",
        "10-el UHF Long-Boom Yagi · 432.1 MHz",
        "10-element long-boom UHF Yagi-Uda (2.8 λ)",
        "10 elements · 210 segs",
        "10 elements across a 2.8 λ boom (210 segs): classic narrow "
        "pencil beam + multi-ring 3D sidelobe bouquet.",
        {"template": "yagi", "freq_hz": 432.1e6,
         "kwargs": {
             "source_index": 1, "radius_mm": 1.0, "seg": 21,
             "elements": [
                 {"x": -0.18 * _LAM70, "length": 0.495 * _LAM70},
                 {"x": 0.0, "length": 0.468 * _LAM70},
                 {"x": 0.12 * _LAM70, "length": 0.445 * _LAM70},
                 {"x": 0.30 * _LAM70, "length": 0.435 * _LAM70},
                 {"x": 0.56 * _LAM70, "length": 0.426 * _LAM70},
                 {"x": 0.88 * _LAM70, "length": 0.418 * _LAM70},
                 {"x": 1.24 * _LAM70, "length": 0.412 * _LAM70},
                 {"x": 1.64 * _LAM70, "length": 0.406 * _LAM70},
                 {"x": 2.08 * _LAM70, "length": 0.400 * _LAM70},
                 {"x": 2.55 * _LAM70, "length": 0.394 * _LAM70},
             ]}}),
    # ------------------------------------------------------------------
    # 3D Solid Surfaces & Patch Antennas (native RWG triangle-mesh MoM)
    # ------------------------------------------------------------------
    _builtin("surface_patch_2450", "3D Solid Surfaces & Patch Antennas",
             "Wi-Fi 2.45 GHz Patch over Ground",
             "2.45 GHz Microstrip Patch over Finite 3D Ground Plane",
             "RWG 3D",
             "True 3D solid air-dielectric microstrip patch with vertical "
             "coaxial probe feed over a finite metallic ground plate. "
             "Solved directly on a watertight triangle mesh via Full-Wave "
             "3D Surface RWG MoM (~9.1 dBi broadside, ~15 dB F/B).",
             {"template": "surface", "freq_hz": 2450.0e6,
              "kwargs": {"kind": "patch_ground"}}),
    _builtin("surface_bowtie_2450", "3D Solid Surfaces & Patch Antennas",
             "2.45 GHz Wideband Bowtie Plate",
             "2.45 GHz Solid Planar Bowtie Plate Antenna",
             "RWG 3D",
             "Wideband flared metallic bowtie sheet antenna (60° flare) "
             "meshed as a continuous 3D surface for RWG MoM — smooth "
             "impedance across wide bandwidths compared to thin wires.",
             {"template": "surface", "freq_hz": 2450.0e6,
              "kwargs": {"kind": "bowtie"}}),
    _builtin("surface_strip_2m", "3D Solid Surfaces & Patch Antennas",
             "2 m Solid Strip / Blade Dipole",
             "144 MHz Solid Flat Metal Strip / Blade Dipole",
             "RWG 3D",
             "Flat metallic blade / strip half-wave dipole modeled as a "
             "true finite-width 3D sheet (73.5 Ω resonant match, 2.14 dBi).",
             {"template": "surface", "freq_hz": 144.0e6,
              "kwargs": {"kind": "strip_dipole"}}),
    _builtin("surface_corner_70cm", "3D Solid Surfaces & Patch Antennas",
             "70 cm Solid 90° Corner Reflector",
             "435 MHz Solid 90° Corner Reflector Sheet + Driven Strip",
             "RWG 3D",
             "Continuous 3D metallic 90° corner reflector walls with a "
             "driven vertical blade feed — eliminates wire-grid leakage "
             "for ~8.7 dBi forward gain and > 10 dB F/B.",
             {"template": "surface", "freq_hz": 435.0e6,
              "kwargs": {"kind": "corner_reflector"}}),
    _builtin("surface_dish_2450", "3D Solid Surfaces & Patch Antennas",
             "2.45 GHz Solid Parabolic Dish",
             "2.45 GHz Curved Solid Parabolic Reflector Dish (1.5 λ)",
             "RWG 3D",
             "Curved 3D solid parabolic metallic dish (D = 1.5 λ, f/D = 0.30) "
             "illuminated by a focal dipole strip — directional +9.9 dBi "
             "boresight beam with > 20 dB front-to-back ratio.",
             {"template": "surface", "freq_hz": 2450.0e6,
              "kwargs": {"kind": "parabolic_dish"}}),
    # -- Real-World Applications (expanded: Satcom / 5G / WISP / ADAS / ISS) -
    _builtin(
        "starlink_ka_array", "Real-World Applications (Sat / FPV / IoT / Air)",
        "12 GHz LEO Satcom 4×4 Planar AESA",
        "12 GHz Ku-Band LEO Satcom 4×4 Planar AESA (Steered 65° El)",
        "Satcom · AESA · 4×4",
        "Flat-panel Ku-band user terminal AESA model (4×4 horizontal dipoles "
        "over a wire-grid ground screen) electronically steered off-zenith "
        "toward a LEO satellite pass with cosine amplitude taper.",
        {"template": "phased_array", "freq_hz": 12.0e9,
         "kwargs": {"architecture": "planar", "plane": "XY",
                    "nx": 4, "ny": 4, "dx_lambda": 0.5, "dy_lambda": 0.5,
                    "steer_az_deg": 25.0, "steer_el_deg": 65.0,
                    "taper": "cosine", "radius_mm": 0.10, "seg": 5}}),
    _builtin(
        "fiveg_mmwave_hybrid", "Real-World Applications (Sat / FPV / IoT / Air)",
        "28 GHz 5G mmWave Hybrid Subarray (4×2)",
        "28 GHz 5G NR mmWave Hybrid Phased Subarray (4×2, Steered +20°)",
        "5G mmWave · Hybrid",
        "Standard 5G NR n257/n261 hybrid beamforming subarray: analog phase "
        "steering across 4 columns (+20° azimuth) paired with digital elevation "
        "cosine weighting across 2 rows over a reflector screen.",
        {"template": "phased_array", "freq_hz": 28.0e9,
         "kwargs": {"architecture": "hybrid", "nx": 4, "ny": 2,
                    "dx_lambda": 0.5, "dy_lambda": 0.5,
                    "steer_az_deg": 20.0, "radius_mm": 0.04, "seg": 5}}),
    _builtin(
        "wifi6e_sector_4el", "Real-World Applications (Sat / FPV / IoT / Air)",
        "5.8 GHz WISP / Wi-Fi 4-El Sector Array",
        "5.8 GHz WISP / Wi-Fi 4-Element Vertical Sector Panel Array",
        "WISP · Sector · 4-El",
        "Tower-mounted 4-bay collinear vertical dipole sector panel (0.65 λ "
        "vertical spacing, cosine taper, rear wire-grid reflector) delivering "
        "broad azimuth coverage with narrow vertical beamwidth.",
        {"template": "phased_array", "freq_hz": 5800.0e6,
         "kwargs": {"architecture": "planar", "nx": 1, "ny": 4,
                    "dx_lambda": 0.5, "dy_lambda": 0.65,
                    "taper": "cosine", "radius_mm": 0.25, "seg": 5}}),
    _builtin(
        "radar_77ghz_auto", "Real-World Applications (Sat / FPV / IoT / Air)",
        "77 GHz Automotive ADAS Radar (8-El Taylor)",
        "77 GHz Automotive ADAS 8-Element Linear Phased Array (Taylor Taper)",
        "ADAS · 77 GHz · 8-El",
        "Front-bumper 77 GHz automotive radar transmit/receive array: 8 dipoles "
        "with Taylor low-sidelobe amplitude weighting steered to +15° azimuth "
        "for crisp multi-lane target separation over a ground screen.",
        {"template": "phased_array", "freq_hz": 77.0e9,
         "kwargs": {"architecture": "linear", "nx": 8, "ny": 1,
                    "dx_lambda": 0.5, "steer_az_deg": 15.0,
                    "taper": "taylor", "radius_mm": 0.015, "seg": 5}}),
    _builtin(
        "iss_cross_yagi_2m", "Real-World Applications (Sat / FPV / IoT / Air)",
        "145.8 MHz ISS / Satcom Crossed-Yagi (RHCP)",
        "145.8 MHz ISS / LEO Satcom Quadrature Crossed-Yagi (RHCP)",
        "Satcom · RHCP · 2×3-El",
        "Dual-orthogonal 3-element VHF satellite Yagi-Uda boom fed in 0°/−90° "
        "quadrature for circular polarization (RHCP) to eliminate Faraday "
        "rotation and spacecraft tumbling fades.",
        {"template": "phased_array", "freq_hz": 145.8e6,
         "kwargs": {"architecture": "cross_yagi", "nx": 3, "ny": 2,
                    "radius_mm": 2.0, "seg": 9}},
        default_pol="rhcp"),
    # -- High-gain & complex arrays (MD architectures) -----------------------
    _builtin(
        "pesa_linear_8el", "High-gain & complex arrays",
        "PESA 1D Linear Phased Array · 8-El (+30°)",
        "PESA 1D Linear Phased Array (8-El Uniform, Steered +30° Az) · 2.45 GHz",
        "PESA · 1D · +30°",
        "Passive Electronically Scanned Array (PESA) baseline: 8 uniformly "
        "weighted dipoles fed from one central transceiver through phase "
        "shifters steering the main beam to +30° azimuth.",
        {"template": "phased_array", "freq_hz": 2450.0e6,
         "kwargs": {"architecture": "linear", "nx": 8, "ny": 1,
                    "dx_lambda": 0.5, "steer_az_deg": 30.0,
                    "taper": "uniform", "radius_mm": 0.35, "seg": 5}}),
    _builtin(
        "aesa_planar_4x4", "High-gain & complex arrays",
        "AESA 2D Planar Array · 4×4 (Cosine)",
        "AESA 2D Planar Phased Array (4×4 Cosine Taper, +20°/+15°) · 2.45 GHz",
        "AESA · 2D · 4×4",
        "Active Electronically Scanned Array (AESA) 4×4 planar aperture with "
        "per-element T/R amplitude/phase control: 2D steered beam (+20° az, "
        "+15° el) with cosine taper for reduced sidelobes over a screen.",
        {"template": "phased_array", "freq_hz": 2450.0e6,
         "kwargs": {"architecture": "planar", "plane": "YZ",
                    "nx": 4, "ny": 4, "dx_lambda": 0.5, "dy_lambda": 0.5,
                    "steer_az_deg": 20.0, "steer_el_deg": 15.0,
                    "taper": "cosine", "radius_mm": 0.35, "seg": 5}}),
    _builtin(
        "dbf_dual_beam_8el", "High-gain & complex arrays",
        "DBF Digital Beamforming · Dual-Beam ±25°",
        "DBF Digital Beamforming Array (8-El Simultaneous ±25° Beams) · 2.45 GHz",
        "DBF · Dual-Beam",
        "Digital Beamforming (DBF) multi-beam demonstration: per-element ADC/DAC "
        "complex baseband superposition synthesizes two simultaneous main "
        "beams pointing at +25° and −25° azimuth from one physical aperture.",
        {"template": "phased_array", "freq_hz": 2450.0e6,
         "kwargs": {"architecture": "dbf_dual", "nx": 8, "ny": 1,
                    "dx_lambda": 0.5, "steer_az_deg": 25.0,
                    "radius_mm": 0.35, "seg": 5}}),
    _builtin(
        "adaptive_null_6el", "High-gain & complex arrays",
        "Smart / Adaptive Nulling · 6-El (Null +35°)",
        "Smart / Adaptive Array (6-El Orthogonal Null @ +35° Az) · 2.45 GHz",
        "Adaptive · Null",
        "Closed-form LMS/MVDR-style orthogonal null-projection beamformer: "
        "maintains main beam at broadside (0°) while carving a deep spatial "
        "interference null directly at +35° azimuth.",
        {"template": "phased_array", "freq_hz": 2450.0e6,
         "kwargs": {"architecture": "adaptive_null", "nx": 6, "ny": 1,
                    "dx_lambda": 0.5, "steer_az_deg": 0.0,
                    "null_az_deg": 35.0, "radius_mm": 0.35, "seg": 5}}),
    _builtin(
        "butler_switched_4el", "High-gain & complex arrays",
        "Switched-Beam Butler Matrix · 4-El (+14.5°)",
        "Switched-Beam Butler Matrix Array (4-El Port 2R, −45° Step) · 2.45 GHz",
        "Butler · Switched",
        "4×4 Butler Matrix switched-beam network driven on Port 2R (−45° fixed "
        "inter-element progressive phase), producing a discrete squinted beam "
        "near +14.5° azimuth with zero active phase shifters.",
        {"template": "phased_array", "freq_hz": 2450.0e6,
         "kwargs": {"architecture": "butler", "nx": 4, "ny": 1,
                    "dx_lambda": 0.5, "steer_az_deg": 14.5,
                    "radius_mm": 0.35, "seg": 5}}),
    _builtin(
        "conformal_circular_8el", "High-gain & complex arrays",
        "Conformal 3D Circular Ring · 8-El (360°)",
        "Conformal 3D Circular Ring Array (8-El Full-Azimuth Scan) · 1.0 GHz",
        "Conformal · 360°",
        "Cylindrical/conformal 8-element dipole ring (radius 0.65 λ) cophased "
        "toward +X (0° azimuth) for full 360° electronic horizon scanning "
        "around aircraft fuselages, masts, or radar domes.",
        {"template": "phased_array", "freq_hz": 1000.0e6,
         "kwargs": {"architecture": "conformal_ring", "nx": 8, "ny": 1,
                    "dx_lambda": 0.65, "steer_az_deg": 0.0,
                    "reflector": False, "radius_mm": 0.8, "seg": 5}}),
    _builtin(
        "sparse_thinned_8el", "High-gain & complex arrays",
        "Sparse / Thinned Aperiodic · 8-El (6.5 λ)",
        "Sparse / Thinned Aperiodic Linear Array (8-El over 6.5 λ) · 2.45 GHz",
        "Sparse · Narrow HPBW",
        "Aperiodic thinned 8-element array spanning a wide 6.5 λ aperture: "
        "achieves razor-sharp angular resolution with half the T/R modules of "
        "a filled λ/2 array, illustrating the classic resolution/sidelobe trade.",
        {"template": "phased_array", "freq_hz": 2450.0e6,
         "kwargs": {"architecture": "sparse", "nx": 8, "ny": 1,
                    "dx_lambda": 0.5, "steer_az_deg": 0.0,
                    "radius_mm": 0.35, "seg": 5}}),
    _builtin(
        "curtain_broadside_4x2", "High-gain & complex arrays",
        "Broadside Curtain Array · HR 4/2 (14.15 MHz)",
        "Driven Fixed-Phase Curtain Array (HR 4/2 Broadside) · 14.15 MHz",
        "Curtain · HR 4/2",
        "Classic international shortwave broadcast HRS/HR 4/2 curtain array: "
        "4 collinear horizontal dipole bays × 2 stacked tiers cophased in front "
        "of a passive horizontal wire-grid reflector screen.",
        {"template": "phased_array", "freq_hz": 14.15e6,
         "kwargs": {"architecture": "curtain", "nx": 4, "ny": 2,
                    "dx_lambda": 0.55, "dy_lambda": 0.5,
                    "taper": "uniform", "radius_mm": 2.0, "seg": 5}}),
    _builtin(
        "endfire_hansen_6el", "High-gain & complex arrays",
        "End-Fire Hansen-Woodyard · 6-El (432.1 MHz)",
        "Driven Fixed-Phase End-Fire Array (6-El Hansen-Woodyard) · 432.1 MHz",
        "End-Fire · HW-6",
        "6 closely spaced vertical dipoles (0.25 λ along X) with Hansen-Woodyard "
        "extra progressive phase lag −(kd + π/N) delivering enhanced end-fire "
        "directivity and suppressed backlobe along +X.",
        {"template": "phased_array", "freq_hz": 432.1e6,
         "kwargs": {"architecture": "endfire", "nx": 6, "ny": 1,
                    "dx_lambda": 0.25, "reflector": False,
                    "radius_mm": 1.0, "seg": 5}}),
    _builtin(
        "tcda_wideband_6el", "High-gain & complex arrays",
        "Tightly Coupled Dipole Array (TCDA) · 6-El",
        "Tightly Coupled Dipole Array (TCDA 6-El Capacitive Gap) · 1.0 GHz",
        "TCDA · Wideband",
        "Ben Munk's Tightly Coupled Dipole Array concept: 6 collinear dipoles "
        "with tiny 0.03 λ inter-tip gaps over a λ/4 reflector screen so strong "
        "capacitive mutual coupling counters ground-plane inductance.",
        {"template": "phased_array", "freq_hz": 1000.0e6,
         "kwargs": {"architecture": "tcda", "nx": 6, "ny": 1,
                    "dx_lambda": 0.45, "element_length_lambda": 0.42,
                    "radius_mm": 0.8, "seg": 5}}),
    _builtin(
        "phased_yagi_2x4", "High-gain & complex arrays",
        "Hybrid Phased Stacked Yagi · 2×4 (144.2 MHz)",
        "Hybrid Driven-Parasitic Phased Stacked Yagi (2×4-El, +10°) · 144.2 MHz",
        "Phased Yagi · 2×4",
        "Two parallel 4-element vertical Yagi-Uda bays (0.65 λ spacing) whose "
        "driven elements are phased together to combine parasitic end-fire "
        "gain with electronic azimuth beam steering.",
        {"template": "phased_array", "freq_hz": 144.2e6,
         "kwargs": {"architecture": "phased_yagi", "nx": 4, "ny": 2,
                    "dy_lambda": 0.65, "steer_az_deg": 10.0,
                    "reflector": False, "radius_mm": 2.0, "seg": 5}}),
    _builtin(
        "reflectarray_5x5", "High-gain & complex arrays",
        "Planar Reflectarray · 5×5 (5.8 GHz)",
        "Spatially Fed Planar Reflectarray (5×5 Phase-Loaded Cells) · 5.8 GHz",
        "Reflectarray · 5×5",
        "Single focal feed dipole illuminating a flat 5×5 grid of reactively "
        "phase-compensated passive dipole unit cells over a backing screen — "
        "mimics a parabolic reflector without curved dish geometry.",
        {"template": "reflectarray", "freq_hz": 5800.0e6,
         "kwargs": {"nx": 5, "ny": 5, "spacing_lambda": 0.5,
                    "focal_lambda": 1.1, "radius_mm": 0.25, "seg": 3}}),
]


# -- user preset store (full validated documents, JSON) ----------------


def default_user_presets_path() -> Path:
    if sys.platform == "darwin":
        return (Path.home() / "Library" / "Application Support" /
                "antfieldbench" / "presets.json")
    if sys.platform == "win32":
        base = os.environ.get("APPDATA")
        root = Path(base) if base else Path.home() / "AppData" / "Roaming"
        return root / "antfieldbench" / "presets.json"
    xdg = os.environ.get("XDG_CONFIG_HOME")
    root = Path(xdg) if xdg else Path.home() / ".config"
    return root / "antfieldbench" / "presets.json"


def _reject_nonfinite_json(token: str) -> float:
    raise ValueError(f"user preset store contains non-finite constant {token!r}")


def _write_json_atomic(path: Path, data: Any) -> None:
    payload = json.dumps(data, indent=1, ensure_ascii=False, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=path.name + ".", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise


def load_user_presets(path: str | Path | None = None
                      ) -> list[dict[str, Any]]:
    p = Path(path) if path is not None else default_user_presets_path()
    if not p.exists():
        return []
    try:
        data = json.loads(
            p.read_text("utf-8"), parse_constant=_reject_nonfinite_json
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"user preset store {p}: unreadable ({exc})") \
            from exc
    if not isinstance(data, list):
        raise ValueError(f"user preset store {p}: expected a JSON list")
    out: list[dict[str, Any]] = []
    for i, e in enumerate(data):
        if (not isinstance(e, dict) or not e.get("key")
                or not isinstance(e.get("document"), dict)):
            raise ValueError(
                f"user preset store {p}: entry {i} malformed "
                "(needs key + document) — refusing to half-load")
        try:
            AntennaDocument.from_dict(e["document"])
        except Exception as exc:
            raise ValueError(
                f"user preset store {p}: entry {i} ({e.get('key')!r}) invalid document: {exc}"
            ) from exc
        out.append(e)
    return out


def _slugify(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return s or "preset"


def save_user_preset(name: str, document_dict: dict[str, Any], *,
                     summary: str = "",
                     path: str | Path | None = None) -> dict[str, Any]:
    """Validate the FULL document through the model guards, then
    persist. Rejection raises; the store is never half-written."""
    clean = name.strip()
    if not clean:
        raise ValueError("preset name cannot be empty")
    AntennaDocument.from_dict(document_dict)  # guards decide
    p = Path(path) if path is not None else default_user_presets_path()
    existing = load_user_presets(p)
    used = ({e["key"] for e in BUILTIN_PRESETS}
            | {e["key"] for e in existing})
    base = f"user_{_slugify(clean)}"
    key, n = base, 2
    while key in used:
        key, n = f"{base}_{n}", n + 1
    entry = {
        "key": key, "group": USER_GROUP, "preset_label": clean[:34],
        "title": clean, "badge": "User Preset",
        "summary": (summary.strip() or
                    "Custom AntFieldBench design (full document)."),
        "specs": "", "cli": "", "is_user": True,
        "document": json.loads(json.dumps(document_dict, allow_nan=False)),
    }
    _write_json_atomic(p, existing + [entry])
    return entry


def delete_user_preset(key: str, path: str | Path | None = None) -> bool:
    """Delete a user preset by key; built-ins are always protected."""
    if any(e["key"] == key for e in BUILTIN_PRESETS):
        return False
    p = Path(path) if path is not None else default_user_presets_path()
    existing = load_user_presets(p)
    kept = [e for e in existing if e["key"] != key]
    if len(kept) == len(existing):
        return False
    _write_json_atomic(p, kept)
    return True


def all_presets(user_presets_path: str | Path | None = None
                ) -> list[dict[str, Any]]:
    return list(BUILTIN_PRESETS) + load_user_presets(user_presets_path)


def grouped_presets(user_presets_path: str | Path | None = None
                    ) -> list[tuple[str, list[dict[str, Any]]]]:
    buckets: dict[str, list[dict[str, Any]]] = {
        g: [] for g in PRESET_GROUPS}
    for item in all_presets(user_presets_path):
        buckets.setdefault(item.get("group", USER_GROUP), []
                           ).append(item)
    return [(g, lst) for g, lst in buckets.items() if lst]


def find_preset(key: str, user_presets_path: str | Path | None = None
                ) -> dict[str, Any] | None:
    for e in all_presets(user_presets_path):
        if e["key"] == key:
            return e
    return None


def preset_document(entry: dict[str, Any]) -> AntennaDocument:
    """Resolve a preset to a guarded document: built-ins REBUILD
    through the builders (physics anchor stays alive); user presets
    replay their stored document through from_dict."""
    if entry.get("is_user"):
        return AntennaDocument.from_dict(entry["document"])
    d = entry.get("design")
    if not isinstance(d, dict) or "template" not in d:
        raise ValueError(f"preset {entry.get('key')!r}: no design")
    fn = getattr(builders, f"build_{d['template']}", None)
    if fn is None:
        raise ValueError(f"preset {entry.get('key')!r}: unknown "
                         f"template {d['template']!r}")
    freq_hz = float(d["freq_hz"])
    kwargs = d.get("kwargs", {})
    return fn(freq_hz, **kwargs)


from .preset_references import (  # noqa: E402, F401
    PRESET_REFERENCE_SPECS,
    preset_reference_spec,
)
