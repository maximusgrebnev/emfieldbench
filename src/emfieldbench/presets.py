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
    "Dipoles",
    "Monopoles & Verticals",
    "Loops",
    "Yagi-Uda & Parasitic",
    "Reflector & Aperture",
    "Microstrip & Patch",
    "Dielectric & PCB Substrates",
    "Helical & Spiral",
    "Broadband & Traveling-Wave",
    "Driven Arrays",
    "Phased Arrays",
    "User Presets",
)

USER_GROUP = "User Presets"


def _halfwave(f_mhz: float) -> float:
    """Resonant full half-wave length at the solver-measured anchor
    (builders.RESONANT_HALF_WAVE = 0.4745 λ is already the full dipole length)."""
    return builders.RESONANT_HALF_WAVE * builders.C_M_PER_S / (f_mhz * 1e6)


def _cli_for(tpl: str, freq: float, kw: dict[str, Any]) -> str:
    """REAL, re-runnable command line (gated: the CLI replays every
    built-in preset's printed command and must hit the same model
    hash). Flags mirror cli.py's build parser exactly; floats print
    via repr so the replay is EXACT, not a rounded approximation."""
    parts = [f"emfieldbench build {tpl} OUT --freq {freq!r}"]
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
    if "substrate" in kw and tpl == "surface" and kw["substrate"]:
        sub_d = kw["substrate"]
        parts.append(f"--substrate-model {sub_d['model']}")
        if sub_d.get("material"):
            parts.append(f"--substrate-material {sub_d['material']}")
        layers_d = sub_d.get("layers") or []
        if len(layers_d) > 1:
            for ld in layers_d:
                h_mm_s = repr(round(float(ld["thickness_m"]) * 1000.0, 6))
                spec_s = f"{h_mm_s}:{ld['eps_r']!r}:{ld.get('tan_delta', 0.0)!r}"
                if ld.get("name"):
                    spec_s += f":{ld['name']}"
                parts.append(f"--substrate-layer {spec_s}")
        elif layers_d:
            l0 = layers_d[0]
            parts.append(f"--eps-r {l0['eps_r']!r}")
            parts.append(f"--tan-delta {l0.get('tan_delta', 0.0)!r}")
            parts.append(f"--substrate-h-mm {float(l0['thickness_m']) * 1000.0!r}")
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
        "dipole_20m", "Dipoles", "20 m dipole · 14.05 MHz",
        "Half-wave dipole, 20 m band",
        "Resonant by construction",
        "Builder defaults sit at the solver-MEASURED resonance "
        "(0.4745 free-space wavelengths), not a textbook 0.5.",
        {"template": "dipole", "freq_hz": 14.05e6}),
    _builtin(
        "qfh_noaa_137", "Helical & Spiral",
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
        "cloverleaf_5800", "Loops",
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
        "spw_5800", "Loops",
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
        "gps_l1_helix", "Helical & Spiral",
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
        "adsb_1090", "Monopoles & Verticals",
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
        "lora_868", "Monopoles & Verticals",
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
        "lpda_uhf", "Broadband & Traveling-Wave",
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
    _builtin(
        "folded_dipole_2m", "Dipoles",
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
        "ocfd_40_20_10m", "Dipoles",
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
        "jpole_2m", "Monopoles & Verticals",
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
        "slim_jim_2m", "Monopoles & Verticals",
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
        "dipole_40m", "Dipoles", "40 m dipole (Real Ground) · 7.05 MHz",
        "Half-wave dipole, 40 m band (Real Ground)", "12 m height · NVIS/HF",
        "Resonant 40 m half-wave dipole elevated 12 m (~0.28 λ) above real "
        "Fresnel ground (εr=13, σ=5 mS/m) showing high-angle NVIS / regional lobes.",
        {"template": "dipole", "freq_hz": 7.05e6,
         "kwargs": {"height_m": 12.0, "ground_mode": "real"}}),
    _builtin(
        "dipole_10m", "Dipoles", "10 m dipole (Real Ground) · 28.5 MHz",
        "Half-wave dipole, 10 m band (Real Ground)", "10 m height · DX",
        "Resonant 10 m half-wave dipole elevated 10 m (~0.95 λ) above real "
        "Fresnel ground (εr=13, σ=5 mS/m) showing clean low-angle DX lobes.",
        {"template": "dipole", "freq_hz": 28.5e6,
         "kwargs": {"height_m": 10.0, "ground_mode": "real"}}),
    _builtin(
        "fan_80_20m", "Dipoles", "Fan dipole · 80 m + 20 m (Real Ground)",
        "Two-arm horizontal fan (3.7 + 14.05 MHz, Real Ground)",
        "12 m height · all arms real wires",
        "A fan is NOT a trap: every arm is a real wire elevated 12 m above "
        "real Fresnel ground and every arm couples — the sweep proves it.",
        {"template": "fan", "freq_hz": 3.7e6,
         "kwargs": {"height_m": 12.0, "ground_mode": "real", "arms": [
             {"angle_deg": 0.0, "length": round(_halfwave(3.7), 3)},
             {"angle_deg": 25.0, "length": round(_halfwave(14.05), 3)}]}}),
    _builtin(
        "fan_40_20_10m", "Dipoles", "Tri-band Fan · 40 / 20 / 10 m (Real Ground)",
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
        "loop_20m", "Loops",
        "Small loop · 0.1 λ perimeter",
        "Square small loop, 20 m band", "Validated envelope ≤ 0.3 λ",
        "Small-loop (magnetic dipole) class from bench-003; the "
        "builder REFUSES perimeters above 0.3 λ — no pretend "
        "full-size loops.",
        {"template": "loop", "freq_hz": 14.05e6,
         "kwargs": {"perimeter_lambda": 0.1}}),
    _builtin(
        "triangle_20m", "Loops",
        "Delta loop · 0.1 λ perimeter",
        "Triangular small loop, 20 m band", "Validated envelope",
        "Same validated small-loop class, triangular geometry.",
        {"template": "triangle", "freq_hz": 14.05e6,
         "kwargs": {"perimeter_lambda": 0.1}}),
    _builtin(
        "vquad_20m", "Loops",
        "Vertical loop · 0.1 λ perimeter",
        "Square loop in the vertical plane, 20 m band",
        "Validated envelope",
        "Small-loop class in the vertical plane (low takeoff "
        "pattern per the sweep, not claimed here).",
        {"template": "vquad", "freq_hz": 14.05e6,
         "kwargs": {"perimeter_lambda": 0.1}}),
    _builtin(
        "vertical_20m", "Monopoles & Verticals",
        "Quarter vertical · 14.05 MHz",
        "Monopole over perfect ground", "Template default height",
        "Perfect-ground monopole; radials are a modeling choice — "
        "see the GP preset for elevated radials.",
        {"template": "vertical", "freq_hz": 14.05e6}),
    _builtin(
        "gp_40m", "Monopoles & Verticals",
        "GP 40 m · 4 elevated radials (Real Ground)",
        "Ground-plane vertical, 40 m band (Real Ground)",
        "Elevated radials only",
        "Radials are ELEVATED: on-ground radial geometry is refused "
        "at build time (formulation-degenerate — documented M9j).",
        {"template": "gp", "freq_hz": 7.05e6,
         "kwargs": {"n_radials": 4}}),
    _builtin(
        "invv_20m", "Dipoles",
        "Inverted-V (Real Ground) · 14.05 MHz",
        "Inverted-V dipole, 20 m band (Real Ground)", "10 m apex · Real Ground",
        "Inverted-V apex at 10 m over real Fresnel ground (leg ends at 6.42 m / "
        "0.30 λ clearance); sweep shows the classic inverted-V impedance droop.",
        {"template": "inverted_v", "freq_hz": 14.05e6,
         "kwargs": {"height_m": 10.0, "ground_mode": "real"}}),
    _builtin(
        "invl_40m", "Monopoles & Verticals",
        "Inverted-L · 40 m (7 + 13 m)",
        "Inverted-L, 40 m band", "≈ 0.47 λ total",
        "7 m riser + 13 m top ≈ 0.47 wavelengths: a starting "
        "model — re-tune with the editors, verify with sweeps.",
        {"template": "inverted_l", "freq_hz": 7.05e6,
         "kwargs": {"height_m": 7.0, "top_m": 13.0}}),
    _builtin(
        "yagi_3el_20m", "Yagi-Uda & Parasitic", "3-element Yagi · 14.05 MHz",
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
        "moxon_20m", "Yagi-Uda & Parasitic", "Moxon Rectangle · 14.1 MHz",
        "2-element folded Moxon beam, 20 m band",
        "Compact ~50 Ω DX beam",
        "Folded driven + parasitic reflector rectangle (~0.36 λ × 0.13 λ) "
        "yielding compact footprint, ~50 Ω feed, and deep F/B null.",
        {"template": "moxon", "freq_hz": 14.1e6}),
    _builtin(
        "quad_2el_10m", "Yagi-Uda & Parasitic", "2-el Cubical Quad (Real Ground) · 28.5 MHz",
        "2-element full-wave Cubical Quad, 10 m band (Real Ground)",
        "1 λ boom · 3D loop beam",
        "Two vertical full-wave square wire loops (driven + reflector) "
        "at 0.16 λ spacing elevated 10.5 m (~1 λ boom) over real Fresnel ground.",
        {"template": "quad", "freq_hz": 28.5e6,
         "kwargs": {"spacing_lambda": 0.16, "height_m": 10.5,
                    "ground_mode": "real"}}),
    _builtin(
        "biquad_2450", "Reflector & Aperture", "2.45 GHz BiQuad + Reflector",
        "Double-Quad panel over 7-wire reflector (2.45 GHz)",
        "16 wires · ISM panel",
        "Classic 2.45 GHz Wi-Fi / ISM figure-8 biquad over a 7-wire "
        "reflector plane — ~9.5 dBi forward gain, SWR ~1.16, F/B ~17 dB.",
        {"template": "biquad", "freq_hz": 2450.0e6,
         "kwargs": {"n_ref_wires": 7, "radius_mm": 0.4, "seg": 7}}),
    _builtin(
        "circle_loop_2m", "Loops",
        "Circular Loop (1λ) · 144.2 MHz",
        "Resonant full-wave 16-gon circular wire loop, 2 m band",
        "16 wires · ~4.2 dBi",
        "Full-wave circular wire loop in the YZ plane tuned to its measured "
        "thin-wire resonance (radius 0.169 λ, Zin ~158 Ω, broadside ±X lobes).",
        {"template": "circle", "freq_hz": 144.2e6,
         "kwargs": {"radius_lambda": 0.169, "sides": 16, "plane": "YZ",
                    "radius_mm": 1.0, "seg": 3}}),
    _builtin(
        "star_5pt_2m", "Dipoles",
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
        "turnstile_2m", "Dipoles",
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
        "planar_spiral_70cm", "Helical & Spiral",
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
        "conical_spiral_70cm", "Helical & Spiral",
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
        "helix_6turn_2450", "Helical & Spiral",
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
        "parabolic_dish_2450", "Reflector & Aperture",
        "Parabolic Wire Dish · 2.45 GHz",
        "2λ 3D parabolic wire-grid dish reflector + focus dipole (2.45 GHz)",
        "81 wires · ~10 dBi",
        "True 3D paraboloid wire-grid dish (10 radial ribs × 4 rings, f/D=0.40) "
        "fed by a half-wave dipole at the focus — ~10 dBi pencil beam + diffraction rings.",
        {"template": "parabolic", "freq_hz": 2450.0e6,
         "kwargs": {"diameter_lambda": 2.0, "focal_ratio": 0.40,
                    "n_ribs": 10, "n_rings": 4, "radius_mm": 0.4, "seg": 2}}),
    _builtin(
        "discone_vhf", "Broadband & Traveling-Wave",
        "3D Discone Cage · 144.2 MHz",
        "Wideband 3D wire-cage Discone antenna, 2 m band",
        "33 wires · wideband omni",
        "8-rib top wire disc over an 8-rib inverted wire cone with closed "
        "rim rings — classic wideband omnidirectional horizon coverage.",
        {"template": "conical", "freq_hz": 144.2e6,
         "kwargs": {"kind": "discone", "n_ribs": 8, "height_lambda": 0.22,
                    "radius_lambda": 0.18, "radius_mm": 1.0, "seg": 5}}),
    _builtin(
        "biconical_uhf", "Broadband & Traveling-Wave",
        "3D Biconical Cage · 432 MHz",
        "Symmetric hourglass 3D biconical wire cage, 70 cm band",
        "33 wires · EMC bicone",
        "Symmetric upper & lower 8-rib wire cones excited across a center "
        "feed bridge — classic broadband measurement & EMC biconical radiator.",
        {"template": "conical", "freq_hz": 432.1e6,
         "kwargs": {"kind": "biconical", "n_ribs": 8, "height_lambda": 0.18,
                    "radius_lambda": 0.14, "radius_mm": 0.6, "seg": 5}}),
    _builtin(
        "monocone_2m", "Broadband & Traveling-Wave",
        "3D Conus / Monocone · 144.2 MHz",
        "Inverted 3D wire cone (conus) over perfect ground, 2 m band",
        "17 wires · ~5 dBi omni",
        "8-rib inverted wire conus over perfect ground: broadband monopole "
        "variant with SWR ~2.7 and ~4.9 dBi low-angle omnidirectional gain.",
        {"template": "conical", "freq_hz": 144.2e6,
         "kwargs": {"kind": "cone", "n_ribs": 8, "height_lambda": 0.20,
                    "radius_lambda": 0.16, "radius_mm": 1.0, "seg": 5}}),
    _builtin(
        "vbeam_ground_20m", "Broadband & Traveling-Wave",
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
        "rhombic_20m", "Broadband & Traveling-Wave",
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
        "collinear_5bay_2m", "Monopoles & Verticals",
        "5-Bay Franklin Collinear · 144.2 MHz",
        "5-bay stacked vertical Franklin collinear with hairpin stubs",
        "Stacked vertical omni",
        "Five stacked half-wave vertical radiators joined by quarter-wave "
        "hairpin phasing stubs — pancake main disk + low-angle vertical gain.",
        {"template": "collinear", "freq_hz": 144.2e6,
         "kwargs": {"n_bays": 5, "stub_lambda": 0.24,
                    "radius_mm": 1.0, "seg": 11}}),
    _builtin(
        "ellipse_loop_20m", "Loops",
        "Elliptical Loop · 14.05 MHz",
        "Resonant elliptical wire loop (1.8:1 aspect), 20 m band",
        "Study · elliptic loop",
        "Classroom eccentricity study: elongated elliptic full-wave loop "
        "(rx=0.208 λ, ry=0.115 λ) showing how aspect ratio reshapes Zin and beamwidth.",
        {"template": "ellipse", "freq_hz": 14.05e6,
         "kwargs": {"rx_lambda": 0.208, "ry_lambda": 0.115, "sides": 16,
                    "plane": "YZ", "radius_mm": 1.0, "seg": 3}}),
    _builtin(
        "dipole_35wl_20m", "Dipoles",
        "3.5λ Harmonic Long-Wire · 14.05 MHz",
        "3.5-wavelength center-fed harmonic long-wire dipole",
        "Study · 7-lobe harmonic",
        "Textbook standing-wave harmonic study (Balanis Ch. 4): 3.5 λ wire "
        "exciting the 7th harmonic with seven concentric conical 3D lobes.",
        {"template": "dipole", "freq_hz": 14.05e6,
         "kwargs": {"length_m": round(3.5 * _LAM20, 3), "seg": 105}}),
    _builtin(
        "circle_2wl_clover_2m", "Loops",
        "2λ Circular Cloverleaf · 144.2 MHz",
        "2-wavelength horizontal circular loop (4-petal cloverleaf)",
        "Study · 4-petal loop",
        "Textbook standing-wave loop mode study: double-wavelength circular "
        "loop (radius 0.34 λ) carving a four-lobed 3D cloverleaf pattern.",
        {"template": "circle", "freq_hz": 144.2e6,
         "kwargs": {"radius_lambda": 0.34, "sides": 20, "plane": "XY",
                    "radius_mm": 1.0, "seg": 3}}),
    _builtin(
        "vbeam_25wl_20m", "Broadband & Traveling-Wave",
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
        "spherical_cage_2m", "Broadband & Traveling-Wave",
        "3D Spherical Wire Cage · 144.2 MHz",
        "Split-equatorial 3D spherical dipole wire cage, 2 m band",
        "Study · Chu sphere",
        "Academic Chu-Harrington small-antenna Q-limit model: upper and lower "
        "6-meridian hemisphere wire domes driven across an equatorial feed.",
        {"template": "spherical", "freq_hz": 144.2e6,
         "kwargs": {"radius_lambda": 0.24, "n_meridians": 6, "n_rings": 2,
                    "radius_mm": 1.0, "seg": 2}}),
    _builtin(
        "spherical_harmonic_70cm", "Broadband & Traveling-Wave",
        "Harmonic 3D Sphere Cage · 432 MHz",
        "0.9 λ diameter spherical wire cage (multi-lobe harmonic)",
        "Study · 183 segs",
        "Electrically large spherical wire cage (radius 0.45 λ) demonstrating "
        "higher-order spherical-harmonic Y_lm modes in 3D.",
        {"template": "spherical", "freq_hz": 432.1e6,
         "kwargs": {"radius_lambda": 0.45, "n_meridians": 6, "n_rings": 2,
                    "radius_mm": 0.6, "seg": 3}}),
    _builtin(
        "yagi_5el_20m", "Yagi-Uda & Parasitic", "5-element DX Yagi · 14.15 MHz",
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
        "yagi_5el_20m_ground", "Yagi-Uda & Parasitic",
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
        "yagi_7el_2m", "Yagi-Uda & Parasitic", "7-element VHF Yagi · 144.2 MHz",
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
        "corner_ref_70cm", "Reflector & Aperture",
        "90° Corner Reflector · 432 MHz",
        "14-wire 90° Corner Reflector, 70 cm band",
        "14 wires · 210 segs",
        "Driven dipole inside a 90° 13-wire reflector V-grid (210 segs): "
        "volumetric 3D structure with high gain and clean front/back.",
        {"template": "corner_reflector", "freq_hz": 432.1e6,
         "kwargs": {"wing_angle_deg": 90.0, "n_wires_per_wing": 6,
                    "radius_mm": 1.0, "seg": 15}}),
    _builtin(
        "yagi_10el_70cm", "Yagi-Uda & Parasitic",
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
    # Native 3D Surface RWG Models (grouped strictly by antenna type)
    # ------------------------------------------------------------------
    _builtin("surface_patch_2450", "Microstrip & Patch",
             "Wi-Fi 2.45 GHz Patch over Ground",
             "2.45 GHz Microstrip Patch over Finite 3D Ground Plane",
             "RWG 3D",
             "True 3D solid air-dielectric microstrip patch with vertical "
             "coaxial probe feed over a finite metallic ground plate. "
             "Solved directly on a watertight triangle mesh via Full-Wave "
             "3D Surface RWG MoM (~9.1 dBi broadside, ~15 dB F/B).",
             {"template": "surface", "freq_hz": 2450.0e6,
              "kwargs": {"kind": "patch_ground"}}),
    _builtin("surface_bowtie_2450", "Broadband & Traveling-Wave",
             "2.45 GHz Wideband Bowtie Plate",
             "2.45 GHz Solid Planar Bowtie Plate Antenna",
             "RWG 3D",
             "Wideband flared metallic bowtie sheet antenna (60° flare) "
             "meshed as a continuous 3D surface for RWG MoM — smooth "
             "impedance across wide bandwidths compared to thin wires.",
             {"template": "surface", "freq_hz": 2450.0e6,
              "kwargs": {"kind": "bowtie"}}),
    _builtin("surface_strip_2m", "Dipoles",
             "2 m Solid Strip / Blade Dipole",
             "144 MHz Solid Flat Metal Strip / Blade Dipole",
             "RWG 3D",
             "Flat metallic blade / strip half-wave dipole modeled as a "
             "true finite-width 3D sheet (73.5 Ω resonant match, 2.14 dBi).",
             {"template": "surface", "freq_hz": 144.0e6,
              "kwargs": {"kind": "strip_dipole"}}),
    _builtin("surface_corner_70cm", "Reflector & Aperture",
             "70 cm Solid 90° Corner Reflector",
             "435 MHz Solid 90° Corner Reflector Sheet + Driven Strip",
             "RWG 3D",
             "Continuous 3D metallic 90° corner reflector walls with a "
             "driven vertical blade feed — eliminates wire-grid leakage "
             "for ~8.7 dBi forward gain and > 10 dB F/B.",
             {"template": "surface", "freq_hz": 435.0e6,
              "kwargs": {"kind": "corner_reflector"}}),
    _builtin("surface_dish_2450", "Reflector & Aperture",
             "2.45 GHz Solid Parabolic Dish",
             "2.45 GHz Curved Solid Parabolic Reflector Dish (1.5 λ)",
             "RWG 3D",
             "Curved 3D solid parabolic metallic dish (D = 1.5 λ, f/D = 0.30) "
             "illuminated by a focal dipole strip — directional +9.9 dBi "
             "boresight beam with > 20 dB front-to-back ratio.",
             {"template": "surface", "freq_hz": 2450.0e6,
              "kwargs": {"kind": "parabolic_dish"}}),
    # -- Driven & Phased Arrays ----------------------------------------------
    _builtin(
        "starlink_ka_array", "Phased Arrays",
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
        "fiveg_mmwave_hybrid", "Phased Arrays",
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
        "wifi6e_sector_4el", "Driven Arrays",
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
        "radar_77ghz_auto", "Phased Arrays",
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
        "iss_cross_yagi_2m", "Yagi-Uda & Parasitic",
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
    _builtin(
        "pesa_linear_8el", "Phased Arrays",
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
        "aesa_planar_4x4", "Phased Arrays",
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
        "dbf_dual_beam_8el", "Phased Arrays",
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
        "adaptive_null_6el", "Phased Arrays",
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
        "butler_switched_4el", "Phased Arrays",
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
        "conformal_circular_8el", "Phased Arrays",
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
        "sparse_thinned_8el", "Phased Arrays",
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
        "curtain_broadside_4x2", "Driven Arrays",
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
        "endfire_hansen_6el", "Driven Arrays",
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
        "tcda_wideband_6el", "Driven Arrays",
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
        "phased_yagi_2x4", "Phased Arrays",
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
        "reflectarray_5x5", "Reflector & Aperture",
        "Planar Reflectarray · 5×5 (5.8 GHz)",
        "Spatially Fed Planar Reflectarray (5×5 Phase-Loaded Cells) · 5.8 GHz",
        "Reflectarray · 5×5",
        "Single focal feed dipole illuminating a flat 5×5 grid of reactively "
        "phase-compensated passive dipole unit cells over a backing screen — "
        "mimics a parabolic reflector without curved dish geometry.",
        {"template": "reflectarray", "freq_hz": 5800.0e6,
         "kwargs": {"nx": 5, "ny": 5, "spacing_lambda": 0.5,
                    "focal_lambda": 1.1, "radius_mm": 0.25, "seg": 3}}),
    # -- Satellite User Terminals & Spacecraft Onboard Antennas --------------
    _builtin(
        "leo_ku_hex_aesa_19el", "Phased Arrays",
        "LEO Ku Hex Patch AESA · 19-El (11.7 GHz)",
        "LEO Ku-Band Hexagonal Patch AESA (19-El, RHCP/LHCP) · 11.7 GHz",
        "LEO AESA · 19-El Hex",
        "2-ring hexagonal-lattice (19-element) dual-feed CP patch AESA over a "
        "watertight 3D hexagonal metallic ground plane (Starlink / Bureau 1440 "
        "architecture). Pitch 14.5 mm (0.566 λ) suppresses grating lobes over "
        "±60° scan with 50 Ω inset RHCP/LHCP quadrature excitation (~18.2 dBic, "
        "SWR 1.05–1.56 across subdiv 2–4).",
        {"template": "surface", "freq_hz": 11.7e9,
         "kwargs": {"kind": "hex_patch_aesa", "zref_ohm": 50.0,
                    "params": {
                        "n_rings": 2.0,
                        "pitch_m": 0.0145,
                        "patch_size_m": 0.0112,
                        "height_m": 0.00095,
                        "feed_offset_frac": 0.38,
                        "steer_theta_deg": 0.0,
                        "steer_phi_deg": 0.0,
                        "beam_sep_deg": 0.0,
                        "pol_sense": 1.0,
                        "taper_db": 0.0,
                        "chassis_depth_m": 0.0,
                        "mesh_subdiv": 2.0,
                    }}},
        default_pol="rhcp"),
    _builtin(
        "stacked_satcom_patch_4x4", "Microstrip & Patch",
        "Stacked Ku Satcom Patch · 4×4 (12.5 GHz)",
        "Stacked Dual-Layer Ku/Ka Satcom Patch Subarray (4×4) · 12.5 GHz",
        "3D RWG · Stacked 4×4",
        "16-element dual-layer electromagnetically coupled wideband satcom "
        "patch subarray on a continuous solid ground plane: driven lower "
        "50 Ω inset quadrature-fed RHCP patches coupled to floating upper "
        "parasitic director patches (~19.1 dBic, AR < 0.1 dB, SWR < 1.3 across "
        "subdiv 2–4 and < 1.9 over 12.0–13.0 GHz).",
        {"template": "surface", "freq_hz": 12.5e9,
         "kwargs": {"kind": "stacked_patch_array", "zref_ohm": 50.0,
                    "params": {
                        "nx": 4.0,
                        "ny": 4.0,
                        "pitch_m": 0.0150,
                        "lower_patch_m": 0.0116,
                        "upper_patch_m": 0.0092,
                        "h_lower_m": 0.0014,
                        "h_upper_m": 0.0038,
                        "feed_offset_frac": 0.34,
                        "pol_sense": 1.0,
                        "mesh_subdiv": 2.0,
                    }}},
        default_pol="rhcp"),
    _builtin(
        "ka_sotm_array_tapered", "Phased Arrays",
        "Ka SOTM Phased Array · Taylor (20 GHz)",
        "Ka-Band SOTM Phased Array (20/30 GHz, Taylor Tapered)",
        "Ka SOTM · Taylor -28 dB",
        "Satcom-on-the-Move (SOTM) Ka-band RHCP planar phased array with "
        "Balanis Taylor n̄=4 (−28 dB) amplitude weighting to suppress "
        "off-axis sidelobes (ITU-R S.524 / FCC 25.209) and pre-configured "
        "AFB-02 Ka-band Rx pass/fail compliance limits (50 Ω inset match, "
        "SWR 1.18–1.49 at 20 GHz across 6×6/8×8 subdiv 2–4).",
        {"template": "surface", "freq_hz": 20.0e9,
         "kwargs": {"kind": "sotm_phased_array", "zref_ohm": 50.0,
                    "params": {
                        "nx": 6.0,
                        "ny": 6.0,
                        "pitch_m": 0.0082,
                        "patch_size_m": 0.00665,
                        "height_m": 0.00075,
                        "feed_offset_frac": 0.38,
                        "taylor_sll_db": 28.0,
                        "steer_theta_deg": 0.0,
                        "steer_phi_deg": 0.0,
                        "pol_sense": 1.0,
                        "mesh_subdiv": 2.0,
                    },
                    "limits": [
                        {"id": "sotm_ka_rx_swr", "metric": "swr", "op": "<=",
                         "threshold": 2.2, "f_min_hz": 19.7e9, "f_max_hz": 20.2e9},
                        {"id": "sotm_ka_rx_gain", "metric": "gain_dbi", "op": ">=",
                         "threshold": 16.0, "f_min_hz": 19.7e9, "f_max_hz": 20.2e9},
                        {"id": "sotm_ka_rx_fb", "metric": "fb_db", "op": ">=",
                         "threshold": 15.0, "f_min_hz": 19.7e9, "f_max_hz": 20.2e9},
                    ]}},
        default_pol="rhcp"),
    _builtin(
        "spacecraft_leo_dra_37el", "Phased Arrays",
        "Spacecraft LEO DRA · 37-El Hex (19.7 GHz)",
        "Spacecraft LEO Ku/Ka Multi-Beam DRA (37-El Hex) · 19.7 GHz",
        "Spacecraft · 37-El DRA",
        "3-ring (37-element) hexagonal Direct Radiating Array mounted on a "
        "conductive spacecraft payload deck skirt, excited with simultaneous "
        "±18° Digital Beamforming (DBF) RHCP spot beams, 50 Ω inset probes, "
        "and −12 dB radial edge taper (Starlink V2 / Bureau 1440 Rassvet class).",
        {"template": "surface", "freq_hz": 19.7e9,
         "kwargs": {"kind": "hex_patch_aesa", "zref_ohm": 50.0,
                    "params": {
                        "n_rings": 3.0,
                        "pitch_m": 0.0086,
                        "patch_size_m": 0.00675,
                        "height_m": 0.00058,
                        "feed_offset_frac": 0.36,
                        "steer_theta_deg": 0.0,
                        "steer_phi_deg": 0.0,
                        "beam_sep_deg": 18.0,
                        "pol_sense": 1.0,
                        "taper_db": 12.0,
                        "chassis_depth_m": 0.004,
                        "mesh_subdiv": 2.0,
                    }}},
        default_pol="rhcp"),
    _builtin(
        "spacecraft_sband_isoflux_ttc", "Microstrip & Patch",
        "Spacecraft S-Band Isoflux TT&C · 2.25 GHz",
        "Spacecraft S-Band Isoflux TT&C Antenna (2.25 GHz, RHCP)",
        "Spacecraft · Isoflux TT&C",
        "Choke-rimmed S-band TT&C spacecraft antenna combining a sequential "
        "conical ring mode with central nadir RHCP fill to produce the "
        "characteristic Earth-coverage 'batwing' pattern — shallow nadir dip "
        "and peak gain off-nadir to equalize LEO slant-range path loss.",
        {"template": "surface", "freq_hz": 2.25e9,
         "kwargs": {"kind": "isoflux_ttc", "zref_ohm": 50.0,
                    "params": {
                        "ground_diam_m": 0.2065,
                        "rim_height_m": 0.0213,
                        "ring_radius_m": 0.0586,
                        "nadir_weight": 0.65,
                        "pol_sense": 1.0,
                        "n_az": 16.0,
                        "n_rings": 4.0,
                    }}},
        default_pol="rhcp"),
    _builtin(
        "cubesat_3u_uhf_turnstile", "Dipoles",
        "3U CubeSat UHF Turnstile · 435.5 MHz",
        "3U/6U CubeSat Deployable UHF Turnstile (435.5 MHz, RHCP)",
        "CubeSat · 3U Chassis",
        "Full-wave 3D RWG model of a conductive 3U CubeSat bus (100×100×340.5 "
        "mm) with 4 canted spring-steel tape-spring monopoles deployed at 45° "
        "in sequential 0°/−90°/−180°/−270° quadrature — captures real finite "
        "chassis counterpoise impedance shift and pattern ripple.",
        {"template": "surface", "freq_hz": 435.5e6,
         "kwargs": {"kind": "cubesat_turnstile", "zref_ohm": 50.0,
                    "params": {
                        "chassis_w_m": 0.100,
                        "chassis_d_m": 0.100,
                        "chassis_h_m": 0.3405,
                        "rod_len_m": 0.1446,
                        "rod_width_m": 0.012,
                        "cant_deg": 45.0,
                        "pol_sense": 1.0,
                        "n_rod_seg": 8.0,
                        "n_body_z": 5.0,
                    }}},
        default_pol="rhcp"),
    _builtin(
        "spacecraft_sband_qfh_2250", "Helical & Spiral",
        "Spacecraft S-Band QFH · 2.25 GHz (RHCP)",
        "Spacecraft S-Band Telemetry QFH (2.25 GHz, RHCP)",
        "Spacecraft · S-Band QFH",
        "Precision 0.5-turn quadrifilar helix for S-band LEO spacecraft "
        "telemetry and nadir Earth-disk downlink: broad 130°–150° beamwidth "
        "with high axial-ratio purity (XPD > 20 dB) requiring no pointing.",
        {"template": "qfh", "freq_hz": 2.25e9,
         "kwargs": {"turns": 0.5, "diameter_height_ratio": 0.54,
                    "loop_length_lambda": 1.095, "segs_per_helix": 8,
                    "wind_sense": "rhcp", "radius_mm": 0.6, "seg": 5}},
        default_pol="rhcp"),
    _builtin(
        "spacecraft_x_offset_dish_horn", "Reflector & Aperture",
        "Spacecraft X Offset Dish + Horn · 8.4 GHz",
        "Spacecraft X/Ka-Band Offset Reflector + Horn Feed (8.4 GHz, RHCP)",
        "3D RWG · Offset Dish",
        "Unblocked offset parabolic reflector illuminated by a 3D pyramidal "
        "metallic feed horn with closed backshort and internal quadrature CP "
        "probes (feed excites opposite sense so mirror reflection radiates "
        "pure RHCP along +X with XPD > 25 dB and zero aperture blockage).",
        {"template": "surface", "freq_hz": 8.4e9,
         "kwargs": {"kind": "offset_reflector_horn", "zref_ohm": 200.0,
                    "params": {
                        "diameter_m": 0.0857,
                        "focal_m": 0.0642,
                        "offset_z_m": 0.0557,
                        "horn_aperture_m": 0.0321,
                        "horn_len_m": 0.0339,
                        "pol_sense": 1.0,
                        "n_rings": 6.0,
                        "n_az": 20.0,
                    }}},
        default_pol="rhcp"),
    _builtin(
        "spacecraft_gnss_choke_ring", "Microstrip & Patch",
        "Spacecraft GNSS POD Choke-Ring · 1575.4 MHz",
        "Spacecraft GNSS POD Choke-Ring Patch (1575.42 MHz, RHCP)",
        "Spacecraft · GNSS POD",
        "Zenith-facing GPS L1 Precise Orbit Determination (POD) quadrature "
        "RHCP microstrip patch surrounded by two concentric λ/4 metallic "
        "choke-ring walls suppressing solar-panel multipath and spacecraft "
        "back-lobe radiation.",
        {"template": "surface", "freq_hz": 1575.42e6,
         "kwargs": {"kind": "gnss_choke_patch", "zref_ohm": 50.0,
                    "params": {
                        "patch_size_m": 0.0866,
                        "patch_height_m": 0.0091,
                        "ground_diam_m": 0.3387,
                        "n_chokes": 2.0,
                        "choke_height_m": 0.0476,
                        "pol_sense": 1.0,
                        "n_az": 20.0,
                        "n_patch": 3.0,
                    }}},
        default_pol="rhcp"),
    # -- Driven Arrays & Microstrip/Patch Expansion (+8 Built-In Models) -----
    _builtin(
        "phased_verticals_2el_40m", "Driven Arrays",
        "2-El Phased Vertical Array · 40m (Cardioid)",
        "2-Element Phased Vertical Array · 40m Cardioid (7.074 MHz)",
        "Cardioid · F/B > 30 dB",
        "Two λ/4 vertical monopoles spaced 0.25 λ along X over PEC ground "
        "driven with Christman mutual-coupling voltage compensation for pure "
        "quadrature currents — deep cardioid rear null (F/B ~30 dB, +8.3 dBi) "
        "and canonical 2-port mutual coupling in Multi-Port / MIMO (AFB-05).",
        {"template": "phased_array", "freq_hz": 7.074e6,
         "kwargs": {"architecture": "phased_verticals", "dx_lambda": 0.25,
                    "element_length_lambda": 0.242, "ground_mode": "perfect",
                    "radius_mm": 15.0, "seg": 21, "zref_ohm": 50.0}}),
    _builtin(
        "four_square_20m", "Driven Arrays",
        "4-Square Vertical Array · 20m (14.15 MHz)",
        "4-Square Vertical Array · 20m DX (14.15 MHz)",
        "4-Square · +10.8 dBi",
        "Classic ON4UN / Comtek 4-Square array of four λ/4 verticals on a "
        "0.25 λ square rotated 45° firing along +X over PEC ground. Hybrid "
        "quadrature excitation yields +10.8 dBi low-angle DX gain, >30 dB F/B, "
        "and negative real active impedance on the rear port in AFB-05.",
        {"template": "phased_array", "freq_hz": 14.15e6,
         "kwargs": {"architecture": "four_square", "dx_lambda": 0.25,
                    "element_length_lambda": 0.242, "ground_mode": "perfect",
                    "radius_mm": 12.0, "seg": 19, "zref_ohm": 50.0}}),
    _builtin(
        "collinear_4el_uhf", "Driven Arrays",
        "Collinear Dipole Array · 4-El UHF (435 MHz)",
        "Collinear Dipole Array · 4-El UHF Base Station (435 MHz)",
        "UHF · Omni · +7.9 dBi",
        "Four co-phased vertical half-wave dipoles stacked along Z at 0.75 λ "
        "center spacing in free space: omnidirectional azimuth coverage "
        "(ΔG < 0.01 dB) with compressed ~16° vertical beamwidth and +7.9 dBi.",
        {"template": "phased_array", "freq_hz": 435.0e6,
         "kwargs": {"architecture": "collinear", "ny": 4, "dy_lambda": 0.75,
                    "element_length_lambda": 0.474, "reflector": False,
                    "radius_mm": 2.0, "seg": 15, "zref_ohm": 50.0}}),
    _builtin(
        "vivaldi_tsa_4el_uwb", "Driven Arrays",
        "Vivaldi Tapered Slot Array (TSA) · 4-El (6.0 GHz)",
        "Vivaldi Tapered Slot Array (TSA) · 4-El UWB (6.0 GHz)",
        "3D RWG · UWB >2.5:1",
        "Linear 4-element connected metallic exponentially tapered Vivaldi slot "
        "blade array (pitch 24 mm, L = 65 mm, 100 Ω port Zref): >2.5:1 UWB "
        "impedance bandwidth (VSWR < 2.2 across 3.5–9.0 GHz) and +9.1 dBi "
        "end-fire beam with travelling flare-edge currents in 3D Currents.",
        {"template": "surface", "freq_hz": 6.0e9,
         "kwargs": {"kind": "vivaldi_tsa", "zref_ohm": 100.0,
                    "params": {
                        "n_elements": 4.0,
                        "pitch_m": 0.024,
                        "flare_len_m": 0.065,
                        "mouth_w_m": 0.022,
                        "throat_w_m": 0.0012,
                        "back_len_m": 0.016,
                        "exp_rate": 2.9,
                        "steer_az_deg": 0.0,
                        "n_axial": 8.0,
                        "n_fin": 2.0,
                    }}}),
    _builtin(
        "patch_eshaped_5800", "Microstrip & Patch",
        "E-Shaped Wideband Patch · 5.8 GHz (C-Band / FPV)",
        "E-Shaped Wideband Slotted Patch · 5.8 GHz (C-Band / FPV)",
        "3D RWG · >20% BW",
        "Air-suspended E-shaped metallic patch (20.5×29 mm at h = 4.2 mm over "
        "a 60×60 mm finite ground plane) with twin longitudinal slots creating "
        "a dual-mode coupled resonance (>20% VSWR < 2 bandwidth, 5.2–6.4 GHz, "
        "SWR ~1.11 at 5.8 GHz, ~9.7 dBi broadside).",
        {"template": "surface", "freq_hz": 5.8e9,
         "kwargs": {"kind": "patch_eshaped", "zref_ohm": 50.0,
                    "params": {
                        "patch_l_m": 0.0205,
                        "patch_w_m": 0.029,
                        "height_m": 0.0042,
                        "ground_l_m": 0.060,
                        "ground_w_m": 0.060,
                        "slot_len_m": 0.014,
                        "slot_w_m": 0.002,
                        "slot_spacing_m": 0.009,
                        "feed_offset_frac": 0.24,
                    }}}),
    _builtin(
        "patch_truncated_cp_915", "Microstrip & Patch",
        "Truncated-Corner CP Patch · 915 MHz (RFID / LoRa)",
        "Truncated-Corner Single-Feed CP Patch · 915 MHz (RHCP)",
        "3D RWG · RHCP · AR 0.5 dB",
        "Single-feed square air-suspended patch (149×149 mm, h = 9.5 mm over "
        "260×260 mm ground) with two opposite 22 mm diagonal corner chamfers "
        "splitting TM10/TM01 into quadrature — pure boresight RHCP (+9.2 dBic, "
        "AR ~0.5 dB, XPD > 30 dB, SWR ~1.6).",
        {"template": "surface", "freq_hz": 915.0e6,
         "kwargs": {"kind": "patch_truncated_cp", "zref_ohm": 50.0,
                    "params": {
                        "patch_size_m": 0.149,
                        "chamfer_m": 0.022,
                        "height_m": 0.0095,
                        "ground_size_m": 0.260,
                        "feed_offset_frac": 0.24,
                        "pol_sense": 1.0,
                        "n_patch": 5.0,
                    }}},
        default_pol="rhcp"),
    _builtin(
        "patch_seq_rot_2x2_5800", "Microstrip & Patch",
        "2×2 Sequential-Rotation CP Patch Array · 5.8 GHz",
        "2×2 Sequential-Rotation CP Patch Array · 5.8 GHz (RHCP)",
        "3D RWG · RHCP · AR < 0.1 dB",
        "2×2 planar array (34 mm pitch over 95×95 mm finite ground) of "
        "truncated-corner patches sequentially rotated 0°/90°/180°/270° with "
        "matching 0°/−90°/−180°/−270° phase steps — broadband cross-pol "
        "cancellation achieving AR < 0.1 dB across the sweep and +13.8 dBic.",
        {"template": "surface", "freq_hz": 5.8e9,
         "kwargs": {"kind": "patch_seq_rot_array", "zref_ohm": 50.0,
                    "params": {
                        "pitch_m": 0.034,
                        "patch_size_m": 0.0238,
                        "chamfer_m": 0.0035,
                        "height_m": 0.0022,
                        "ground_size_m": 0.095,
                        "feed_offset_frac": 0.22,
                        "pol_sense": 1.0,
                        "mesh_subdiv": 3.0,
                    }}},
        default_pol="rhcp"),
    _builtin(
        "radar_series_patch_1x8_77g", "Microstrip & Patch",
        "77 GHz Automotive Radar Series-Fed Patch Array (1×8)",
        "77 GHz Automotive Radar Series-Fed Patch Array (1×8, Tapered)",
        "3D RWG · 77 GHz · −20 dB SLL",
        "Linear 8-element standing-wave series-fed microstrip patch comb "
        "over a finite metallic ground plane (h = 0.13 mm) with Taylor-tapered "
        "patch widths — +14.9 dBi broadside fan-beam (HPBW ~11°), first "
        "sidelobes below −20 dB, and SWR ~1.40 at 77 GHz.",
        {"template": "surface", "freq_hz": 77.0e9,
         "kwargs": {"kind": "radar_series_patch", "zref_ohm": 50.0,
                    "params": {
                        "n_elements": 8.0,
                        "patch_l_m": 0.00175,
                        "max_patch_w_m": 0.00230,
                        "pitch_m": 0.00325,
                        "line_w_m": 0.00022,
                        "height_m": 0.00013,
                        "ground_w_m": 0.0065,
                        "taper_sll_db": 32.0,
                    }}}),
    # ---- Airborne & Radar Phased Array Reference Architectures (3D RWG) ---
    _builtin(
        "airborne_wx_radar_xband", "Phased Arrays",
        "X-Band Weather Radar Circular AESA (9.375 GHz)",
        "X-Band Airborne Weather Radar Circular AESA (9.375 GHz)",
        "3D RWG · 37-El Circular Taylor −32 dB",
        "3-ring circular hexagonal AESA (37 dual-feed RHCP/LHCP patch elements, "
        "17.5 mm pitch = 0.55λ) with exact 2D circular Taylor illumination "
        "(SLL = −32 dB, n̄ = 5) for weather-radar ground-clutter suppression — "
        "+19.9 dBi pencil beam (+19.7 dBic RHCP), SLL ~−27 dB (vs −17.5 dB "
        "uniform), and 50 Ω inset SWR 1.06–1.41 across subdiv 2–3.",
        {"template": "surface", "freq_hz": 9.375e9,
         "kwargs": {"kind": "hex_patch_aesa", "zref_ohm": 50.0,
                    "params": {
                        "n_rings": 3.0,
                        "pitch_m": 0.0175,
                        "patch_size_m": 0.01395,
                        "height_m": 0.00115,
                        "feed_offset_frac": 0.38,
                        "steer_theta_deg": 0.0,
                        "steer_phi_deg": 0.0,
                        "beam_sep_deg": 0.0,
                        "pol_sense": 1.0,
                        "taper_db": 0.0,
                        "taylor_sll_db": 32.0,
                        "taylor_nbar": 5.0,
                        "monopulse_mode": 0.0,
                        "chassis_depth_m": 0.0,
                        "mesh_subdiv": 2.0,
                    }}},
        default_pol="rhcp"),
    _builtin(
        "airborne_fuselage_satcom_ku", "Phased Arrays",
        "Ku-Band Fuselage Satcom AESA · 60° Scan",
        "Airborne Ku-Band Fuselage Satcom AESA (Low-Profile)",
        "3D RWG · 37-El · 60° Wide Scan",
        "Low-profile fuselage-mounted 37-element circular hexagonal CP AESA "
        "(13.0 mm pitch = 0.52λ) with a 4 mm conductive fuselage skirt, steered "
        "to θ₀ = 60° off zenith for roll/pitch satcom tracking — grating-lobe-"
        "free +18.1 dBi scanned beam (vs +20.3 dBi, SWR 1.21–1.36 at broadside) "
        "demonstrating scan-loss roll-off and active scan impedance drift.",
        {"template": "surface", "freq_hz": 11.95e9,
         "kwargs": {"kind": "hex_patch_aesa", "zref_ohm": 50.0,
                    "params": {
                        "n_rings": 3.0,
                        "pitch_m": 0.0130,
                        "patch_size_m": 0.01045,
                        "height_m": 0.00105,
                        "feed_offset_frac": 0.38,
                        "steer_theta_deg": 60.0,
                        "steer_phi_deg": 0.0,
                        "beam_sep_deg": 0.0,
                        "pol_sense": 1.0,
                        "taper_db": 0.0,
                        "taylor_sll_db": 20.0,
                        "taylor_nbar": 4.0,
                        "monopulse_mode": 0.0,
                        "chassis_depth_m": 0.004,
                        "mesh_subdiv": 2.0,
                    }}},
        default_pol="rhcp"),
    _builtin(
        "uav_conformal_cyl_patch_5800", "Microstrip & Patch",
        "Conformal Cylindrical Patch Array · 4-El (5.8 GHz)",
        "Conformal Cylindrical Patch Array · 4-El (5.8 GHz, UAV)",
        "3D RWG · Curved R=120 mm · Phase Comp",
        "Four curved metallic patches conformed onto a cylindrical UAV fuselage "
        "shell (R_cyl = 120 mm, Δφ = 21°, air height h = 2.5 mm) with radial "
        "inset feed probes and geometric curvature path-length phase "
        "compensation — +13.4 dBi broadside beam (+4.85 dB gain recovery over "
        "uncompensated phases) and SWR 1.17 at 5.80 GHz.",
        {"template": "surface", "freq_hz": 5.80e9,
         "kwargs": {"kind": "conformal_cyl_patch", "zref_ohm": 50.0,
                    "params": {
                        "n_elements": 4.0,
                        "cyl_radius_m": 0.120,
                        "angular_pitch_deg": 21.0,
                        "patch_arc_m": 0.0230,
                        "patch_w_m": 0.0268,
                        "height_m": 0.0025,
                        "phase_comp": 1.0,
                        "steer_theta_deg": 0.0,
                        "mesh_subdiv": 3.0,
                    }}}),
    _builtin(
        "radar_monopulse_xband_aesa", "Phased Arrays",
        "X-Band Monopulse Radar AESA (Σ/Δ, 10 GHz)",
        "X-Band Circular Radar AESA (Monopulse Σ/Δ, Taylor −35 dB)",
        "3D RWG · 37-El · Σ / Δaz / Δel",
        "37-element circular hexagonal X-band radar AESA (16.0 mm pitch = "
        "0.53λ) with ultra-low-sidelobe circular Taylor −35 dB (n̄ = 6) "
        "illumination and switchable monopulse Sum (Σ, +19.5 dBi, SLL −29 dB, "
        "50 Ω inset SWR 1.10–1.48) and Difference modes (Δ_az > 34 dB and "
        "Δ_el > 31 dB boresight tracking nulls).",
        {"template": "surface", "freq_hz": 10.0e9,
         "kwargs": {"kind": "hex_patch_aesa", "zref_ohm": 50.0,
                    "params": {
                        "n_rings": 3.0,
                        "pitch_m": 0.0160,
                        "patch_size_m": 0.01305,
                        "height_m": 0.0010,
                        "feed_offset_frac": 0.36,
                        "steer_theta_deg": 0.0,
                        "steer_phi_deg": 0.0,
                        "beam_sep_deg": 0.0,
                        "pol_sense": 0.0,
                        "taper_db": 0.0,
                        "taylor_sll_db": 35.0,
                        "taylor_nbar": 6.0,
                        "monopulse_mode": 0.0,
                        "chassis_depth_m": 0.0,
                        "mesh_subdiv": 2.0,
                    }}}),
    _builtin(
        "vivaldi_eggcrate_dualpol_uwb", "Driven Arrays",
        "Dual-Pol Vivaldi Egg-Crate Array (6–18 GHz)",
        "Dual-Pol Vivaldi Notch Array (Egg-Crate, 6–18 GHz)",
        "3D RWG · 3×3 Dual-Pol · 3:1 UWB",
        "Watertight orthogonal intersecting (\"egg-crate\") 3×3 lattice of "
        "exponentially flared metallic Vivaldi notch blades (11.5 mm pitch = "
        "0.46λ at 12 GHz) backed by a shorted rear cavity — broadband dual-"
        "polarized (V / H / ±45° / RHCP / LHCP) operation from 6 to 18 GHz "
        "with SWR 1.79 (100 Ω) and +14.6 dBi (+30 dB X-pol) at 12 GHz.",
        {"template": "surface", "freq_hz": 12.0e9,
         "kwargs": {"kind": "vivaldi_eggcrate", "zref_ohm": 100.0,
                    "params": {
                        "nx": 3.0,
                        "ny": 3.0,
                        "pitch_m": 0.0115,
                        "flare_len_m": 0.028,
                        "mouth_w_m": 0.01035,
                        "throat_w_m": 0.0006,
                        "back_len_m": 0.0040,
                        "exp_rate": 3.6,
                        "pol_mode": 3.0,
                        "steer_theta_deg": 0.0,
                        "steer_phi_deg": 0.0,
                        "n_axial": 6.0,
                    }}},
        default_pol="rhcp"),
    _builtin(
        "adaptive_null_steering_array", "Phased Arrays",
        "Adaptive Null-Steering Array · 8-El (2.45 GHz)",
        "Adaptive Null-Steering Array (Interference Suppression)",
        "3D RWG · 8-El LCMV · −48 dB Null",
        "8-element linear 3D microstrip patch array (68 mm pitch over a "
        "continuous finite ground plane, 8 integral RWG ports for Multi-Port / "
        "MIMO) driven with closed-form LCMV complex weights — holds a +16.1 dBi "
        "broadside beam (only 0.30 dB loss, SWR 1.22) while placing a −48 dB "
        "spatial interference null at θ_null = +28°.",
        {"template": "surface", "freq_hz": 2.45e9,
         "kwargs": {"kind": "adaptive_null_array", "zref_ohm": 50.0,
                    "params": {
                        "n_elements": 8.0,
                        "pitch_m": 0.068,
                        "patch_l_m": 0.055,
                        "patch_w_m": 0.064,
                        "height_m": 0.0050,
                        "steer_theta_deg": 0.0,
                        "null_theta_deg": 28.0,
                        "null_enable": 1.0,
                        "taper_db": 0.0,
                        "mesh_subdiv": 3.0,
                    }}}),
    # ---- Corporate Feed Networks & Power Dividers (3D RWG) ---------------
    _builtin(
        "patch_corp_1x4_5800", "Microstrip & Patch",
        "1×4 Corporate-Fed Patch Array · 5.8 GHz (H-Tree)",
        "1×4 Corporate-Fed Microstrip Patch Array · 5.8 GHz (Binary H-Tree)",
        "3D RWG · Single 50 Ω Feed · SWR 1.35",
        "Single-port 1×4 planar microstrip patch array driven through a physical "
        "equal-path binary H-tree corporate feed network (50 Ω trunk → 70.7 Ω "
        "T-junction branches → λ/4 impedance transformers) over a finite ground "
        "plane — +16.3 dBi broadside beam, F/B 22.6 dB, and SWR 1.35 at 5.8 GHz.",
        {"template": "surface", "freq_hz": 5.8e9,
         "kwargs": {"kind": "patch_corp_array", "zref_ohm": 50.0,
                    "params": {
                        "layout": 1.0,
                        "patch_l_m": 0.02419,
                        "patch_w_m": 0.02584,
                        "pitch_x_m": 0.03722,
                        "pitch_y_m": 0.04652,
                        "qwt_len_m": 0.01241,
                        "line_w_m": 0.00680,
                        "qwt_w_m": 0.00200,
                        "height_m": 0.00140,
                        "ground_pad_m": 0.01292,
                    }}}),
    _builtin(
        "corp_divider_1to2_5800", "Microstrip & Patch",
        "1-to-2 Corporate Power Divider · 5.8 GHz (3-Port)",
        "1-to-2 Microstrip Corporate Power Divider · 5.8 GHz (λ/4 T-Junction, 3-Port)",
        "3D RWG · 3-Port S-Params · −3.2 dB Split",
        "Full-wave 3D microstrip 1-to-2 reactive corporate feed T-junction power "
        "divider with quarter-wave 70.7 Ω matching arms over a finite ground plane — "
        "evaluate with Multi-Port / S-Params: S11 ≈ −21 dB, S21 = S31 ≈ −3.2 dB, "
        "and < 0.2° phase balance at 5.8 GHz.",
        {"template": "surface", "freq_hz": 5.8e9,
         "kwargs": {"kind": "corporate_power_divider", "zref_ohm": 50.0,
                    "params": {
                        "n_ways": 2.0,
                        "qwt_len_m": 0.01292,
                        "branch_pitch_m": 0.01551,
                        "line_w_m": 0.00490,
                        "qwt_w_m": 0.00280,
                        "height_m": 0.00100,
                        "ground_pad_m": 0.01137,
                    }}}),
    _builtin(
        "corp_divider_1to4_5800", "Microstrip & Patch",
        "1-to-4 Corporate Feed Network · 5.8 GHz (5-Port)",
        "1-to-4 Microstrip Corporate Power Divider Tree · 5.8 GHz (5-Port)",
        "3D RWG · 5-Port S-Params · −6.3 dB Split",
        "Two-stage binary 1-to-4 microstrip corporate feed network (50 Ω input → "
        "two 70.7 Ω λ/4 split stages → four equal-path 50 Ω output ports) solved "
        "in full-wave 3D RWG — S11 ≈ −17 dB and S21..S51 ≈ −6.3 dB with < 3° "
        "phase spread at 5.8 GHz.",
        {"template": "surface", "freq_hz": 5.8e9,
         "kwargs": {"kind": "corporate_power_divider", "zref_ohm": 50.0,
                    "params": {
                        "n_ways": 4.0,
                        "qwt_len_m": 0.01292,
                        "branch_pitch_m": 0.01137,
                        "line_w_m": 0.00490,
                        "qwt_w_m": 0.00280,
                        "height_m": 0.00100,
                        "ground_pad_m": 0.01137,
                    }}}),
    # ---- Native Dielectric & Planar Substrate MoM (AFB-15) ---------------
    _builtin(
        "rogers5880_patch_2450", "Dielectric & PCB Substrates",
        "Rogers RT/duroid 5880 Patch · 2.45 GHz (2.5D MoM)",
        "2.45 GHz Inset-Fed Microstrip Patch on Rogers RT/duroid 5880 (εr = 2.2)",
        "2.5D Substrate MoM · εr=2.2 · SWR 1.10 · 7.1 dBi",
        "Canonical Balanis §14.2 / Carver & Mink inset-fed microstrip patch on "
        "1.575 mm Rogers RT/duroid 5880 laminate (εr = 2.20, tan δ = 0.0009), "
        "solved natively with full-wave 2.5D multilayer grounded-slab MPIE "
        "including TM₀ surface-wave and dielectric loss accounting (~7.1 dBi, SWR 1.10).",
        {"template": "surface", "freq_hz": 2450.0e6,
         "kwargs": {"kind": "patch_inset_substrate", "ground_mode": "perfect", "zref_ohm": 50.0,
                    "params": {
                        "patch_l_m": 0.04062,
                        "patch_w_m": 0.04840,
                        "height_m": 0.001575,
                        "inset_depth_m": 0.01180,
                        "inset_gap_m": 0.00120,
                        "feed_line_w_m": 0.00480,
                        "feed_line_l_m": 0.00500,
                        "nx_patch": 18.0,
                        "ny_patch": 10.0,
                    },
                    "substrate": {
                        "model": "multilayer_25d",
                        "material": "rogers_rt5880",
                        "layers": [
                            {
                                "thickness_m": 0.001575,
                                "eps_r": 2.2,
                                "tan_delta": 0.0009,
                                "mu_r": 1.0,
                            }
                        ],
                    }}}),
    _builtin(
        "fr4_patch_5800", "Dielectric & PCB Substrates",
        "FR-4 PCB Microstrip Patch · 5.8 GHz (2.5D MoM)",
        "5.8 GHz Inset-Fed Microstrip Patch on Lossy FR-4 High-Freq (εr = 4.2, tan δ = 0.025)",
        "2.5D Substrate MoM · FR-4 HF εr=4.2 · SWR 1.02",
        "5.8 GHz ISM inset-fed PCB patch on 0.80 mm FR-4 High-Freq laminate "
        "(εr = 4.20, tan δ = 0.025) solved via full-wave 2.5D multilayer MPIE — "
        "demonstrates realistic high-frequency FR-4 dielectric loss efficiency (~35%) "
        "and gain drop (~1.9 dBi) compared to low-loss PTFE/Rogers laminates.",
        {"template": "surface", "freq_hz": 5800.0e6,
         "kwargs": {"kind": "patch_inset_substrate", "ground_mode": "perfect", "zref_ohm": 50.0,
                    "params": {
                        "patch_l_m": 0.01251,
                        "patch_w_m": 0.01570,
                        "height_m": 0.00080,
                        "inset_depth_m": 0.00285,
                        "inset_gap_m": 0.00050,
                        "feed_line_w_m": 0.00150,
                        "feed_line_l_m": 0.00250,
                        "nx_patch": 18.0,
                        "ny_patch": 10.0,
                    },
                    "substrate": {
                        "model": "multilayer_25d",
                        "material": "fr4_high_freq",
                        "layers": [
                            {
                                "thickness_m": 0.00080,
                                "eps_r": 4.2,
                                "tan_delta": 0.025,
                                "mu_r": 1.0,
                            }
                        ],
                    }}}),
    _builtin(
        "ro3003_mmwave_patch_28ghz", "Dielectric & PCB Substrates",
        "Rogers RO3003 5G mmWave Patch · 28 GHz (2.5D MoM)",
        "28 GHz 5G FR2 mmWave Microstrip Patch on Rogers RO3003 (0.254 mm, εr = 3.0)",
        "2.5D MoM · RO3003 εr=3.0 · SWR 1.02 · 5.5 dBi",
        "28.0 GHz 5G n257/n261 mmWave inset-fed microstrip patch on 10-mil (0.254 mm) "
        "Rogers RO3003 ceramic-filled PTFE laminate (εr = 3.00, tan δ = 0.0010, rated "
        "to 77 GHz). Full-wave 2.5D grounded-slab MPIE yields SWR 1.02, 5.5 dBi broadside "
        "gain, and ~68% efficiency including TM₀ surface-wave loss.",
        {"template": "surface", "freq_hz": 28000.0e6,
         "kwargs": {"kind": "patch_inset_substrate", "ground_mode": "perfect", "zref_ohm": 50.0,
                    "params": {
                        "patch_l_m": 0.003013,
                        "patch_w_m": 0.00379,
                        "height_m": 0.000254,
                        "inset_depth_m": 0.000736,
                        "inset_gap_m": 0.00015,
                        "feed_line_w_m": 0.00064,
                        "feed_line_l_m": 0.00128,
                        "nx_patch": 18.0,
                        "ny_patch": 10.0,
                    },
                    "substrate": {
                        "model": "multilayer_25d",
                        "material": "rogers_ro3003",
                        "layers": [
                            {
                                "thickness_m": 0.000254,
                                "eps_r": 3.0,
                                "tan_delta": 0.001,
                                "mu_r": 1.0,
                            }
                        ],
                    }}}),
    _builtin(
        "ro3010_gps_patch_1575", "Dielectric & PCB Substrates",
        "Rogers RO3010 Compact GPS L1 Patch · 1.575 GHz (2.5D MoM)",
        "1.575 GHz Miniaturized GPS L1 Patch on High-Dk Rogers RO3010 (εr = 10.2)",
        "2.5D MoM · High-Dk εr=10.2 · SWR 1.12 · 3.4 dBi",
        "Compact 1575.42 MHz GPS L1 inset-fed patch miniaturized to 29.6 mm length "
        "(~3× smaller than an air patch) on 50-mil (1.27 mm) high-permittivity Rogers "
        "RO3010 ceramic-PTFE laminate (εr = 10.20, tan δ = 0.0022). Demonstrates classic "
        "high-Dk size reduction vs gain/efficiency trade-off (~3.4 dBi, η ≈ 60%, SWR 1.12).",
        {"template": "surface", "freq_hz": 1575.42e6,
         "kwargs": {"kind": "patch_inset_substrate", "ground_mode": "perfect", "zref_ohm": 50.0,
                    "params": {
                        "patch_l_m": 0.029642,
                        "patch_w_m": 0.04021,
                        "height_m": 0.00127,
                        "inset_depth_m": 0.012061,
                        "inset_gap_m": 0.00064,
                        "feed_line_w_m": 0.00161,
                        "feed_line_l_m": 0.00417,
                        "nx_patch": 18.0,
                        "ny_patch": 10.0,
                    },
                    "substrate": {
                        "model": "multilayer_25d",
                        "material": "rogers_ro3010",
                        "layers": [
                            {
                                "thickness_m": 0.00127,
                                "eps_r": 10.2,
                                "tan_delta": 0.0022,
                                "mu_r": 1.0,
                            }
                        ],
                    }}}),
    _builtin(
        "faf4d_xband_patch_10ghz", "Dielectric & PCB Substrates",
        "GOST FAF-4D X-Band Patch · 10 GHz (2.5D MoM)",
        "10 GHz X-Band Inset-Fed Microstrip Patch on GOST PTFE FAF-4D (εr = 2.5)",
        "2.5D MoM · FAF-4D εr=2.5 · SWR 1.01 · 6.5 dBi",
        "10.0 GHz X-Band radar/comms inset-fed microstrip patch on 0.50 mm GOST "
        "FAF-4D reinforced PTFE laminate (εr = 2.50, tan δ = 0.0010, rated to 30 GHz). "
        "Low dielectric loss and thin slab yield high radiation efficiency (~80%), "
        "6.5 dBi broadside gain, and SWR 1.01.",
        {"template": "surface", "freq_hz": 10000.0e6,
         "kwargs": {"kind": "patch_inset_substrate", "ground_mode": "perfect", "zref_ohm": 50.0,
                    "params": {
                        "patch_l_m": 0.009311,
                        "patch_w_m": 0.01133,
                        "height_m": 0.0005,
                        "inset_depth_m": 0.002512,
                        "inset_gap_m": 0.00034,
                        "feed_line_w_m": 0.00142,
                        "feed_line_l_m": 0.00284,
                        "nx_patch": 18.0,
                        "ny_patch": 10.0,
                    },
                    "substrate": {
                        "model": "multilayer_25d",
                        "material": "faf_4d",
                        "layers": [
                            {
                                "thickness_m": 0.0005,
                                "eps_r": 2.5,
                                "tan_delta": 0.001,
                                "mu_r": 1.0,
                            }
                        ],
                    }}}),
    _builtin(
        "multilayer_radome_patch_2450", "Dielectric & PCB Substrates",
        "2-Layer Embedded PCB Patch + ABS Radome · 2.45 GHz (2.5D MoM)",
        "2.45 GHz 2-Layer Embedded RO4003C Patch with 1.5 mm ABS Radome Superstrate",
        "2-Layer 2.5D MoM · RO4003C + ABS · SWR 1.04 · 5.1 dBi",
        "True multi-layer embedded PCB patch antenna: copper radiator at z = 1.524 mm "
        "on Rogers RO4003C (L1: εr = 3.55, tan δ = 0.0027) buried beneath a 1.50 mm "
        "weatherproof ABS radome superstrate (L2: εr = 2.75, tan δ = 0.0080). Solved via "
        "exact embedded-elevation 2.5D multilayer MPIE (SWR 1.04, 5.1 dBi, η ≈ 66%).",
        {"template": "surface", "freq_hz": 2450.0e6,
         "kwargs": {"kind": "patch_inset_substrate", "ground_mode": "perfect", "zref_ohm": 50.0,
                    "params": {
                        "patch_l_m": 0.03128,
                        "patch_w_m": 0.03909,
                        "height_m": 0.001524,
                        "inset_depth_m": 0.00855,
                        "inset_gap_m": 0.00117,
                        "feed_line_w_m": 0.00319,
                        "feed_line_l_m": 0.00637,
                        "nx_patch": 18.0,
                        "ny_patch": 10.0,
                    },
                    "substrate": {
                        "model": "multilayer_25d",
                        "material": "rogers_ro4003c",
                        "layers": [
                            {
                                "name": "rogers_ro4003c",
                                "thickness_m": 0.001524,
                                "eps_r": 3.55,
                                "tan_delta": 0.0027,
                                "mu_r": 1.0,
                            },
                            {
                                "name": "abs_radome",
                                "thickness_m": 0.0015,
                                "eps_r": 2.75,
                                "tan_delta": 0.008,
                                "mu_r": 1.0,
                            },
                        ],
                    }}}),
    _builtin(
        "stacked_dual_pcb_patch_5800", "Dielectric & PCB Substrates",
        "Dual-PCB Stacked Parasitic Patch · 5.8 GHz (3-Layer 2.5D MoM)",
        "5.8 GHz Dual-PCB Wideband Stacked Patch (RO4350B + Air Spacer + RT5880)",
        "3-Layer Dual-PCB 2.5D MoM · SWR 1.06 · 8.0 dBi · η 88%",
        "Multi-PCB wideband stacked parasitic patch antenna across a 3-layer stackup: "
        "bottom driven inset-fed patch on 0.508 mm Rogers RO4350B (L1, εr = 3.66, z = 0.508 mm), "
        "2.40 mm air/standoff cavity spacer (L2, εr = 1.0), and upper EM-coupled parasitic "
        "patch etched face-down on 0.508 mm Rogers RT/duroid 5880 radome PCB (L3, z = 2.908 mm). "
        "Boosts gain to 8.0 dBi, efficiency to 88%, and 2:1 SWR bandwidth ~4× over single PCB.",
        {"template": "surface", "freq_hz": 5800.0e6,
         "kwargs": {"kind": "patch_stacked_substrate", "ground_mode": "perfect", "zref_ohm": 50.0,
                    "params": {
                        "patch_l_m": 0.01285,
                        "patch_w_m": 0.01750,
                        "height_m": 0.000508,
                        "par_l_m": 0.01664,
                        "par_w_m": 0.02150,
                        "spacer_h_m": 0.00240,
                        "inset_depth_m": 0.00125,
                        "inset_gap_m": 0.00045,
                        "feed_line_w_m": 0.00110,
                        "feed_line_l_m": 0.00250,
                        "nx_patch": 12.0,
                        "ny_patch": 8.0,
                    },
                    "substrate": {
                        "model": "multilayer_25d",
                        "material": "rogers_ro4350b",
                        "layers": [
                            {
                                "name": "rogers_ro4350b",
                                "thickness_m": 0.000508,
                                "eps_r": 3.66,
                                "tan_delta": 0.0037,
                                "mu_r": 1.0,
                            },
                            {
                                "name": "air",
                                "thickness_m": 0.0024,
                                "eps_r": 1.0,
                                "tan_delta": 0.0,
                                "mu_r": 1.0,
                            },
                            {
                                "name": "rogers_rt5880",
                                "thickness_m": 0.000508,
                                "eps_r": 2.2,
                                "tan_delta": 0.0009,
                                "mu_r": 1.0,
                            },
                        ],
                    }}}),
    _builtin(
        "satcom_ku_dual_pcb_array_12ghz", "Dielectric & PCB Substrates",
        "Ku-Band Satcom 2×2 Dual-PCB RHCP Array · 12.25 GHz (3-Layer)",
        "12.25 GHz Ku-Band Satcom Terminal 2×2 Dual-PCB Stacked RHCP Array",
        "3-Layer Dual-PCB · 12.9 dBic RHCP · AR 0.02 dB · SWR 1.03",
        "Compact 12.25 GHz Ku-Band LEO/GEO satcom terminal 2×2 dual-PCB stacked "
        "RHCP subarray: bottom dual-probe driven PCB on 0.381 mm Rogers RO4350B "
        "(L1, εr = 3.66), 1.50 mm air cavity spacer (L2), and upper parasitic "
        "radiators beneath a 0.254 mm Rogers RT/duroid 5880 radome PCB (L3, εr = 2.2). "
        "Delivers 12.9 dBic RHCP, AR = 0.02 dB, 93% efficiency, and SWR 1.03.",
        {"template": "surface", "freq_hz": 12250.0e6,
         "kwargs": {"kind": "stacked_patch_array", "ground_mode": "perfect", "zref_ohm": 50.0,
                    "params": {
                        "nx": 2.0,
                        "ny": 2.0,
                        "pitch_m": 0.0145,
                        "lower_patch_m": 0.006138,
                        "upper_patch_m": 0.008295,
                        "h_lower_m": 0.000381,
                        "h_upper_m": 0.001881,
                        "feed_offset_frac": 0.3817,
                        "pol_sense": 1.0,
                        "mesh_subdiv": 3.0,
                    },
                    "substrate": {
                        "model": "multilayer_25d",
                        "material": "rogers_ro4350b",
                        "layers": [
                            {
                                "name": "rogers_ro4350b",
                                "thickness_m": 0.000381,
                                "eps_r": 3.66,
                                "tan_delta": 0.0037,
                                "mu_r": 1.0,
                            },
                            {
                                "name": "air",
                                "thickness_m": 0.0015,
                                "eps_r": 1.0,
                                "tan_delta": 0.0,
                                "mu_r": 1.0,
                            },
                            {
                                "name": "rogers_rt5880",
                                "thickness_m": 0.000254,
                                "eps_r": 2.2,
                                "tan_delta": 0.0009,
                                "mu_r": 1.0,
                            },
                        ],
                    }}},
        default_pol="rhcp"),
    _builtin(
        "satcom_ka_sotm_pcb_array_20ghz", "Dielectric & PCB Substrates",
        "Ka-Band SOTM Satcom 2×2 PCB Array + PTFE Radome · 20 GHz (2-Layer)",
        "20 GHz Ka-Band SOTM Flat-Panel Satcom 2×2 RHCP Array (TLY-5 + PTFE Radome)",
        "2-Layer 2.5D MoM · 12.5 dBic RHCP · AR 0.00 dB · SWR 1.21",
        "20.0 GHz Ka-Band Satcom-on-the-Move (SOTM) flat-panel 2×2 RHCP subarray "
        "printed on 10-mil (0.254 mm) Taconic TLY-5 PTFE laminate (L1, εr = 2.20, "
        "tan δ = 0.0009) protected by a 0.20 mm PTFE radome skin (L2, εr = 2.10). "
        "Achieves 12.5 dBic RHCP, AR = 0.00 dB, 95% radiation efficiency, and SWR 1.21.",
        {"template": "surface", "freq_hz": 20000.0e6,
         "kwargs": {"kind": "sotm_phased_array", "ground_mode": "perfect", "zref_ohm": 50.0,
                    "params": {
                        "nx": 2.0,
                        "ny": 2.0,
                        "pitch_m": 0.0085,
                        "patch_size_m": 0.004826,
                        "height_m": 0.000254,
                        "feed_offset_frac": 0.18,
                        "taylor_sll_db": 20.0,
                        "steer_theta_deg": 0.0,
                        "steer_phi_deg": 0.0,
                        "pol_sense": 1.0,
                        "mesh_subdiv": 3.0,
                    },
                    "substrate": {
                        "model": "multilayer_25d",
                        "material": "taconic_tly5",
                        "layers": [
                            {
                                "name": "taconic_tly5",
                                "thickness_m": 0.000254,
                                "eps_r": 2.2,
                                "tan_delta": 0.0009,
                                "mu_r": 1.0,
                            },
                            {
                                "name": "ptfe",
                                "thickness_m": 0.0002,
                                "eps_r": 2.1,
                                "tan_delta": 0.0002,
                                "mu_r": 1.0,
                            },
                        ],
                    }}},
        default_pol="rhcp"),
    _builtin(
        "satcom_lband_iridium_dual_pcb_1620", "Dielectric & PCB Substrates",
        "L-Band Iridium / Satcom Dual-PCB RHCP Patch · 1.62 GHz (3-Layer)",
        "1.62 GHz L-Band Satellite / Iridium Dual-PCB Stacked RHCP Patch (RO3006 + Air + RT5880)",
        "3-Layer Dual-PCB · 7.6 dBic RHCP · AR 1.2 dB · SWR 1.01",
        "Compact 1.62 GHz L-Band Iridium / Inmarsat / GNSS satcom terminal element "
        "combining a miniaturized 34.7 mm driven patch on 2.54 mm Rogers RO3006 "
        "(L1, εr = 6.15), a 7.0 mm air spacer cavity (L2), and a 62.4 mm parasitic "
        "patch beneath 1.575 mm Rogers RT/duroid 5880 (L3, εr = 2.2). Yields 7.6 dBic "
        "RHCP, AR = 1.22 dB, 89% efficiency, and SWR 1.01.",
        {"template": "surface", "freq_hz": 1620.0e6,
         "kwargs": {"kind": "stacked_patch_array", "ground_mode": "perfect", "zref_ohm": 50.0,
                    "params": {
                        "nx": 1.0,
                        "ny": 1.0,
                        "pitch_m": 0.09,
                        "lower_patch_m": 0.03468,
                        "upper_patch_m": 0.062352,
                        "h_lower_m": 0.00254,
                        "h_upper_m": 0.00954,
                        "feed_offset_frac": 0.3183,
                        "pol_sense": 1.0,
                        "mesh_subdiv": 3.0,
                    },
                    "substrate": {
                        "model": "multilayer_25d",
                        "material": "rogers_ro3006",
                        "layers": [
                            {
                                "name": "rogers_ro3006",
                                "thickness_m": 0.00254,
                                "eps_r": 6.15,
                                "tan_delta": 0.002,
                                "mu_r": 1.0,
                            },
                            {
                                "name": "air",
                                "thickness_m": 0.007,
                                "eps_r": 1.0,
                                "tan_delta": 0.0,
                                "mu_r": 1.0,
                            },
                            {
                                "name": "rogers_rt5880",
                                "thickness_m": 0.001575,
                                "eps_r": 2.2,
                                "tan_delta": 0.0009,
                                "mu_r": 1.0,
                            },
                        ],
                    }}},
        default_pol="rhcp"),
    _builtin(
        "fpv_58ghz_dual_pcb_cp_array", "Dielectric & PCB Substrates",
        "5.8 GHz FPV Goggles 2×2 RHCP Array + ABS Radome (2-Layer)",
        "5.8 GHz FPV Goggles 2×2 Sequential-Rotation RHCP Array (RO4003C + ABS Radome)",
        "2-Layer 2.5D MoM · 10.6 dBic RHCP · AR 0.00 dB · SWR 1.01",
        "High-gain 5.8 GHz FPV goggles / ground-station 2×2 sequential-rotation RHCP "
        "truncated-corner patch array on 0.813 mm Rogers RO4003C (L1, εr = 3.55) "
        "sealed beneath a 0.50 mm molded ABS protective radome (L2, εr = 2.75). "
        "Delivers 10.6 dBic RHCP, AR = 0.00 dB, 72% efficiency, and SWR 1.01.",
        {"template": "surface", "freq_hz": 5800.0e6,
         "kwargs": {"kind": "patch_seq_rot_array", "ground_mode": "perfect", "zref_ohm": 50.0,
                    "params": {
                        "pitch_m": 0.032,
                        "patch_size_m": 0.013046,
                        "chamfer_m": 0.001793,
                        "height_m": 0.000813,
                        "ground_size_m": 0.08,
                        "feed_offset_frac": 0.2523,
                        "pol_sense": 1.0,
                        "mesh_subdiv": 3.0,
                    },
                    "substrate": {
                        "model": "multilayer_25d",
                        "material": "rogers_ro4003c",
                        "layers": [
                            {
                                "name": "rogers_ro4003c",
                                "thickness_m": 0.000813,
                                "eps_r": 3.55,
                                "tan_delta": 0.0027,
                                "mu_r": 1.0,
                            },
                            {
                                "name": "abs_radome",
                                "thickness_m": 0.0005,
                                "eps_r": 2.75,
                                "tan_delta": 0.008,
                                "mu_r": 1.0,
                            },
                        ],
                    }}},
        default_pol="rhcp"),
    _builtin(
        "fpv_58ghz_cp_radome_patch", "Dielectric & PCB Substrates",
        "5.8 GHz FPV Compact RHCP Patch + ABS Radome (2-Layer)",
        "5.8 GHz FPV Single-Element Truncated-Corner RHCP Patch (RT5880 + ABS Radome)",
        "2-Layer 2.5D MoM · 6.8 dBic RHCP · AR 0.01 dB · SWR 1.23",
        "Ultra-compact 5.8 GHz FPV goggles / receiver single-feed truncated-corner "
        "RHCP patch (16.3 mm square) on 0.787 mm Rogers RT/duroid 5880 (L1, εr = 2.20) "
        "under a 0.75 mm ABS radome cover (L2, εr = 2.75). Simultaneously matched for "
        "circular polarization purity (AR = 0.01 dB, 6.8 dBic RHCP, η = 83%) and SWR 1.23.",
        {"template": "surface", "freq_hz": 5800.0e6,
         "kwargs": {"kind": "patch_truncated_cp", "ground_mode": "perfect", "zref_ohm": 50.0,
                    "params": {
                        "patch_size_m": 0.016299,
                        "chamfer_m": 0.001739,
                        "height_m": 0.000787,
                        "ground_size_m": 0.036,
                        "feed_offset_frac": 0.2194,
                        "pol_sense": 1.0,
                        "n_patch": 5.0,
                    },
                    "substrate": {
                        "model": "multilayer_25d",
                        "material": "rogers_rt5880",
                        "layers": [
                            {
                                "name": "rogers_rt5880",
                                "thickness_m": 0.000787,
                                "eps_r": 2.2,
                                "tan_delta": 0.0009,
                                "mu_r": 1.0,
                            },
                            {
                                "name": "abs_radome",
                                "thickness_m": 0.00075,
                                "eps_r": 2.75,
                                "tan_delta": 0.008,
                                "mu_r": 1.0,
                            },
                        ],
                    }}},
        default_pol="rhcp"),
    _builtin(
        "uav_915mhz_elrs_dual_pcb_cp", "Dielectric & PCB Substrates",
        "915 MHz UAV / ELRS Dual-PCB Stacked RHCP Patch (3-Layer)",
        "915 MHz Long-Range UAV / ELRS Ground-Station Dual-PCB RHCP Patch (FR-4 + Air + FR-4)",
        "3-Layer Dual-PCB · 6.2 dBic RHCP · 902–928 MHz SWR<1.62",
        "Low-cost 915 MHz UAV telemetry / ExpressLRS / Crossfire ground-station "
        "dual-PCB stacked RHCP patch: bottom driven PCB on 4.8 mm FR-4 (L1, εr = 4.4), "
        "16.0 mm standoff air cavity (L2) lifting the radiating mode out of lossy FR-4, "
        "and upper parasitic patch on 0.80 mm FR-4 radome PCB (L3). Covers the entire "
        "902–928 MHz ISM band under SWR < 1.62 (6.2 dBic RHCP, AR = 1.34 dB, η = 67%).",
        {"template": "surface", "freq_hz": 915.0e6,
         "kwargs": {"kind": "stacked_patch_array", "ground_mode": "perfect", "zref_ohm": 50.0,
                    "params": {
                        "nx": 1.0,
                        "ny": 1.0,
                        "pitch_m": 0.16,
                        "lower_patch_m": 0.07455,
                        "upper_patch_m": 0.11456,
                        "h_lower_m": 0.0048,
                        "h_upper_m": 0.0208,
                        "feed_offset_frac": 0.3185,
                        "pol_sense": 1.0,
                        "mesh_subdiv": 3.0,
                    },
                    "substrate": {
                        "model": "multilayer_25d",
                        "material": "fr4_standard",
                        "layers": [
                            {
                                "name": "fr4_standard",
                                "thickness_m": 0.0048,
                                "eps_r": 4.4,
                                "tan_delta": 0.02,
                                "mu_r": 1.0,
                            },
                            {
                                "name": "air",
                                "thickness_m": 0.016,
                                "eps_r": 1.0,
                                "tan_delta": 0.0,
                                "mu_r": 1.0,
                            },
                            {
                                "name": "fr4_standard",
                                "thickness_m": 0.0008,
                                "eps_r": 4.4,
                                "tan_delta": 0.02,
                                "mu_r": 1.0,
                            },
                        ],
                    }}},
        default_pol="rhcp"),
    _builtin(
        "alumina_dra_3500", "Dielectric & PCB Substrates",
        "Alumina Ceramic DRA · 3.5 GHz 5G (PMCHWT 3D)",
        "3.5 GHz 5G Alumina Cylindrical Dielectric Resonator Antenna (εr = 9.8)",
        "PMCHWT 3D MoM · Al₂O₃ εr=9.8 · SWR 1.11 · 5.8 dBi",
        "Compact 3.5 GHz 5G n78 cylindrical Alumina (Al₂O₃, εr = 9.8, tan δ = 0.0001) "
        "Dielectric Resonator Antenna excited by a sidewall coaxial probe over a PEC "
        "ground plane, solved via coupled PEC + PMCHWT (J_s, M_s) 3D dielectric MoM "
        "(broadside HEM₁₁δ peak ~5.8 dBi, SWR 1.11).",
        {"template": "surface", "freq_hz": 3500.0e6,
         "kwargs": {"kind": "dielectric_dra", "ground_mode": "perfect", "zref_ohm": 50.0,
                    "params": {
                        "dra_radius_m": 0.01135,
                        "dra_height_m": 0.02150,
                        "probe_height_m": 0.02060,
                        "probe_gap_m": 0.00040,
                        "probe_width_m": 0.00100,
                        "n_az": 16.0,
                        "n_z": 5.0,
                    },
                    "substrate": {
                        "model": "pmchwt_3d",
                        "material": "alumina_996",
                        "layers": [
                            {
                                "thickness_m": 0.02150,
                                "eps_r": 9.8,
                                "tan_delta": 0.0001,
                                "mu_r": 1.0,
                            }
                        ],
                    }}}),
]


# -- user preset store (full validated documents, JSON) ----------------


def default_user_presets_path() -> Path:
    if sys.platform == "darwin":
        return (Path.home() / "Library" / "Application Support" /
                "emfieldbench" / "presets.json")
    if sys.platform == "win32":
        base = os.environ.get("APPDATA")
        root = Path(base) if base else Path.home() / "AppData" / "Roaming"
        return root / "emfieldbench" / "presets.json"
    xdg = os.environ.get("XDG_CONFIG_HOME")
    root = Path(xdg) if xdg else Path.home() / ".config"
    return root / "emfieldbench" / "presets.json"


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
                    "Custom EMFieldBench design (full document)."),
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
        grp = USER_GROUP if item.get("is_user") else item.get("group", USER_GROUP)
        buckets.setdefault(grp, []).append(item)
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
