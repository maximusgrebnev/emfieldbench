"""Headless schematic & circuit-marker helpers for antenna feeds and loads.

Pure Python + NumPy (no PySide6/PyVista imports) so both the interactive
``AntennaCircuitWidget``, the 3D scene builders, and the modal wire editor
share the exact same pulse-to-position math, component symbols, and labels.
"""
from __future__ import annotations

import math
import re
from typing import Any

from ..formulation.loads import load_impedance, trap_self_resonance_hz

_PULSE_RE = re.compile(r"^([CBE])(-?[0-9]+)$")


def pulse_fraction(pulse: str, seg_count: int) -> tuple[float, int]:
    """Map an MMANA pulse code (e.g. ``'C0'``, ``'B+2'``, ``'E-1'``) to
    ``(t_frac, local_seg_index)`` along a wire of ``seg_count`` segments.

    ``t_frac`` lies in ``(0, 1)`` at the segment midpoint (``(local + 0.5) / n``).
    Out-of-range offsets are clamped for display only; solver guards still
    refuse out-of-range offsets during discretization.
    """
    n = max(1, int(seg_count))
    m = _PULSE_RE.fullmatch(str(pulse or "").strip())
    if not m:
        local = n // 2
        return ((local + 0.5) / n, local)
    code, off_s = m.groups()
    off = int(off_s)
    if code == "B":
        base = 0
    elif code == "E":
        base = n - 1
    else:
        base = n // 2
    local = max(0, min(n - 1, base + off))
    return ((local + 0.5) / n, local)


def format_pulse_human(pulse: str, lang: str = "en") -> str:
    """Human-readable description of a pulse code (e.g. ``'Center'``)."""
    ru = lang == "ru"
    m = _PULSE_RE.fullmatch(str(pulse or "").strip())
    if not m:
        return str(pulse or "")
    code, off_s = m.groups()
    off = int(off_s)
    base_lbl = {
        "C": "Центр" if ru else "Center",
        "B": "Начало" if ru else "Start",
        "E": "Конец" if ru else "End",
    }[code]
    if off == 0:
        return base_lbl
    return f"{base_lbl} {off:+d}"


def load_symbol_kind(kind: str, params: dict[str, Any] | None) -> str:
    """Pick the schematic symbol kind for a schema load dictionary."""
    k = str(kind or "rjx").lower()
    p = dict(params or {})
    if k == "rlc":
        r = abs(float(p.get("r_ohm", 0.0) or 0.0))
        l_h = abs(float(p.get("l_h", 0.0) or 0.0))
        c_f = abs(float(p.get("c_f", 0.0) or 0.0))
        nz_r, nz_l, nz_c = r > 1e-15, l_h > 1e-18, c_f > 1e-21
        count = int(nz_r) + int(nz_l) + int(nz_c)
        if count == 1:
            if nz_l:
                return "inductor"
            if nz_c:
                return "capacitor"
            return "resistor"
        return "rlc"
    if k == "trap":
        return "trap"
    if k == "rjx":
        r = float(p.get("r_ohm", 0.0) or 0.0)
        x = float(p.get("x_ohm", 0.0) or 0.0)
        if abs(x) < 1e-12 and r > 0.0:
            return "resistor"
        return "rjx"
    if k == "laplace":
        return "laplace"
    return "rjx"


def _fmt_val(v: float) -> str:
    if v == 0.0:
        return "0"
    av = abs(v)
    if av >= 100.0:
        return f"{v:.3g}"
    if av >= 1.0:
        return f"{v:.3g}"
    return f"{v:.2g}"


def _fmt_complex_ohm(z: complex, lang: str = "en") -> str:
    u = "Ом" if lang == "ru" else "Ω"
    re_s = _fmt_val(z.real)
    im = z.imag
    if abs(im) < 1e-6:
        return f"{re_s} {u}"
    if abs(z.real) < 1e-6:
        return f"{im:+.3g}j {u}"
    return f"{re_s}{im:+.3g}j {u}"


def _fmt_l(l_h: float, lang: str = "en") -> str:
    u_uh = "мкГн" if lang == "ru" else "µH"
    u_nh = "нГн" if lang == "ru" else "nH"
    u_mh = "мГн" if lang == "ru" else "mH"
    uh = l_h * 1e6
    if abs(uh) >= 1000.0:
        return f"{uh * 1e-3:.3g} {u_mh}"
    if abs(uh) >= 0.1:
        return f"{uh:.3g} {u_uh}"
    return f"{l_h * 1e9:.3g} {u_nh}"


def _fmt_c(c_f: float, lang: str = "en") -> str:
    u_pf = "пФ" if lang == "ru" else "pF"
    u_nf = "нФ" if lang == "ru" else "nF"
    pf = c_f * 1e12
    if abs(pf) >= 1000.0:
        return f"{pf * 1e-3:.3g} {u_nf}"
    return f"{pf:.3g} {u_pf}"


def format_source_short(
    idx: int, src: dict[str, Any], lang: str = "en"
) -> tuple[str, str]:
    """Return ``(refdes, value_str)`` for a feed source dict."""
    v = float(src.get("voltage_v", 1.0))
    ph = float(src.get("phase_deg", 0.0))
    v_u = "В" if lang == "ru" else "V"
    val = f"{v:g} {v_u}"
    if abs(ph) > 1e-6:
        val += f" ∠{ph:g}°"
    return (f"V{idx + 1}", val)


def format_load_short(
    idx: int,
    load: dict[str, Any],
    freq_hz: float,
    lang: str = "en",
) -> tuple[str, str, str]:
    """Return ``(refdes, short_val, z_text)`` for a lumped load dict."""
    kind = str(load.get("kind", "rjx")).lower()
    params = dict(load.get("params") or {})
    sym = load_symbol_kind(kind, params)
    u_ohm = "Ом" if lang == "ru" else "Ω"
    u_mhz = "МГц" if lang == "ru" else "MHz"
    u_uh = "мкГн" if lang == "ru" else "µH"
    u_pf = "пФ" if lang == "ru" else "pF"

    prefix_map = {
        "inductor": "L",
        "capacitor": "C",
        "resistor": "R",
        "rlc": "RLC",
        "trap": "T",
        "rjx": "Z",
        "laplace": "H",
    }
    refdes = f"{prefix_map.get(sym, 'Z')}{idx + 1}"

    # Evaluate Z(f) defensively
    z_str = ""
    if freq_hz > 0.0 and math.isfinite(freq_hz):
        try:
            z_val = load_impedance(kind, params, 2.0 * math.pi * float(freq_hz))
            z_str = _fmt_complex_ohm(z_val, lang=lang)
        except Exception:  # noqa: BLE001 — display fallback
            z_str = "∞"

    if sym == "inductor":
        short_val = _fmt_l(float(params.get("l_h", 0.0)), lang=lang)
    elif sym == "capacitor":
        short_val = _fmt_c(float(params.get("c_f", 0.0)), lang=lang)
    elif sym == "resistor":
        short_val = f"{_fmt_val(float(params.get('r_ohm', 0.0)))} {u_ohm}"
    elif sym == "trap":
        l_uh = float(params.get("l_uh", 0.0))
        c_pf = float(params.get("c_pf", 0.0))
        if l_uh > 0.0 and c_pf > 0.0:
            try:
                f0 = trap_self_resonance_hz(l_uh, c_pf) * 1e-6
                short_val = f"{f0:.3g} {u_mhz}"
            except Exception:  # noqa: BLE001
                short_val = f"{l_uh:g}{u_uh}/{c_pf:g}{u_pf}"
        else:
            short_val = f"{l_uh:g}{u_uh}/{c_pf:g}{u_pf}"
    elif sym == "rlc":
        parts = []
        r = float(params.get("r_ohm", 0.0) or 0.0)
        l_h = float(params.get("l_h", 0.0) or 0.0)
        c_f = float(params.get("c_f", 0.0) or 0.0)
        if abs(r) > 1e-12:
            parts.append(f"{_fmt_val(r)}{u_ohm}")
        if abs(l_h) > 1e-18:
            parts.append(_fmt_l(l_h, lang=lang).replace(" ", ""))
        if abs(c_f) > 1e-21:
            parts.append(_fmt_c(c_f, lang=lang).replace(" ", ""))
        short_val = "+".join(parts) or "RLC"
    elif sym == "rjx":
        r = float(params.get("r_ohm", 0.0) or 0.0)
        x = float(params.get("x_ohm", 0.0) or 0.0)
        short_val = _fmt_complex_ohm(complex(r, x), lang=lang)
    else:  # laplace
        short_val = z_str or "Z(s)"

    return (refdes, short_val, z_str)


def compute_circuit_markers(
    doc_dict: dict[str, Any] | None,
    *,
    freq_hz: float | None = None,
    lang: str = "en",
    live_wire_override: tuple[int, dict[str, float], dict[str, float]] | None = None,
) -> list[dict[str, Any]]:
    """Resolve all feed sources and lumped loads to 3D markers with labels."""
    if not doc_dict:
        return []
    ants = doc_dict.get("antennas") or []
    if not ants:
        return []
    meta = doc_dict.get("meta") or {}
    f_hz = float(freq_hz if freq_hz is not None else meta.get("freq_hz", 14.05e6))

    wire_by_id: dict[int, dict[str, Any]] = {}
    for a in ants:
        for w in a.get("wires") or []:
            wid = int(w["id"])
            wire_by_id[wid] = w

    markers: list[dict[str, Any]] = []

    def _wire_xyz_and_seg(
        wid: int,
    ) -> tuple[tuple[float, float, float], tuple[float, float, float], int] | None:
        w = wire_by_id.get(wid)
        if w is None:
            return None
        if live_wire_override is not None and int(live_wire_override[0]) == wid:
            p1, p2 = live_wire_override[1], live_wire_override[2]
        else:
            p1, p2 = w["p1"], w["p2"]
        seg = int(w.get("seg", 1) or 1)
        if seg <= 0:
            seg = 11
        return (
            (float(p1["x"]), float(p1["y"]), float(p1["z"])),
            (float(p2["x"]), float(p2["y"]), float(p2["z"])),
            seg,
        )

    for a in ants:
        for idx, src in enumerate(a.get("sources") or []):
            wid = int(src.get("wire", 1))
            ws = _wire_xyz_and_seg(wid)
            if ws is None:
                continue
            p1, p2, seg = ws
            pulse = str(src.get("pulse", "C0"))
            t_frac, local_seg = pulse_fraction(pulse, seg)
            xyz = (
                p1[0] + (p2[0] - p1[0]) * t_frac,
                p1[1] + (p2[1] - p1[1]) * t_frac,
                p1[2] + (p2[2] - p1[2]) * t_frac,
            )
            refdes, val_s = format_source_short(idx, src, lang=lang)
            markers.append({
                "element_type": "source",
                "index": idx,
                "wire_id": wid,
                "pulse": pulse,
                "pos_human": format_pulse_human(pulse, lang=lang),
                "local_seg": local_seg,
                "t_frac": t_frac,
                "xyz": xyz,
                "symbol_kind": "source",
                "refdes": refdes,
                "value_str": val_s,
                "z_str": "",
                "short_label": f"{refdes} · {val_s}",
            })

        for idx, ld in enumerate(a.get("loads") or []):
            wid = int(ld.get("wire", 1))
            ws = _wire_xyz_and_seg(wid)
            if ws is None:
                continue
            p1, p2, seg = ws
            pulse = str(ld.get("pulse", "C0"))
            t_frac, local_seg = pulse_fraction(pulse, seg)
            xyz = (
                p1[0] + (p2[0] - p1[0]) * t_frac,
                p1[1] + (p2[1] - p1[1]) * t_frac,
                p1[2] + (p2[2] - p1[2]) * t_frac,
            )
            sym = load_symbol_kind(str(ld.get("kind", "rjx")), ld.get("params"))
            refdes, val_s, z_s = format_load_short(idx, ld, f_hz, lang=lang)
            markers.append({
                "element_type": "load",
                "index": idx,
                "wire_id": wid,
                "pulse": pulse,
                "pos_human": format_pulse_human(pulse, lang=lang),
                "local_seg": local_seg,
                "t_frac": t_frac,
                "xyz": xyz,
                "symbol_kind": sym,
                "refdes": refdes,
                "value_str": val_s,
                "z_str": z_s,
                "short_label": f"{refdes} · {val_s}",
            })

    return markers


def circuit_summary_text(
    doc_dict: dict[str, Any] | None,
    *,
    freq_hz: float | None = None,
    lang: str = "en",
) -> str:
    """Short total summary strip for the Elements tab and modal editor."""
    ru = lang == "ru"
    if not doc_dict:
        return "Нет активной антенны" if ru else "No antenna loaded"
    ants = doc_dict.get("antennas") or []
    if not ants:
        return "Нет активной антенны" if ru else "No antenna loaded"
    ant = ants[0]
    wires = ant.get("wires") or []
    sources = ant.get("sources") or []
    loads = ant.get("loads") or []
    n_w = len(wires)
    n_s = len(sources)
    n_l = len(loads)
    active_w = {int(s.get("wire", 1)) for s in sources} | {
        int(ld.get("wire", 1)) for ld in loads
    }
    if ru:
        s_txt = (
            f"{n_s} ист."
            if n_s != 1
            else f"1 ист. ({float(sources[0].get('voltage_v', 1.0)):g} В)"
        )
        if n_s == 0:
            s_txt = "0 ист. (добавьте питание)"
    else:
        s_txt = (
            f"{n_s} Feeds"
            if n_s > 1
            else (
                f"1 Feed ({float(sources[0].get('voltage_v', 1.0)):g} V)"
                if n_s == 1
                else "0 Feeds (add feed)"
            )
        )

    if n_l == 0:
        l_txt = "0 нагрузок" if ru else "0 Loads"
    else:
        counts: dict[str, int] = {}
        for ld in loads:
            sym = load_symbol_kind(str(ld.get("kind", "rjx")), ld.get("params"))
            counts[sym] = counts.get(sym, 0) + 1
        names_en = {
            "inductor": "Coil",
            "capacitor": "Cap",
            "resistor": "R",
            "rlc": "RLC",
            "trap": "Trap",
            "rjx": "R+jX",
            "laplace": "Z(s)",
        }
        names_ru = {
            "inductor": "катуш.",
            "capacitor": "конд.",
            "resistor": "R",
            "rlc": "RLC",
            "trap": "трап",
            "rjx": "R+jX",
            "laplace": "Z(s)",
        }
        nmap = names_ru if ru else names_en
        breakdown = ", ".join(f"{c} {nmap.get(k, k)}" for k, c in counts.items())
        if ru:
            l_word = "нагрузка" if n_l == 1 else ("нагрузки" if 2 <= n_l <= 4 else "нагрузок")
            l_txt = f"{n_l} {l_word} ({breakdown})"
        else:
            l_word = "Load" if n_l == 1 else "Loads"
            l_txt = f"{n_l} {l_word} ({breakdown})"

    w_lbl = (
        f"{len(active_w)}/{n_w} пр."
        if ru
        else f"{len(active_w)}/{n_w} {'wire' if n_w == 1 else 'wires'}"
    )
    return f"{s_txt} · {l_txt} · {w_lbl}"


__all__ = [
    "circuit_summary_text",
    "compute_circuit_markers",
    "format_load_short",
    "format_pulse_human",
    "format_source_short",
    "load_symbol_kind",
    "pulse_fraction",
]
