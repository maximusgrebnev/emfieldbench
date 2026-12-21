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

import json
import os
import re
import sys
from pathlib import Path
from typing import Any

from .model import builders
from .model.document import AntennaDocument

PRESET_GROUPS: tuple[str, ...] = (
    "Dipoles & fans",
    "Loops (validated envelope)",
    "Verticals & ground-plane",
    "Tilted / low-profile",
    "Arrays",
    "Custom User Presets",
)

USER_GROUP = "Custom User Presets"


def _halfwave(f_mhz: float) -> float:
    """Resonant full length at the solver-measured anchor
    (builders.RESONANT_HALF_WAVE is the HALF length)."""
    return 2.0 * builders.RESONANT_HALF_WAVE * builders.C_M_PER_S / (
        f_mhz * 1e6)


def _cli_for(tpl: str, freq: float, kw: dict[str, Any]) -> str:
    """REAL, re-runnable command line (gated: the CLI replays every
    built-in preset's printed command and must hit the same model
    hash). Flags mirror cli.py's build parser exactly; floats print
    via repr so the replay is EXACT, not a rounded approximation."""
    parts = [f"antfieldbench build {tpl} OUT --freq {freq!r}"]
    if "length_m" in kw:
        parts.append(f"--length {kw['length_m']!r}")
    if "perimeter_lambda" in kw:
        parts.append(f"--perimeter-lambda {kw['perimeter_lambda']!r}")
    for a in kw.get("arms", []):
        parts.append(f'--arm={a["angle_deg"]!r}:{a["length"]!r}')
    if "n_radials" in kw:
        parts.append(f"--radials {kw['n_radials']}")
    if "height_m" in kw:
        parts.append(f"--height {kw['height_m']!r}")
    if "top_m" in kw:
        parts.append(f"--top {kw['top_m']!r}")
    if "leg_length_m" in kw:
        parts.append(f"--leg-length {kw['leg_length_m']!r}")
    for e in kw.get("elements", []):
        parts.append(f'--element={e["x"]!r}:{e["length"]!r}')
    if "source_index" in kw:
        parts.append(f"--source-index {kw['source_index']}")
    return " ".join(parts)


def _builtin(key: str, group: str, label: str, title: str, badge: str,
             summary: str, design: dict[str, Any]) -> dict[str, Any]:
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
    }


_LAM20 = builders.C_M_PER_S / 14.05e6

BUILTIN_PRESETS: list[dict[str, Any]] = [
    _builtin(
        "dipole_20m", "Dipoles & fans", "20 m dipole · 14.05 MHz",
        "Half-wave dipole, 20 m band",
        "Resonant by construction",
        "Builder defaults sit at the solver-MEASURED resonance "
        "(0.4745 free-space wavelengths), not a textbook 0.5.",
        {"template": "dipole", "freq_hz": 14.05e6}),
    _builtin(
        "dipole_40m", "Dipoles & fans", "40 m dipole · 7.05 MHz",
        "Half-wave dipole, 40 m band", "Resonant by construction",
        "Same physics anchor as the 20 m preset: defaults are the "
        "measured resonance, scaled by frequency.",
        {"template": "dipole", "freq_hz": 7.05e6}),
    _builtin(
        "dipole_10m", "Dipoles & fans", "10 m dipole · 28.5 MHz",
        "Half-wave dipole, 10 m band", "Resonant by construction",
        "Highest-frequency dipole preset — segment defaults keep "
        "the wire thin relative to the wavelength.",
        {"template": "dipole", "freq_hz": 28.5e6}),
    _builtin(
        "fan_80_20m", "Dipoles & fans", "Fan dipole · 80 m + 20 m",
        "Two-arm horizontal fan (3.7 + 14.05 MHz)",
        "All arms real wires",
        "A fan is NOT a trap: every arm is a real wire and every "
        "arm couples — the sweep proves it (M9i gate style).",
        {"template": "fan", "freq_hz": 3.7e6,
         "kwargs": {"arms": [
             {"angle_deg": 0.0, "length": round(_halfwave(3.7), 3)},
             {"angle_deg": 25.0, "length": round(_halfwave(14.05), 3)}]}}),
    _builtin(
        "loop_20m", "Loops (validated envelope)",
        "Small loop · 0.1 λ perimeter",
        "Circular small loop, 20 m band", "Validated envelope ≤ 0.3 λ",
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
        "GP 40 m · 4 elevated radials",
        "Ground-plane vertical, 40 m band",
        "Elevated radials only",
        "Radials are ELEVATED: on-ground radial geometry is refused "
        "at build time (formulation-degenerate — documented M9j).",
        {"template": "gp", "freq_hz": 7.05e6,
         "kwargs": {"n_radials": 4}}),
    _builtin(
        "invv_20m", "Tilted / low-profile",
        "Inverted-V · 14.05 MHz",
        "Inverted-V dipole, 20 m band", "Low-profile model",
        "Builder defaults at the measured resonance; the sweep "
        "shows the classic inverted-V impedance droop.",
        {"template": "inverted_v", "freq_hz": 14.05e6}),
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
                  "length": 1.05 * 2 * builders.RESONANT_HALF_WAVE
                           * _LAM20},
                 {"x": 0.0,
                  "length": 2 * builders.RESONANT_HALF_WAVE * _LAM20},
                 {"x": 0.125 * _LAM20,
                  "length": 0.95 * 2 * builders.RESONANT_HALF_WAVE
                           * _LAM20}]}},
        ),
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
    return Path.home() / ".config" / "antfieldbench" / "presets.json"


def load_user_presets(path: str | Path | None = None
                      ) -> list[dict[str, Any]]:
    p = Path(path) if path is not None else default_user_presets_path()
    if not p.exists():
        return []
    try:
        data = json.loads(p.read_text("utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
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
        "document": json.loads(json.dumps(document_dict)),
    }
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(existing + [entry], indent=1), "utf-8")
    os.replace(tmp, p)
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
    p.write_text(json.dumps(kept, indent=1), "utf-8")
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
    return fn(float(d["freq_hz"]), **d.get("kwargs", {}))
