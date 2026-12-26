"""AFB-01 headless revision control core (docs/plans/v0.2.0/specs/AFB-01 §3).

Strictly headless: no PySide6, no pyvista/vtk, no file I/O. All functions
mutate an :class:`~antfieldbench.model.document.AntennaDocument` in place and
return plain JSON-serializable values; saving is the CLI/GUI's job (single
write path in :mod:`antfieldbench.io.project`).

Data model (frozen convention — additive fields, all optional on load)::

    head:      {"branch": str | None, "rev_id": str | None}
    branches:  dict[str, str | None]   # branch name -> tip rev_id
    revisions: dict[str, dict]         # rev_id -> revision record

Revision records store exactly ``meta/ground/setup/antennas`` snapshots —
never ``results``, ``optimizer_history``, ``head``, ``branches``,
``revisions`` or ``schema``. Metrics are never fabricated: a commit without
a synced solve stores ``metrics_summary = None``.
"""
from __future__ import annotations

import copy
import hashlib
import math
from datetime import UTC, datetime
from typing import Any

from ..model.document import SCHEMA_ID, AntennaDocument, ProjectFileError
from ..model.errors import ModelGuardError
from ..model.hashing import canonical_json, document_model_hash

#: Sentinel refs accepted by :func:`diff_revisions` to compare against the
#: current live document state (GUI diff card).
WORKTREE_REFS = ("WORKTREE", "ACTIVE")

#: Exact key set of a stored revision record.
REVISION_KEYS = (
    "rev_id",
    "parent_id",
    "branch",
    "created",
    "message",
    "model_hash",
    "model_snapshot",
    "metrics_summary",
)

_SNAPSHOT_KEYS = ("meta", "ground", "setup", "antennas")


# ---------------------------------------------------------------------------
# state initialization
# ---------------------------------------------------------------------------

def ensure_revision_state(doc: AntennaDocument) -> None:
    """Initialize ``doc.head`` / ``doc.branches`` / ``doc.revisions`` if absent."""
    if getattr(doc, "head", None) is None:
        doc.head = {"branch": "main", "rev_id": None}
    if getattr(doc, "branches", None) is None:
        doc.branches = {"main": None}
    if getattr(doc, "revisions", None) is None:
        doc.revisions = {}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _model_snapshot(doc: AntennaDocument) -> dict[str, Any]:
    """Deep-copied ``{meta, ground, setup, antennas}`` snapshot of ``doc``."""
    full = doc.to_dict()
    return {key: copy.deepcopy(full[key]) for key in _SNAPSHOT_KEYS}


def _utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _normalize_metrics(metrics: dict[str, Any] | None) -> dict[str, Any] | None:
    """Clean JSON-serializable metrics summary; never fabricate values."""
    if metrics is None:
        return None
    if not isinstance(metrics, dict):
        raise ModelGuardError(f"metrics: expected an object, got {type(metrics).__name__}")
    out: dict[str, Any] = {}
    for key in ("freq_hz", "swr", "max_gain_dbi", "fb_db"):
        value = metrics.get(key)
        if value is not None:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ModelGuardError(f"metrics.{key}: expected a number, got {value!r}")
            out[key] = float(value)
    zin = metrics.get("zin_ohm")
    if zin is not None:
        if isinstance(zin, complex):
            out["zin_ohm"] = {"r_ohm": float(zin.real), "x_ohm": float(zin.imag)}
        elif isinstance(zin, dict):
            r = zin.get("r_ohm", zin.get("r"))
            x = zin.get("x_ohm", zin.get("x"))
            if r is not None and x is not None:
                out["zin_ohm"] = {"r_ohm": float(r), "x_ohm": float(x)}
        else:
            raise ModelGuardError(
                f"metrics.zin_ohm: expected a complex number or "
                f"{{'r_ohm', 'x_ohm'}} object, got {type(zin).__name__}"
            )
    return out


def _unique_rev_id(base_id: str, revisions: dict[str, dict]) -> str:
    """Deterministic collision suffix: ``-2``, ``-3``, ... until unique."""
    candidate = base_id
    counter = 2
    while candidate in revisions:
        candidate = f"{base_id}-{counter}"
        counter += 1
    return candidate


def _resolve_side(doc: AntennaDocument, ref: str) -> tuple[dict[str, Any], dict | None]:
    """Resolve a diff reference to ``(snapshot, metrics_summary | None)``.

    Accepts a branch name, a ``rev_id``, or a :data:`WORKTREE_REFS` sentinel
    for the current live document state.
    """
    ensure_revision_state(doc)
    if ref in WORKTREE_REFS:
        return _model_snapshot(doc), None
    if ref in doc.branches:
        tip = doc.branches[ref]
        if tip is None:
            raise ModelGuardError(f"branch {ref!r} has no commits yet — nothing to diff")
        rec = doc.revisions[tip]
        return copy.deepcopy(rec["model_snapshot"]), rec.get("metrics_summary")
    if ref in doc.revisions:
        rec = doc.revisions[ref]
        return copy.deepcopy(rec["model_snapshot"]), rec.get("metrics_summary")
    raise ModelGuardError(f"unknown revision or branch: {ref!r}")


# ---------------------------------------------------------------------------
# commit / branch / checkout
# ---------------------------------------------------------------------------

def commit_revision(
    doc: AntennaDocument,
    message: str,
    metrics: dict | None = None,
    *,
    created: str | None = None,
) -> str:
    """Commit the current model state; return the new ``rev_id``."""
    if not isinstance(message, str) or not message.strip():
        raise ModelGuardError("commit message must be a non-empty string")
    ensure_revision_state(doc)
    if doc.head.get("branch") is None:
        raise ModelGuardError(
            "detached HEAD: run create_branch first before committing "
            "(committing while detached would silently overwrite later commits)"
        )
    branch = doc.head["branch"]
    snapshot = _model_snapshot(doc)
    model_hash = f"sha256:{document_model_hash(doc)}"
    created_iso = created if created is not None else _utc_now_iso()
    parent_id = doc.head.get("rev_id")
    payload = {"model": snapshot, "parent_id": parent_id, "created": created_iso}
    base_id = hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()[:8]
    rev_id = _unique_rev_id(base_id, doc.revisions)
    record = {
        "rev_id": rev_id,
        "parent_id": parent_id,
        "branch": branch,
        "created": created_iso,
        "message": message.strip(),
        "model_hash": model_hash,
        "model_snapshot": snapshot,
        "metrics_summary": _normalize_metrics(metrics),
    }
    doc.revisions[rev_id] = record
    doc.branches[branch] = rev_id
    doc.head["rev_id"] = rev_id
    return rev_id


def create_branch(
    doc: AntennaDocument,
    branch_name: str,
    from_rev_id: str | None = None,
) -> str:
    """Create a branch at ``from_rev_id`` (default: current head tip) and switch to it."""
    ensure_revision_state(doc)
    if not isinstance(branch_name, str) or not branch_name.strip():
        raise ModelGuardError("branch name must be a non-empty string")
    name = branch_name.strip()
    if name in doc.branches:
        raise ModelGuardError(f"branch {name!r} already exists")
    base_rev = doc.head.get("rev_id") if from_rev_id is None else from_rev_id
    if base_rev is not None and base_rev not in doc.revisions:
        raise ModelGuardError(f"unknown revision: {base_rev!r}")
    doc.branches[name] = base_rev
    doc.head = {"branch": name, "rev_id": base_rev}
    return name


def unique_branch_name(doc: AntennaDocument, base: str) -> str:
    """Return a branch name derived from ``base`` that does not exist yet in ``doc``."""
    ensure_revision_state(doc)
    clean = str(base or "preset").strip() or "preset"
    if clean not in doc.branches:
        return clean
    suffix = 2
    while f"{clean}-{suffix}" in doc.branches:
        suffix += 1
    return f"{clean}-{suffix}"


def apply_model_on_new_branch(
    doc: AntennaDocument,
    new_model: AntennaDocument,
    branch_name: str,
    *,
    message: str,
    from_rev_id: str | None = None,
    auto_commit_current: bool = True,
    current_metrics: dict[str, Any] | None = None,
    created: str | None = None,
) -> dict[str, Any]:
    """Apply ``new_model`` inside ``doc`` on a brand-new branch without losing history.

    Preserves ``doc.branches`` and ``doc.revisions``. If ``auto_commit_current``
    is True and the active branch has uncommitted changes (or zero commits yet),
    the current live model is snapshotted on the current branch first so nothing
    is overwritten when switching to the new branch.
    """
    ensure_revision_state(doc)
    if not isinstance(branch_name, str) or not branch_name.strip():
        raise ModelGuardError("branch name must be a non-empty string")
    if not isinstance(message, str) or not message.strip():
        raise ModelGuardError("commit message must be a non-empty string")
    name = branch_name.strip()
    if name in doc.branches:
        raise ModelGuardError(f"branch {name!r} already exists")
    if from_rev_id is not None and from_rev_id not in doc.revisions:
        raise ModelGuardError(f"unknown revision: {from_rev_id!r}")

    # Validate new_model snapshot cleanly BEFORE mutating doc.
    snapshot = _model_snapshot(new_model)
    merged = {"schema": SCHEMA_ID, **snapshot, "results": [], "optimizer_history": []}
    try:
        rebuilt = AntennaDocument.from_dict(merged)
    except (ProjectFileError, ValueError) as exc:
        raise ProjectFileError(
            f"apply_model_on_new_branch {name!r}: model failed validation: {exc}"
        ) from exc

    auto_rev_id: str | None = None
    cur_branch = doc.head.get("branch")
    cur_rev = doc.head.get("rev_id")
    if auto_commit_current and from_rev_id is None and cur_branch is not None:
        needs_snap = cur_rev is None
        if not needs_snap and cur_rev in doc.revisions:
            cur_hash = f"sha256:{document_model_hash(doc)}"
            needs_snap = doc.revisions[cur_rev].get("model_hash") != cur_hash
        if needs_snap:
            auto_rev_id = commit_revision(
                doc,
                f"Snapshot before branching to {name}",
                metrics=current_metrics,
                created=created,
            )

    create_branch(doc, name, from_rev_id=from_rev_id)
    doc.meta = rebuilt.meta
    doc.ground = rebuilt.ground
    doc.setup = rebuilt.setup
    doc.antennas = rebuilt.antennas
    rev_id = commit_revision(doc, message.strip(), metrics=None, created=created)
    return {
        "branch": name,
        "rev_id": rev_id,
        "auto_commit_rev_id": auto_rev_id,
        "head": dict(doc.head),
    }


def checkout_revision(doc: AntennaDocument, target: str) -> dict | None:
    """Restore ``target`` (branch name or rev_id) into the live document.

    Returns the restored revision's ``metrics_summary`` (deep copy, may be
    ``None``). On any validation failure the document is left completely
    untouched.
    """
    ensure_revision_state(doc)
    if not isinstance(target, str) or not target.strip():
        raise ModelGuardError("checkout target must be a non-empty string")
    target = target.strip()
    from_branch: str | None = None
    target_rev_id: str
    if target in doc.branches:
        from_branch = target
        target_rev_id = doc.branches[target]
        if target_rev_id is None:
            doc.head = {"branch": target, "rev_id": None}
            return None
    elif target in doc.revisions:
        target_rev_id = target
    else:
        raise ModelGuardError(f"unknown revision or branch: {target!r}")
    rec = doc.revisions[target_rev_id]
    snapshot = copy.deepcopy(rec["model_snapshot"])
    merged = {"schema": SCHEMA_ID, **snapshot, "results": [], "optimizer_history": []}
    # Validate BEFORE mutating anything: schema guards must run on the merged
    # dict so an injected invalid snapshot leaves `doc` bit-exact.
    try:
        rebuilt = AntennaDocument.from_dict(merged)
    except (ProjectFileError, ValueError) as exc:
        raise ProjectFileError(f"checkout {target!r}: snapshot failed validation: {exc}") from exc
    doc.meta = rebuilt.meta
    doc.ground = rebuilt.ground
    doc.setup = rebuilt.setup
    doc.antennas = rebuilt.antennas
    if from_branch is not None:
        doc.head = {"branch": from_branch, "rev_id": target_rev_id}
    elif doc.branches.get(rec["branch"]) == target_rev_id:
        doc.head = {"branch": rec["branch"], "rev_id": target_rev_id}
    else:
        doc.head = {"branch": None, "rev_id": target_rev_id}
    return copy.deepcopy(rec.get("metrics_summary"))


# ---------------------------------------------------------------------------
# diff
# ---------------------------------------------------------------------------

def _wire_length(wire: dict[str, Any]) -> float:
    p1, p2 = wire["p1"], wire["p2"]
    return math.sqrt(
        (p2["x"] - p1["x"]) ** 2 + (p2["y"] - p1["y"]) ** 2 + (p2["z"] - p1["z"]) ** 2
    )


def _vec_delta(a: dict[str, float], b: dict[str, float]) -> dict[str, float]:
    return {axis: b[axis] - a[axis] for axis in ("x", "y", "z")}


def _diff_wires(snap_a: dict, snap_b: dict) -> dict[str, list]:
    out: dict[str, list] = {"added": [], "removed": [], "modified": []}
    ants_a = snap_a.get("antennas", [])
    ants_b = snap_b.get("antennas", [])
    for ai in range(max(len(ants_a), len(ants_b))):
        wires_a = {w["id"]: w for w in ants_a[ai]["wires"]} if ai < len(ants_a) else {}
        wires_b = {w["id"]: w for w in ants_b[ai]["wires"]} if ai < len(ants_b) else {}
        for wid in sorted(set(wires_a) | set(wires_b)):
            wa, wb = wires_a.get(wid), wires_b.get(wid)
            if wa is not None and wb is None:
                out["removed"].append({"wire_id": wid, "antenna_index": ai})
            elif wa is None and wb is not None:
                out["added"].append({"wire_id": wid, "antenna_index": ai})
            elif wa is not None and wb is not None:
                entry: dict[str, Any] = {"wire_id": wid, "antenna_index": ai}
                la, lb = _wire_length(wa), _wire_length(wb)
                if la != lb:
                    entry["delta_length"] = lb - la
                if wa["p1"] != wb["p1"]:
                    entry["p1_delta"] = _vec_delta(wa["p1"], wb["p1"])
                if wa["p2"] != wb["p2"]:
                    entry["p2_delta"] = _vec_delta(wa["p2"], wb["p2"])
                if wa.get("radius_mm") != wb.get("radius_mm"):
                    entry["radius_mm"] = {
                        "before": wa.get("radius_mm"),
                        "after": wb.get("radius_mm"),
                    }
                if wa.get("seg") != wb.get("seg"):
                    entry["seg"] = {"before": wa.get("seg"), "after": wb.get("seg")}
                if wa.get("seg_expr") != wb.get("seg_expr"):
                    entry["seg_expr"] = {"before": wa.get("seg_expr"), "after": wb.get("seg_expr")}
                if len(entry) > 2:
                    out["modified"].append(entry)
    return out


def _keyed_items(antennas: list[dict], field: str) -> dict[tuple, dict]:
    """Group items by ``(antenna_index, wire, pulse, occurrence_index)``."""
    grouped: dict[tuple, dict] = {}
    seen: dict[tuple, int] = {}
    for ai, antenna in enumerate(antennas):
        for item in antenna.get(field, []):
            base = (ai, item.get("wire"), item.get("pulse"))
            occ = seen.get(base, 0)
            seen[base] = occ + 1
            grouped[(*base, occ)] = item
    return grouped


def _diff_pulse_items(
    snap_a: dict,
    snap_b: dict,
    field: str,
    compare_fields: tuple[str, ...],
) -> list[dict]:
    """Diff loads/sources keyed by ``(antenna_index, wire, pulse, occurrence)``."""
    out: list[dict] = []
    items_a = _keyed_items(snap_a.get("antennas", []), field)
    items_b = _keyed_items(snap_b.get("antennas", []), field)
    for key in sorted(set(items_a) | set(items_b), key=str):
        ai, wire, pulse, occ = key
        ia, ib = items_a.get(key), items_b.get(key)
        base = {"antenna_index": ai, "wire": wire, "pulse": pulse, "occurrence_index": occ}
        if ia is not None and ib is None:
            out.append({"change": "removed", **base, "before": ia})
        elif ia is None and ib is not None:
            out.append({"change": "added", **base, "after": ib})
        else:
            assert ia is not None and ib is not None
            fields: dict[str, Any] = {}
            for f in compare_fields:
                va, vb = ia.get(f), ib.get(f)
                if va != vb:
                    fields[f] = {"before": va, "after": vb}
            if fields:
                out.append({"change": "modified", **base, "fields": fields})
    return out


def _diff_surfaces(snap_a: dict, snap_b: dict) -> dict[str, list] | None:
    """3D surface + parametric changes, or ``None`` when identical/absent."""
    changes: dict[str, list] = {"added": [], "removed": [], "modified": [], "parametric": []}
    ants_a = snap_a.get("antennas", [])
    ants_b = snap_b.get("antennas", [])
    for ai in range(max(len(ants_a), len(ants_b))):
        ant_a = ants_a[ai] if ai < len(ants_a) else {}
        ant_b = ants_b[ai] if ai < len(ants_b) else {}
        for kind in ("surface", "parametric"):
            sa, sb = ant_a.get(kind), ant_b.get(kind)
            if sa is None and sb is None:
                continue
            if sa is None:
                changes["added"].append({"antenna_index": ai, "kind": kind, "after": sb})
            elif sb is None:
                changes["removed"].append({"antenna_index": ai, "kind": kind, "before": sa})
            else:
                fields: dict[str, Any] = {}
                for f in ("template", "params", "offset_m", "rotation_deg", "kind",
                          "scale", "design_freq_hz"):
                    if sa.get(f) != sb.get(f):
                        fields[f] = {"before": sa.get(f), "after": sb.get(f)}
                if fields:
                    entry = {"antenna_index": ai, "kind": kind, "fields": fields}
                    changes["parametric" if kind == "parametric" else "modified"].append(entry)
    if not any(changes.values()):
        return None
    return changes


def _diff_ground(snap_a: dict, snap_b: dict) -> dict[str, dict]:
    ga, gb = snap_a.get("ground", {}), snap_b.get("ground", {})
    out: dict[str, dict] = {}
    for field in sorted(set(ga) | set(gb)):
        if ga.get(field) != gb.get(field):
            out[field] = {"before": ga.get(field), "after": gb.get(field)}
    return out


def _diff_setup(snap_a: dict, snap_b: dict) -> dict[str, dict]:
    out: dict[str, dict] = {}
    sa, sb = snap_a.get("setup", {}), snap_b.get("setup", {})
    for field in sorted(set(sa) | set(sb)):
        if sa.get(field) != sb.get(field):
            out[field] = {"before": sa.get(field), "after": sb.get(field)}
    ma, mb = snap_a.get("meta", {}), snap_b.get("meta", {})
    for field in ("freq_hz", "unit_mode"):
        if ma.get(field) != mb.get(field):
            out[f"meta.{field}"] = {"before": ma.get(field), "after": mb.get(field)}
    return out


def _diff_metrics(metrics_a: dict | None, metrics_b: dict | None) -> dict | None:
    """Metric deltas only when BOTH sides have a non-None ``metrics_summary``."""
    if metrics_a is None or metrics_b is None:
        return None
    out: dict[str, Any] = {}
    za, zb = metrics_a.get("zin_ohm"), metrics_b.get("zin_ohm")
    if isinstance(za, dict) and isinstance(zb, dict):
        ra, xa = za.get("r_ohm"), za.get("x_ohm")
        rb, xb = zb.get("r_ohm"), zb.get("x_ohm")
        if ra is not None and xa is not None and rb is not None and xb is not None:
            out["delta_zin_ohm"] = {"r": rb - ra, "x": xb - xa}
    for key, out_key in (
        ("swr", "delta_swr"),
        ("max_gain_dbi", "delta_max_gain_dbi"),
        ("fb_db", "delta_fb_db"),
    ):
        va, vb = metrics_a.get(key), metrics_b.get(key)
        if va is not None and vb is not None:
            out[out_key] = vb - va
    return out


def diff_snapshots(
    snap_a: dict[str, Any],
    snap_b: dict[str, Any],
    *,
    rev_a: str,
    rev_b: str,
    metrics_a: dict | None = None,
    metrics_b: dict | None = None,
) -> dict[str, Any]:
    """Structural + metric diff between two ``{meta, ground, setup, antennas}`` snapshots."""
    return {
        "rev_a": rev_a,
        "rev_b": rev_b,
        "wires": _diff_wires(snap_a, snap_b),
        "loads": _diff_pulse_items(snap_a, snap_b, "loads", ("kind", "params")),
        "sources": _diff_pulse_items(snap_a, snap_b, "sources", ("voltage_v", "phase_deg")),
        "surface": _diff_surfaces(snap_a, snap_b),
        "ground": _diff_ground(snap_a, snap_b),
        "setup": _diff_setup(snap_a, snap_b),
        "metrics": _diff_metrics(metrics_a, metrics_b),
    }


def diff_revisions(doc: AntennaDocument, rev_a: str, rev_b: str) -> dict[str, Any]:
    """Diff two revisions; either side may be a branch name or ``WORKTREE``/``ACTIVE``."""
    snap_a, metrics_a = _resolve_side(doc, rev_a)
    snap_b, metrics_b = _resolve_side(doc, rev_b)
    return diff_snapshots(
        snap_a,
        snap_b,
        rev_a=rev_a,
        rev_b=rev_b,
        metrics_a=metrics_a,
        metrics_b=metrics_b,
    )


# ---------------------------------------------------------------------------
# listing / dirty check
# ---------------------------------------------------------------------------

def list_revisions(doc: AntennaDocument, branch: str | None = None) -> list[dict]:
    """Revision records, newest first (deep copies)."""
    ensure_revision_state(doc)
    if branch is not None:
        if branch not in doc.branches:
            raise ModelGuardError(f"unknown branch: {branch!r}")
        out: list[dict] = []
        visited: set[str] = set()
        cur = doc.branches[branch]
        while cur is not None and cur in doc.revisions and cur not in visited:
            visited.add(cur)
            out.append(copy.deepcopy(doc.revisions[cur]))
            cur = doc.revisions[cur].get("parent_id")
        return out
    return [
        copy.deepcopy(rec)
        for _, rec in sorted(
            doc.revisions.items(),
            key=lambda item: (item[1].get("created", ""), item[0]),
            reverse=True,
        )
    ]


def is_dirty(doc: AntennaDocument) -> bool:
    """True when the live model differs from the head revision (or no commits yet)."""
    ensure_revision_state(doc)
    rev_id = doc.head.get("rev_id")
    if rev_id is None:
        return True
    rec = doc.revisions.get(rev_id)
    if rec is None:
        return True
    return f"sha256:{document_model_hash(doc)}" != rec.get("model_hash")


# ---------------------------------------------------------------------------
# strict validation (called by AntennaDocument.from_dict)
# ---------------------------------------------------------------------------

def _validate_head(head: Any) -> dict[str, Any]:
    if not isinstance(head, dict):
        raise ProjectFileError(f"head: expected an object, got {type(head).__name__}")
    unknown = sorted(set(head) - {"branch", "rev_id"})
    if unknown:
        raise ProjectFileError(f"head: unknown key(s) {unknown}; allowed: ['branch', 'rev_id']")
    branch = head.get("branch")
    rev_id = head.get("rev_id")
    if branch is not None and (not isinstance(branch, str) or not branch.strip()):
        raise ProjectFileError(
            f"head.branch: expected a non-empty string or null, got {branch!r}"
        )
    if rev_id is not None and (not isinstance(rev_id, str) or not rev_id.strip()):
        raise ProjectFileError(
            f"head.rev_id: expected a non-empty string or null, got {rev_id!r}"
        )
    return {"branch": branch, "rev_id": rev_id}


def _validate_branches(branches: Any) -> dict[str, str | None]:
    if not isinstance(branches, dict):
        raise ProjectFileError(
            f"branches: expected an object, got {type(branches).__name__}"
        )
    out: dict[str, str | None] = {}
    for name, tip in branches.items():
        if not isinstance(name, str) or not name.strip():
            raise ProjectFileError(
                f"branches: branch name must be a non-empty string, got {name!r}"
            )
        if tip is not None and not isinstance(tip, str):
            raise ProjectFileError(
                f"branches[{name!r}]: tip must be a rev_id string or null, got {tip!r}"
            )
        out[name] = tip
    return out


def _validate_revisions(revisions: Any) -> dict[str, dict]:
    if not isinstance(revisions, dict):
        raise ProjectFileError(
            f"revisions: expected an object, got {type(revisions).__name__}"
        )
    out: dict[str, dict] = {}
    for rev_id, rec in revisions.items():
        if not isinstance(rev_id, str) or not rev_id.strip():
            raise ProjectFileError(
                f"revisions: rev_id must be a non-empty string, got {rev_id!r}"
            )
        if not isinstance(rec, dict):
            raise ProjectFileError(
                f"revisions[{rev_id!r}]: expected an object, got {type(rec).__name__}"
            )
        unknown = sorted(set(rec) - set(REVISION_KEYS))
        if unknown:
            raise ProjectFileError(
                f"revisions[{rev_id!r}]: unknown key(s) {unknown}; allowed: {list(REVISION_KEYS)}"
            )
        missing = [key for key in REVISION_KEYS if key not in rec]
        if missing:
            raise ProjectFileError(f"revisions[{rev_id!r}]: missing key(s) {missing}")
        if rec["rev_id"] != rev_id:
            raise ProjectFileError(
                f"revisions[{rev_id!r}]: record rev_id {rec['rev_id']!r} does not match its key"
            )
        parent_id = rec["parent_id"]
        if parent_id is not None and not isinstance(parent_id, str):
            raise ProjectFileError(
                f"revisions[{rev_id!r}].parent_id: expected a string or null, got {parent_id!r}"
            )
        if not isinstance(rec["branch"], str) or not rec["branch"].strip():
            raise ProjectFileError(
                f"revisions[{rev_id!r}].branch: expected a non-empty string, got {rec['branch']!r}"
            )
        if not isinstance(rec["created"], str) or not rec["created"].strip():
            raise ProjectFileError(
                f"revisions[{rev_id!r}].created: expected a non-empty ISO-8601 string, "
                f"got {rec['created']!r}"
            )
        if not isinstance(rec["message"], str) or not rec["message"].strip():
            raise ProjectFileError(
                f"revisions[{rev_id!r}].message: must be a non-empty string"
            )
        if not isinstance(rec["model_hash"], str) or not rec["model_hash"].startswith("sha256:"):
            raise ProjectFileError(
                f"revisions[{rev_id!r}].model_hash: expected 'sha256:<hex>', "
                f"got {rec['model_hash']!r}"
            )
        snapshot = rec["model_snapshot"]
        if not isinstance(snapshot, dict):
            raise ProjectFileError(
                f"revisions[{rev_id!r}].model_snapshot: expected an object, "
                f"got {type(snapshot).__name__}"
            )
        snap_unknown = sorted(set(snapshot) - set(_SNAPSHOT_KEYS))
        if snap_unknown:
            raise ProjectFileError(
                f"revisions[{rev_id!r}].model_snapshot: unknown key(s) {snap_unknown}; "
                f"allowed: {list(_SNAPSHOT_KEYS)}"
            )
        snap_missing = [key for key in _SNAPSHOT_KEYS if key not in snapshot]
        if snap_missing:
            raise ProjectFileError(
                f"revisions[{rev_id!r}].model_snapshot: missing key(s) {snap_missing}"
            )
        metrics = rec["metrics_summary"]
        if metrics is not None and not isinstance(metrics, dict):
            raise ProjectFileError(
                f"revisions[{rev_id!r}].metrics_summary: expected an object or null, "
                f"got {type(metrics).__name__}"
            )
        out[rev_id] = copy.deepcopy(rec)
    return out


def validate_revision_fields(
    head: Any,
    branches: Any,
    revisions: Any,
) -> tuple[dict[str, Any], dict[str, str | None], dict[str, dict]]:
    """Strict validation of the revision sections; raises :class:`ProjectFileError`."""
    validated_head = _validate_head(head)
    validated_branches = _validate_branches(branches)
    validated_revisions = _validate_revisions(revisions)
    for name, tip in validated_branches.items():
        if tip is not None and tip not in validated_revisions:
            raise ProjectFileError(
                f"branches[{name!r}]: tip {tip!r} does not exist in revisions"
            )
    for rev_id, rec in validated_revisions.items():
        parent_id = rec["parent_id"]
        if parent_id is not None and parent_id not in validated_revisions:
            raise ProjectFileError(
                f"revisions[{rev_id!r}].parent_id: {parent_id!r} does not exist in revisions"
            )
    head_rev = validated_head["rev_id"]
    if head_rev is not None and head_rev not in validated_revisions:
        raise ProjectFileError(f"head.rev_id: {head_rev!r} does not exist in revisions")
    return validated_head, validated_branches, validated_revisions
