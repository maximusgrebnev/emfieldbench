"""Content hashing for reproducible provenance (PLAN.md §9, §12.2).

Canonical-JSON recipe (FROZEN at M1; spec also in benchmarks/README.md
"model_hash spec" and docs/NUMERICAL_CONVENTIONS.md §10):

    sha256( json.dumps(obj, sort_keys=True, separators=(",", ":"),
                       ensure_ascii=False, allow_nan=False).encode("utf-8") )

Two hash domains share the recipe:

- ``document_model_hash`` — over a project document's solution-bearing
  content (frequency, unit mode, ground, setup, antennas); attached to every
  ``Solution.provenance``.
- benchmark-card ``size.model_hash`` — over the card's ``problem`` block
  (see :mod:`antfieldbench.benchmarks.card`).
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

from .document import AntennaDocument


def canonical_json(obj: Any) -> str:
    """Deterministic JSON text: sorted keys, compact separators, UTF-8 safe."""
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def hash_json(obj: Any) -> str:
    """sha256 hex digest of :func:`canonical_json` (UTF-8 encoded)."""
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def document_model_hash(doc: AntennaDocument) -> str:
    """sha256 over everything that changes the solution.

    Excluded on purpose: ``meta.name`` / ``meta.created`` /
    ``meta.antfieldbench_version`` (bookkeeping), ``setup.limits`` (visual
    pass/fail masks, AFB-02), ``results``, ``optimizer_history``, and
    ``head``/``branches``/``revisions`` (outputs/history, not physics inputs).
    """
    setup_dict = doc.setup.to_dict()
    setup_dict.pop("limits", None)
    payload = {
        "freq_hz": doc.meta.freq_hz,
        "unit_mode": doc.meta.unit_mode,
        "ground": doc.ground.to_dict(),
        "setup": setup_dict,
        "antennas": [a.to_dict() for a in doc.antennas],
    }
    return hash_json(payload)
