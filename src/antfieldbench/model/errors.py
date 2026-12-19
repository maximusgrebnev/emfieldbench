"""Shared model-level error types (honest-refusal contract, AGENTS.md §1.2).

Two distinct failure classes, mapped by the CLI to different exit codes:

- :class:`ModelGuardError` — the model is ill-posed or outside the frozen
  validity envelope of the current milestone (bad segment length/radius
  ratios, ambiguous feed placement, memory preflight). CLI exit **2**.
- ``NotImplementedError`` — a *feature* scheduled for a later milestone
  (taper segmentation, real ground, loads, pulse offsets, mixed precision).
  The message must name the milestone. CLI exit **3**.

Nothing is silently approximated: every refusal names its reason.
"""
from __future__ import annotations


class ModelGuardError(ValueError):
    """Ill-posed model or violation of a frozen validity guard (CLI rc 2)."""
