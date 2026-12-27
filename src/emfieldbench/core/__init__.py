"""Headless core services (AFB-01): git-like revision control for projects.

Strictly headless — no PySide6, no pyvista/vtk, no file I/O. Saving and
undo integration are the CLI/GUI layers' responsibility.
"""
from __future__ import annotations

from .revisions import (
    checkout_revision,
    commit_revision,
    create_branch,
    diff_revisions,
    diff_snapshots,
    ensure_revision_state,
    is_dirty,
    list_revisions,
    validate_revision_fields,
)

__all__ = [
    "checkout_revision",
    "commit_revision",
    "create_branch",
    "diff_revisions",
    "diff_snapshots",
    "ensure_revision_state",
    "is_dirty",
    "list_revisions",
    "validate_revision_fields",
]
