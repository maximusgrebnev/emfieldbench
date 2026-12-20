"""nec2c binary discovery + subprocess execution (never linked, never bundled).

Resolution order: ``ANTFIELDBENCH_NEC2C`` (explicit path; a missing file
here is an honest error, not a silent fallback) then ``nec2c`` on
``PATH``. No engine -> :class:`Nec2cNotFound` (CLI rc 3) naming install
options — an external solver is the user's installation, exactly like a
graphics driver (docs/NEC_ADAPTER.md).
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

ENV_VAR = "ANTFIELDBENCH_NEC2C"


class Nec2cNotFound(NotImplementedError):
    """No nec2c engine available (honest refusal, CLI rc 3)."""


def find_engine() -> str | None:
    """Absolute path of the nec2c binary, or ``None``."""
    override = os.environ.get(ENV_VAR)
    if override:
        path = Path(override)
        return str(path) if path.is_file() else None
    return shutil.which("nec2c")


def engine_version(exe: str) -> str:
    """Best-effort ``nec2c -v`` banner (provenance metadata)."""
    try:
        out = subprocess.run(
            [exe, "-v"], capture_output=True, text=True, timeout=10, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    line = (out.stdout or out.stderr).strip().splitlines()
    return line[0] if line else "unknown"


def run_engine(exe: str, card: str, *, timeout_s: float = 300.0) -> str:
    """Run ``nec2c -i card -o out`` in a scratch dir; return punch text.

    nec2c 1.3.x copies both file-name arguments into fixed ``char[81]``
    buffers ("Input file name too long" on macOS's deep default
    ``$TMPDIR`` — observed 2026-12-20), so the scratch dir is created in
    the shortest system temp location that keeps both paths under 80
    characters.

    nec2c's own exit status is only advisory (it aborts card errors with
    rc 255 while still writing output) — the caller must parse the punch
    (:func:`antfieldbench.solver.nec2c.punch.parse_punch`), which is the
    real verdict.
    """
    scratch_root = "/tmp" if len(tempfile.gettempdir()) >= 60 else tempfile.gettempdir()
    tmp = Path(tempfile.mkdtemp(prefix="afb-nec-", dir=scratch_root))
    try:
        card_path = tmp / "m.nec"
        out_path = tmp / "m.out"
        card_path.write_text(card, encoding="utf-8")
        try:
            subprocess.run(
                [exe, "-i", str(card_path), "-o", str(out_path)],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise Nec2cPunchRunError(f"nec2c invocation failed: {exc}") from exc
        if not out_path.is_file():
            raise Nec2cPunchRunError(
                "nec2c produced no output file (engine aborted before opening "
                "the punch — check the card, docs/NEC_ADAPTER.md §2)"
            )
        return out_path.read_text(encoding="utf-8", errors="replace")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


class Nec2cPunchRunError(RuntimeError):
    """The engine process itself failed (distinct from card/punch errors)."""
