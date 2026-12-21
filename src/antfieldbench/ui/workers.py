"""QThread workers: every solve/sweep/pattern computation runs OFF the
GUI thread (ARCHITECTURE §7 threading rule); results arrive via signals,
so widgets are only ever touched on the GUI thread.

The worker executes a plain callable (headless core only — it must never
touch widgets) and marshals its return value through a signal. Exceptions
travel as readable strings: a failed computation is reported, never
swallowed.
"""
from __future__ import annotations

import traceback
from collections.abc import Callable

from PySide6.QtCore import QThread, Signal


class ComputeWorker(QThread):
    """Run ``fn()`` once on a worker thread; emit result or error."""

    finished_ok = Signal(object)
    failed = Signal(str)

    def __init__(self, fn: Callable[[], object], parent=None) -> None:
        super().__init__(parent)
        self._fn = fn

    def run(self) -> None:  # noqa: D102 (QThread contract)
        try:
            result = self._fn()
        except Exception as exc:  # noqa: BLE001 — reported, never swallowed
            self.failed.emit(f"{type(exc).__name__}: {exc}\n"
                             f"{traceback.format_exc(limit=4)}")
        else:
            self.finished_ok.emit(result)
