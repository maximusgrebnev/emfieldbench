"""QThread workers: every solve/sweep/pattern computation runs OFF the
GUI thread (ARCHITECTURE §7 threading rule); results arrive via signals,
so widgets are only ever touched on the GUI thread.

The worker executes a plain callable (headless core only — it must never
touch widgets) and marshals its return value through a signal. Exceptions
travel as readable strings: a failed computation is reported, never
swallowed.
"""
from __future__ import annotations

import threading
import traceback
from collections.abc import Callable

from PySide6.QtCore import QThread, Signal


class ComputeCancelled(Exception):
    """Raised cooperatively on the worker thread when the user clicks Stop."""


class ComputeWorker(QThread):
    """Run ``fn()`` once on a worker thread; emit progress, result, cancel, or error."""

    finished_ok = Signal(object)
    failed = Signal(str)
    cancelled = Signal()
    progress = Signal(int, str)

    def __init__(
        self,
        fn: Callable[..., object],
        parent=None,
        *,
        pass_progress: bool = False,
    ) -> None:
        super().__init__(parent)
        self._fn = fn
        self._pass_progress = bool(pass_progress)
        self._cancel_event = threading.Event()
        self._last_pct = -1
        self._last_stage = ""

    def request_cancel(self) -> None:
        """Ask the running worker to abort cooperatively at the next check."""
        self._cancel_event.set()

    def is_cancelled(self) -> bool:
        return self._cancel_event.is_set()

    def report_progress(self, pct: int, stage: str = "") -> None:
        """Emit throttled monotonic progress updates ``(0..100, stage)`` and
        check the cooperative cancellation flag."""
        if self._cancel_event.is_set():
            raise ComputeCancelled("computation stopped by user")
        clamped = max(0, min(100, int(pct)))
        if clamped != self._last_pct or stage != self._last_stage:
            self._last_pct = clamped
            self._last_stage = stage
            self.progress.emit(clamped, stage)

    def run(self) -> None:  # noqa: D102 (QThread contract)
        try:
            result = (
                self._fn(self.report_progress)
                if self._pass_progress
                else self._fn()
            )
        except ComputeCancelled:
            self.cancelled.emit()
        except Exception as exc:  # noqa: BLE001 — reported, never swallowed
            if self._cancel_event.is_set():
                self.cancelled.emit()
            else:
                self.failed.emit(f"{type(exc).__name__}: {exc}\n"
                                 f"{traceback.format_exc(limit=4)}")
        else:
            if self._cancel_event.is_set():
                self.cancelled.emit()
            else:
                self.finished_ok.emit(result)
