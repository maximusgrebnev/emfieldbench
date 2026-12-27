"""Headless multi-core CPU parallel execution primitives for EMFieldBench.

Pure Python stdlib (zero Qt / PyVista / third-party dependencies). NumPy and
SciPy C ufuncs (``exp``, ``sqrt``, ``sin``, ``cos``, ``einsum``, elliptic
integrals, BLAS/LAPACK) release the Python GIL, so a persistent shared
:class:`concurrent.futures.ThreadPoolExecutor` scales across CPU cores with:

- Zero process-spawn / pickling overhead (works identically in frozen
  PyInstaller ``.dmg`` / portable ``.exe`` bundles and unit tests).
- Automatic reentrancy guard (``_TLS.depth``) preventing nested thread
  oversubscription when an outer sweep/scrub/MIMO loop already runs across
  CPU cores (inner matrix assembly and far-field automatically stay
  single-threaded per worker, while single solves use all cores).
- Exact deterministic output ordering and earliest-index fail-fast exception
  semantics so parallel execution is bit-for-bit identical to sequential.
"""
from __future__ import annotations

import atexit
import os
import sys
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, as_completed

from ..model.errors import ComputeCancelled

__all__ = [
    "cpu_count",
    "get_cpu_threads",
    "set_cpu_threads",
    "resolved_cpu_workers",
    "in_parallel_worker",
    "effective_cpu_workers",
    "parallel_for_ranges",
    "parallel_map",
    "shutdown_cpu_pool",
]

_TLS = threading.local()
_LOCK = threading.Lock()

#: ``0`` means Auto (use all logical CPU cores); ``>= 1`` pins explicit count.
_CONFIGURED_THREADS: int | None = None
_POOL: ThreadPoolExecutor | None = None
_POOL_WORKERS: int = 0


def cpu_count() -> int:
    """Return available logical CPU cores (at least 1)."""
    return max(1, int(os.cpu_count() or 1))


def _env_threads() -> int:
    raw = (
        os.environ.get("EMFB_CPU_THREADS", "").strip()
        or os.environ.get("AFB_CPU_THREADS", "").strip()
    )
    if not raw:
        return 0
    try:
        val = int(raw)
    except ValueError:
        return 0
    return max(0, val)


def get_cpu_threads() -> int:
    """Return configured CPU thread setting (``0`` = Auto, ``>= 1`` = explicit)."""
    with _LOCK:
        if _CONFIGURED_THREADS is not None:
            return _CONFIGURED_THREADS
    return _env_threads()


def set_cpu_threads(n_threads: int) -> int:
    """Set CPU worker thread preference (``0`` = Auto, ``>= 1`` = explicit)."""
    val = max(0, int(n_threads))
    with _LOCK:
        global _CONFIGURED_THREADS
        _CONFIGURED_THREADS = val
    return val


#: OpenBLAS Windows wheels are typically compiled with a 24-thread ceiling;
#: cap Auto on win32 to 16 workers to stay safely below OpenBLAS metadata limits.
_WIN32_AUTO_CAP = 16


def resolved_cpu_workers() -> int:
    """Return the active CPU worker thread count (``>= 1``)."""
    cfg = get_cpu_threads()
    avail = cpu_count()
    if cfg <= 0:
        return min(avail, _WIN32_AUTO_CAP) if sys.platform == "win32" else avail
    return max(1, min(cfg, max(avail, 64)))


def in_parallel_worker() -> bool:
    """Return ``True`` when the current thread is already inside a CPU worker."""
    return getattr(_TLS, "depth", 0) > 0


def effective_cpu_workers(
    n_tasks: int,
    *,
    min_tasks: int = 2,
    max_workers_cap: int | None = None,
) -> int:
    """Return how many CPU workers should run ``n_tasks`` independent units.

    Returns ``1`` if already nested inside a worker thread, if ``n_tasks`` is
    below ``min_tasks``, or if CPU parallelism is pinned to 1 thread.
    """
    if n_tasks < min_tasks or in_parallel_worker():
        return 1
    w = resolved_cpu_workers()
    if max_workers_cap is not None and max_workers_cap > 0:
        w = min(w, int(max_workers_cap))
    return max(1, min(w, int(n_tasks)))


def _get_pool(workers: int) -> ThreadPoolExecutor:
    global _POOL, _POOL_WORKERS
    with _LOCK:
        if _POOL is not None and workers == _POOL_WORKERS:
            return _POOL
        old = _POOL
        _POOL = ThreadPoolExecutor(
            max_workers=workers,
            thread_name_prefix="emfb-cpu",
        )
        _POOL_WORKERS = workers
    if old is not None:
        old.shutdown(wait=False)
    return _POOL


def shutdown_cpu_pool() -> None:
    """Shut down the cached CPU worker pool cleanly (called on exit)."""
    global _POOL, _POOL_WORKERS
    with _LOCK:
        old = _POOL
        _POOL = None
        _POOL_WORKERS = 0
    if old is not None:
        old.shutdown(wait=False)


atexit.register(shutdown_cpu_pool)


def parallel_for_ranges(
    n_items: int,
    block_size: int,
    fn: Callable[[int, int], None],
    *,
    min_blocks: int = 2,
    max_workers_cap: int | None = None,
) -> None:
    """Execute ``fn(start, stop)`` across disjoint blocks covering ``[0, n_items)``.

    Falls back to a direct sequential loop when nested inside a parallel worker
    or when the work is too small to benefit from multi-threading.
    """
    n = int(n_items)
    if n <= 0:
        return
    blk = max(1, int(block_size))
    n_blocks = (n + blk - 1) // blk
    workers = effective_cpu_workers(
        n_blocks, min_tasks=min_blocks, max_workers_cap=max_workers_cap
    )
    if workers <= 1:
        for start in range(0, n, blk):
            fn(start, min(start + blk, n))
        return

    ranges = [(s, min(s + blk, n)) for s in range(0, n, blk)]

    def _run_range(r0: int, r1: int) -> None:
        prev = getattr(_TLS, "depth", 0)
        _TLS.depth = prev + 1
        try:
            fn(r0, r1)
        finally:
            _TLS.depth = prev

    pool = _get_pool(workers)
    futs = [pool.submit(_run_range, r0, r1) for r0, r1 in ranges]
    first_exc: BaseException | None = None
    for fut in futs:
        try:
            fut.result()
        except BaseException as exc:  # noqa: BLE001 — propagate exact caller error
            if first_exc is None:
                first_exc = exc
                for pending in futs:
                    pending.cancel()
    if first_exc is not None:
        raise first_exc


def parallel_map[T, R](
    items: Sequence[T],
    fn: Callable[[int, T], R],
    *,
    progress_cb: Callable[[int, int], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    min_items: int = 2,
    max_workers_cap: int | None = None,
) -> list[R]:
    """Evaluate ``fn(index, item)`` across ``items`` preserving exact index order.

    - Supports cooperative cancellation via ``cancel_check`` (raises
      :class:`ComputeCancelled`).
    - Fail-fast on errors: cancels unstarted futures and re-raises the
      earliest-index exception deterministically.
    - Invokes ``progress_cb(completed_count, total)`` monotonically as tasks
      finish.
    """
    total = len(items)
    if total == 0:
        return []

    workers = effective_cpu_workers(
        total, min_tasks=min_items, max_workers_cap=max_workers_cap
    )
    if workers <= 1:
        out: list[R] = []
        for idx, item in enumerate(items):
            if cancel_check is not None and cancel_check():
                raise ComputeCancelled("computation cancelled")
            out.append(fn(idx, item))
            if progress_cb is not None:
                progress_cb(idx + 1, total)
        return out

    if cancel_check is not None and cancel_check():
        raise ComputeCancelled("computation cancelled")

    stop_event = threading.Event()
    results: list[R | None] = [None] * total
    errors: dict[int, BaseException] = {}
    err_lock = threading.Lock()

    def _run_item(idx: int, item: T) -> tuple[int, R]:
        try:
            if stop_event.is_set() or (cancel_check is not None and cancel_check()):
                stop_event.set()
                raise ComputeCancelled("computation cancelled")
            prev = getattr(_TLS, "depth", 0)
            _TLS.depth = prev + 1
            try:
                return idx, fn(idx, item)
            finally:
                _TLS.depth = prev
        except BaseException as exc:  # noqa: BLE001 — preserve exact exception
            stop_event.set()
            with err_lock:
                errors[idx] = exc
            raise

    pool = _get_pool(workers)
    futs: list[Future[tuple[int, R]]] = [
        pool.submit(_run_item, idx, item) for idx, item in enumerate(items)
    ]

    done_count = 0
    for fut in as_completed(futs):
        if fut.cancelled():
            continue
        try:
            idx, val = fut.result()
            results[idx] = val
            done_count += 1
            if progress_cb is not None and not stop_event.is_set():
                progress_cb(done_count, total)
        except BaseException:  # noqa: BLE001
            stop_event.set()
            for pending in futs:
                pending.cancel()

    if errors:
        # Prefer explicit ComputeCancelled if user cancelled, else earliest index error
        if cancel_check is not None and cancel_check():
            raise ComputeCancelled("computation cancelled")
        first_idx = min(errors)
        raise errors[first_idx]

    return results  # type: ignore[return-value]
