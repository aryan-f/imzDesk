"""Background jobs whose progress the GUI polls from the main thread.

Workers never touch Qt or MRML: they run a plain function and publish their
progress through a :class:`Job`. The module polls jobs with a timer and applies
results on the main thread.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any


class Cancelled(Exception):
    """Raised inside a job's function when the job was cancelled."""


class Job:
    """A function running in a worker thread.

    The function receives the job and reports with :meth:`report`, which
    raises :class:`Cancelled` once :meth:`cancel` was called.
    """

    def __init__(self, label: str) -> None:
        self.label = label
        self.fraction = 0.0
        self.message = label
        self._cancel = threading.Event()
        self.future: Future | None = None

    def report(self, fraction: float | None = None, message: str | None = None) -> None:
        """Publish progress; raises :class:`Cancelled` if the job was cancelled."""
        if fraction is not None:
            self.fraction = max(0.0, min(1.0, float(fraction)))
        if message is not None:
            self.message = message
        if self._cancel.is_set():
            raise Cancelled(self.label)

    def cancel(self) -> None:
        """Ask the job to stop at its next progress report."""
        self._cancel.set()

    @property
    def cancelled(self) -> bool:
        """Whether :meth:`cancel` was called."""
        return self._cancel.is_set()

    @property
    def done(self) -> bool:
        """Whether the function has returned or raised."""
        return self.future is not None and self.future.done()

    def result(self) -> Any:
        """The function's return value; re-raises its exception."""
        assert self.future is not None
        return self.future.result()


class JobRunner:
    """Runs jobs on a small thread pool."""

    def __init__(self, workers: int = 2) -> None:
        self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="imzDesk")

    def submit(self, label: str, fn: Callable[[Job], Any]) -> Job:
        """Start ``fn(job)`` in a worker thread."""
        job = Job(label)

        def call() -> Any:
            job.report()  # honours a cancel issued before the job started
            return fn(job)

        job.future = self.pool.submit(call)
        return job

    def shutdown(self) -> None:
        """Stop accepting jobs; queued jobs are dropped."""
        self.pool.shutdown(wait=False, cancel_futures=True)
