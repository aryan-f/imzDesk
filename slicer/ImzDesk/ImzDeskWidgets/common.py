"""Helpers shared by the panels: background jobs, settings, colours."""

from __future__ import annotations

import json
import logging
import threading
import time
import warnings
from collections import deque

import numpy as np
import qt
from slicer.i18n import tr as _

import slicer

log = logging.getLogger(__name__)

SETTINGS_PREFIX = "imzDesk/"


def copy_text(text: str) -> None:
    """Put ``text`` on the clipboard."""
    qt.QApplication.clipboard().setText(text)
    slicer.util.showStatusMessage(_("Copied {text}").format(text=text), 3000)


def reveal_path(path) -> None:
    """Show ``path`` in the system file manager, selected where the platform allows it."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    path = Path(path)
    try:
        env = slicer.util.startupEnvironment()  # without Slicer's library paths
    except Exception:  # pragma: no cover - older Slicer
        env = None
    try:
        if path.is_file() or not path.exists():
            if sys.platform == "darwin":
                subprocess.Popen(["open", "-R", str(path)], env=env)
                return
            if os.name == "nt":
                subprocess.Popen(["explorer", "/select,", str(path)], env=env)
                return
            uri = qt.QUrl.fromLocalFile(str(path)).toString()
            done = subprocess.run(
                [
                    "dbus-send",
                    "--session",
                    "--print-reply",
                    "--dest=org.freedesktop.FileManager1",
                    "--type=method_call",
                    "/org/freedesktop/FileManager1",
                    "org.freedesktop.FileManager1.ShowItems",
                    f"array:string:{uri}",
                    "string:",
                ],
                env=env,
                capture_output=True,
                timeout=3,
            )
            if done.returncode == 0:
                return
    except (OSError, subprocess.SubprocessError):
        pass
    folder = path if path.is_dir() else path.parent
    qt.QDesktopServices.openUrl(qt.QUrl.fromLocalFile(str(folder)))


def setting(key: str, default=None):
    """Value of ``imzDesk/<key>`` in Slicer's per-user settings."""
    return qt.QSettings().value(SETTINGS_PREFIX + key, default)


def set_setting(key: str, value) -> None:
    """Store ``imzDesk/<key>`` in Slicer's per-user settings."""
    qt.QSettings().setValue(SETTINGS_PREFIX + key, value)


def json_setting(key: str, default):
    """A JSON-encoded setting, or ``default`` when it is missing or unreadable."""
    raw = setting(key, "")
    if not raw:
        return default
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        log.warning("ignoring unreadable setting %s", key)
        return default


def set_json_setting(key: str, value) -> None:
    """Store ``value`` as JSON."""
    set_setting(key, json.dumps(value))


def colormap_lut(name: str, n: int = 256) -> np.ndarray | None:
    """``(n, 3)`` colours in ``[0, 1]`` sampled from a Slicer color node, or ``None``."""
    node = slicer.mrmlScene.GetFirstNodeByName(name)
    if node is None or not hasattr(node, "GetScalarsToColors"):
        return None
    stc = node.GetScalarsToColors()
    if stc is None:
        return None
    lo, hi = stc.GetRange()
    out = np.empty((n, 3))
    rgb = [0.0, 0.0, 0.0]
    for i in range(n):
        stc.GetColor(lo + (hi - lo) * i / (n - 1), rgb)
        out[i] = rgb
    return out


_deferred: deque = deque()
_installed = False


class _DeferFromWorkers(logging.Filter):
    """Hold back log records of worker threads; Slicer's handlers touch Qt widgets."""

    def filter(self, record: logging.LogRecord) -> bool:
        if threading.current_thread() is threading.main_thread():
            return True
        _deferred.append(record)
        return False


def install_thread_safe_logging() -> None:
    """Route logging and warnings from worker threads through the main thread.

    Records and warnings raised in workers are queued and emitted by
    :func:`flush_deferred_logs`, which the job timer calls.
    """
    global _installed
    if _installed:
        return
    _installed = True
    flt = _DeferFromWorkers()
    for handler in logging.getLogger().handlers:
        handler.addFilter(flt)
    show = warnings.showwarning

    def showwarning(message, category, filename, lineno, file=None, line=None):
        if threading.current_thread() is threading.main_thread():
            show(message, category, filename, lineno, file, line)
        else:
            _deferred.append((message, category, filename, lineno))

    warnings.showwarning = showwarning


def flush_deferred_logs() -> None:
    """Emit what worker threads logged (call from the main thread)."""
    while _deferred:
        item = _deferred.popleft()
        if isinstance(item, logging.LogRecord):
            for handler in logging.getLogger().handlers:
                if item.levelno >= handler.level:
                    handler.handle(item)
        else:
            warnings.showwarning(*item)


class JobMonitor(qt.QObject):
    """Runs :class:`ImzDeskLib.jobs.Job` callbacks on the main thread.

    Slicer's main thread holds Python's global interpreter lock while it waits
    for events, so worker threads would never run. While jobs are pending, a
    timer briefly sleeps on the main thread to let them work, and calls each
    job's ``on_done(job)`` once it has finished.
    """

    def __init__(self, workers: int = 2) -> None:
        super().__init__()
        from ImzDeskLib.jobs import JobRunner

        install_thread_safe_logging()
        self.runner = JobRunner(workers)
        self.jobs: list[tuple[object, object, object]] = []
        self.timer = qt.QTimer()
        self.timer.setInterval(10)
        self.timer.connect("timeout()", self._tick)
        self.listeners: list = []

    def pending(self) -> list:
        """Jobs that have not finished yet."""
        return [job for job, _d, _p in self.jobs if not job.done]

    def _notify(self) -> None:
        for fn in self.listeners:
            try:
                fn(self.pending())
            except Exception:
                log.exception("job listener failed")

    def submit(self, label: str, fn, on_done=None, on_progress=None):
        """Start ``fn(job)`` in a worker; ``on_done(job)`` runs on the main thread."""
        job = self.runner.submit(label, fn)
        self.jobs.append((job, on_done, on_progress))
        if not self.timer.isActive():
            self.timer.start()
        self._notify()
        return job

    def _tick(self) -> None:
        time.sleep(0.005)  # release the GIL so workers can run
        flush_deferred_logs()
        pending = []
        for job, on_done, on_progress in self.jobs:
            if job.done:
                if on_done is not None:
                    try:
                        on_done(job)
                    except Exception:
                        log.exception("job %s: completion handler failed", job.label)
            else:
                if on_progress is not None:
                    on_progress(job)
                pending.append((job, on_done, on_progress))
        self.jobs = pending
        self._ticks = getattr(self, "_ticks", 0) + 1
        if not self.jobs or self._ticks % 10 == 0:
            self._notify()
        if not self.jobs:
            self.timer.stop()

    def cancel_all(self, predicate=None) -> None:
        """Cancel pending jobs (those matching ``predicate``)."""
        for job, _d, _p in self.jobs:
            if predicate is None or predicate(job):
                job.cancel()

    def run_modal(self, label: str, fn, cancellable: bool = True):
        """Run ``fn(job)`` in a worker behind a progress dialog and return its result.

        Raises the job's exception, including
        :class:`ImzDeskLib.jobs.Cancelled` when the user cancels.
        """
        dialog = qt.QProgressDialog(
            label, _("Cancel") if cancellable else "", 0, 1000, slicer.util.mainWindow()
        )
        if not cancellable:
            dialog.setCancelButton(None)
        dialog.windowModality = qt.Qt.WindowModal
        dialog.minimumDuration = 300
        dialog.autoClose = False
        dialog.autoReset = False
        job = self.runner.submit(label, fn)
        try:
            while not job.done:
                time.sleep(0.01)
                flush_deferred_logs()
                dialog.setValue(int(job.fraction * 1000))
                dialog.setLabelText(job.message)
                slicer.app.processEvents()
                if dialog.wasCanceled:
                    job.cancel()
            return job.result()
        finally:
            flush_deferred_logs()
            dialog.close()
            dialog.deleteLater()

    def shutdown(self) -> None:
        """Cancel everything and stop the workers."""
        self.cancel_all()
        self.timer.stop()
        self.runner.shutdown()


def double_spin(lo: float, hi: float, value: float, step: float = 0.1, decimals: int = 2):
    """A configured ``QDoubleSpinBox``."""
    w = qt.QDoubleSpinBox()
    w.setRange(lo, hi)
    w.decimals = decimals
    w.singleStep = step
    w.value = value
    return w


def int_spin(lo: int, hi: int, value: int, step: int = 1):
    """A configured ``QSpinBox``."""
    w = qt.QSpinBox()
    w.setRange(lo, hi)
    w.singleStep = step
    w.value = value
    return w


def ask_text(title: str, label: str, text: str = "", multiline: bool = False) -> str | None:
    """Ask for a line (or block) of text; ``None`` when the user cancels."""
    dialog = qt.QInputDialog(slicer.util.mainWindow())
    dialog.setWindowTitle(title)
    dialog.setLabelText(label)
    dialog.setTextValue(text)
    if multiline:
        dialog.setOption(qt.QInputDialog.UsePlainTextEditForTextInput)
    try:
        if dialog.exec_() != qt.QDialog.Accepted:
            return None
        return dialog.textValue()
    finally:
        dialog.deleteLater()
