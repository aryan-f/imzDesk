"""Foundation models in the workbench: dependencies and the Hugging Face token.

Torch comes from the PyTorch extension (it picks the CUDA or CPU build that
suits the computer); the Hugging Face libraries are installed with pip.
"""

from __future__ import annotations

import importlib
import logging
import os
import re
import time

import qt
from slicer.i18n import tr as _

import slicer

from .common import set_setting, setting

log = logging.getLogger(__name__)

TOKEN_KEY = "HuggingFaceToken"


def hf_token() -> str | None:
    """The token set in imzDesk, or ``None`` to fall back to ``HF_TOKEN`` or ``hf auth login``."""
    return (setting(TOKEN_KEY, "") or "").strip() or None


def ask_hf_token() -> None:
    """Let the user set or clear the Hugging Face token."""
    dialog = qt.QInputDialog(slicer.util.mainWindow())
    dialog.setWindowTitle(_("Hugging Face token"))
    dialog.setLabelText(
        _(
            "Access token for private or gated models on the Hugging Face Hub.\n"
            "Leave empty to use the HF_TOKEN variable or the login stored by "
            "`hf auth login`{found}."
        ).format(found=_(" (one is set)") if os.environ.get("HF_TOKEN") else "")
    )
    dialog.setTextEchoMode(qt.QLineEdit.Password)
    dialog.setTextValue(hf_token() or "")
    try:
        if dialog.exec_() == qt.QDialog.Accepted:
            set_setting(TOKEN_KEY, dialog.textValue().strip())
    finally:
        dialog.deleteLater()


def _setup_message(missing: list[str]) -> str:
    steps = []
    if "torch" in missing:
        steps.append(
            _(
                "PyTorch: a download of up to a few GB (the CUDA build if an NVIDIA GPU is "
                "found). It takes a few minutes; a window shows the progress."
            )
        )
    packages = [d for d in missing if d != "torch"]
    if packages or "torch" in missing:
        steps.append(
            _("Python packages: {packages} (small).").format(
                packages=", ".join(packages or ["transformers", "huggingface-hub", "safetensors"])
            )
        )
    return (
        _("Foundation models need a one-time setup:")
        + "\n\n"
        + "\n".join(f"•  {s}" for s in steps)
        + "\n\n"
        + _(
            "Afterwards, each model is downloaded once when first used, and each image is "
            "embedded once and cached (much faster on a GPU)."
        )
        + "\n\n"
        + _("Set up now?")
    )


def ensure_foundation() -> bool:
    """Offer the one-time setup embeddings need; return whether everything is available."""
    from ImzDeskLib.foundation import REQUIREMENTS, missing_dependencies

    missing = missing_dependencies()
    if not missing:
        return True
    if "torch" in missing:
        try:
            import PyTorchUtils  # noqa: F401
        except ImportError:
            slicer.util.errorDisplay(
                _(
                    "Foundation models need PyTorch, which comes with the PyTorch extension. "
                    "It is installed together with imzDesk from the Extensions Manager; when "
                    "imzDesk runs from a source checkout, install the PyTorch extension from "
                    "the Extensions Manager, restart Slicer and try again."
                ),
                windowTitle=_("PyTorch extension missing"),
            )
            return False
    if not slicer.util.confirmOkCancelDisplay(
        _setup_message(missing), windowTitle=_("Set up foundation models")
    ):
        return False
    if "torch" in missing and not install_torch():
        return False
    if [d for d in missing_dependencies() if d != "torch"]:
        try:
            # Slicer's progress dialog keeps the application responsive
            slicer.util.pip_install(list(REQUIREMENTS), requester="imzDesk")
        except Exception:
            log.exception("installing %s failed", REQUIREMENTS)
            return False  # the dialog has shown the log
    return not missing_dependencies()


def install_torch() -> bool:
    """Install PyTorch the way the PyTorch extension does, without blocking Slicer.

    The PyTorch extension picks the build (CUDA or CPU) with light-the-torch but
    runs it on the main thread, which freezes the application for minutes; here
    it runs in a child process behind a progress window.
    """
    import PyTorchUtils
    from ImzDeskLib.foundation import TORCH_REQUIREMENT

    logic = PyTorchUtils.PyTorchUtilsLogic
    try:
        args = logic._getPipInstallArguments(None, TORCH_REQUIREMENT, None)
        install_ltt = logic._installLightTheTorch
    except AttributeError:  # a PyTorch extension without these helpers: its own (blocking) way
        log.warning("PyTorch extension helpers not found; installing torch the blocking way")
        with slicer.util.tryWithErrorDisplay(_("Installing PyTorch failed."), waitCursor=True):
            return logic().installTorch(torchVersionRequirement=TORCH_REQUIREMENT) is not None
        return False
    # Keep torchvision in: transformers imports it when present, so a torchvision
    # left from another install must match torch, and light-the-torch alone picks
    # an older torch (it ranks 2.9 above 2.14); the newest torchvision pins the
    # matching torch.
    try:
        import light_the_torch._patch  # noqa: F401
    except ImportError:
        try:
            install_ltt()  # a small pip install with Slicer's progress dialog
        except Exception:
            log.exception("installing light-the-torch failed")
            return False
    dialog = TorchInstallDialog(args)
    ok = dialog.run()
    importlib.invalidate_caches()
    return ok


class TorchInstallDialog(qt.QDialog):
    """Runs ``light_the_torch install`` in a child process and shows its progress."""

    def __init__(self, args: list[str]) -> None:
        qt.QDialog.__init__(self, slicer.util.mainWindow())
        self.args = args
        self.proc = None
        self.returncode = None
        self.cancelled = False
        self.installing = False
        self.started = time.monotonic()
        self.package = ""
        self.windowTitle = _("Installing PyTorch")
        self.setModal(True)
        self.setMinimumWidth(520)
        lay = qt.QVBoxLayout(self)
        intro = qt.QLabel(
            _(
                "Downloading and installing PyTorch for this computer. This takes a few "
                "minutes; Slicer stays responsive meanwhile."
            )
        )
        intro.wordWrap = True
        lay.addWidget(intro)
        self.bar = qt.QProgressBar()
        self.bar.setRange(0, 0)
        self.bar.textVisible = False
        lay.addWidget(self.bar)
        row = qt.QHBoxLayout()
        self.status = qt.QLabel(_("Starting…"))
        self.elapsed = qt.QLabel("")
        row.addWidget(self.status, 1)
        row.addWidget(self.elapsed)
        lay.addLayout(row)
        self.log = qt.QPlainTextEdit()
        self.log.readOnly = True
        self.log.setMinimumHeight(160)
        self.log.visible = False
        lay.addWidget(self.log)
        buttons = qt.QHBoxLayout()
        self.details = qt.QPushButton(_("Show details"))
        self.details.checkable = True
        self.details.connect("toggled(bool)", self._toggle_details)
        self.cancel_button = qt.QPushButton(_("Cancel"))
        self.cancel_button.connect("clicked()", self.reject)
        buttons.addWidget(self.details)
        buttons.addStretch(1)
        buttons.addWidget(self.cancel_button)
        lay.addLayout(buttons)
        self.timer = qt.QTimer(self)
        self.timer.setInterval(1000)
        self.timer.connect("timeout()", self._tick)

    # -- running ---------------------------------------------------------------------------
    def run(self) -> bool:
        """Install and wait (the event loop keeps running); whether it succeeded."""
        import shutil

        python = shutil.which("PythonSlicer")
        if python is None:
            slicer.util.errorDisplay(_("PythonSlicer was not found; cannot install PyTorch."))
            return False
        command = [python, "-m", "light_the_torch", *self.args, "--progress-bar", "raw"]
        self._append("$ " + " ".join(command[1:]))
        self._start(command)
        self.timer.start()
        if self.returncode is None:
            self.exec_()
        self.timer.stop()
        if self.cancelled:
            slicer.util.showStatusMessage(_("PyTorch installation cancelled."), 5000)
            return False
        if self.returncode != 0:
            slicer.util.errorDisplay(
                _("Installing PyTorch failed (exit code {code}).").format(code=self.returncode),
                detailedText=self.log.toPlainText(),
            )
            return False
        return True

    def _on_line(self, line: str) -> None:
        line = line.rstrip()
        m = _PROGRESS.match(line)
        if m:
            done, total = int(m.group(1)), int(m.group(2))
            if total > 0:
                self.bar.setRange(0, 1000)
                self.bar.value = int(1000 * done / total)
                self.status.text = _("{package}: {done:.0f} of {total:.0f} MB").format(
                    package=self.package, done=done / 1e6, total=total / 1e6
                )
            return
        self._append(line)
        m = _DOWNLOADING.match(line)
        if m:
            self.package = _package_name(m.group(1))
            self.bar.setRange(0, 0)
            self.status.text = _("Downloading {package} ({size})").format(
                package=self.package, size=m.group(2)
            )
        elif line.startswith("Installing collected packages"):
            self.installing = True
            self.cancel_button.enabled = False  # stopping now could leave a broken install
            self.bar.setRange(0, 0)
            self.status.text = _("Installing… (this can take a minute)")

    def _on_finished(self, returncode: int) -> None:
        self.returncode = returncode
        if self.isVisible():
            self.done(qt.QDialog.Accepted if returncode == 0 else qt.QDialog.Rejected)

    def reject(self) -> None:  # Cancel button, Esc or closing the window
        if self.returncode is not None:
            qt.QDialog.reject(self)
            return
        if self.installing:
            return
        if not slicer.util.confirmYesNoDisplay(_("Stop installing PyTorch?")):
            return
        self.cancelled = True
        self._stop()
        qt.QDialog.reject(self)

    # -- child process ---------------------------------------------------------------------
    def _start(self, command: list[str]) -> None:
        """Start ``command`` in its own process group; its output is read on a thread.

        (``PythonSlicer`` is a launcher that starts the real interpreter as a
        child, so stopping the installation has to stop the whole group.)
        """
        import queue
        import subprocess
        import threading

        kw = {}
        if os.name == "nt":
            info = subprocess.STARTUPINFO()
            info.dwFlags = subprocess.STARTF_USESHOWWINDOW
            info.wShowWindow = 0  # no console window
            kw["startupinfo"] = info
        else:
            kw["start_new_session"] = True
        self.proc = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            **kw,
        )
        lines: queue.Queue = queue.Queue()

        def read() -> None:
            for line in self.proc.stdout:
                lines.put(line)
            lines.put(None)

        threading.Thread(target=read, daemon=True).start()

        def drain() -> None:
            while True:
                try:
                    line = lines.get_nowait()
                except queue.Empty:
                    return
                if line is None:
                    self.poll.stop()
                    self._on_finished(self.proc.wait())
                    return
                self._on_line(line)

        self.poll = qt.QTimer(self)
        self.poll.setInterval(100)
        self.poll.connect("timeout()", drain)
        self.poll.start()

    def _stop(self) -> None:
        import signal
        import subprocess

        proc = self.proc
        if proc is None or proc.poll() is not None:
            return
        try:
            if os.name == "nt":
                subprocess.run(
                    ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                    capture_output=True,
                    creationflags=subprocess.CREATE_NO_WINDOW,
                )
            else:
                os.killpg(proc.pid, signal.SIGTERM)
        except OSError as exc:
            log.warning("could not stop the PyTorch installation: %s", exc)

    # -- display ---------------------------------------------------------------------------
    def _append(self, line: str) -> None:
        self.log.appendPlainText(line)

    def _toggle_details(self, on: bool) -> None:
        self.log.visible = on
        self.details.text = _("Hide details") if on else _("Show details")
        self.adjustSize()

    def _tick(self) -> None:
        s = int(time.monotonic() - self.started)
        self.elapsed.text = f"{s // 60}:{s % 60:02d}"


_PROGRESS = re.compile(r"^Progress (\d+) of (\d+)$")
_DOWNLOADING = re.compile(r"^\s*Downloading (\S+\.whl) \(([^)]+)\)")


def _package_name(url: str) -> str:
    """``.../torch-2.14.1%2Bcu130-cp312-...whl`` → ``torch 2.14.1+cu130``."""
    from urllib.parse import unquote

    parts = unquote(url.rsplit("/", 1)[-1]).split("-")
    return " ".join(parts[:2]) if len(parts) > 1 else parts[0]
