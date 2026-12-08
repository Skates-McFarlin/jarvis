"""Approved Windows UI Automation workflow for the local Settings Test app."""

import base64
import ctypes
import json
import os
import subprocess
import tempfile
import threading
import time
from ctypes import wintypes
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from .cancellation import check_turn
from .screen_capture import Capture, DesktopCapture
from .tool_io import win_api
from .tool_schema import ToolError
from .workspace_process import capture_process


SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
APP = "Jarvis Settings Test"
STEPS = ("Enter Display name", "Click Save setting", "Click Close settings", "Reopen Settings Test",
         "Verify the saved Display name")


@dataclass(frozen=True)
class SelectedWindow:
    handle: int
    process_id: int
    title: str


class SettingsTest:
    def __init__(self, state_dir, *, variant="normal"):
        self.desktop = DesktopCapture()
        self.owner = win_api("user32", "GetWindowThreadProcessId", wintypes.DWORD,
                             wintypes.HWND, ctypes.POINTER(wintypes.DWORD))
        self.powershell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
        self.title = f"{APP} ({uuid4().hex[:8]})"
        working = state_dir / "app-interaction"
        working.mkdir(parents=True, exist_ok=True)
        self.settings = Path(tempfile.mkdtemp(prefix="settings-", dir=working)) / "display-name.txt"
        self.process = None
        self.variant = variant

    def visible_process_windows(self):
        visible = []
        for handle in self.desktop.windows():
            pid = wintypes.DWORD()
            self.owner(handle, ctypes.byref(pid))
            if pid.value == self.process.pid and self.desktop.user.IsWindowVisible(handle):
                title = ctypes.create_unicode_buffer(256)
                self.desktop.user.GetWindowTextW(handle, title, len(title))
                visible.append(SelectedWindow(handle, pid.value, title.value))
        return visible

    def select(self):
        if self.process is None or self.process.poll() is not None:
            raise ToolError("window_changed", "The selected Settings Test process is no longer open.")
        visible = self.visible_process_windows()
        if len(visible) > 1:
            raise ToolError("unexpected_dialog", "An unexpected dialog appeared in the selected app.")
        if len(visible) != 1 or visible[0].title != self.title or not self.desktop.visible(visible[0].handle):
            raise ToolError("window_changed", "The selected Settings Test window changed or is unavailable.")
        return visible[0]

    def command(self, script):
        # Fixed bundled adapter source. Text, paths, and window identity are data.
        source = (SCRIPTS / script).read_text(encoding="utf-8")
        encoded = base64.b64encode(source.encode("utf-16-le")).decode("ascii")
        return [str(self.powershell), "-NoLogo", "-NoProfile", "-NonInteractive", "-STA", "-EncodedCommand", encoded]

    def open(self, cancel):
        check_turn(cancel)
        if self.process is not None and self.process.poll() is None:
            return self.select()
        self.process = subprocess.Popen(
            self.command("jarvis-settings-test.ps1"),
            env=os.environ | {"JARVIS_SETTINGS_TEST_TITLE": self.title, "JARVIS_SETTINGS_TEST_FILE": str(self.settings),
                              "JARVIS_SETTINGS_TEST_VARIANT": self.variant},
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        deadline = time.monotonic() + 10
        while self.process.poll() is None and time.monotonic() < deadline:
            check_turn(cancel)
            try:
                return self.select()
            except ToolError as exc:
                if exc.code != "window_changed":
                    raise
            cancel.wait(0.05)
        raise ToolError("app_unavailable", "The Settings Test window could not open on the interactive desktop.")

    def require_window(self, expected):
        if self.select() != expected:
            raise ToolError("window_changed", "The selected window is different from the approved window.")

    def uia(self, selected, action, text, cancel):
        check_turn(cancel)
        self.require_window(selected)
        result = capture_process(
            self.command("workspace-uia.ps1"), cancel,
            data=json.dumps(vars(selected) | {"action": action, "text": text}).encode(), limit=8192,
            timeout=9, allowed_exit=None,
        )
        try:
            reply = json.loads(result.output.decode("utf-8-sig"))
        except (ValueError, UnicodeError) as exc:
            detail = result.output.decode("utf-8", errors="replace").strip().splitlines()[:2]
            raise ToolError("uia_unavailable", "Windows UI Automation returned no usable result. " +
                            " ".join(detail)[:300]) from exc
        if result.exit_code or reply.get("ok") is not True:
            raise ToolError("uia_paused", reply.get("detail", "The expected control is unavailable."))
        return reply.get("value")

    def verify_saved(self, selected, text, cancel):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            check_turn(cancel)
            self.require_window(selected)
            if self.settings.is_file() and self.settings.read_text(encoding="utf-8") == text:
                return
            cancel.wait(0.05)
        raise ToolError("verification_failed", "Save setting did not produce the approved value.")

    def verify_closed(self, cancel):
        deadline = time.monotonic() + 3
        while self.process.poll() is None and time.monotonic() < deadline:
            check_turn(cancel)
            if len(self.visible_process_windows()) > 1:
                raise ToolError("unexpected_dialog", "An unexpected dialog appeared while closing.")
            cancel.wait(0.05)
        if self.process.poll() != 0:
            raise ToolError("verification_failed", "Close settings did not close the app normally.")

    def capture_target(self, selected):
        self.require_window(selected)
        return Capture("window", window=selected.handle)

    def dispose(self):
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            self.process.wait(timeout=5)


@dataclass(frozen=True)
class AppPreview:
    window: SelectedWindow
    before: str
    text: str

    def display(self):
        return (f"App: {self.window.title}\nWindow: {self.window.handle:#x}\n"
                f"Current Display name: {self.before!r}\nProposed Display name: {self.text!r}\n\n"
                + "\n".join(f"{index}. {label}" for index, label in enumerate(STEPS, 1)))


@dataclass(frozen=True)
class AppOutcome:
    status: str
    completed: tuple[str, ...]
    detail: str
    pending_verification: str | None = None

    def display(self):
        text = f"{self.detail}\n\nCompleted actions\n" + ("\n".join(self.completed) or "None")
        if self.pending_verification:
            text += "\n\nStarted, completion unverified\n" + self.pending_verification
        return text


class AppInteraction:
    def __init__(self, app):
        self.app = app
        self.preview = None

    def inspect(self, text, cancel):
        if not text.strip() or len(text.encode("utf-16-le")) > 240 or any(ord(ch) < 32 for ch in text):
            raise ToolError("invalid_text", "Enter a single Display name of up to 120 UTF-16 units.")
        window = self.app.open(cancel)
        before = self.app.uia(window, "inspect", "", cancel)
        check_turn(cancel)
        self.preview = AppPreview(window, before, text)
        return self.preview

    def apply(self, approval, cancel=None, on_progress=lambda _: None):
        if approval is None or approval is not self.preview:
            raise ToolError("no_preview", "Inspect the selected app and approve its current action preview.")
        self.preview = None
        cancel = cancel if cancel is not None else threading.Event()
        window, text = approval.window, approval.text
        completed = []
        pending = None
        try:
            check_turn(cancel)
            current = self.app.uia(window, "inspect", "", cancel)
            if current != approval.before:
                raise ToolError("window_changed", "Display name changed after the action preview.")
            pending = STEPS[0]
            self.app.uia(window, "set", text, cancel)
            completed.append(pending)
            pending = None
            on_progress(completed[-1])
            check_turn(cancel)
            pending = STEPS[1]
            self.app.uia(window, "save", text, cancel)
            self.app.verify_saved(window, text, cancel)
            completed.append(pending)
            pending = None
            on_progress(completed[-1])
            check_turn(cancel)
            pending = STEPS[2]
            self.app.uia(window, "close", text, cancel)
            self.app.verify_closed(cancel)
            completed.append(pending)
            pending = None
            on_progress(completed[-1])
            check_turn(cancel)
            pending = STEPS[3]
            window = self.app.open(cancel)
            completed.append(pending)
            pending = None
            on_progress(completed[-1])
            check_turn(cancel)
            if self.app.uia(window, "read", "", cancel) != text:
                raise ToolError("verification_failed", "The reopened window did not show the approved setting.")
            completed.append(STEPS[4])
            return AppOutcome("verified", tuple(completed), "The reopened app shows the approved Display name.")
        except (ToolError, OSError, subprocess.SubprocessError, KeyboardInterrupt) as exc:
            stopped = cancel.is_set() or isinstance(exc, KeyboardInterrupt)
            return AppOutcome("stopped" if stopped else "paused", tuple(completed),
                              "Windows app interaction stopped." if stopped else str(exc), pending)
