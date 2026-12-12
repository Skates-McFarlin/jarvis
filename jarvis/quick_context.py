"""What the user is looking at, for the quick overlay: selected text, the active window's controls, the clipboard.

Reading never sends keys, moves focus or changes the clipboard in the other app."""

import ctypes as ct
import os
import threading
import time
from contextlib import closing
from ctypes import wintypes as w

from .screen_capture import Capture, DesktopCapture, physical_pixels
from .screen_text import fit_controls
from .screen_uia import IS_PASSWORD, MAX_SELECTION, Automation, start_read
from .tool_schema import ToolError


SELECTION_SECONDS = 0.4
TREE_SECONDS = 1.5
MAX_CHARS = MAX_SELECTION  # The clipboard gets the same room as a selection.
WINDOW_TOKENS = 4000
# The desktop and the taskbar have the focus when no app does.
SHELL_WINDOWS = {"Progman", "WorkerW", "Shell_TrayWnd", "Shell_SecondaryTrayWnd"}
# Password managers mark what they copy with these, so clipboard tools leave it alone.
PRIVATE_FORMATS = ("ExcludeClipboardContentFromMonitorProcessing", "CanIncludeInClipboardHistory",
                   "Clipboard Viewer Ignore")


def clipboard_is_private():
    """True when the app that filled the clipboard asked other programs not to read or keep it."""
    user = ct.WinDLL("user32", use_last_error=True)
    user.RegisterClipboardFormatW.argtypes, user.RegisterClipboardFormatW.restype = (w.LPCWSTR,), w.UINT
    user.IsClipboardFormatAvailable.argtypes = (w.UINT,)
    return any(user.IsClipboardFormatAvailable(user.RegisterClipboardFormatW(name)) for name in PRIVATE_FORMATS)


def active_window(desktop):
    """The foreground window's handle, or None when it is Jarvis, the desktop or the taskbar."""
    handle = desktop.user.GetForegroundWindow()
    if not handle:
        return None
    process = w.DWORD()
    desktop.user.GetWindowThreadProcessId(handle, ct.byref(process))
    name = ct.create_unicode_buffer(64)
    desktop.user.GetClassNameW(handle, name, len(name))
    return None if process.value == os.getpid() or name.value in SHELL_WINDOWS else handle


def read_selection(seconds=SELECTION_SECONDS):
    """Text selected in the focused control, or in the document around it."""
    automation = Automation(seconds)
    try:
        with closing(automation.focused()) as controls:
            for control in controls:
                if automation.value(control, IS_PASSWORD, live=True):
                    return ""
                try:
                    text = automation.selection(control)
                except OSError:
                    continue  # This control has no selection to report.
                if text:
                    return text
        return ""
    finally:
        automation.close()


class ContextRead:
    """One read of a window, off the calling thread. Start it before another window takes the focus."""

    def __init__(self, desktop, handle, *, select=read_selection, read_tree=start_read):
        self.title = " ".join(desktop.title(handle).split())
        self.selection, self.tree = "", None
        self.selected = threading.Event()  # The focus may now move.
        self.finished = threading.Event()
        self.deadline = time.monotonic() + SELECTION_SECONDS + TREE_SECONDS + 0.5
        with physical_pixels(desktop.user):
            desktop.window_bounds(handle)  # Refuses hidden windows and ones protected from capture.

        def selection():
            try:
                self.selection = select()
            except Exception:
                pass  # The window's controls may still be readable.
            finally:
                self.selected.set()

        def run():
            try:
                # First, because a large tree keeps the app busy. A hung app blocks only its own thread.
                threading.Thread(target=selection, name="jarvis-selection", daemon=True).start()
                self.selected.wait(SELECTION_SECONDS)
                tree = read_tree(desktop, Capture("window", window=handle), seconds=TREE_SECONDS).wait()
                # A browser reports nothing to the first program that asks, so its selection comes with the tree.
                self.selection = self.selection or tree.selection
                # There is no picture to fall back on here, so even a few labels are worth offering.
                self.tree = tree if any(c.role != "window" for c in tree.readable()) else None
            except Exception:
                pass  # The overlay offers whatever else was found.
            finally:
                self.finished.set()

        threading.Thread(target=run, name="jarvis-quick-context", daemon=True).start()

    @property
    def done(self):
        return self.finished.is_set() or time.monotonic() >= self.deadline


def start_context():
    """Start reading the active window. None when there is no other app's window that may be read."""
    try:
        desktop = DesktopCapture()
        handle = active_window(desktop)
        return ContextRead(desktop, handle) if handle else None
    except (ToolError, OSError):
        return None


def window_text(tree, question, max_tokens=WINDOW_TOKENS):
    """The window's controls in reading order, most relevant kept first when they do not all fit."""
    controls, _ = fit_controls(tree.readable(), max_tokens, question)
    return "\n".join(" " * min(control.depth, 8) + control.describe() for control in controls.values())


def attachment(kind, title, text):
    where = f' in the window "{title[:200]}"' if title else ""
    name = {"selection": f"Text the user selected{where}", "clipboard": "Text the user copied to the clipboard",
            "window": f"Controls and text{where or ' in the active window'}"}[kind]
    return {"name": name, "text": text}
