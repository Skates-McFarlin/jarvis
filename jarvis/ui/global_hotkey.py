"""A keyboard shortcut that works while another app has the focus."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import re
import sys
from typing import Any, Callable

from PySide6.QtCore import QAbstractNativeEventFilter

WM_HOTKEY = 0x0312
MOD_NOREPEAT = 0x4000
MODIFIERS = {"alt": 1, "ctrl": 2, "shift": 4, "win": 8}
HOTKEY_ID = 0x4A51  # Any number below 0xC000 that nothing else in the app uses.


def parse_hotkey(text: str) -> tuple[int, int] | None:
    """Windows modifier flags and key code for text such as "Ctrl+Alt+J". None when it cannot be a shortcut."""
    *names, key = [part.strip().lower() for part in text.split("+")]
    if len(set(names)) < len(names) or any(name not in MODIFIERS for name in names):
        return None
    if re.fullmatch(r"[a-z0-9]", key):
        code = ord(key.upper())
    elif match := re.fullmatch(r"f([1-9]|1\d|2[0-4])", key):
        return sum(MODIFIERS[name] for name in names), 0x6F + int(match[1])
    elif key == "space":
        code = 0x20
    else:
        return None
    # Without one of these the shortcut would swallow ordinary typing.
    return (sum(MODIFIERS[name] for name in names), code) if set(names) & {"ctrl", "alt", "win"} else None


class GlobalHotkey(QAbstractNativeEventFilter):
    """Registers the shortcut on the calling thread, which must be the one that runs the Qt event loop."""

    def __init__(self, on_press: Callable[[], Any]) -> None:
        super().__init__()
        self._on_press = on_press
        self.registered = False

    def register(self, text: str) -> str:
        """Start listening. Returns what went wrong, or an empty string."""
        parsed = parse_hotkey(text)
        if parsed is None:
            return (f'"{text}" is not a shortcut Jarvis can use. Set [overlay] hotkey to something like '
                    '"Ctrl+Alt+J" in the configuration file.')
        if sys.platform != "win32":
            return "The overlay shortcut requires Windows."
        self.registered = bool(ctypes.windll.user32.RegisterHotKey(
            None, HOTKEY_ID, parsed[0] | MOD_NOREPEAT, parsed[1]))
        return "" if self.registered else (
            f"Another app already uses {text}, so it will not open Jarvis. Choose another [overlay] hotkey in the "
            "configuration file.")

    def unregister(self) -> None:
        if self.registered:
            ctypes.windll.user32.UnregisterHotKey(None, HOTKEY_ID)
            self.registered = False

    def nativeEventFilter(self, event_type: Any, message: Any) -> tuple[bool, int]:
        if bytes(event_type) == b"windows_generic_MSG":
            msg = ctypes.cast(int(message), ctypes.POINTER(wintypes.MSG)).contents
            if msg.message == WM_HOTKEY and msg.wParam == HOTKEY_ID:
                self._on_press()
                return True, 0
        return False, 0
