"""Tell the app when Windows goes to sleep and wakes up."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from typing import Any, Callable

from PySide6.QtCore import QAbstractNativeEventFilter

WM_POWERBROADCAST = 0x0218
PBT_APMSUSPEND = 0x0004
PBT_APMRESUMEAUTOMATIC = 0x0012  # sent on every wake; PBT_APMRESUMESUSPEND may follow it


class PowerEventFilter(QAbstractNativeEventFilter):
    """Windows sends the message to every window of the app, so repeats are dropped."""

    def __init__(self, on_suspend: Callable[[], Any], on_resume: Callable[[], Any]) -> None:
        super().__init__()
        self._on_suspend = on_suspend
        self._on_resume = on_resume
        self._suspended = False

    def handle(self, event: int) -> None:
        if event == PBT_APMSUSPEND and not self._suspended:
            self._suspended = True
            self._on_suspend()
        elif event == PBT_APMRESUMEAUTOMATIC and self._suspended:
            self._suspended = False
            self._on_resume()

    def nativeEventFilter(self, event_type: Any, message: Any) -> tuple[bool, int]:
        if bytes(event_type) == b"windows_generic_MSG":
            msg = ctypes.cast(int(message), ctypes.POINTER(wintypes.MSG)).contents
            if msg.message == WM_POWERBROADCAST:
                self.handle(int(msg.wParam))
        return False, 0
