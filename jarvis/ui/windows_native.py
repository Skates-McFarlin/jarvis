"""App-wide Windows native event filter for power, device, and OS session lifecycle.

Uses Qt's QAbstractNativeEventFilter on QCoreApplication so WM_POWERBROADCAST
(sleep/resume/AC-battery), WM_DEVICECHANGE (audio device arrival/removal), and
WM_ENDSESSION (Windows shutdown/logoff) are handled reliably even when Jarvis is
minimized to the system tray or when VoiceAssistantWindow is closed.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import sys
import time
from typing import Any

from PySide6.QtCore import QAbstractNativeEventFilter, QCoreApplication, QObject, Signal, Slot


WM_QUERYENDSESSION = 0x0011
WM_ENDSESSION = 0x0016
WM_POWERBROADCAST = 0x0218
WM_DEVICECHANGE = 0x0219

PBT_APMSUSPEND = 0x0004
PBT_APMRESUMESUSPEND = 0x0007
PBT_APMPOWERSTATUSCHANGE = 0x000A
PBT_APMRESUMEAUTOMATIC = 0x0012

DBT_DEVNODES_CHANGED = 0x0007
DBT_DEVICEARRIVAL = 0x8000
DBT_DEVICEREMOVECOMPLETE = 0x8004

_DEVICE_CHANGE_EVENTS = frozenset({
    DBT_DEVNODES_CHANGED,
    DBT_DEVICEARRIVAL,
    DBT_DEVICEREMOVECOMPLETE,
})


class _Win32PowerDeviceNativeFilter(QAbstractNativeEventFilter):
    """Low-overhead native event filter inspecting Win32 MSG structs."""

    def __init__(self, dispatcher: Any) -> None:
        super().__init__()
        self._dispatcher = dispatcher

    def nativeEventFilter(self, eventType: Any, message: Any) -> tuple[bool, int]:  # type: ignore[override]
        try:
            ev_bytes = bytes(eventType)
        except Exception:
            ev_bytes = b""
        if ev_bytes not in (b"windows_generic_MSG", b"windows_dispatcher_MSG"):
            return False, 0

        try:
            addr = int(message)
        except (TypeError, ValueError):
            return False, 0
        if not addr:
            return False, 0

        msg = wintypes.MSG.from_address(addr)
        self._dispatcher(int(msg.message), int(msg.wParam), int(msg.lParam))
        # Never swallow power/device/session messages so Windows & Qt continue normal processing.
        return False, 0


class Win32PowerDeviceMonitor(QObject):
    """Application-level Win32 power, audio device, and session-end monitor."""

    system_suspending = Signal()
    system_resumed = Signal(str)  # "automatic" | "user"
    power_status_changed = Signal()
    device_changed = Signal(int)  # DBT_* wParam code
    session_ending = Signal()

    def __init__(
        self,
        *,
        app: QCoreApplication | None = None,
        auto_install: bool = True,
        device_debounce_s: float = 0.5,
        resume_debounce_s: float = 1.0,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._app = app if app is not None else QCoreApplication.instance()
        self._filter: _Win32PowerDeviceNativeFilter | None = None
        self._installed = False
        self._device_debounce_s = max(0.0, float(device_debounce_s))
        self._resume_debounce_s = max(0.0, float(resume_debounce_s))
        self._last_device_ts: float = 0.0
        self._last_resume_ts: float = 0.0
        self._suspended: bool = False

        if self._app is not None:
            self._app.aboutToQuit.connect(self.uninstall)
            if auto_install and sys.platform == "win32":
                self.install()

    @property
    def is_installed(self) -> bool:
        return self._installed

    @property
    def is_suspended(self) -> bool:
        return self._suspended

    def install(self) -> bool:
        """Install the native event filter on QCoreApplication."""
        if self._installed or self._app is None:
            return self._installed
        if self._filter is None:
            self._filter = _Win32PowerDeviceNativeFilter(self.dispatch_native_message)
        self._app.installNativeEventFilter(self._filter)
        self._installed = True
        return True

    @Slot()
    def uninstall(self) -> None:
        """Remove the native event filter cleanly."""
        if self._installed and self._app is not None and self._filter is not None:
            try:
                self._app.removeNativeEventFilter(self._filter)
            except RuntimeError:
                pass
        self._installed = False

    def dispatch_native_message(self, message: int, wparam: int, lparam: int = 0) -> bool:
        """Process a Win32 message (invoked by the native filter or deterministic tests)."""
        del lparam
        now = time.monotonic()

        if message == WM_POWERBROADCAST:
            if wparam == PBT_APMSUSPEND:
                if not self._suspended:
                    self._suspended = True
                    self.system_suspending.emit()
                return True
            if wparam in (PBT_APMRESUMEAUTOMATIC, PBT_APMRESUMESUSPEND):
                # Windows often sends PBT_APMRESUMEAUTOMATIC followed immediately by
                # PBT_APMRESUMESUSPEND; debounce duplicate resume bursts cleanly.
                if self._suspended or (now - self._last_resume_ts) >= self._resume_debounce_s:
                    self._suspended = False
                    self._last_resume_ts = now
                    reason = "automatic" if wparam == PBT_APMRESUMEAUTOMATIC else "user"
                    self.system_resumed.emit(reason)
                return True
            if wparam == PBT_APMPOWERSTATUSCHANGE:
                self.power_status_changed.emit()
                return True
            return False

        if message == WM_DEVICECHANGE:
            if wparam in _DEVICE_CHANGE_EVENTS:
                if (now - self._last_device_ts) >= self._device_debounce_s:
                    self._last_device_ts = now
                    self.device_changed.emit(int(wparam))
                return True
            return False

        if message == WM_ENDSESSION and wparam != 0:
            self.session_ending.emit()
            return True

        return False
