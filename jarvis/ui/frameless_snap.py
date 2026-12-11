"""Give a frameless Qt window the native Windows resize frame, Snap and maximize behaviour.

Qt.FramelessWindowHint makes Qt create a WS_POPUP window. Windows only offers Aero Snap
(drag to a screen edge, Win+arrow keys, the Snap layouts) and native edge resizing to
windows with a thick frame. This filter adds the frame styles back and then answers
WM_NCCALCSIZE so the frame takes no space: the app keeps drawing its own title bar.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import sys
from typing import Any

from PySide6.QtCore import QAbstractNativeEventFilter, QCoreApplication

WM_NCCALCSIZE = 0x0083
WM_NCHITTEST = 0x0084

GWL_STYLE = -16
WS_CAPTION = 0x00C00000
WS_THICKFRAME = 0x00040000
WS_MINIMIZEBOX = 0x00020000
WS_MAXIMIZEBOX = 0x00010000
WS_SYSMENU = 0x00080000

SWP_NOSIZE = 0x0001
SWP_NOMOVE = 0x0002
SWP_NOZORDER = 0x0004
SWP_NOACTIVATE = 0x0010
SWP_FRAMECHANGED = 0x0020

SM_CXSIZEFRAME = 32
SM_CYSIZEFRAME = 33
SM_CXPADDEDBORDER = 92

HTLEFT, HTRIGHT, HTTOP, HTTOPLEFT, HTTOPRIGHT = 10, 11, 12, 13, 14
HTBOTTOM, HTBOTTOMLEFT, HTBOTTOMRIGHT = 15, 16, 17

# Resize grip width in device-independent pixels, measured inward from the window edge.
RESIZE_BORDER_DIP = 6


class _NCCALCSIZE_PARAMS(ctypes.Structure):
    _fields_ = [("rgrc", wintypes.RECT * 3), ("lppos", ctypes.c_void_p)]


def hit_test(x: int, y: int, rect: tuple[int, int, int, int], border: int) -> int:
    """Return the resize hit code for a screen point, or 0 when it is inside the client area."""
    left, top, right, bottom = rect
    on_left, on_right = x < left + border, x >= right - border
    on_top, on_bottom = y < top + border, y >= bottom - border
    if on_top and on_left:
        return HTTOPLEFT
    if on_top and on_right:
        return HTTOPRIGHT
    if on_bottom and on_left:
        return HTBOTTOMLEFT
    if on_bottom and on_right:
        return HTBOTTOMRIGHT
    if on_left:
        return HTLEFT
    if on_right:
        return HTRIGHT
    if on_top:
        return HTTOP
    if on_bottom:
        return HTBOTTOM
    return 0


class _FramelessSnapFilter(QAbstractNativeEventFilter):
    def __init__(self, hwnd: int) -> None:
        super().__init__()
        self.hwnd = hwnd
        self.user32 = ctypes.windll.user32
        self.user32.GetWindowLongPtrW.restype = ctypes.c_ssize_t
        self.user32.GetWindowLongPtrW.argtypes = (wintypes.HWND, ctypes.c_int)
        self.user32.SetWindowLongPtrW.restype = ctypes.c_ssize_t
        self.user32.SetWindowLongPtrW.argtypes = (wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t)

    def _dpi(self) -> int:
        try:
            return int(self.user32.GetDpiForWindow(wintypes.HWND(self.hwnd))) or 96
        except (AttributeError, OSError):
            return 96

    def _frame(self, dpi: int) -> tuple[int, int]:
        try:
            metric = self.user32.GetSystemMetricsForDpi
            padded = metric(SM_CXPADDEDBORDER, dpi)
            return metric(SM_CXSIZEFRAME, dpi) + padded, metric(SM_CYSIZEFRAME, dpi) + padded
        except (AttributeError, OSError):
            padded = self.user32.GetSystemMetrics(SM_CXPADDEDBORDER)
            return (self.user32.GetSystemMetrics(SM_CXSIZEFRAME) + padded,
                    self.user32.GetSystemMetrics(SM_CYSIZEFRAME) + padded)

    def nativeEventFilter(self, eventType: Any, message: Any) -> tuple[bool, int]:  # type: ignore[override]
        if bytes(eventType) not in (b"windows_generic_MSG", b"windows_dispatcher_MSG"):
            return False, 0
        try:
            msg = wintypes.MSG.from_address(int(message))
        except (TypeError, ValueError):
            return False, 0
        if int(msg.hWnd or 0) != self.hwnd:
            return False, 0

        if msg.message == WM_NCCALCSIZE and msg.wParam:
            # The whole window is client area. A maximized window hangs its frame off the
            # screen edges, so pull the client rect back in by the frame size.
            if self.user32.IsZoomed(wintypes.HWND(self.hwnd)):
                params = _NCCALCSIZE_PARAMS.from_address(int(msg.lParam))
                fx, fy = self._frame(self._dpi())
                rect = params.rgrc[0]
                rect.left += fx
                rect.top += fy
                rect.right -= fx
                rect.bottom -= fy
            return True, 0

        if msg.message == WM_NCHITTEST:
            if self.user32.IsZoomed(wintypes.HWND(self.hwnd)):
                return False, 0
            lparam = int(msg.lParam)
            x = ctypes.c_short(lparam & 0xFFFF).value
            y = ctypes.c_short((lparam >> 16) & 0xFFFF).value
            rect = wintypes.RECT()
            self.user32.GetWindowRect(wintypes.HWND(self.hwnd), ctypes.byref(rect))
            border = max(1, round(RESIZE_BORDER_DIP * self._dpi() / 96))
            code = hit_test(x, y, (rect.left, rect.top, rect.right, rect.bottom), border)
            if code:
                return True, code
        return False, 0

    def add_frame_styles(self) -> None:
        hwnd = wintypes.HWND(self.hwnd)
        style = self.user32.GetWindowLongPtrW(hwnd, GWL_STYLE)
        wanted = WS_THICKFRAME | WS_CAPTION | WS_MINIMIZEBOX | WS_MAXIMIZEBOX | WS_SYSMENU
        self.user32.SetWindowLongPtrW(hwnd, GWL_STYLE, style | wanted)
        self.user32.SetWindowPos(hwnd, None, 0, 0, 0, 0,
                                 SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE | SWP_FRAMECHANGED)


def enable_native_snap(window: Any) -> _FramelessSnapFilter | None:
    """Install the filter for one window. Keep the returned object alive with the window."""
    if sys.platform != "win32":
        return None
    app = QCoreApplication.instance()
    if app is None:
        return None
    try:
        hwnd = int(window.winId())
        if not hwnd:
            return None
        snap = _FramelessSnapFilter(hwnd)
        app.installNativeEventFilter(snap)
        snap.add_frame_styles()
        return snap
    except (AttributeError, OSError, ValueError):
        return None
