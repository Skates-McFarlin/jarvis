"""Windows recursive folder change notifications."""

import ctypes
import struct
from ctypes import wintypes as win

from .tool_io import win_api


class Overlapped(ctypes.Structure):
    _fields_ = [("internal", ctypes.c_size_t), ("internal_high", ctypes.c_size_t),
                ("offset", win.DWORD), ("offset_high", win.DWORD), ("event", win.HANDLE)]


class DirectoryWatch:
    """One outstanding ReadDirectoryChangesW request, armed during each scan."""

    def __init__(self, root, exclude):
        self.root, self.exclude = root, exclude
        self.buffer = ctypes.create_string_buffer(64 * 1024)
        self.pending = False
        self.close_handle = win_api("kernel32", "CloseHandle", win.BOOL, win.HANDLE)
        self.read = win_api("kernel32", "ReadDirectoryChangesW", win.BOOL, win.HANDLE,
                            ctypes.c_void_p, win.DWORD, win.BOOL, win.DWORD, ctypes.c_void_p,
                            ctypes.POINTER(Overlapped), ctypes.c_void_p)
        self.result = win_api("kernel32", "GetOverlappedResult", win.BOOL, win.HANDLE,
                              ctypes.POINTER(Overlapped), ctypes.POINTER(win.DWORD), win.BOOL)
        self.cancel = win_api("kernel32", "CancelIoEx", win.BOOL, win.HANDLE, ctypes.POINTER(Overlapped))
        create = win_api("kernel32", "CreateFileW", win.HANDLE, win.LPCWSTR, win.DWORD, win.DWORD,
                         ctypes.c_void_p, win.DWORD, win.DWORD, win.HANDLE)
        self.handle = create(str(root), 0x0001, 0x0007, None, 3, 0x42000000, None)
        if self.handle == ctypes.c_void_p(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        self.event = None
        try:
            create_event = win_api("kernel32", "CreateEventW", win.HANDLE, ctypes.c_void_p,
                                   win.BOOL, win.BOOL, win.LPCWSTR)
            self.event = create_event(None, True, False, None)
            if not self.event:
                raise ctypes.WinError(ctypes.get_last_error())
            self._arm()
        except BaseException:
            self.close()
            raise

    def _arm(self):
        self.operation = Overlapped(event=self.event)
        # File/directory names, size and last write. Omit last access (our own reads).
        if not self.read(self.handle, self.buffer, len(self.buffer), True, 0x1B,
                         None, ctypes.byref(self.operation), None):
            error = ctypes.get_last_error()
            if error != 997:  # ERROR_IO_PENDING
                raise ctypes.WinError(error)
        self.pending = True

    def changed(self):
        size = win.DWORD()
        if not self.result(self.handle, ctypes.byref(self.operation), ctypes.byref(size), False):
            error = ctypes.get_last_error()
            if error == 996:  # ERROR_IO_INCOMPLETE
                return False
            self.pending = False
            if error != 1022:  # ERROR_NOTIFY_ENUM_DIR, possible events lost
                raise ctypes.WinError(error)
        self.pending = False
        data = self.buffer.raw[:size.value]
        self._arm()
        if not data:
            return True  # A full reconciliation also recovers buffer overflows.
        offset = 0
        while offset + 12 <= len(data):
            following, _, length = struct.unpack_from("<III", data, offset)
            end = offset + 12 + length
            if end > len(data):
                return True
            name = data[offset + 12:end].decode("utf-16-le", errors="replace")
            if not self.exclude(self.root, self.root / name):
                return True
            if not following:
                break
            offset += following
        return False

    def close(self):
        if self.pending:
            self.cancel(self.handle, ctypes.byref(self.operation))
            self.result(self.handle, ctypes.byref(self.operation), ctypes.byref(win.DWORD()), True)
            self.pending = False
        if self.event:
            self.close_handle(self.event)
        self.close_handle(self.handle)
