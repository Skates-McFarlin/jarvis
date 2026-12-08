"""Windows recursive notifications and background knowledge reconciliation."""

import ctypes
import sqlite3
import struct
import time
from ctypes import wintypes as win
from queue import Empty, SimpleQueue
from threading import Event, Thread

from .config import JarvisError
from .knowledge import SyncStopped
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


class KnowledgeSync:
    """Schedule startup, debounced changes, manual sync, and periodic recovery."""

    def __init__(self, knowledge, fallback, *, debounce=0.6, period=60, retry_base=2):
        self.knowledge, self.fallback = knowledge, fallback
        self.debounce, self.period, self.retry_base = debounce, period, retry_base
        self.requests = SimpleQueue()
        self.events = SimpleQueue()
        self.stop = Event()
        self.watch = None
        self.watch_message = None
        self.thread = Thread(target=self._run, name="Jarvis knowledge sync", daemon=True)

    def start(self):
        self.thread.start()

    def request(self, folder=None):
        self.requests.put(folder)

    def close(self):
        self.stop.set()

    def _clear_watch(self):
        if self.watch is not None:
            self.watch.close()
            self.watch = None

    def _watch_folder(self, root):
        if self.watch is not None and self.watch.root == root:
            return
        self._clear_watch()
        try:
            self.watch = DirectoryWatch(root, self.knowledge.excludes)
            self.watch_message = None
        except OSError:
            self.watch_message = "Live folder notifications are unavailable. Periodic sync is active."

    def _run(self):
        deadline, dirty_at, burst_limit, retries = 0, None, None, 0
        try:
            while not self.stop.is_set():
                now = time.monotonic()
                try:
                    if self.watch is not None and self.watch.changed():
                        burst_limit = burst_limit or now + max(3.0, self.debounce)
                        dirty_at = min(now + self.debounce, burst_limit)
                except OSError:
                    self._clear_watch()
                    deadline = now
                try:
                    folder = self.requests.get_nowait()
                    requested = True
                except Empty:
                    folder, requested = None, False
                if requested or now >= deadline or dirty_at is not None and now >= dirty_at:
                    dirty_at = burst_limit = None
                    try:
                        retry = self._scan(folder)
                    except (OSError, sqlite3.Error) as exc:
                        self._clear_watch()
                        self.events.put(("error", str(exc)))
                        retry = True
                    retries = min(retries + 1, 5) if retry else 0
                    delay = min(self.period, 30, self.retry_base * 2 ** (retries - 1)) if retry else self.period
                    deadline = time.monotonic() + delay
                self.stop.wait(0.1)
        except SyncStopped:
            pass
        finally:
            self._clear_watch()

    def _scan(self, folder):
        retry = False
        info = self.knowledge.status(self.fallback)
        if folder is not None or info["selected_root"] is not None:
            self.events.put(("syncing", str(folder or info["selected_root"])))
            try:
                result = self.knowledge.sync(
                    folder or self.fallback, select=folder is not None, stop=self.stop, begin_watch=self._watch_folder,
                )
                retry = result["status"] == "retrying"
            except (JarvisError, OSError, sqlite3.Error) as exc:
                self._clear_watch()
                self.watch_message = None
                retry = True
                info = self.knowledge.status(self.fallback)
                if info["status"] != "unavailable":
                    info.update(status="retrying", detail=str(exc))
                self.events.put(("status", info))
                return retry
            info = self.knowledge.status(self.fallback)
        self.events.put(("status", info | {"watch_message": self.watch_message}))
        return retry
