"""Windows notification icon, context menu and registered hold-to-talk shortcut."""

import ctypes as ct
from ctypes import wintypes as w
from threading import Event, Thread

from .screen_capture import windows_api


TRAY_MESSAGE = 0x8001
PTT_KEY = 0x78  # F9
MODIFIERS = 0x0002 | 0x0004  # Ctrl+Shift
SHORTCUT = "Ctrl+Shift+F9"
PROC = getattr(ct, "WINFUNCTYPE", ct.CFUNCTYPE)(ct.c_ssize_t, w.HWND, w.UINT, w.WPARAM, w.LPARAM)


class WindowClass(ct.Structure):
    _fields_ = [("style", w.UINT), ("proc", PROC), ("class_extra", ct.c_int), ("window_extra", ct.c_int),
                ("instance", w.HINSTANCE), ("icon", w.HANDLE), ("cursor", w.HANDLE), ("background", w.HANDLE),
                ("menu", w.LPCWSTR), ("name", w.LPCWSTR)]


class Notification(ct.Structure):
    _fields_ = [("size", w.DWORD), ("window", w.HWND), ("id", w.UINT), ("flags", w.UINT),
                ("message", w.UINT), ("icon", w.HANDLE), ("tip", w.WCHAR * 128),
                ("state", w.DWORD), ("state_mask", w.DWORD), ("info", w.WCHAR * 256),
                ("version", w.UINT), ("info_title", w.WCHAR * 64), ("info_flags", w.DWORD),
                ("guid", ct.c_byte * 16), ("balloon_icon", w.HANDLE)]


class TrayIcon:
    def __init__(self, events):
        self.events = events
        self.closed = Event()
        self.status = ("Microphone off", False)
        self.thread = Thread(target=self._run, name="jarvis-windows-tray", daemon=True)
        self.thread.start()

    def close(self):
        self.closed.set()
        self.thread.join(timeout=2)

    def _run(self):
        try:
            self._message_loop()
        except Exception:
            self.events.put(("tray_error", "Windows could not start the notification icon. Use the Jarvis window."))

    def _message_loop(self):
        user = windows_api()
        shell = ct.WinDLL("shell32", use_last_error=True)
        kernel = ct.WinDLL("kernel32", use_last_error=True)

        def bind(dll, name, result, *args):
            function = getattr(dll, name)
            function.restype, function.argtypes = result, args
            return function

        module = bind(kernel, "GetModuleHandleW", w.HINSTANCE, w.LPCWSTR)(None)
        register = bind(user, "RegisterClassW", w.ATOM, ct.POINTER(WindowClass))
        unregister = bind(user, "UnregisterClassW", w.BOOL, w.LPCWSTR, w.HINSTANCE)
        create = bind(user, "CreateWindowExW", w.HWND, w.DWORD, w.LPCWSTR, w.LPCWSTR, w.DWORD,
                      ct.c_int, ct.c_int, ct.c_int, ct.c_int, w.HWND, w.HMENU, w.HINSTANCE, w.LPVOID)
        destroy = bind(user, "DestroyWindow", w.BOOL, w.HWND)
        default_proc = bind(user, "DefWindowProcW", ct.c_ssize_t, w.HWND, w.UINT, w.WPARAM, w.LPARAM)
        dispatch = bind(user, "DispatchMessageW", ct.c_ssize_t, ct.POINTER(w.MSG))
        key_state = bind(user, "GetAsyncKeyState", ct.c_short, ct.c_int)
        load_icon = bind(user, "LoadIconW", w.HANDLE, w.HINSTANCE, ct.c_void_p)
        notify = bind(shell, "Shell_NotifyIconW", w.BOOL, w.DWORD, ct.POINTER(Notification))
        taskbar_created = bind(user, "RegisterWindowMessageW", w.UINT, w.LPCWSTR)("TaskbarCreated")
        create_menu = bind(user, "CreatePopupMenu", w.HMENU)
        append = bind(user, "AppendMenuW", w.BOOL, w.HMENU, w.UINT, ct.c_size_t, w.LPCWSTR)
        track = bind(user, "TrackPopupMenu", w.UINT, w.HMENU, w.UINT, ct.c_int, ct.c_int, ct.c_int, w.HWND, w.LPVOID)
        destroy_menu = bind(user, "DestroyMenu", w.BOOL, w.HMENU)
        foreground = bind(user, "SetForegroundWindow", w.BOOL, w.HWND)
        cursor = bind(user, "GetCursorPos", w.BOOL, ct.POINTER(w.POINT))
        post = bind(user, "PostMessageW", w.BOOL, w.HWND, w.UINT, w.WPARAM, w.LPARAM)
        actions = (("Open Jarvis", "show"), ("Stop current work", "cancel"), ("Knowledge", "knowledge"),
                   ("Export Antigravity spec", "export"), ("Quit Jarvis", "quit"))
        passive, active = load_icon(None, 32512), load_icon(None, 32516)
        data = Notification(size=ct.sizeof(Notification), id=1, flags=0x7, message=TRAY_MESSAGE,
                            icon=passive, tip="Jarvis · microphone off")

        def menu(hwnd):
            popup = create_menu()
            if not popup:
                return
            try:
                for index, (label, _) in enumerate(actions, 1):
                    append(popup, 0, index, label)
                point = w.POINT()
                cursor(ct.byref(point))
                foreground(hwnd)
                selected = track(popup, 0x0100 | 0x0002, point.x, point.y, 0, hwnd, None)
                if selected:
                    self.events.put((actions[selected - 1][1], None))
                post(hwnd, 0, 0, 0)
            finally:
                destroy_menu(popup)

        @PROC
        def window_proc(hwnd, message, word, long):
            if message == TRAY_MESSAGE:
                if long == 0x0202:
                    self.events.put(("show", None))
                elif long == 0x0205:
                    menu(hwnd)
                return 0
            if message == taskbar_created:
                notify(0, ct.byref(data))
                return 0
            return default_proc(hwnd, message, word, long)

        name = "JarvisVoiceTray"
        if not register(ct.byref(WindowClass(proc=window_proc, instance=module, name=name))):
            raise ct.WinError(ct.get_last_error())
        window = create(0, name, name, 0, 0, 0, 0, 0, None, None, module, None)
        if not window:
            unregister(name, module)
            raise ct.WinError(ct.get_last_error())
        data.window = window
        registered = user.RegisterHotKey(window, 1, MODIFIERS | 0x4000, PTT_KEY)
        try:
            if not notify(0, ct.byref(data)):
                self.events.put(("tray_error", "Windows did not add the icon. Use the Jarvis window."))
            self.events.put(("shortcut", SHORTCUT if registered else None))
            held = False
            last_status = None
            msg = w.MSG()
            while not self.closed.is_set():
                while user.PeekMessageW(ct.byref(msg), None, 0, 0, 1):
                    if msg.message == 0x0312 and msg.wParam == 1 and not held:
                        held = True
                        self.events.put(("press", None))
                    else:
                        dispatch(ct.byref(msg))
                if held and not all(key_state(key) < 0 for key in (PTT_KEY, 0x11, 0x10)):
                    held = False
                    self.events.put(("release", None))
                if self.status != last_status:
                    last_status = title, recording = self.status
                    data.tip = f"Jarvis · {title}"[:127]
                    data.icon = active if recording else passive
                    notify(1, ct.byref(data))
                self.closed.wait(0.02)
        finally:
            if registered:
                user.UnregisterHotKey(window, 1)
            notify(2, ct.byref(data))
            destroy(window)
            unregister(name, module)
