"""Open apps from the Start menu, and switch, minimize, maximize or restore windows, or ask them to close.

The voice commands never close anything. The chat does, after the user approves. See pc_apps.py.
"""

import ctypes as ct
import json
import os
import re
import subprocess
import time
from ctypes import wintypes as w
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

from .quick_context import SHELL_WINDOWS, active_window
from .screen_capture import DesktopCapture
from .win_job import KillOnCloseJob


SHOW = {"minimize": 6, "maximize": 3, "restore": 9}  # ShowWindow commands
DONE_SECONDS = 0.6
STALE_SECONDS = 600
# Makers people leave out when they say an app's name.
VENDORS = {"google", "microsoft", "mozilla", "adobe", "windows"}
# Browsers that can append a profile name after their own name in window titles,
# mapped from short(app_name) to known process image stems.
BROWSER_PROGRAMS = {
    ("chrome",): {"chrome"},
    ("edge",): {"msedge"},
    ("brave",): {"brave"},
    ("chromium",): {"chrome", "chromium"},
    ("vivaldi",): {"vivaldi"},
}
# The Start menu also lists uninstallers, web links and documents.
NOT_APPS = re.compile(r"\buninstall|\bremove\b|\breset\b", re.I)
NOT_APP_IDS = re.compile(r"^https?:|\.(?:url|html?|chm|txt|pdf|rtf|md)$", re.I)
LIST_APPS = ("[Console]::OutputEncoding=[Text.Encoding]::UTF8; "
             "ConvertTo-Json -Compress @(Get-StartApps | Select-Object Name,AppID)")


def words(text):
    return tuple(re.findall(r"[^\W_]+", text.casefold()))


def short(name):
    """A name as people say it: lower case, without the maker."""
    found = words(name)
    return found[1:] if len(found) > 1 and found[0] in VENDORS else found


def _strip_paren_suffix(segment):
    return re.sub(r"\s*\([^()]*\)\s*$", "", segment).strip()


def window_app_candidates(title, program=""):
    """App-name forms for a window title and process stem, handling multi-profile browser titles."""
    candidates = set()
    prog_stem = (program or "").casefold().strip()
    if prog_stem:
        candidates.add(short(prog_stem))
        for browser, stems in BROWSER_PROGRAMS.items():
            if prog_stem in stems:
                candidates.add(browser)
    segments = [part.strip() for part in re.split(r"\s[-–—]\s", title or "") if part.strip()]
    if not segments:
        return candidates - {()}
    last = short(segments[-1])
    last_base = short(_strip_paren_suffix(segments[-1]))
    multi_browser = None
    if len(segments) >= 3:
        prev = short(_strip_paren_suffix(segments[-2]))
        if prev in BROWSER_PROGRAMS and (not prog_stem or prog_stem in BROWSER_PROGRAMS[prev]):
            multi_browser = prev
    if multi_browser is not None:
        candidates.add(multi_browser)
        if last:
            candidates.add(multi_browser + last)
    else:
        candidates.add(last)
        if last_base in BROWSER_PROGRAMS:
            candidates.add(last_base)
    return candidates - {()}


def start_apps():
    """Installed apps as {name: id}. Takes most of a second."""
    with subprocess.Popen(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", LIST_APPS],
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, encoding="utf-8", errors="replace",
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as process:
        job = KillOnCloseJob()
        job.assign(process)
        try:
            output, _ = process.communicate(timeout=10)
        finally:
            process.kill()
            job.close()
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, process.args)
    return {row["Name"]: row["AppID"] for row in json.loads(output)
            if not NOT_APPS.search(row["Name"]) and not NOT_APP_IDS.search(row["AppID"])}


@dataclass(frozen=True)
class OpenWindow:
    handle: int
    process: int
    program: str
    app: str
    title: str
    state: str  # "in front", "open", "maximized" or "minimized"


class WindowControl:
    def __init__(self, list_apps=start_apps):
        self.list_apps = list_apps
        self.apps, self.read_at = {}, None
        self.lock = Lock()
        self.desktop = None

    def refresh(self):
        """Read the app list unless it was read lately."""
        with self.lock:
            if self.read_at is None or time.monotonic() - self.read_at > STALE_SECONDS:
                try:
                    self.apps = self.list_apps()
                except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError):
                    pass  # Keep the list there was.
                self.read_at = time.monotonic()

    def find_app(self, spoken):
        """Return the (name, id) of the one app called *spoken*, or None."""
        self.refresh()
        return self._match(spoken)

    def _match(self, spoken):
        for form in (words, short):
            found = [item for item in self.apps.items() if form(item[0]) == form(spoken)]
            if found:
                return found[0] if len(found) == 1 else None
        return None

    @staticmethod
    def open_app(app_id):
        os.startfile(f"shell:AppsFolder\\{app_id}")

    # -- Windows -----------------------------------------------------------

    def _desktop(self):
        if self.desktop is None:
            desktop = DesktopCapture()
            user = desktop.user
            user.ShowWindowAsync.argtypes = (w.HWND, ct.c_int)
            user.IsZoomed.argtypes = user.SetForegroundWindow.argtypes = (w.HWND,)
            user.GetWindowLongW.argtypes, user.GetWindowLongW.restype = (w.HWND, ct.c_int), w.LONG
            user.FindWindowW.argtypes, user.FindWindowW.restype = (w.LPCWSTR, w.LPCWSTR), w.HWND
            user.PostMessageW.argtypes = (w.HWND, w.UINT, w.WPARAM, w.LPARAM)
            user.IsWindow.argtypes = (w.HWND,)
            self.desktop = desktop
        return self.desktop

    def active(self):
        """The window in front, or None when that is Jarvis or the desktop."""
        return active_window(self._desktop())

    @staticmethod
    def _program(process):
        kernel = ct.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes, kernel.OpenProcess.restype = (w.DWORD, w.BOOL, w.DWORD), w.HANDLE
        kernel.QueryFullProcessImageNameW.argtypes = (w.HANDLE, w.DWORD, w.LPWSTR, ct.POINTER(w.DWORD))
        kernel.CloseHandle.argtypes = (w.HANDLE,)
        handle = kernel.OpenProcess(0x1000, False, process)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return ""
        try:
            path, size = ct.create_unicode_buffer(1024), w.DWORD(1024)
            return Path(path.value).stem if kernel.QueryFullProcessImageNameW(
                handle, 0, path, ct.byref(size)) else ""
        finally:
            kernel.CloseHandle(handle)

    def find_window(self, spoken):
        """The frontmost window of the app called *spoken*, minimized ones included, or None."""
        wanted = short(spoken)
        if not wanted:
            return None
        for handle, title, process in self._app_windows():
            # Apps put their own name last in the title (multi-profile browsers may append a profile segment).
            if wanted in window_app_candidates(title, self._program(process)):
                return handle
        return None

    def _app_windows(self):
        """Yield (handle, title, process) of the windows a person would call open, topmost first."""
        desktop = self._desktop()
        for handle in desktop.windows():
            cloaked, process, kind = w.DWORD(), w.DWORD(), ct.create_unicode_buffer(64)
            desktop.dwm(handle, 14, ct.byref(cloaked), ct.sizeof(cloaked))  # DWMWA_CLOAKED
            if cloaked.value or not desktop.user.IsWindowVisible(handle):
                continue
            title = desktop.title(handle)
            desktop.user.GetClassNameW(handle, kind, len(kind))
            if (not title or kind.value in SHELL_WINDOWS
                    or desktop.user.GetWindowLongW(handle, -20) & 0x80):  # WS_EX_TOOLWINDOW
                continue
            desktop.user.GetWindowThreadProcessId(handle, ct.byref(process))
            yield handle, title, process.value

    def open_windows(self):
        """Every open app window except Jarvis's own, topmost first."""
        user, front, found = self._desktop().user, self._desktop().user.GetForegroundWindow(), []
        for handle, title, process in self._app_windows():
            if process == os.getpid():
                continue
            program = self._program(process)
            # Store apps all run in one host program, so only the title names them.
            host = program.casefold() in {"applicationframehost", ""}
            app = re.split(r"\s[-–—]\s", title)[-1].strip() if host else program
            state = ("minimized" if user.IsIconic(handle) else "in front" if handle == front
                     else "maximized" if user.IsZoomed(handle) else "open")
            found.append(OpenWindow(handle, process, program, app, title, state))
        return found

    def owner(self, handle):
        """The process of a window, or 0 when the window is gone."""
        user, process = self._desktop().user, w.DWORD()
        if not user.IsWindow(handle) or not user.IsWindowVisible(handle):
            return 0
        user.GetWindowThreadProcessId(handle, ct.byref(process))
        return process.value

    def ask_to_close(self, handle):
        """Do what the X button does. The app may ask to save first. Returns whether Windows passed it on."""
        return bool(self._desktop().user.PostMessageW(handle, 0x0010, 0, 0))  # WM_CLOSE

    @staticmethod
    def _until(check):
        deadline = time.monotonic() + DONE_SECONDS
        while not check():
            if time.monotonic() > deadline:
                return False
            time.sleep(0.02)
        return True

    def show(self, handle, action):
        """Minimize, maximize or restore a window. Returns whether Windows did it."""
        user = self._desktop().user
        user.ShowWindowAsync(handle, SHOW[action])
        return self._until({"minimize": lambda: user.IsIconic(handle), "maximize": lambda: user.IsZoomed(handle),
                            "restore": lambda: not (user.IsIconic(handle) or user.IsZoomed(handle))}[action])

    def switch(self, handle):
        """Bring a window to the front. Returns whether Windows allowed it."""
        user = self._desktop().user
        if user.IsIconic(handle):
            user.ShowWindowAsync(handle, SHOW["restore"])
            self._until(lambda: not user.IsIconic(handle))
        user.SetForegroundWindow(handle)
        if user.GetForegroundWindow() == handle:
            return True
        # Windows refuses a program in the background. A press of an unused key makes this one the last to have input.
        user.keybd_event(0xE8, 0, 0, 0)
        user.keybd_event(0xE8, 0, 2, 0)
        user.SetForegroundWindow(handle)
        return self._until(lambda: user.GetForegroundWindow() == handle)

    def show_desktop(self):
        """Minimize every window, as the taskbar's own command does."""
        user = self._desktop().user
        return bool(user.PostMessageW(user.FindWindowW("Shell_TrayWnd", None), 0x0111, 419, 0))
