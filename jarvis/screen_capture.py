"""Physical-pixel screen capture on the interactive Windows desktop."""

import ctypes as ct
import sys
from contextlib import contextmanager
from ctypes import wintypes as w
from dataclasses import dataclass

from .tool_schema import ToolError


@dataclass(frozen=True)
class Rect:
    x: int
    y: int
    width: int
    height: int

    @property
    def box(self):
        return self.x, self.y, self.x + self.width, self.y + self.height

    def intersection(self, other):
        ax, ay, ar, ab = self.box
        bx, by, br, bb = other.box
        x, y = max(ax, bx), max(ay, by)
        return Rect(x, y, min(ar, br) - x, min(ab, bb) - y)

    @property
    def area(self):
        return max(0, self.width) * max(0, self.height)


@dataclass(frozen=True)
class Capture:
    target: str = "foreground"
    monitor: int = 1
    window: int | None = None
    crop: Rect | None = None


@dataclass
class Frame:
    pixels: object
    bounds: Rect
    target: str
    crop: bool
    tree: object = None  # The window's controls from screen_uia. With a usable tree, pixels may be None.


def capture_bounds(target, crop, monitors, covers=()):
    region = target
    if crop is not None:
        if not crop.area or crop.intersection(Rect(0, 0, target.width, target.height)) != crop:
            raise ToolError("invalid_crop", "The crop must fit inside the target, in physical target-relative pixels.")
        region = Rect(target.x + crop.x, target.y + crop.y, crop.width, crop.height)
        if max(region.width, region.height) > 2048 or region.area > 3_145_728:
            raise ToolError("invalid_crop", "Choose a native crop up to 2048 pixels on either edge and 3 megapixels.")
    # Subtract each monitor from the requested rectangle. Gaps in a virtual desktop
    # cannot be treated as captured pixels, even when their bounding rectangle fits.
    uncovered = [region]
    for monitor in monitors:
        remaining = []
        for piece in uncovered:
            overlap = piece.intersection(monitor)
            if not overlap.area:
                remaining.append(piece)
                continue
            x, y, right, bottom = piece.box
            ix, iy, ir, ib = overlap.box
            remaining.extend(part for part in (
                Rect(x, y, right - x, iy - y), Rect(x, ib, right - x, bottom - ib),
                Rect(x, iy, ix - x, ib - iy), Rect(ir, iy, right - ir, ib - iy),
            ) if part.area)
        uncovered = remaining
    if uncovered:
        raise ToolError("offscreen", "Part of the requested area is offscreen. Move the window or select a visible crop.")
    if any(region.intersection(cover).area for cover in covers):
        raise ToolError("occluded", "Another window covers the requested area. Bring the selected window into view.")
    if region.area > 35_000_000:
        raise ToolError("capture_size", "The target is too large. Select a smaller area.")
    return region


def windows_api():
    if sys.platform != "win32":
        raise ToolError("capture_unavailable", "Screenshot capture requires an interactive Windows desktop.")
    user = ct.WinDLL("user32", use_last_error=True)
    signatures = {
        "GetForegroundWindow": (w.HWND, ()),
        "GetWindow": (w.HWND, (w.HWND, w.UINT)),
        "GetWindowRect": (w.BOOL, (w.HWND, ct.POINTER(w.RECT))),
        "IsWindow": (w.BOOL, (w.HWND,)),
        "IsWindowVisible": (w.BOOL, (w.HWND,)),
        "IsIconic": (w.BOOL, (w.HWND,)),
        "SetThreadDpiAwarenessContext": (ct.c_void_p, (ct.c_void_p,)),
        "GetWindowTextW": (ct.c_int, (w.HWND, w.LPWSTR, ct.c_int)),
        "GetClassNameW": (ct.c_int, (w.HWND, w.LPWSTR, ct.c_int)),
        "GetWindowThreadProcessId": (w.DWORD, (w.HWND, ct.POINTER(w.DWORD))),
        "GetTopWindow": (w.HWND, (w.HWND,)),
        "RegisterHotKey": (w.BOOL, (w.HWND, ct.c_int, w.UINT, w.UINT)),
        "UnregisterHotKey": (w.BOOL, (w.HWND, ct.c_int)),
        "PeekMessageW": (w.BOOL, (ct.POINTER(w.MSG), w.HWND, w.UINT, w.UINT, w.UINT)),
        "GetWindowDisplayAffinity": (w.BOOL, (w.HWND, ct.POINTER(w.DWORD))),
    }
    for name, (result, args) in signatures.items():
        call = getattr(user, name)
        call.argtypes, call.restype = args, result
    return user


@contextmanager
def physical_pixels(user):
    previous = user.SetThreadDpiAwarenessContext(ct.c_void_p(-4))  # PER_MONITOR_AWARE_V2
    if not previous:
        raise ToolError("dpi_unavailable", "Windows could not enable physical per-monitor coordinates.")
    try:
        yield
    finally:
        user.SetThreadDpiAwarenessContext(previous)


class PillowCapture:
    """Use Pillow's Windows screen reader when the optional MSS module is absent."""

    def __init__(self, user):
        self.monitors = [{}]
        callback_type = ct.WINFUNCTYPE(w.BOOL, w.HANDLE, w.HDC, ct.POINTER(w.RECT), w.LPARAM)

        @callback_type
        def collect(_monitor, _dc, box, _data):
            rect = box.contents
            self.monitors.append({"left": rect.left, "top": rect.top, "width": rect.right - rect.left,
                                  "height": rect.bottom - rect.top})
            return True

        enumerate_monitors = user.EnumDisplayMonitors
        enumerate_monitors.argtypes = (w.HDC, ct.POINTER(w.RECT), callback_type, w.LPARAM)
        enumerate_monitors.restype = w.BOOL
        if not enumerate_monitors(None, None, collect, 0):
            raise ToolError("capture_unavailable", "Windows could not enumerate monitors on this desktop.")

    @staticmethod
    def pixels(region):
        from PIL import ImageGrab

        return ImageGrab.grab(bbox=region.box, all_screens=True).convert("RGB")


class DesktopCapture:
    def __init__(self):
        self.user = windows_api()
        self.dwm = ct.WinDLL("dwmapi").DwmGetWindowAttribute
        self.dwm.argtypes = (w.HWND, w.DWORD, ct.c_void_p, w.DWORD)
        self.dwm.restype = ct.c_long

    def visible(self, handle):
        cloaked = w.DWORD()
        self.dwm(handle, 14, ct.byref(cloaked), ct.sizeof(cloaked))  # DWMWA_CLOAKED
        return self.user.IsWindowVisible(handle) and not self.user.IsIconic(handle) and not cloaked.value

    def windows(self):
        """Walk top-level windows in compositor order, topmost first."""
        current = self.user.GetTopWindow(None)
        seen = set()
        while current and current not in seen:
            seen.add(current)
            yield current
            current = self.user.GetWindow(current, 2)  # GW_HWNDNEXT

    def choices(self):
        result = []
        for handle in self.windows():
            if self.visible(handle):
                title = self.title(handle)
                if title:
                    result.append((handle, title))
        return result

    def title(self, handle):
        text = ct.create_unicode_buffer(256)
        self.user.GetWindowTextW(handle, text, len(text))
        return text.value

    def handle(self, request):
        return self.user.GetForegroundWindow() if request.target == "foreground" else request.window

    def rect(self, handle):
        native = w.RECT()
        # DWM extended frame bounds omit the invisible resize borders and are physical pixels.
        if self.dwm(handle, 9, ct.byref(native), ct.sizeof(native)) and not self.user.GetWindowRect(
                handle, ct.byref(native)):
            return Rect(0, 0, 0, 0)
        return Rect(native.left, native.top, native.right - native.left, native.bottom - native.top)

    @contextmanager
    def capture_reader(self):
        try:
            from mss import mss
        except ImportError:
            reader = PillowCapture(self.user)
            yield self.monitors(reader), reader.pixels
            return
        from PIL import Image
        from mss.exception import ScreenShotError

        with mss() as screen:
            def pixels(region):
                try:
                    shot = screen.grab(region.box)
                except ScreenShotError as exc:
                    raise OSError("MSS could not read this desktop.") from exc
                return Image.frombytes("RGB", (shot.width, shot.height), shot.bgra, "raw", "BGRX")

            yield self.monitors(screen), pixels

    @staticmethod
    def monitors(screen):
        return [Rect(item["left"], item["top"], item["width"], item["height"])
                for item in screen.monitors[1:]]

    def monitor_choices(self):
        with physical_pixels(self.user), self.capture_reader() as (monitors, _pixels):
            return monitors

    def window_bounds(self, handle):
        """Bounds of a window that may be read. Refuses hidden windows and ones protected from capture."""
        if not handle or not self.user.IsWindow(handle) or not self.visible(handle):
            raise ToolError("hidden_window", "The selected window is minimized, closed, or hidden.")
        affinity = w.DWORD()
        if self.user.GetWindowDisplayAffinity(handle, ct.byref(affinity)) and affinity.value:
            raise ToolError("hidden_window", "Windows has protected the selected window from capture.")
        target = self.rect(handle)
        if not target.area:
            raise ToolError("hidden_window", "The selected window has no visible bounds.")
        return target

    def window_region(self, handle, crop, monitors):
        target = self.window_bounds(handle)
        above = []
        for current in self.windows():
            if current == handle:
                return capture_bounds(target, crop, monitors, above)
            if self.visible(current):
                above.append(self.rect(current))
        raise ToolError("hidden_window", "The selected window is unavailable on this desktop.")

    def grab(self, request):
        if request.target not in {"monitor", "foreground", "window"}:
            raise ToolError("capture_target", "Choose a monitor, a selected window, or the foreground window.")
        with physical_pixels(self.user), self.capture_reader() as (monitors, read_pixels):
            if request.target == "monitor":
                if not 1 <= request.monitor <= len(monitors):
                    raise ToolError("capture_target", "Choose a connected monitor by its one-based number.")
                region = capture_bounds(monitors[request.monitor - 1], request.crop, monitors)
                handle = None
            else:
                handle = self.handle(request)
                region = self.window_region(handle, request.crop, monitors)
            try:
                pixels = read_pixels(region)
            except OSError:
                raise ToolError("capture_unavailable", "Windows could not read pixels from this desktop.") from None
            if handle and self.window_region(handle, request.crop, monitors) != region:
                raise ToolError("capture_moved", "The window moved during capture. Try again.")
        return Frame(pixels, region, request.target, request.crop is not None)
