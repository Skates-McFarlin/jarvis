"""Present a synthetic fixture on the real Windows compositor for MSS acceptance runs."""

import ctypes as ct
import tkinter as tk
from ctypes import wintypes as w

from .screen_capture import Capture, DesktopCapture, Rect, physical_pixels
from .tool_schema import ToolError


def capture_fixtures(placement, monitor_number, overview):
    from PIL import Image, ImageTk

    desktop = DesktopCapture()
    with physical_pixels(desktop.user):
        monitors = desktop.monitor_choices()
        if not 1 <= monitor_number <= len(monitors):
            raise ToolError("capture_target", "Choose a connected benchmark monitor.")
        monitor = monitors[monitor_number - 1]
        if placement == "monitor":
            bounds = monitor
        else:
            width, height = min(monitor.width - 20, 1000), min(monitor.height - 20, 660)
            bounds = Rect(monitor.x + (monitor.width - width) // 2, monitor.y + (monitor.height - height) // 2,
                          width, height)
        try:
            root = tk.Tk()
        except tk.TclError:
            raise ToolError("fixture_window", "Tk could not open an interactive desktop fixture.") from None
        root.withdraw()
        try:
            root.overrideredirect(True)
            root.attributes("-topmost", True)
            root.configure(background="#f3f6fb")
            root.geometry(f"{bounds.width}x{bounds.height}")
            rendered = overview.pixels.resize((bounds.width, bounds.height), Image.Resampling.LANCZOS)
            photo = ImageTk.PhotoImage(rendered, master=root)
            tk.Label(root, image=photo, borderwidth=0, highlightthickness=0).pack(fill="both", expand=True)
            root.deiconify()
            root.update()
            handle = int(root.wm_frame(), 0)
            set_position = desktop.user.SetWindowPos
            set_position.argtypes = (w.HWND, w.HWND, ct.c_int, ct.c_int, ct.c_int, ct.c_int, w.UINT)
            set_position.restype = w.BOOL
            if not set_position(handle, w.HWND(-1), bounds.x, bounds.y, bounds.width, bounds.height, 0x0010):
                raise ToolError("fixture_window", "Windows could not place the synthetic fixture on the chosen monitor.")
            root.update()
            if desktop.window_region(handle, None, monitors) != bounds:
                raise ToolError("fixture_window", "The synthetic fixture did not fill the expected physical bounds.")
            target = Capture(placement, monitor_number, handle)
            left, top = 7 * bounds.width // 10, 73 * bounds.height // 100
            # Cover the label while keeping the measured native crop within the production budget.
            crop = Rect(left, top, min(bounds.width - left, 2048), min(bounds.height - top, 1024))
            full = desktop.grab(target)
            exact = desktop.grab(Capture(placement, monitor_number, handle, crop))
            desktop.window_region(handle, None, monitors)
            # The two corner colors verify that this is the synthetic window before using its pixels.
            for x, y in ((3, 3), (bounds.width - 5, bounds.height - 5)):
                if full.pixels.getpixel((x, y)) != rendered.getpixel((x, y)):
                    raise ToolError("fixture_window", "The captured pixels did not match the synthetic fixture.")
            dpi = desktop.user.GetDpiForWindow
            dpi.argtypes, dpi.restype = (w.HWND,), w.UINT
            return exact, full, {"monitor_count": len(monitors), "monitor_number": monitor_number,
                                 "monitor_bounds": monitor.box, "window_dpi": dpi(handle)}
        finally:
            root.destroy()
