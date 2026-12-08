"""Platform preference detection for Windows and Qt 6.

Detects:
- System color scheme via QGuiApplication.styleHints().colorScheme()
- Windows High-Contrast via QStyleHints.accessibility().contrastPreference(),
  Win32 SPI_GETHIGHCONTRAST, and system QPalette fallback
- Windows Reduced Motion via Win32 SPI_GETCLIENTAREAANIMATION and
  QStyleHints.accessibility().motionPreference()
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import sys
from typing import Callable

from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication, QPalette

from .tokens import ResolvedTheme


# Win32 SystemParametersInfo constants
SPI_GETHIGHCONTRAST = 0x0042
SPI_GETCLIENTAREAANIMATION = 0x1042
HCF_HIGHCONTRASTON = 0x00000001


class _HIGHCONTRASTW(ctypes.Structure):
    _fields_ = [
        ("cbSize", ctypes.c_uint),
        ("dwFlags", ctypes.c_uint),
        ("lpszDefaultScheme", ctypes.c_wchar_p),
    ]


@dataclass(frozen=True)
class SystemPreferences:
    """Snapshot of OS/Qt visual and accessibility preferences."""

    color_scheme: ResolvedTheme
    high_contrast: bool
    reduced_motion: bool


def query_win32_client_area_animation() -> bool | None:
    """Query Windows SPI_GETCLIENTAREAANIMATION.

    Returns True when animations are enabled, False when disabled (reduced motion),
    or None if unavailable on the current platform.
    """
    if sys.platform != "win32":
        return None
    try:
        enabled = ctypes.c_int(1)
        ok = ctypes.windll.user32.SystemParametersInfoW(
            SPI_GETCLIENTAREAANIMATION,
            0,
            ctypes.byref(enabled),
            0,
        )
        if ok:
            return bool(enabled.value)
    except Exception:
        return None
    return None


def query_win32_high_contrast() -> bool | None:
    """Query Windows SPI_GETHIGHCONTRAST (HCF_HIGHCONTRASTON).

    Returns True if Windows High Contrast is enabled, False if disabled,
    or None if unavailable.
    """
    if sys.platform != "win32":
        return None
    try:
        hc = _HIGHCONTRASTW()
        hc.cbSize = ctypes.sizeof(_HIGHCONTRASTW)
        ok = ctypes.windll.user32.SystemParametersInfoW(
            SPI_GETHIGHCONTRAST,
            hc.cbSize,
            ctypes.byref(hc),
            0,
        )
        if ok:
            return bool(hc.dwFlags & HCF_HIGHCONTRASTON)
    except Exception:
        return None
    return None


def detect_qt_color_scheme(app: QGuiApplication | None = None) -> ResolvedTheme:
    """Detect Light/Dark from Qt styleHints().colorScheme() with palette fallback."""
    gui_app = app or QGuiApplication.instance()
    if isinstance(gui_app, QGuiApplication):
        try:
            hints = gui_app.styleHints()
            scheme = hints.colorScheme()
            if scheme == Qt.ColorScheme.Dark:
                return ResolvedTheme.DARK
            if scheme == Qt.ColorScheme.Light:
                return ResolvedTheme.LIGHT
        except RuntimeError:
            pass
        # Fallback to system palette luminance when colorScheme() is Unknown.
        pal = gui_app.palette()
        window_color = pal.color(QPalette.ColorRole.Window)
        if window_color.lightness() < 128:
            return ResolvedTheme.DARK
    return ResolvedTheme.LIGHT


def detect_palette_high_contrast(palette: QPalette | None) -> bool:
    """Heuristic fallback: detect extreme pure-black/pure-white system high-contrast palettes."""
    if palette is None:
        return False
    bg = palette.color(QPalette.ColorRole.Window)
    fg = palette.color(QPalette.ColorRole.WindowText)
    btn = palette.color(QPalette.ColorRole.Button)
    # Windows High Contrast Black / Aquatic / Dusk / Desert typically set pure #000/#FFF
    # with identical window and button backgrounds and extreme luminance separation.
    bg_l = bg.lightness()
    fg_l = fg.lightness()
    if bg_l == 0 and fg_l == 255 and btn.lightness() == 0:
        return True
    return False


def detect_high_contrast(
    app: QGuiApplication | None = None,
    *,
    win32_probe: Callable[[], bool | None] = query_win32_high_contrast,
) -> bool:
    """Detect High-Contrast mode via Qt accessibility hints, Win32 SPI, or palette fallback."""
    gui_app = app or QGuiApplication.instance()
    if isinstance(gui_app, QGuiApplication):
        try:
            hints = gui_app.styleHints()
            acc = hints.accessibility()
            if acc is not None and acc.contrastPreference() == Qt.ContrastPreference.HighContrast:
                return True
        except (AttributeError, RuntimeError):
            pass

    win32_result = win32_probe()
    if win32_result is not None:
        return win32_result

    if isinstance(gui_app, QGuiApplication):
        return detect_palette_high_contrast(gui_app.palette())
    return False


def detect_reduced_motion(
    app: QGuiApplication | None = None,
    *,
    win32_probe: Callable[[], bool | None] = query_win32_client_area_animation,
) -> bool:
    """Detect reduced-motion preference via Win32 SPI_GETCLIENTAREAANIMATION and Qt hints.

    On Windows, SPI_GETCLIENTAREAANIMATION == False means animations are disabled
    (reduced motion is active).
    """
    win32_anim = win32_probe()
    if win32_anim is False:
        return True

    gui_app = app or QGuiApplication.instance()
    if isinstance(gui_app, QGuiApplication):
        try:
            hints = gui_app.styleHints()
            acc = hints.accessibility()
            if acc is not None and hasattr(acc, "motionPreference"):
                pref = acc.motionPreference()
                if getattr(pref, "name", "") == "ReducedMotion":
                    return True
        except (AttributeError, RuntimeError):
            pass

    return False


def read_system_preferences(
    app: QGuiApplication | None = None,
    *,
    win32_high_contrast_probe: Callable[[], bool | None] = query_win32_high_contrast,
    win32_animation_probe: Callable[[], bool | None] = query_win32_client_area_animation,
) -> SystemPreferences:
    """Read a complete snapshot of current OS/Qt visual preferences."""
    return SystemPreferences(
        color_scheme=detect_qt_color_scheme(app),
        high_contrast=detect_high_contrast(app, win32_probe=win32_high_contrast_probe),
        reduced_motion=detect_reduced_motion(app, win32_probe=win32_animation_probe),
    )
