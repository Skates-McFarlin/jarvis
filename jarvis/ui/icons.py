"""DPI-independent SVG icon rendering via QSvgRenderer and QIconEngine.

Avoids heavy third-party icon packs by embedding a concise set of clean 16x16
geometric SVG paths tinted dynamically to match the active ThemeTokens.
"""

from __future__ import annotations

from functools import lru_cache

from PySide6.QtCore import QByteArray, QRect, QRectF, QSize, Qt
from PySide6.QtGui import QIcon, QIconEngine, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

from .tokens import ThemeTokens


_SVG_TEMPLATE = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" '
    'viewBox="0 0 16 16" fill="none" stroke="{color}" stroke-width="1.5" '
    'stroke-linecap="round" stroke-linejoin="round">{body}</svg>'
)

# Minimal, crisp 16x16 stroke icons aligned to a clean pixel grid.
ICON_PATHS: dict[str, str] = {
    "chevron_right": '<path d="M6 3.5L10.5 8L6 12.5"/>',
    "chevron_down": '<path d="M3.5 6L8 10.5L12.5 6"/>',
    "search": '<circle cx="7.2" cy="7.2" r="4.4"/><path d="M10.5 10.5L13.5 13.5"/>',
    "close": '<path d="M4 4L12 12"/><path d="M12 4L4 12"/>',
    "check": '<path d="M3.2 8.4L6.5 11.7L12.8 4.8"/>',
    "info": '<circle cx="8" cy="8" r="5.8"/><path d="M8 7.2V11"/><path d="M8 5.1H8.01"/>',
    "warning": '<path d="M8 2.6L13.8 12.8H2.2L8 2.6Z"/><path d="M8 6.4V9.3"/><path d="M8 11.2H8.01"/>',
    "error": '<circle cx="8" cy="8" r="5.8"/><path d="M6 6L10 10"/><path d="M10 6L6 10"/>',
    "sparkle": '<path d="M8 2.2L9.4 6.6L13.8 8L9.4 9.4L8 13.8L6.6 9.4L2.2 8L6.6 6.6L8 2.2Z"/>',
    "sidebar": '<rect x="2.2" y="2.8" width="11.6" height="10.4" rx="1.6"/><path d="M6 2.8V13.2"/>',
    "send": '<path d="M2.5 8L13.5 2.8L10.4 13.5L7.6 9.4L2.5 8Z"/><path d="M7.6 9.4L13.5 2.8"/>',
    "settings": '<circle cx="8" cy="8" r="2.2"/><path d="M8 2.4V4"/><path d="M8 12V13.6"/><path d="M2.4 8H4"/><path d="M12 8H13.6"/><path d="M4 4L5.2 5.2"/><path d="M10.8 10.8L12 12"/><path d="M12 4L10.8 5.2"/><path d="M5.2 10.8L4 12"/>',
    "sun": '<circle cx="8" cy="8" r="2.8"/><path d="M8 2V3.3"/><path d="M8 12.7V14"/><path d="M2 8H3.3"/><path d="M12.7 8H14"/><path d="M3.8 3.8L4.7 4.7"/><path d="M11.3 11.3L12.2 12.2"/><path d="M12.2 3.8L11.3 4.7"/><path d="M4.7 11.3L3.8 12.2"/>',
    "moon": '<path d="M12.6 9.9A5.2 5.2 0 0 1 6.1 3.4A5.4 5.4 0 1 0 12.6 9.9Z"/>',
    "contrast": '<circle cx="8" cy="8" r="5.8"/><path d="M8 2.2V13.8"/><path d="M8 4.4L11.4 7.8"/><path d="M8 7.4L11.8 11.2"/>',
    "folder": '<path d="M2.2 4.6C2.2 3.8 2.8 3.2 3.6 3.2H6.4L7.8 4.8H12.4C13.2 4.8 13.8 5.4 13.8 6.2V11.6C13.8 12.4 13.2 13 12.4 13H3.6C2.8 13 2.2 12.4 2.2 11.6V4.6Z"/>',
    "code": '<path d="M5.5 4.8L2.4 8L5.5 11.2"/><path d="M10.5 4.8L13.6 8L10.5 11.2"/><path d="M9 3.6L7 12.4"/>',
    "plus": '<path d="M8 3.2V12.8"/><path d="M3.2 8H12.8"/>',
    "filter": '<path d="M2.4 3.5H13.6L9.4 8.3V12.4L6.6 11V8.3L2.4 3.5Z"/>',
    "panel_right": '<rect x="2.2" y="2.8" width="11.6" height="10.4" rx="1.6"/><path d="M10 2.8V13.2"/>',
    "sources": '<path d="M3 3.5H7.2C8 3.5 8.5 4 8.5 4.8V12.8C8.5 12.2 7.8 11.8 7 11.8H3V3.5Z"/><path d="M13 3.5H8.8C8 3.5 7.5 4 7.5 4.8V12.8C7.5 12.2 8.2 11.8 9 11.8H13V3.5Z"/>',
    "artifacts": '<path d="M4.2 2.4H9.4L12.4 5.4V13.6H4.2V2.4Z"/><path d="M9.4 2.4V5.4H12.4"/>',
    "tasks": '<path d="M3.2 4.6L4.6 6L7 3.6"/><path d="M8.8 4.8H13"/><path d="M3.2 10.6L4.6 12L7 9.6"/><path d="M8.8 10.8H13"/>',
    "diffs": '<path d="M3.5 5.2H8.5"/><path d="M6 2.7V7.7"/><path d="M7.5 11.2H12.5"/>',
    "knowledge": '<ellipse cx="8" cy="4.4" rx="4.6" ry="1.8"/><path d="M3.4 4.4V11.6C3.4 12.6 5.5 13.4 8 13.4C10.5 13.4 12.6 12.6 12.6 11.6V4.4"/><path d="M3.4 8C3.4 9 5.5 9.8 8 9.8C10.5 9.8 12.6 9 12.6 8"/>',
    "diagnostics": '<path d="M2.2 8.5H4.8L6.4 4.2L9.2 11.8L10.8 8.5H13.8"/>',
    "stop": '<rect x="4" y="4" width="8" height="8" rx="1.2"/>',
    "copy": '<rect x="5.5" y="5.5" width="7.5" height="7.5" rx="1.2"/><path d="M10.5 5.5V3.8C10.5 3.1 9.9 2.5 9.2 2.5H3.8C3.1 2.5 2.5 3.1 2.5 3.8V9.2C2.5 9.9 3.1 10.5 3.8 10.5H5.5"/>',
    "trash": '<path d="M2.8 4.4H13.2"/><path d="M6 4.4V2.8H10V4.4"/><path d="M4.2 4.4L4.8 13.2H11.2L11.8 4.4"/><path d="M6.8 7V10.8"/><path d="M9.2 7V10.8"/>',
    "chevron_left": '<path d="M10 3.5L5.5 8L10 12.5"/>',
    "chevron_up": '<path d="M3.5 10L8 5.5L12.5 10"/>',
    "edit": '<path d="M11.2 2.6L13.4 4.8L5.4 12.8L2.6 13.4L3.2 10.6L11.2 2.6Z"/>',
    "refresh": '<path d="M13 8A5 5 0 1 1 11.4 4.3"/><path d="M13 2.8V5.6H10.2"/>',
    "image": '<rect x="2.2" y="3" width="11.6" height="10" rx="1.5"/><circle cx="5.6" cy="6.2" r="1.1"/><path d="M2.6 11.4L6 8.2L8.8 10.6L10.8 8.8L13.4 11.4"/>',
    "shield": '<path d="M8 2.2L12.8 4.2V7.8C12.8 10.8 10.7 12.8 8 13.8C5.3 12.8 3.2 10.8 3.2 7.8V4.2L8 2.2Z"/>',
    "tool": '<path d="M10.4 2.8A3 3 0 0 0 6.8 6.4L3 10.2A1.4 1.4 0 0 0 5 12.2L8.8 8.4A3 3 0 0 0 12.4 4.8L10.8 6.4L9.6 5.2L11.2 3.6A3 3 0 0 0 10.4 2.8Z"/>',
    "mic": '<rect x="5.8" y="2.2" width="4.4" height="6.8" rx="2.2"/><path d="M3.8 7.8A4.2 4.2 0 0 0 12.2 7.8"/><path d="M8 12V14"/><path d="M5.6 14H10.4"/>',
    "mic_off": '<rect x="5.8" y="2.2" width="4.4" height="6.8" rx="2.2"/><path d="M3.8 7.8A4.2 4.2 0 0 0 12.2 7.8"/><path d="M8 12V14"/><path d="M5.6 14H10.4"/><path d="M2.5 2.5L13.5 13.5"/>',
    "volume_on": '<path d="M2.5 6H5.2L8.6 3.2V12.8L5.2 10H2.5V6Z"/><path d="M10.8 5.6A3.4 3.4 0 0 1 10.8 10.4"/><path d="M12.6 3.8A5.8 5.8 0 0 1 12.6 12.2"/>',
    "volume_off": '<path d="M2.5 6H5.2L8.6 3.2V12.8L5.2 10H2.5V6Z"/><path d="M10.8 6L14 9.2"/><path d="M14 6L10.8 9.2"/>',
    "play": '<path d="M4.5 3.2L12.8 8L4.5 12.8V3.2Z"/>',
    "external": '<path d="M9.5 2.5H13.5V6.5"/><path d="M7.5 8.5L13.5 2.5"/><path d="M12.5 9.2V12.4C12.5 13 12 13.5 11.4 13.5H3.6C3 13.5 2.5 13 2.5 12.4V4.6C2.5 4 3 3.5 3.6 3.5H6.8"/>',
    "camera": '<path d="M2.2 5.4C2.2 4.6 2.8 4 3.6 4H5.2L6.2 2.6H9.8L10.8 4H12.4C13.2 4 13.8 4.6 13.8 5.4V11.8C13.8 12.6 13.2 13.2 12.4 13.2H3.6C2.8 13.2 2.2 12.6 2.2 11.8V5.4Z"/><circle cx="8" cy="8.5" r="2.2"/>',
    "paperclip": '<path d="M11.6 6.2L6.4 11.4A2.2 2.2 0 0 1 3.3 8.3L8.8 2.8A1.5 1.5 0 0 1 10.9 4.9L5.8 10A.8.8 0 0 1 4.7 8.9L9.2 4.4"/>',
    "command": '<path d="M5.5 5.5H3.8A1.6 1.6 0 1 1 5.4 3.9V12.1A1.6 1.6 0 1 1 3.8 10.5H12.2A1.6 1.6 0 1 1 10.6 12.1V3.9A1.6 1.6 0 1 1 12.2 5.5H5.5Z"/>',
}


def available_icons() -> tuple[str, ...]:
    """Return sorted names of all built-in SVG icons."""
    return tuple(sorted(ICON_PATHS))


def build_svg_bytes(name: str, color: str) -> bytes:
    """Return UTF-8 SVG markup bytes for the named icon tinted with color."""
    if name not in ICON_PATHS:
        raise KeyError(f"Unknown icon name: {name!r}")
    svg = _SVG_TEMPLATE.format(color=color, body=ICON_PATHS[name])
    return svg.encode("utf-8")


@lru_cache(maxsize=256)
def render_svg_pixmap(
    name: str,
    color: str,
    logical_width: int,
    logical_height: int,
    dpr: float = 1.0,
) -> QPixmap:
    """Render an SVG icon into a sharp QPixmap at the exact physical pixel size."""
    safe_dpr = max(1.0, round(float(dpr), 2))
    phys_w = max(1, int(round(logical_width * safe_dpr)))
    phys_h = max(1, int(round(logical_height * safe_dpr)))

    renderer = QSvgRenderer(QByteArray(build_svg_bytes(name, color)))
    pixmap = QPixmap(phys_w, phys_h)
    pixmap.fill(Qt.GlobalColor.transparent)

    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
    renderer.render(painter, QRectF(0.0, 0.0, float(phys_w), float(phys_h)))
    painter.end()

    pixmap.setDevicePixelRatio(safe_dpr)
    return pixmap


class SvgIconEngine(QIconEngine):
    """DPI-aware QIconEngine backed by QSvgRenderer."""

    def __init__(
        self,
        name: str,
        *,
        normal_color: str,
        disabled_color: str,
        selected_color: str | None = None,
    ) -> None:
        super().__init__()
        if name not in ICON_PATHS:
            raise KeyError(f"Unknown icon name: {name!r}")
        self._name = name
        self._normal_color = normal_color
        self._disabled_color = disabled_color
        self._selected_color = selected_color or normal_color

    def _color_for_mode(self, mode: QIcon.Mode) -> str:
        if mode == QIcon.Mode.Disabled:
            return self._disabled_color
        if mode == QIcon.Mode.Selected:
            return self._selected_color
        return self._normal_color

    def paint(
        self,
        painter: QPainter,
        rect: QRect,
        mode: QIcon.Mode,
        state: QIcon.State,
    ) -> None:
        if rect.isEmpty():
            return
        dpr = 1.0
        device = painter.device()
        if device is not None and hasattr(device, "devicePixelRatioF"):
            dpr = float(device.devicePixelRatioF()) or 1.0
        pixmap = render_svg_pixmap(
            self._name,
            self._color_for_mode(mode),
            rect.width(),
            rect.height(),
            dpr,
        )
        painter.drawPixmap(rect, pixmap)

    def pixmap(self, size: QSize, mode: QIcon.Mode, state: QIcon.State) -> QPixmap:
        return self.scaledPixmap(size, mode, state, 1.0)

    def scaledPixmap(
        self,
        size: QSize,
        mode: QIcon.Mode,
        state: QIcon.State,
        scale: float,
    ) -> QPixmap:
        return render_svg_pixmap(
            self._name,
            self._color_for_mode(mode),
            max(1, size.width()),
            max(1, size.height()),
            scale,
        )

    def clone(self) -> QIconEngine:
        return SvgIconEngine(
            self._name,
            normal_color=self._normal_color,
            disabled_color=self._disabled_color,
            selected_color=self._selected_color,
        )


def make_icon(
    name: str,
    *,
    color: str,
    disabled_color: str | None = None,
    selected_color: str | None = None,
) -> QIcon:
    """Build a DPI-independent QIcon for the named built-in SVG."""
    return QIcon(
        SvgIconEngine(
            name,
            normal_color=color,
            disabled_color=disabled_color or color,
            selected_color=selected_color or color,
        )
    )


def make_themed_icon(
    name: str,
    tokens: ThemeTokens,
    *,
    role: str = "default",
) -> QIcon:
    """Build a themed QIcon using semantic roles from ThemeTokens."""
    c = tokens.colors
    role_colors = {
        "default": c.text_secondary,
        "primary": c.text_primary,
        "muted": c.text_muted,
        "accent": c.accent,
        "on_accent": c.text_on_accent,
        "on_danger": c.text_on_danger,
        "info": c.info_fg,
        "success": c.success_fg,
        "warning": c.warning_fg,
        "danger": c.danger_fg,
    }
    fg = role_colors.get(role, c.text_secondary)
    return make_icon(
        name,
        color=fg,
        disabled_color=c.text_disabled,
        selected_color=c.text_on_accent if tokens.is_high_contrast else fg,
    )
