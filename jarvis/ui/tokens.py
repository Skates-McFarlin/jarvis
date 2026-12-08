"""Typed design tokens for the Jarvis PySide6 Product Design System.

All visual values (colors, typography, spacing, radii, elevation, motion) live in
frozen dataclasses so the QSS compiler, QPalette builder, SVG icon renderer, and
motion helpers share a single source of truth without per-widget inline styles.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class ThemeMode(str, Enum):
    """User-selectable theme preference."""

    SYSTEM = "system"
    LIGHT = "light"
    DARK = "dark"
    HIGH_CONTRAST = "high_contrast"


class ResolvedTheme(str, Enum):
    """Concrete resolved theme applied to the application."""

    LIGHT = "light"
    DARK = "dark"
    HIGH_CONTRAST = "high_contrast"


@dataclass(frozen=True)
class ColorTokens:
    """Semantic color roles for surfaces, text, borders, accents, and states."""

    # Surfaces
    bg_canvas: str
    bg_surface: str
    bg_subtle: str
    bg_elevated: str
    bg_hover: str
    bg_active: str
    bg_selected: str
    bg_input: str
    bg_input_disabled: str
    bg_code: str

    # Typography
    text_primary: str
    text_secondary: str
    text_muted: str
    text_disabled: str
    text_on_accent: str
    text_on_danger: str

    # Borders & dividers
    border_subtle: str
    border_default: str
    border_strong: str
    divider: str

    # Accent & focus
    accent: str
    accent_hover: str
    accent_pressed: str
    accent_subtle: str
    accent_border: str
    focus_ring: str

    # Semantic tones
    info_fg: str
    info_bg: str
    info_border: str

    success_fg: str
    success_bg: str
    success_border: str

    warning_fg: str
    warning_bg: str
    warning_border: str

    danger_fg: str
    danger_bg: str
    danger_border: str
    danger_solid: str
    danger_solid_hover: str
    danger_solid_pressed: str

    # Scrollbar
    scrollbar_thumb: str
    scrollbar_thumb_hover: str


@dataclass(frozen=True)
class TypographyTokens:
    """Point-based typography scale that scales cleanly across 100%-200% DPI."""

    sans_fallbacks: tuple[str, ...] = (
        "Segoe UI Variable Text",
        "Segoe UI",
        "Inter",
        "Arial",
    )
    mono_fallbacks: tuple[str, ...] = (
        "Cascadia Code",
        "Cascadia Mono",
        "Consolas",
        "Courier New",
    )

    # Point sizes (pt, DPI-independent in Qt)
    display_pt: float = 18.0
    title_pt: float = 14.0
    section_pt: float = 11.5
    body_pt: float = 10.0
    prose_pt: float = 10.5
    caption_pt: float = 9.0
    mono_pt: float = 9.5
    mono_small_pt: float = 8.5

    # Line-height percentages for QTextBlockFormat / prose readability
    prose_line_height_pct: float = 148.0
    mono_line_height_pct: float = 140.0


@dataclass(frozen=True)
class SpacingTokens:
    """4px-based spacing scale for generous, quiet layouts."""

    xxs: int = 2
    xs: int = 4
    sm: int = 8
    md: int = 12
    lg: int = 16
    xl: int = 24
    xxl: int = 32

    control_pad_x: int = 12
    control_pad_y: int = 7
    control_min_height: int = 32
    control_sm_height: int = 26


@dataclass(frozen=True)
class RadiusTokens:
    """Restrained corner radii."""

    none: int = 0
    sm: int = 4
    md: int = 6
    lg: int = 8
    pill: int = 10


@dataclass(frozen=True)
class ElevationTokens:
    """Border-width and outline elevation tokens (no heavy drop shadows)."""

    border_width: int = 1
    focus_ring_width: int = 2
    high_contrast_border_width: int = 2


@dataclass(frozen=True)
class MotionTokens:
    """Animation durations in milliseconds (0 when reduced motion is active)."""

    fast_ms: int = 110
    normal_ms: int = 170
    slow_ms: int = 240

    def effective(self, duration_ms: int, *, reduced_motion: bool) -> int:
        """Return 0 when reduced motion is active, otherwise duration_ms."""
        return 0 if reduced_motion else max(0, int(duration_ms))


@dataclass(frozen=True)
class ThemeTokens:
    """Complete token bundle for a resolved theme."""

    name: ResolvedTheme
    is_dark: bool
    is_high_contrast: bool
    colors: ColorTokens
    typography: TypographyTokens = TypographyTokens()
    spacing: SpacingTokens = SpacingTokens()
    radii: RadiusTokens = RadiusTokens()
    elevation: ElevationTokens = ElevationTokens()
    motion: MotionTokens = MotionTokens()

    @property
    def active_border_width(self) -> int:
        return (
            self.elevation.high_contrast_border_width
            if self.is_high_contrast
            else self.elevation.border_width
        )


LIGHT_COLORS = ColorTokens(
    bg_canvas="#F7F8FA",
    bg_surface="#FFFFFF",
    bg_subtle="#F1F3F6",
    bg_elevated="#FFFFFF",
    bg_hover="#E9EDF3",
    bg_active="#DFE5EE",
    bg_selected="#E7F0FE",
    bg_input="#FFFFFF",
    bg_input_disabled="#F3F4F6",
    bg_code="#F3F5F8",
    text_primary="#14171F",
    text_secondary="#475467",
    text_muted="#5F6B7D",
    text_disabled="#98A2B3",
    text_on_accent="#FFFFFF",
    text_on_danger="#FFFFFF",
    border_subtle="#E4E7EC",
    border_default="#D0D5DD",
    border_strong="#98A2B3",
    divider="#E4E7EC",
    accent="#2563EB",
    accent_hover="#1D4ED8",
    accent_pressed="#1E40AF",
    accent_subtle="#EFF6FF",
    accent_border="#BFDBFE",
    focus_ring="#2563EB",
    info_fg="#1D4ED8",
    info_bg="#EFF6FF",
    info_border="#BFDBFE",
    success_fg="#166534",
    success_bg="#ECFDF3",
    success_border="#A7F3D0",
    warning_fg="#92400E",
    warning_bg="#FFFBEB",
    warning_border="#FDE68A",
    danger_fg="#B91C1C",
    danger_bg="#FEF2F2",
    danger_border="#FECACA",
    danger_solid="#DC2626",
    danger_solid_hover="#B91C1C",
    danger_solid_pressed="#991B1B",
    scrollbar_thumb="#C8D0DC",
    scrollbar_thumb_hover="#98A2B3",
)

DARK_COLORS = ColorTokens(
    bg_canvas="#111318",
    bg_surface="#171A21",
    bg_subtle="#1E222B",
    bg_elevated="#202530",
    bg_hover="#262C38",
    bg_active="#2E3545",
    bg_selected="#1C2C4A",
    bg_input="#14171E",
    bg_input_disabled="#1B1F27",
    bg_code="#14171E",
    text_primary="#F1F3F7",
    text_secondary="#B4BDCD",
    text_muted="#8A95A8",
    text_disabled="#5C6678",
    text_on_accent="#0B101A",
    text_on_danger="#FFFFFF",
    border_subtle="#252B37",
    border_default="#333B4B",
    border_strong="#4C566A",
    divider="#252B37",
    accent="#60A5FA",
    accent_hover="#7BB5FC",
    accent_pressed="#3B82F6",
    accent_subtle="#182640",
    accent_border="#2B4878",
    focus_ring="#7BB5FC",
    info_fg="#93C5FD",
    info_bg="#16243D",
    info_border="#2B4878",
    success_fg="#86EFAC",
    success_bg="#122B1E",
    success_border="#1F5135",
    warning_fg="#FCD34D",
    warning_bg="#2E2310",
    warning_border="#5C4419",
    danger_fg="#FCA5A5",
    danger_bg="#331619",
    danger_border="#6B2830",
    danger_solid="#DC2626",
    danger_solid_hover="#EF4444",
    danger_solid_pressed="#B91C1C",
    scrollbar_thumb="#384152",
    scrollbar_thumb_hover="#525E75",
)

HIGH_CONTRAST_COLORS = ColorTokens(
    bg_canvas="#000000",
    bg_surface="#000000",
    bg_subtle="#0A0A0A",
    bg_elevated="#000000",
    bg_hover="#1A1A1A",
    bg_active="#262626",
    bg_selected="#1AEBFF",
    bg_input="#000000",
    bg_input_disabled="#000000",
    bg_code="#000000",
    text_primary="#FFFFFF",
    text_secondary="#FFFFFF",
    text_muted="#E0E0E0",
    text_disabled="#767676",
    text_on_accent="#000000",
    text_on_danger="#000000",
    border_subtle="#FFFFFF",
    border_default="#FFFFFF",
    border_strong="#FFFFFF",
    divider="#FFFFFF",
    accent="#1AEBFF",
    accent_hover="#70F3FF",
    accent_pressed="#00C8DB",
    accent_subtle="#000000",
    accent_border="#1AEBFF",
    focus_ring="#FFFF00",
    info_fg="#1AEBFF",
    info_bg="#000000",
    info_border="#1AEBFF",
    success_fg="#3FF23F",
    success_bg="#000000",
    success_border="#3FF23F",
    warning_fg="#FFFF00",
    warning_bg="#000000",
    warning_border="#FFFF00",
    danger_fg="#FF7B7B",
    danger_bg="#000000",
    danger_border="#FF7B7B",
    danger_solid="#FF7B7B",
    danger_solid_hover="#FFA3A3",
    danger_solid_pressed="#FF5252",
    scrollbar_thumb="#FFFFFF",
    scrollbar_thumb_hover="#FFFF00",
)

LIGHT_THEME = ThemeTokens(
    name=ResolvedTheme.LIGHT,
    is_dark=False,
    is_high_contrast=False,
    colors=LIGHT_COLORS,
)

DARK_THEME = ThemeTokens(
    name=ResolvedTheme.DARK,
    is_dark=True,
    is_high_contrast=False,
    colors=DARK_COLORS,
)

HIGH_CONTRAST_THEME = ThemeTokens(
    name=ResolvedTheme.HIGH_CONTRAST,
    is_dark=True,
    is_high_contrast=True,
    colors=HIGH_CONTRAST_COLORS,
    radii=RadiusTokens(none=0, sm=2, md=4, lg=4, pill=4),
)

THEMES: dict[ResolvedTheme, ThemeTokens] = {
    ResolvedTheme.LIGHT: LIGHT_THEME,
    ResolvedTheme.DARK: DARK_THEME,
    ResolvedTheme.HIGH_CONTRAST: HIGH_CONTRAST_THEME,
}


def get_theme_tokens(theme: ResolvedTheme) -> ThemeTokens:
    """Return the immutable ThemeTokens bundle for a resolved theme."""
    return THEMES[theme]
