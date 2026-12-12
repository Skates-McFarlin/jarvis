"""Applies the Jarvis colours to Qt's own pieces: the tray menu, dialogs and tooltips."""

from __future__ import annotations

from PySide6.QtGui import QColor, QFont, QFontDatabase, QPalette
from PySide6.QtWidgets import QApplication

from .tokens import ThemeTokens


def build_palette(tokens: ThemeTokens) -> QPalette:
    """Build a Fusion-consistent QPalette from ThemeTokens."""
    c = tokens.colors
    palette = QPalette()

    def _set(role: QPalette.ColorRole, hex_color: str, disabled_hex: str | None = None) -> None:
        color = QColor(hex_color)
        palette.setColor(QPalette.ColorGroup.Active, role, color)
        palette.setColor(QPalette.ColorGroup.Inactive, role, color)
        palette.setColor(
            QPalette.ColorGroup.Disabled,
            role,
            QColor(disabled_hex) if disabled_hex else color,
        )

    _set(QPalette.ColorRole.Window, c.bg_canvas)
    _set(QPalette.ColorRole.WindowText, c.text_primary, c.text_disabled)
    _set(QPalette.ColorRole.Base, c.bg_input, c.bg_input_disabled)
    _set(QPalette.ColorRole.AlternateBase, c.bg_subtle)
    _set(QPalette.ColorRole.ToolTipBase, c.bg_elevated)
    _set(QPalette.ColorRole.ToolTipText, c.text_primary)
    _set(QPalette.ColorRole.Text, c.text_primary, c.text_disabled)
    _set(QPalette.ColorRole.PlaceholderText, c.text_muted, c.text_disabled)
    _set(QPalette.ColorRole.Button, c.bg_surface, c.bg_input_disabled)
    _set(QPalette.ColorRole.ButtonText, c.text_primary, c.text_disabled)
    _set(QPalette.ColorRole.BrightText, c.text_on_accent)
    _set(QPalette.ColorRole.Link, c.accent, c.text_disabled)
    _set(QPalette.ColorRole.LinkVisited, c.accent_pressed, c.text_disabled)
    _set(QPalette.ColorRole.Highlight, c.accent, c.bg_subtle)
    _set(QPalette.ColorRole.HighlightedText, c.text_on_accent, c.text_disabled)
    _set(QPalette.ColorRole.Mid, c.border_default)
    _set(QPalette.ColorRole.Dark, c.border_strong)
    _set(QPalette.ColorRole.Light, c.bg_surface)

    return palette


def apply_theme(app: QApplication, tokens: ThemeTokens) -> None:
    """Use Fusion, because the Windows styles draw dark palettes incorrectly."""
    app.setStyle("Fusion")
    fallbacks = tokens.typography.sans_fallbacks
    installed = set(QFontDatabase.families())
    font = QFont(next((name for name in fallbacks if name in installed), fallbacks[-1]))
    font.setPointSizeF(tokens.typography.body_pt)
    app.setFont(font)
    app.setPalette(build_palette(tokens))
