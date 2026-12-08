"""QPalette builder and single-pass QSS stylesheet compiler for ThemeTokens.

All visual styling is compiled into one structured QSS document per theme and
applied at the QApplication level alongside a Fusion-tuned QPalette. Widgets
opt into semantic variants via Qt dynamic properties (e.g., `variant`, `tone`,
`size`, `textRole`) instead of per-widget inline `setStyleSheet()` calls.
"""

from __future__ import annotations

from PySide6.QtGui import QColor, QPalette

from .tokens import ThemeTokens
from .typography import resolve_mono_family, resolve_sans_family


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


def compile_stylesheet(tokens: ThemeTokens) -> str:
    """Compile a single structured QSS stylesheet from ThemeTokens."""
    c = tokens.colors
    t = tokens.typography
    s = tokens.spacing
    r = tokens.radii
    e = tokens.elevation

    bw = tokens.active_border_width
    fw = e.focus_ring_width
    sans = resolve_sans_family(t)
    mono = resolve_mono_family(t)

    # Selected list item text color adapts to high contrast where bg_selected is bright accent.
    list_sel_fg = c.text_on_accent if tokens.is_high_contrast else c.text_primary
    ghost_border = c.border_default if tokens.is_high_contrast else "transparent"
    ghost_hover_border = c.border_strong if tokens.is_high_contrast else "transparent"
    drawer_border = c.border_default if tokens.is_high_contrast else c.border_subtle
    empty_border = f"{bw}px solid {c.border_default}" if tokens.is_high_contrast else "none"

    return f"""
/* ==========================================================================
   Jarvis Product Design System — Compiled QSS ({tokens.name.value})
   ========================================================================== */

QWidget {{
    font-family: "{sans}", "Segoe UI", sans-serif;
    font-size: {t.body_pt:g}pt;
    color: {c.text_primary};
    selection-background-color: {c.accent};
    selection-color: {c.text_on_accent};
}}

QMainWindow, QDialog {{
    background-color: {c.bg_canvas};
}}

QWidget[surface="canvas"] {{
    background-color: {c.bg_canvas};
}}

QWidget[surface="panel"] {{
    background-color: {c.bg_surface};
}}

QWidget[surface="subtle"] {{
    background-color: {c.bg_subtle};
}}

QFrame[divider="horizontal"] {{
    background-color: {c.divider};
    max-height: {bw}px;
    min-height: {bw}px;
    border: none;
}}

QFrame[divider="vertical"] {{
    background-color: {c.divider};
    max-width: {bw}px;
    min-width: {bw}px;
    border: none;
}}

/* --------------------------------------------------------------------------
   Typography Roles
   -------------------------------------------------------------------------- */
QLabel {{
    background: transparent;
    color: {c.text_primary};
}}

QLabel[textRole="display"] {{
    font-size: {t.display_pt:g}pt;
    font-weight: 600;
    color: {c.text_primary};
}}

QLabel[textRole="title"] {{
    font-size: {t.title_pt:g}pt;
    font-weight: 600;
    color: {c.text_primary};
}}

QLabel[textRole="section"] {{
    font-size: {t.section_pt:g}pt;
    font-weight: 600;
    color: {c.text_primary};
}}

QLabel[textRole="prose"] {{
    font-size: {t.prose_pt:g}pt;
    color: {c.text_primary};
}}

QLabel[textRole="secondary"] {{
    font-size: {t.body_pt:g}pt;
    color: {c.text_secondary};
}}

QLabel[textRole="caption"] {{
    font-size: {t.caption_pt:g}pt;
    color: {c.text_muted};
}}

QLabel[textRole="mono"] {{
    font-family: "{mono}", "Consolas", monospace;
    font-size: {t.mono_pt:g}pt;
    color: {c.text_primary};
}}

/* --------------------------------------------------------------------------
   Buttons (JarvisButton, IconButton)
   -------------------------------------------------------------------------- */
QPushButton[jarvisPrimitive="button"] {{
    min-height: {s.control_min_height}px;
    padding: {s.control_pad_y - 1}px {s.control_pad_x}px;
    border-radius: {r.md}px;
    border: {bw}px solid {c.border_default};
    background-color: {c.bg_surface};
    color: {c.text_primary};
    font-weight: 500;
    outline: none;
}}

QPushButton[jarvisPrimitive="button"][size="sm"] {{
    min-height: {s.control_sm_height}px;
    padding: 3px {s.sm + 2}px;
    font-size: {t.caption_pt:g}pt;
    border-radius: {r.sm}px;
}}

QPushButton[jarvisPrimitive="button"]:hover {{
    background-color: {c.bg_hover};
    border-color: {c.border_strong};
}}

QPushButton[jarvisPrimitive="button"]:pressed {{
    background-color: {c.bg_active};
}}

QPushButton[jarvisPrimitive="button"]:focus {{
    border: {fw}px solid {c.focus_ring};
    padding: {max(1, s.control_pad_y - 2)}px {max(2, s.control_pad_x - 1)}px;
}}

QPushButton[jarvisPrimitive="button"][size="sm"]:focus {{
    padding: 2px {s.sm + 1}px;
}}

QPushButton[jarvisPrimitive="button"]:disabled {{
    background-color: {c.bg_input_disabled};
    color: {c.text_disabled};
    border-color: {c.border_subtle};
}}

/* Primary variant */
QPushButton[jarvisPrimitive="button"][variant="primary"] {{
    background-color: {c.accent};
    color: {c.text_on_accent};
    border: {bw}px solid {c.accent};
}}

QPushButton[jarvisPrimitive="button"][variant="primary"]:hover {{
    background-color: {c.accent_hover};
    border-color: {c.accent_hover};
}}

QPushButton[jarvisPrimitive="button"][variant="primary"]:pressed {{
    background-color: {c.accent_pressed};
    border-color: {c.accent_pressed};
}}

QPushButton[jarvisPrimitive="button"][variant="primary"]:focus {{
    border: {fw}px solid {c.focus_ring};
}}

QPushButton[jarvisPrimitive="button"][variant="primary"]:disabled {{
    background-color: {c.bg_subtle};
    color: {c.text_disabled};
    border-color: {c.border_subtle};
}}

/* Ghost variant */
QPushButton[jarvisPrimitive="button"][variant="ghost"] {{
    background-color: transparent;
    border: {bw}px solid {ghost_border};
    color: {c.text_secondary};
}}

QPushButton[jarvisPrimitive="button"][variant="ghost"]:hover {{
    background-color: {c.bg_hover};
    border-color: {ghost_hover_border};
    color: {c.text_primary};
}}

QPushButton[jarvisPrimitive="button"][variant="ghost"]:pressed {{
    background-color: {c.bg_active};
    color: {c.text_primary};
}}

QPushButton[jarvisPrimitive="button"][variant="ghost"]:focus {{
    border: {fw}px solid {c.focus_ring};
}}

/* Danger variant */
QPushButton[jarvisPrimitive="button"][variant="danger"] {{
    background-color: {c.danger_solid};
    color: {c.text_on_danger};
    border: {bw}px solid {c.danger_solid};
}}

QPushButton[jarvisPrimitive="button"][variant="danger"]:hover {{
    background-color: {c.danger_solid_hover};
    border-color: {c.danger_solid_hover};
}}

QPushButton[jarvisPrimitive="button"][variant="danger"]:pressed {{
    background-color: {c.danger_solid_pressed};
    border-color: {c.danger_solid_pressed};
}}

QPushButton[jarvisPrimitive="button"][variant="danger"]:focus {{
    border: {fw}px solid {c.focus_ring};
}}

/* Icon-only button */
QPushButton[jarvisPrimitive="iconButton"] {{
    min-width: 30px;
    max-width: 30px;
    min-height: 30px;
    max-height: 30px;
    padding: 0px;
    border-radius: {r.md}px;
    border: {bw}px solid {ghost_border};
    background-color: transparent;
    outline: none;
}}

QPushButton[jarvisPrimitive="iconButton"]:hover {{
    background-color: {c.bg_hover};
    border-color: {ghost_hover_border};
}}

QPushButton[jarvisPrimitive="iconButton"]:pressed {{
    background-color: {c.bg_active};
}}

QPushButton[jarvisPrimitive="iconButton"]:focus {{
    border: {fw}px solid {c.focus_ring};
}}

QPushButton[jarvisPrimitive="iconButton"]:disabled {{
    color: {c.text_disabled};
    background-color: transparent;
}}

/* --------------------------------------------------------------------------
   Inputs (JarvisLineEdit, JarvisSearchInput, JarvisTextEdit, QComboBox)
   -------------------------------------------------------------------------- */
QLineEdit[jarvisPrimitive="lineEdit"] {{
    min-height: {s.control_min_height}px;
    padding: 4px {s.md - 2}px;
    border-radius: {r.md}px;
    border: {bw}px solid {c.border_default};
    background-color: {c.bg_input};
    color: {c.text_primary};
}}

QLineEdit[jarvisPrimitive="lineEdit"]:hover {{
    border-color: {c.border_strong};
}}

QLineEdit[jarvisPrimitive="lineEdit"]:focus {{
    border: {fw}px solid {c.focus_ring};
    padding: 3px {s.md - 3}px;
}}

QLineEdit[jarvisPrimitive="lineEdit"][invalid="true"] {{
    border: {max(bw, 1)}px solid {c.danger_fg};
}}

QLineEdit[jarvisPrimitive="lineEdit"][invalid="true"]:focus {{
    border: {fw}px solid {c.danger_fg};
}}

QLineEdit[jarvisPrimitive="lineEdit"]:disabled {{
    background-color: {c.bg_input_disabled};
    color: {c.text_disabled};
    border-color: {c.border_subtle};
}}

QPlainTextEdit[jarvisPrimitive="textEdit"],
QTextEdit[jarvisPrimitive="textEdit"] {{
    padding: {s.sm}px {s.md - 2}px;
    border-radius: {r.md}px;
    border: {bw}px solid {c.border_default};
    background-color: {c.bg_input};
    color: {c.text_primary};
}}

QPlainTextEdit[jarvisPrimitive="textEdit"][textRole="mono"],
QTextEdit[jarvisPrimitive="textEdit"][textRole="mono"] {{
    font-family: "{mono}", "Consolas", monospace;
    font-size: {t.mono_pt:g}pt;
    background-color: {c.bg_code};
}}

QPlainTextEdit[jarvisPrimitive="textEdit"]:hover,
QTextEdit[jarvisPrimitive="textEdit"]:hover {{
    border-color: {c.border_strong};
}}

QPlainTextEdit[jarvisPrimitive="textEdit"]:focus,
QTextEdit[jarvisPrimitive="textEdit"]:focus {{
    border: {fw}px solid {c.focus_ring};
}}

QPlainTextEdit[jarvisPrimitive="textEdit"]:disabled,
QTextEdit[jarvisPrimitive="textEdit"]:disabled {{
    background-color: {c.bg_input_disabled};
    color: {c.text_disabled};
}}

/* Search input container */
QFrame[jarvisPrimitive="searchInput"] {{
    min-height: {s.control_min_height}px;
    border-radius: {r.md}px;
    border: {bw}px solid {c.border_default};
    background-color: {c.bg_input};
}}

QFrame[jarvisPrimitive="searchInput"][focused="true"] {{
    border: {fw}px solid {c.focus_ring};
}}

QLineEdit[jarvisRole="searchField"] {{
    border: none;
    background: transparent;
    padding: 4px 2px;
    color: {c.text_primary};
}}

QComboBox {{
    min-height: {s.control_sm_height + 2}px;
    padding: 3px {s.md}px 3px {s.sm + 2}px;
    border-radius: {r.md}px;
    border: {bw}px solid {c.border_default};
    background-color: {c.bg_surface};
    color: {c.text_primary};
}}

QComboBox:hover {{
    border-color: {c.border_strong};
    background-color: {c.bg_hover};
}}

QComboBox:focus {{
    border: {fw}px solid {c.focus_ring};
}}

QComboBox::drop-down {{
    border: none;
    width: 22px;
}}

QComboBox QAbstractItemView {{
    background-color: {c.bg_elevated};
    color: {c.text_primary};
    border: {bw}px solid {c.border_default};
    selection-background-color: {c.bg_selected};
    selection-color: {list_sel_fg};
    outline: none;
}}

QCheckBox {{
    spacing: {s.sm}px;
    color: {c.text_primary};
    outline: none;
}}

QCheckBox::indicator {{
    width: 15px;
    height: 15px;
    border-radius: {r.sm}px;
    border: {bw}px solid {c.border_strong};
    background-color: {c.bg_input};
}}

QCheckBox::indicator:hover {{
    border-color: {c.accent};
}}

QCheckBox::indicator:checked {{
    background-color: {c.accent};
    border-color: {c.accent};
}}

QCheckBox:focus {{
    border: {fw}px solid {c.focus_ring};
    border-radius: {r.sm}px;
    padding: 1px 4px;
}}

/* --------------------------------------------------------------------------
   Lists (JarvisListWidget)
   -------------------------------------------------------------------------- */
QListWidget[jarvisPrimitive="list"] {{
    background-color: {c.bg_surface};
    border: {bw}px solid {c.border_subtle};
    border-radius: {r.md}px;
    padding: {s.xs}px;
    outline: none;
}}

QListWidget[jarvisPrimitive="list"]:focus {{
    border: {fw}px solid {c.focus_ring};
}}

QListWidget[jarvisPrimitive="list"]::item {{
    padding: {s.sm}px {s.md - 2}px;
    border-radius: {r.sm}px;
    color: {c.text_primary};
    margin: 1px 0px;
}}

QListWidget[jarvisPrimitive="list"]::item:hover {{
    background-color: {c.bg_hover};
}}

QListWidget[jarvisPrimitive="list"]::item:selected {{
    background-color: {c.bg_selected};
    color: {list_sel_fg};
}}

/* --------------------------------------------------------------------------
   Splitters (JarvisSplitter)
   -------------------------------------------------------------------------- */
QSplitter[jarvisPrimitive="splitter"]::handle {{
    background-color: {c.divider};
}}

QSplitter[jarvisPrimitive="splitter"]::handle:horizontal {{
    width: {max(bw, 2)}px;
}}

QSplitter[jarvisPrimitive="splitter"]::handle:vertical {{
    height: {max(bw, 2)}px;
}}

QSplitter[jarvisPrimitive="splitter"]::handle:hover {{
    background-color: {c.accent};
}}

QSplitter[jarvisPrimitive="splitter"]::handle:focus {{
    background-color: {c.focus_ring};
}}

/* --------------------------------------------------------------------------
   Badges (JarvisBadge)
   -------------------------------------------------------------------------- */
QLabel[jarvisPrimitive="badge"] {{
    padding: 2px {s.sm}px;
    border-radius: {r.pill}px;
    font-size: {t.caption_pt:g}pt;
    font-weight: 600;
    border: {bw}px solid {c.border_default};
    background-color: {c.bg_subtle};
    color: {c.text_secondary};
}}

QLabel[jarvisPrimitive="badge"][tone="accent"] {{
    background-color: {c.accent_subtle};
    border-color: {c.accent_border};
    color: {c.accent};
}}

QLabel[jarvisPrimitive="badge"][tone="success"] {{
    background-color: {c.success_bg};
    border-color: {c.success_border};
    color: {c.success_fg};
}}

QLabel[jarvisPrimitive="badge"][tone="warning"] {{
    background-color: {c.warning_bg};
    border-color: {c.warning_border};
    color: {c.warning_fg};
}}

QLabel[jarvisPrimitive="badge"][tone="danger"] {{
    background-color: {c.danger_bg};
    border-color: {c.danger_border};
    color: {c.danger_fg};
}}

/* --------------------------------------------------------------------------
   Banners (JarvisBanner)
   -------------------------------------------------------------------------- */
QFrame[jarvisPrimitive="banner"] {{
    border-radius: {r.md}px;
    border: {bw}px solid {c.info_border};
    background-color: {c.info_bg};
}}

QFrame[jarvisPrimitive="banner"][tone="success"] {{
    border-color: {c.success_border};
    background-color: {c.success_bg};
}}

QFrame[jarvisPrimitive="banner"][tone="warning"] {{
    border-color: {c.warning_border};
    background-color: {c.warning_bg};
}}

QFrame[jarvisPrimitive="banner"][tone="danger"] {{
    border-color: {c.danger_border};
    background-color: {c.danger_bg};
}}

QLabel[jarvisRole="bannerTitle"] {{
    font-weight: 600;
    color: {c.text_primary};
}}

QLabel[jarvisRole="bannerBody"] {{
    color: {c.text_secondary};
}}

/* --------------------------------------------------------------------------
   Empty States (JarvisEmptyState)
   -------------------------------------------------------------------------- */
QFrame[jarvisPrimitive="emptyState"] {{
    background-color: transparent;
    border: {empty_border};
    border-radius: {r.lg}px;
}}

/* --------------------------------------------------------------------------
   Collapsible Drawers (CollapsibleDrawer)
   -------------------------------------------------------------------------- */
QFrame[jarvisPrimitive="drawer"] {{
    background-color: {c.bg_surface};
    border: {bw}px solid {drawer_border};
    border-radius: {r.md}px;
}}

QPushButton[jarvisRole="drawerHeader"] {{
    text-align: left;
    padding: {s.sm + 2}px {s.md}px;
    border: {bw}px solid transparent;
    border-radius: {r.md}px;
    background-color: transparent;
    color: {c.text_primary};
    font-weight: 600;
    outline: none;
}}

QPushButton[jarvisRole="drawerHeader"]:hover {{
    background-color: {c.bg_hover};
}}

QPushButton[jarvisRole="drawerHeader"]:focus {{
    border: {fw}px solid {c.focus_ring};
}}

QWidget[jarvisRole="drawerBody"] {{
    background-color: transparent;
}}

/* --------------------------------------------------------------------------
   Scroll Areas & Scrollbars
   -------------------------------------------------------------------------- */
QScrollArea {{
    border: none;
    background-color: transparent;
}}

QScrollBar:vertical {{
    background: transparent;
    width: 10px;
    margin: 2px 2px 2px 0px;
}}

QScrollBar::handle:vertical {{
    background: {c.scrollbar_thumb};
    min-height: 28px;
    border-radius: 4px;
}}

QScrollBar::handle:vertical:hover {{
    background: {c.scrollbar_thumb_hover};
}}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
    background: none;
    height: 0px;
}}

QScrollBar:horizontal {{
    background: transparent;
    height: 10px;
    margin: 0px 2px 2px 2px;
}}

QScrollBar::handle:horizontal {{
    background: {c.scrollbar_thumb};
    min-width: 28px;
    border-radius: 4px;
}}

QScrollBar::handle:horizontal:hover {{
    background: {c.scrollbar_thumb_hover};
}}

QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal,
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{
    background: none;
    width: 0px;
}}

QToolTip {{
    background-color: {c.bg_elevated};
    color: {c.text_primary};
    border: {bw}px solid {c.border_default};
    padding: 4px 8px;
    border-radius: {r.sm}px;
}}

/* --------------------------------------------------------------------------
   Application Shell Surfaces, Segmented Controls, History View & Status
   -------------------------------------------------------------------------- */
QFrame[shellSurface="header"] {{
    background-color: {c.bg_surface};
    border-bottom: {bw}px solid {c.divider};
}}

QFrame[shellSurface="sidebar"] {{
    background-color: {c.bg_surface};
    border-right: {bw}px solid {c.divider};
}}

QFrame[shellSurface="conversation"] {{
    background-color: {c.bg_canvas};
}}

QFrame[shellSurface="composer"] {{
    background-color: {c.bg_surface};
    border-top: {bw}px solid {c.divider};
}}

QFrame[shellSurface="workspace"] {{
    background-color: {c.bg_surface};
    border-left: {bw}px solid {c.divider};
}}

QFrame[shellSurface="segmented"] {{
    background-color: {c.bg_subtle};
    border: {bw}px solid {c.border_subtle};
    border-radius: {r.md}px;
    padding: 2px;
}}

QPushButton[jarvisRole="modeButton"],
QPushButton[jarvisRole="tabButton"] {{
    min-height: {s.control_sm_height}px;
    padding: 3px {s.sm + 2}px;
    border-radius: {r.sm}px;
    border: {bw}px solid transparent;
    background-color: transparent;
    color: {c.text_secondary};
    font-size: {t.caption_pt:g}pt;
    font-weight: 500;
    outline: none;
}}

QPushButton[jarvisRole="modeButton"]:hover,
QPushButton[jarvisRole="tabButton"]:hover {{
    background-color: {c.bg_hover};
    color: {c.text_primary};
}}

QPushButton[jarvisRole="modeButton"]:checked,
QPushButton[jarvisRole="tabButton"]:checked {{
    background-color: {c.bg_surface};
    border-color: {c.border_default};
    color: {c.text_primary};
    font-weight: 600;
}}

QPushButton[jarvisRole="modeButton"]:focus,
QPushButton[jarvisRole="tabButton"]:focus {{
    border: {fw}px solid {c.focus_ring};
}}

QListView[jarvisPrimitive="historyList"] {{
    background-color: transparent;
    border: {bw}px solid {c.border_subtle};
    border-radius: {r.md}px;
    padding: {s.xs}px;
    outline: none;
}}

QListView[jarvisPrimitive="historyList"]:focus {{
    border: {fw}px solid {c.focus_ring};
}}

QFrame[jarvisPrimitive="statusPill"] {{
    background-color: {c.bg_subtle};
    border: {bw}px solid {c.border_subtle};
    border-radius: {r.pill}px;
    padding: 2px {s.sm}px;
}}

QFrame[jarvisPrimitive="statusPill"][tone="accent"] {{
    background-color: {c.accent_subtle};
    border-color: {c.accent_border};
}}

QFrame[jarvisPrimitive="statusPill"][tone="success"] {{
    background-color: {c.success_bg};
    border-color: {c.success_border};
}}

QFrame[jarvisPrimitive="statusPill"][tone="warning"] {{
    background-color: {c.warning_bg};
    border-color: {c.warning_border};
}}

QFrame[jarvisPrimitive="statusPill"][tone="danger"] {{
    background-color: {c.danger_bg};
    border-color: {c.danger_border};
}}

QLabel[jarvisRole="statusDot"] {{
    min-width: 8px;
    max-width: 8px;
    min-height: 8px;
    max-height: 8px;
    border-radius: 4px;
    background-color: {c.text_muted};
}}

QLabel[jarvisRole="statusDot"][tone="accent"] {{
    background-color: {c.accent};
}}

QLabel[jarvisRole="statusDot"][tone="success"] {{
    background-color: {c.success_fg};
}}

QLabel[jarvisRole="statusDot"][tone="warning"] {{
    background-color: {c.warning_fg};
}}

QLabel[jarvisRole="statusDot"][tone="danger"] {{
    background-color: {c.danger_fg};
}}

QLabel[jarvisRole="statusText"] {{
    font-size: {t.caption_pt:g}pt;
    font-weight: 500;
    color: {c.text_secondary};
}}

/* --------------------------------------------------------------------------
   Conversation Transcript & Execution Status Bar (Step 5A)
   -------------------------------------------------------------------------- */
QListView[jarvisPrimitive="transcriptList"] {{
    background-color: transparent;
    border: none;
    outline: none;
}}

QListView[jarvisPrimitive="transcriptList"]::item {{
    background: transparent;
    border: none;
}}

QFrame[jarvisPrimitive="executionStatusBar"] {{
    background-color: {c.bg_subtle};
    border: {bw}px solid {c.border_subtle};
    border-radius: {r.md}px;
}}

QFrame[jarvisPrimitive="executionStatusBar"][tone="accent"] {{
    background-color: {c.accent_subtle};
    border-color: {c.accent_border};
}}

QFrame[jarvisPrimitive="executionStatusBar"][tone="success"] {{
    background-color: {c.success_bg};
    border-color: {c.success_border};
}}

QFrame[jarvisPrimitive="executionStatusBar"][tone="warning"] {{
    background-color: {c.warning_bg};
    border-color: {c.warning_border};
}}

QFrame[jarvisPrimitive="executionStatusBar"][tone="danger"] {{
    background-color: {c.danger_bg};
    border-color: {c.danger_border};
}}

QLabel[jarvisRole="executionStatusText"] {{
    font-size: {t.caption_pt:g}pt;
    font-weight: 500;
    color: {c.text_secondary};
}}

/* --------------------------------------------------------------------------
   Universal Command Palette & Quick-Access Controls (Phase 6)
   -------------------------------------------------------------------------- */
QDialog[jarvisPrimitive="commandPalette"] {{
    background-color: transparent;
}}

QFrame[jarvisRole="paletteSurface"] {{
    background-color: {c.bg_elevated};
    border: {bw}px solid {c.border_strong};
    border-radius: {r.lg}px;
}}

QFrame[jarvisRole="paletteHeader"] {{
    background-color: {c.bg_elevated};
    border: none;
    border-top-left-radius: {r.lg}px;
    border-top-right-radius: {r.lg}px;
}}

QLineEdit[jarvisRole="paletteInput"] {{
    background-color: transparent;
    border: none;
    color: {c.text_primary};
    font-size: {t.prose_pt:g}pt;
    padding: 4px 2px;
}}

QListView[jarvisPrimitive="paletteList"] {{
    background-color: {c.bg_elevated};
    border: none;
    padding: {s.xs}px 0px;
    outline: none;
}}

QFrame[jarvisRole="paletteFooter"] {{
    background-color: {c.bg_subtle};
    border: none;
    border-bottom-left-radius: {r.lg}px;
    border-bottom-right-radius: {r.lg}px;
}}

QFrame[jarvisRole="attachmentChip"] {{
    background-color: {c.accent_subtle};
    border: {bw}px solid {c.accent_border};
    border-radius: {r.pill}px;
    padding: 2px {s.sm}px;
}}

/* --------------------------------------------------------------------------
   Task & Agent Workbench (Phase 7)
   -------------------------------------------------------------------------- */
QFrame[jarvisPrimitive="taskWorkbench"] {{
    background-color: transparent;
    border: none;
}}

QFrame[jarvisRole="workbenchCard"] {{
    background-color: {c.bg_surface};
    border: {bw}px solid {c.border_subtle};
    border-radius: {r.md}px;
}}

QFrame[jarvisRole="workbenchApprovalCard"] {{
    background-color: {c.warning_bg};
    border: {bw}px solid {c.warning_border};
    border-radius: {r.md}px;
}}

QFrame[jarvisRole="workbenchErrorCard"] {{
    background-color: {c.danger_bg};
    border: {bw}px solid {c.danger_border};
    border-radius: {r.md}px;
}}

QFrame[jarvisRole="workbenchOpCard"] {{
    background-color: {c.bg_surface};
    border: {bw}px solid {c.border_subtle};
    border-left: 3px solid {c.border_strong};
    border-radius: {r.sm}px;
}}

QFrame[jarvisRole="workbenchOpCard"][operationStage="planned"] {{
    border-left: 3px solid {c.text_muted};
}}

QFrame[jarvisRole="workbenchOpCard"][operationStage="proposed"] {{
    background-color: {c.warning_bg};
    border-color: {c.warning_border};
    border-left: 3px solid {c.warning_fg};
}}

QFrame[jarvisRole="workbenchOpCard"][operationStage="executed"] {{
    background-color: {c.accent_subtle};
    border-color: {c.accent_border};
    border-left: 3px solid {c.accent};
}}

QFrame[jarvisRole="workbenchOpCard"][operationStage="verified"] {{
    background-color: {c.success_bg};
    border-color: {c.success_border};
    border-left: 3px solid {c.success_fg};
}}

/* --------------------------------------------------------------------------
   Artifact Workbench & Knowledge Workspace (Phases 8 & 9)
   -------------------------------------------------------------------------- */
QFrame[jarvisPrimitive="artifactWorkbench"],
QFrame[jarvisPrimitive="diffViewer"],
QFrame[jarvisPrimitive="imageViewer"],
QFrame[jarvisPrimitive="knowledgeWorkspace"] {{
    background-color: transparent;
    border: none;
}}

QTableView {{
    background-color: {c.bg_surface};
    alternate-background-color: {c.bg_subtle};
    color: {c.text_primary};
    border: {bw}px solid {c.border_subtle};
    border-radius: {r.sm}px;
    gridline-color: {c.border_subtle};
    selection-background-color: {c.accent_subtle};
    selection-color: {c.text_primary};
}}

QHeaderView::section {{
    background-color: {c.bg_subtle};
    color: {c.text_secondary};
    border: none;
    border-bottom: {bw}px solid {c.border_subtle};
    border-right: {bw}px solid {c.border_subtle};
    padding: {s.xs}px {s.sm}px;
    font-weight: 600;
}}

QTabWidget::pane {{
    border: {bw}px solid {c.border_subtle};
    border-radius: {r.sm}px;
    background-color: {c.bg_surface};
    top: -1px;
}}

QTabBar::tab {{
    background-color: transparent;
    color: {c.text_secondary};
    border: {bw}px solid transparent;
    border-bottom: none;
    border-top-left-radius: {r.sm}px;
    border-top-right-radius: {r.sm}px;
    padding: {s.xs}px {s.md}px;
    margin-right: 2px;
}}

QTabBar::tab:selected {{
    background-color: {c.bg_surface};
    color: {c.text_primary};
    border-color: {c.border_subtle};
    font-weight: 600;
}}

QTabBar::tab:hover:!selected {{
    background-color: {c.bg_hover};
    color: {c.text_primary};
}}

/* --------------------------------------------------------------------------
   Dedicated Compact Voice-First Assistant Window (Phase 12)
   -------------------------------------------------------------------------- */
QWidget[jarvisPrimitive="voiceAssistantWindow"] {{
    background-color: {c.bg_canvas};
}}

QFrame[voiceSurface="card"] {{
    background-color: {c.bg_surface};
    border: {bw}px solid {c.border_subtle};
    border-radius: {r.md}px;
}}

QFrame[voiceSurface="transcript"] {{
    background-color: {c.bg_subtle};
    border: {bw}px solid {c.border_subtle};
    border-radius: {r.sm}px;
}}

QFrame[voiceSurface="micIndicator"] {{
    background-color: {c.bg_subtle};
    border: {bw}px solid {c.border_subtle};
    border-radius: {r.pill}px;
}}

QFrame[voiceSurface="micIndicator"][micActive="true"] {{
    background-color: {c.danger_bg};
    border-color: {c.danger_border};
}}

QFrame[voiceSurface="micIndicator"][micUnavailable="true"] {{
    background-color: {c.warning_bg};
    border-color: {c.warning_border};
}}

QLabel[voiceRole="micDot"] {{
    min-width: 8px;
    max-width: 8px;
    min-height: 8px;
    max-height: 8px;
    border-radius: 4px;
    background-color: {c.text_muted};
}}

QLabel[voiceRole="micDot"][micActive="true"] {{
    background-color: {c.danger_fg};
}}

QLabel[voiceRole="micDot"][micUnavailable="true"] {{
    background-color: {c.warning_fg};
}}

QPushButton[voiceAction="ptt"] {{
    min-height: 44px;
    border-radius: {r.md}px;
    font-weight: 600;
    font-size: {t.body_pt:g}pt;
    padding: {s.sm}px {s.lg}px;
}}
""".strip()
