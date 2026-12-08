"""Automated widget, theme, accessibility, DPI, and style tests for jarvis.ui."""

from __future__ import annotations

import ast
import os
from pathlib import Path
import subprocess
import sys
import unittest

from PySide6.QtCore import QEventLoop, QSize, Qt
from PySide6.QtGui import QColor, QKeyEvent, QPalette
from PySide6.QtWidgets import QApplication, QWidget

from jarvis.ui import (
    CollapsibleDrawer,
    IconButton,
    JarvisBadge,
    JarvisBanner,
    JarvisButton,
    JarvisEmptyState,
    JarvisLabel,
    JarvisLineEdit,
    JarvisListWidget,
    JarvisSearchInput,
    JarvisSplitter,
    JarvisTextEdit,
    LIGHT_THEME,
    DARK_THEME,
    HIGH_CONTRAST_THEME,
    ResolvedTheme,
    ThemeManager,
    ThemeMode,
    available_icons,
    build_palette,
    compile_stylesheet,
    detect_high_contrast,
    detect_palette_high_contrast,
    detect_reduced_motion,
    make_font,
    make_themed_icon,
    render_svg_pixmap,
)


ROOT_DIR = Path(__file__).resolve().parent.parent
UI_DIR = ROOT_DIR / "jarvis" / "ui"


def _get_or_create_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        app = QApplication([])
    assert isinstance(app, QApplication)
    return app


def _relative_luminance(hex_color: str) -> float:
    color = QColor(hex_color)
    channels = []
    for c in (color.redF(), color.greenF(), color.blueF()):
        channels.append(c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4)
    return 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]


def _contrast_ratio(fg: str, bg: str) -> float:
    l1 = _relative_luminance(fg)
    l2 = _relative_luminance(bg)
    lighter, darker = max(l1, l2), min(l1, l2)
    return (lighter + 0.05) / (darker + 0.05)


class ArchitectureAndBoundaryTests(unittest.TestCase):
    """Verify no per-widget inline setStyleSheet() calls and no WebEngine imports."""

    def test_no_inline_set_style_sheet_in_primitives_or_gallery(self) -> None:
        targets = [UI_DIR / "primitives.py", ROOT_DIR / "design_gallery.py"]
        for path in targets:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and node.attr == "setStyleSheet":
                    self.fail(f"Unexpected inline setStyleSheet() in {path.name}:{node.lineno}")

    def test_no_webengine_or_heavy_theme_imports(self) -> None:
        forbidden = ("QtWebEngine", "qdarktheme", "qt_material", "qtawesome")
        for path in list(UI_DIR.glob("*.py")) + [ROOT_DIR / "design_gallery.py"]:
            text = path.read_text(encoding="utf-8")
            for name in forbidden:
                self.assertNotIn(name, text, f"Forbidden dependency {name} referenced in {path}")


class TokenAndStylesheetTests(unittest.TestCase):
    """Verify token contrast ratios, palette roles, and compiled QSS rules."""

    def test_contrast_ratios_meet_wcag(self) -> None:
        for theme in (LIGHT_THEME, DARK_THEME):
            c = theme.colors
            self.assertGreaterEqual(_contrast_ratio(c.text_primary, c.bg_canvas), 10.0)
            self.assertGreaterEqual(_contrast_ratio(c.text_primary, c.bg_surface), 10.0)
            self.assertGreaterEqual(_contrast_ratio(c.text_secondary, c.bg_surface), 4.5)
            self.assertGreaterEqual(_contrast_ratio(c.text_muted, c.bg_surface), 4.5)
            self.assertGreaterEqual(_contrast_ratio(c.text_on_accent, c.accent), 4.5)

        hc = HIGH_CONTRAST_THEME.colors
        self.assertGreaterEqual(_contrast_ratio(hc.text_primary, hc.bg_canvas), 15.0)
        self.assertGreaterEqual(_contrast_ratio(hc.focus_ring, hc.bg_canvas), 15.0)
        self.assertGreaterEqual(_contrast_ratio(hc.border_default, hc.bg_canvas), 15.0)
        self.assertGreaterEqual(_contrast_ratio(hc.text_on_accent, hc.accent), 10.0)

    def test_compiled_qss_contains_focus_rings_and_high_contrast_outlines(self) -> None:
        app = _get_or_create_app()
        _ = app  # Ensure QFontDatabase is initialized

        light_qss = compile_stylesheet(LIGHT_THEME)
        hc_qss = compile_stylesheet(HIGH_CONTRAST_THEME)

        for qss, tokens in ((light_qss, LIGHT_THEME), (hc_qss, HIGH_CONTRAST_THEME)):
            self.assertIn(":focus", qss)
            self.assertIn(tokens.colors.focus_ring, qss)
            self.assertIn('QPushButton[jarvisPrimitive="button"]', qss)
            self.assertIn('QFrame[jarvisPrimitive="drawer"]', qss)

        # High-Contrast must enforce 2px outlines on controls and empty state.
        self.assertIn(f"border: 2px solid {HIGH_CONTRAST_THEME.colors.border_default}", hc_qss)
        self.assertIn(f"border: 2px solid {HIGH_CONTRAST_THEME.colors.focus_ring}", hc_qss)

    def test_palette_matches_theme_tokens(self) -> None:
        _get_or_create_app()
        pal = build_palette(DARK_THEME)
        self.assertEqual(
            pal.color(QPalette.ColorRole.Window).name().lower(),
            DARK_THEME.colors.bg_canvas.lower(),
        )
        self.assertEqual(
            pal.color(QPalette.ColorRole.WindowText).name().lower(),
            DARK_THEME.colors.text_primary.lower(),
        )


class SystemPreferenceAndThemeManagerTests(unittest.TestCase):
    """Verify Fusion style, system-following theme switching, High-Contrast, and Reduced Motion."""

    def test_fusion_style_and_theme_switching(self) -> None:
        app = _get_or_create_app()
        app.setStyleSheet("")
        from jarvis.ui import apply_fusion_style

        applied = apply_fusion_style(app)
        self.assertEqual(applied.lower(), "fusion")
        self.assertEqual(app.style().name().lower(), "fusion")

        mgr = ThemeManager(
            app,
            initial_mode=ThemeMode.LIGHT,
            win32_high_contrast_probe=lambda: False,
            win32_animation_probe=lambda: True,
        )
        self.assertEqual(mgr.style_name.lower(), "fusion")
        self.assertEqual(mgr.resolved_theme, ResolvedTheme.LIGHT)

        seen: list[ResolvedTheme] = []
        mgr.theme_changed.connect(lambda tokens: seen.append(tokens.name))

        mgr.set_mode(ThemeMode.DARK)
        self.assertEqual(mgr.resolved_theme, ResolvedTheme.DARK)
        self.assertIn(DARK_THEME.colors.bg_canvas, app.styleSheet())

        mgr.set_mode(ThemeMode.HIGH_CONTRAST)
        self.assertEqual(mgr.resolved_theme, ResolvedTheme.HIGH_CONTRAST)
        self.assertIn(HIGH_CONTRAST_THEME.colors.focus_ring, app.styleSheet())
        self.assertEqual(seen, [ResolvedTheme.DARK, ResolvedTheme.HIGH_CONTRAST])

    def test_system_mode_follows_color_scheme_and_high_contrast(self) -> None:
        app = _get_or_create_app()
        hc_enabled = False
        mgr = ThemeManager(
            app,
            initial_mode=ThemeMode.SYSTEM,
            win32_high_contrast_probe=lambda: hc_enabled,
            win32_animation_probe=lambda: True,
        )

        mgr._on_color_scheme_changed(Qt.ColorScheme.Dark)
        self.assertEqual(mgr.resolved_theme, ResolvedTheme.DARK)

        mgr._on_color_scheme_changed(Qt.ColorScheme.Light)
        self.assertEqual(mgr.resolved_theme, ResolvedTheme.LIGHT)

        # Windows High-Contrast takes precedence in SYSTEM mode.
        hc_enabled = True
        mgr.refresh_system_preferences()
        self.assertEqual(mgr.resolved_theme, ResolvedTheme.HIGH_CONTRAST)

    def test_reduced_motion_detection_via_spi_probe_and_override(self) -> None:
        app = _get_or_create_app()
        # SPI_GETCLIENTAREAANIMATION == False => reduced motion active
        self.assertTrue(detect_reduced_motion(app, win32_probe=lambda: False))

        mgr = ThemeManager(
            app,
            initial_mode=ThemeMode.LIGHT,
            win32_high_contrast_probe=lambda: False,
            win32_animation_probe=lambda: False,
        )
        self.assertTrue(mgr.reduced_motion)
        self.assertEqual(mgr.effective_duration_ms(170), 0)

        target = QWidget()
        anim = mgr.create_property_animation(target, b"maximumHeight", duration_ms=170)
        self.assertEqual(anim.duration(), 0)

        mgr.set_reduced_motion_override(False)
        self.assertFalse(mgr.reduced_motion)
        self.assertEqual(mgr.effective_duration_ms(170), 170)

    def test_palette_high_contrast_fallback_heuristic(self) -> None:
        _get_or_create_app()
        pal = QPalette()
        pal.setColor(QPalette.ColorRole.Window, QColor("#000000"))
        pal.setColor(QPalette.ColorRole.WindowText, QColor("#FFFFFF"))
        pal.setColor(QPalette.ColorRole.Button, QColor("#000000"))
        self.assertTrue(detect_palette_high_contrast(pal))
        self.assertTrue(detect_high_contrast(None, win32_probe=lambda: True))


class TypographyAndSvgIconTests(unittest.TestCase):
    """Verify point-based fonts and DPI-independent SVG icon rendering."""

    def test_typography_uses_point_sizes(self) -> None:
        _get_or_create_app()
        prose = make_font("prose")
        mono = make_font("mono")
        self.assertGreater(prose.pointSizeF(), 0.0)
        self.assertGreater(mono.pointSizeF(), 0.0)
        self.assertEqual(mono.styleHint(), mono.StyleHint.Monospace)

    def test_svg_icons_render_sharply_at_100_125_150_200_dpi(self) -> None:
        _get_or_create_app()
        self.assertGreaterEqual(len(available_icons()), 12)
        for dpr in (1.0, 1.25, 1.5, 2.0):
            pm = render_svg_pixmap("search", "#2563EB", 16, 16, dpr)
            self.assertFalse(pm.isNull())
            self.assertEqual(pm.width(), int(round(16 * dpr)))
            self.assertEqual(pm.height(), int(round(16 * dpr)))
            self.assertAlmostEqual(pm.devicePixelRatio(), dpr, places=2)

        icon = make_themed_icon("sparkle", DARK_THEME, role="accent")
        self.assertFalse(icon.isNull())
        self.assertFalse(icon.pixmap(QSize(16, 16)).isNull())


class PrimitiveAccessibilityAndBehaviorTests(unittest.TestCase):
    """Verify focus policies, accessible names/descriptions, and reduced-motion drawers."""

    def setUp(self) -> None:
        self.app = _get_or_create_app()
        self.mgr = ThemeManager(
            self.app,
            initial_mode=ThemeMode.LIGHT,
            reduced_motion_override=False,
            win32_high_contrast_probe=lambda: False,
            win32_animation_probe=lambda: True,
        )

    def test_primitives_have_accessible_metadata_and_logical_focus_policies(self) -> None:
        btn = JarvisButton("Save", variant="primary", icon_name="check", theme_manager=self.mgr)
        icon_btn = IconButton("close", accessible_name="Close dialog", theme_manager=self.mgr)
        line = JarvisLineEdit(placeholder="Name", accessible_name="Project name")
        search = JarvisSearchInput(theme_manager=self.mgr)
        editor = JarvisTextEdit(role="mono", theme_manager=self.mgr)
        lst = JarvisListWidget(theme_manager=self.mgr)
        lst.add_entry("Overview", icon_name="folder")
        splitter = JarvisSplitter()
        badge = JarvisBadge("Ready", tone="success")
        banner = JarvisBanner("Saved", "Changes written.", tone="success", dismissible=True, theme_manager=self.mgr)
        empty = JarvisEmptyState("Nothing here", "Add an item.", action_label="Add", theme_manager=self.mgr)
        drawer = CollapsibleDrawer("Details", theme_manager=self.mgr)

        interactive = (btn, icon_btn, line, search.line_edit, editor, lst, drawer.header_button)
        for widget in interactive:
            self.assertEqual(widget.focusPolicy(), Qt.FocusPolicy.StrongFocus)
            self.assertTrue(widget.accessibleName().strip())
            self.assertTrue(widget.accessibleDescription().strip())
            self.assertEqual(widget.styleSheet(), "")

        non_interactive = (badge, banner, empty)
        for widget in non_interactive:
            self.assertEqual(widget.focusPolicy(), Qt.FocusPolicy.NoFocus)
            self.assertTrue(widget.accessibleName().strip())
            self.assertEqual(widget.styleSheet(), "")

        self.assertFalse(splitter.childrenCollapsible())
        self.assertTrue(splitter.accessibleName().strip())

    def test_search_input_escape_clears_query(self) -> None:
        search = JarvisSearchInput(theme_manager=self.mgr)
        search.setText("tokens")
        self.assertEqual(search.text(), "tokens")
        esc = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier)
        self.app.sendEvent(search.line_edit, esc)
        self.assertEqual(search.text(), "")

    def test_collapsible_drawer_respects_reduced_motion(self) -> None:
        drawer = CollapsibleDrawer("Logs", expanded=False, theme_manager=self.mgr)
        drawer.content_layout().addWidget(JarvisLabel("Line 1", parent=drawer))
        drawer.show()
        self.app.processEvents()

        # Standard motion: starts QPropertyAnimation with positive duration.
        drawer.set_expanded(True)
        self.assertTrue(drawer.is_expanded)
        self.assertGreater(drawer.animation.duration(), 0)
        self.assertIn("Expanded", drawer.header_button.accessibleName())

        # Reduced motion: instant completion, duration 0, not animating.
        self.mgr.set_reduced_motion_override(True)
        drawer.set_expanded(False)
        self.assertFalse(drawer.is_expanded)
        self.assertFalse(drawer.is_animating)
        self.assertEqual(drawer.animation.duration(), 0)
        self.assertIn("Collapsed", drawer.header_button.accessibleName())

        drawer.close()


class DesignGallerySmokeTests(unittest.TestCase):
    """Verify standalone design_gallery.py across Light, Dark, High-Contrast, Reduced-Motion, and 150% DPI."""

    def test_gallery_renders_in_150_dpi_and_high_contrast_subprocess(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            out_png = Path(tmp) / "gallery_hc_150.png"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT_DIR / "design_gallery.py"),
                    "--theme",
                    "high_contrast",
                    "--reduced-motion",
                    "--scale",
                    "1.5",
                    "--offscreen",
                    "--snapshot",
                    str(out_png),
                ],
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(proc.returncode, 0, f"stderr: {proc.stderr}")
            self.assertTrue(out_png.exists())
            self.assertGreater(out_png.stat().st_size, 5_000)


if __name__ == "__main__":
    unittest.main()
