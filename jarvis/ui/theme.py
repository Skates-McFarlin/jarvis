"""Central ThemeManager and reduced-motion animation helpers for Jarvis Qt UI.

Responsibilities:
- Enforce the `Fusion` QStyle on Windows so Light, Dark, and High-Contrast
  render consistently without `windowsvista` dark-mode defects.
- Follow system color scheme (`colorSchemeChanged`), Windows High-Contrast
  (`QStyleHints.accessibility().contrastPreference()` + Win32 SPI), and
  Windows Reduced Motion (`SPI_GETCLIENTAREAANIMATION` + Qt hints).
- Compile and apply one QPalette + one QSS stylesheet at the QApplication level.
- Provide reduced-motion-aware QPropertyAnimation construction.
"""

from __future__ import annotations

from typing import Callable

from PySide6.QtCore import QEasingCurve, QObject, QPropertyAnimation, Qt, Signal, Slot
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QApplication, QStyleFactory, QWidget

from .stylesheet import build_palette, compile_stylesheet
from .system_prefs import (
    SystemPreferences,
    query_win32_client_area_animation,
    query_win32_high_contrast,
    read_system_preferences,
)
from .tokens import ResolvedTheme, ThemeMode, ThemeTokens, get_theme_tokens
from .typography import make_font


def apply_fusion_style(app: QApplication) -> str:
    """Apply Qt's Fusion style to avoid windowsvista dark-mode rendering defects."""
    style = QStyleFactory.create("Fusion")
    if style is not None:
        app.setStyle(style)
        return "Fusion"
    app.setStyle("Fusion")
    return app.style().objectName() if app.style() is not None else "Fusion"


def repolish(widget: QWidget) -> None:
    """Re-evaluate QSS rules for a widget after updating a dynamic Qt property."""
    style = widget.style()
    if style is not None:
        style.unpolish(widget)
        style.polish(widget)
    widget.update()


class ThemeManager(QObject):
    """Owns theme resolution, QApplication styling, and reduced-motion state."""

    theme_changed = Signal(object)  # emits ThemeTokens
    reduced_motion_changed = Signal(bool)

    def __init__(
        self,
        app: QApplication,
        *,
        initial_mode: ThemeMode = ThemeMode.SYSTEM,
        reduced_motion_override: bool | None = None,
        win32_high_contrast_probe: Callable[[], bool | None] = query_win32_high_contrast,
        win32_animation_probe: Callable[[], bool | None] = query_win32_client_area_animation,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._app = app
        self._mode = initial_mode
        self._reduced_motion_override = reduced_motion_override
        self._win32_hc_probe = win32_high_contrast_probe
        self._win32_anim_probe = win32_animation_probe

        self._style_name = apply_fusion_style(app)

        # Keep strong Python references to styleHints / accessibility to avoid
        # Shiboken premature wrapper invalidation on PySide6 6.12+.
        self._style_hints = app.styleHints() if isinstance(app, QGuiApplication) else None
        self._accessibility_hints = None
        if self._style_hints is not None:
            try:
                self._accessibility_hints = self._style_hints.accessibility()
            except (AttributeError, RuntimeError):
                self._accessibility_hints = None

        self._system_prefs: SystemPreferences = self._read_prefs()
        self._tokens: ThemeTokens = get_theme_tokens(self._resolve_theme())
        self._reduced_motion: bool = self._resolve_reduced_motion()
        self._compiled_qss: str = ""

        self._connect_system_signals()
        self._apply_to_app(emit_signals=False)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------
    @property
    def style_name(self) -> str:
        return self._style_name

    @property
    def mode(self) -> ThemeMode:
        return self._mode

    @property
    def tokens(self) -> ThemeTokens:
        return self._tokens

    @property
    def resolved_theme(self) -> ResolvedTheme:
        return self._tokens.name

    @property
    def reduced_motion(self) -> bool:
        return self._reduced_motion

    @property
    def reduced_motion_override(self) -> bool | None:
        return self._reduced_motion_override

    @property
    def system_preferences(self) -> SystemPreferences:
        return self._system_prefs

    @property
    def compiled_stylesheet(self) -> str:
        return self._compiled_qss

    # ------------------------------------------------------------------
    # Public mutators
    # ------------------------------------------------------------------
    def set_mode(self, mode: ThemeMode | str) -> ThemeTokens:
        """Switch theme mode (system, light, dark, high_contrast) and recompile QSS."""
        parsed = mode if isinstance(mode, ThemeMode) else ThemeMode(mode)
        self._mode = parsed
        self._system_prefs = self._read_prefs()
        return self._reconcile()

    def set_reduced_motion_override(self, enabled: bool | None) -> bool:
        """Force reduced motion on/off, or pass None to follow the OS preference."""
        self._reduced_motion_override = enabled
        self._system_prefs = self._read_prefs()
        new_rm = self._resolve_reduced_motion()
        if new_rm != self._reduced_motion:
            self._reduced_motion = new_rm
            self.reduced_motion_changed.emit(self._reduced_motion)
        return self._reduced_motion

    def refresh_system_preferences(self) -> None:
        """Re-query OS/Qt preferences and re-apply if resolved theme or motion changed."""
        self._system_prefs = self._read_prefs()
        self._reconcile()

    def effective_duration_ms(self, duration_ms: int) -> int:
        """Return 0 when reduced motion is active, otherwise duration_ms."""
        return self._tokens.motion.effective(
            duration_ms, reduced_motion=self._reduced_motion
        )

    def create_property_animation(
        self,
        target: QObject,
        property_name: bytes,
        *,
        duration_ms: int | None = None,
        easing: QEasingCurve.Type = QEasingCurve.Type.OutCubic,
        parent: QObject | None = None,
    ) -> QPropertyAnimation:
        """Create a QPropertyAnimation whose duration obeys reduced-motion."""
        base_ms = self._tokens.motion.normal_ms if duration_ms is None else duration_ms
        anim = QPropertyAnimation(target, property_name, parent or target)
        anim.setDuration(self.effective_duration_ms(base_ms))
        anim.setEasingCurve(easing)
        return anim

    # ------------------------------------------------------------------
    # Internal helpers & Qt signal handlers
    # ------------------------------------------------------------------
    def _read_prefs(self) -> SystemPreferences:
        return read_system_preferences(
            self._app,
            win32_high_contrast_probe=self._win32_hc_probe,
            win32_animation_probe=self._win32_anim_probe,
        )

    def _resolve_theme(self) -> ResolvedTheme:
        if self._mode == ThemeMode.LIGHT:
            return ResolvedTheme.LIGHT
        if self._mode == ThemeMode.DARK:
            return ResolvedTheme.DARK
        if self._mode == ThemeMode.HIGH_CONTRAST:
            return ResolvedTheme.HIGH_CONTRAST
        # SYSTEM mode: Windows High-Contrast takes precedence over Light/Dark.
        if self._system_prefs.high_contrast:
            return ResolvedTheme.HIGH_CONTRAST
        return self._system_prefs.color_scheme

    def _resolve_reduced_motion(self) -> bool:
        if self._reduced_motion_override is not None:
            return self._reduced_motion_override
        return self._system_prefs.reduced_motion

    def _connect_system_signals(self) -> None:
        if self._style_hints is not None:
            try:
                self._style_hints.colorSchemeChanged.connect(self._on_color_scheme_changed)
            except (AttributeError, RuntimeError):
                pass
        if self._accessibility_hints is not None:
            try:
                self._accessibility_hints.contrastPreferenceChanged.connect(
                    self._on_accessibility_changed
                )
            except (AttributeError, RuntimeError):
                pass
            try:
                self._accessibility_hints.motionPreferenceChanged.connect(
                    self._on_accessibility_changed
                )
            except (AttributeError, RuntimeError):
                pass

    @Slot(object)
    def _on_color_scheme_changed(self, scheme: Qt.ColorScheme) -> None:
        self._system_prefs = SystemPreferences(
            color_scheme=(
                ResolvedTheme.DARK
                if scheme == Qt.ColorScheme.Dark
                else ResolvedTheme.LIGHT
            ),
            high_contrast=self._system_prefs.high_contrast,
            reduced_motion=self._system_prefs.reduced_motion,
        )
        self._reconcile()

    @Slot()
    def _on_accessibility_changed(self, *_args: object) -> None:
        self.refresh_system_preferences()

    def _reconcile(self) -> ThemeTokens:
        next_tokens = get_theme_tokens(self._resolve_theme())
        next_rm = self._resolve_reduced_motion()

        theme_changed = next_tokens != self._tokens or not self._compiled_qss
        rm_changed = next_rm != self._reduced_motion

        self._tokens = next_tokens
        self._reduced_motion = next_rm

        if theme_changed:
            self._apply_to_app(emit_signals=True)
        if rm_changed:
            self.reduced_motion_changed.emit(self._reduced_motion)

        return self._tokens

    def _apply_to_app(self, *, emit_signals: bool) -> None:
        palette = build_palette(self._tokens)
        self._compiled_qss = compile_stylesheet(self._tokens)

        self._app.setFont(make_font("body", self._tokens.typography))
        self._app.setPalette(palette)
        self._app.setStyleSheet(self._compiled_qss)

        if emit_signals:
            self.theme_changed.emit(self._tokens)
