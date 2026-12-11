"""Windows system tray integration (QSystemTrayIcon) for the Jarvis PySide6 shell.

Provides compact summon, show/hide toggle, live runtime/voice status indicator,
and clean exit wired to QApplication.aboutToQuit teardown.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from PySide6.QtCore import QObject, QRectF, QSize, Signal, Slot
from PySide6.QtGui import QAction, QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import QMenu, QSystemTrayIcon

from .icons import make_themed_icon, render_svg_pixmap
from .theme import ThemeManager
from .tokens import ThemeTokens, get_theme_tokens


# The same icon as the desktop shortcut, so the tray and taskbar match it.
APP_ICON_PATH = Path(__file__).resolve().parent.parent / "assets" / "jarvis.ico"

_DOT_COLORS = {
    "info": "info_fg",
    "warning": "warning_fg",
    "danger": "danger_fg",
    "muted": "text_muted",
    "accent": "accent",
}


def app_icon() -> QIcon:
    """The Jarvis icon, or an empty icon when the file is missing."""
    return QIcon(str(APP_ICON_PATH)) if APP_ICON_PATH.is_file() else QIcon()


_STATUS_SPECS: dict[str, tuple[str, str, str]] = {
    # state_key: (display_label, icon_name, color_role)
    "ready": ("Ready", "sparkle", "accent"),
    "running": ("Working…", "sparkle", "info"),
    "listening": ("Voice Listening", "mic", "accent"),
    "speaking": ("Voice Speaking", "volume_on", "info"),
    "attention": ("Attention Required", "shield", "warning"),
    "suspended": ("System Suspended", "moon", "muted"),
    "error": ("Error", "error", "danger"),
    "offline": ("Backend Offline", "warning", "warning"),
}


class JarvisSystemTray(QObject):
    """Manages QSystemTrayIcon, its context menu, live status, and clean exit."""

    summon_compact_requested = Signal()
    toggle_visibility_requested = Signal()
    open_voice_requested = Signal()
    open_palette_requested = Signal()
    exit_requested = Signal()

    def __init__(
        self,
        theme_manager: ThemeManager | None = None,
        *,
        tray_available_probe: Callable[[], bool] | None = None,
        create_native_tray: bool = True,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._theme_manager = theme_manager
        self._available_probe = tray_available_probe or QSystemTrayIcon.isSystemTrayAvailable
        self._status_key: str = "ready"
        self._status_detail: str = ""
        self._window_visible: bool = True
        self._hotkey_hint: str = ""
        self._cleaned_up: bool = False

        self.menu = QMenu()
        self.menu.setObjectName("JarvisSystemTrayMenu")
        self.menu.setAccessibleName("Jarvis system tray menu")
        self.menu.setAccessibleDescription("Quick actions to summon, show, hide, or exit Jarvis")

        self.status_action = QAction("Status: Ready", self.menu)
        self.status_action.setEnabled(False)
        self.menu.addAction(self.status_action)

        self.menu.addSeparator()

        self.summon_action = QAction("Summon Compact Assistant", self.menu)
        self.summon_action.triggered.connect(self.summon_compact_requested.emit)
        self.menu.addAction(self.summon_action)

        self.toggle_action = QAction("Hide Jarvis", self.menu)
        self.toggle_action.triggered.connect(self.toggle_visibility_requested.emit)
        self.menu.addAction(self.toggle_action)

        self.voice_action = QAction("Open Voice Assistant", self.menu)
        self.voice_action.triggered.connect(self.open_voice_requested.emit)
        self.menu.addAction(self.voice_action)

        self.palette_action = QAction("Command Palette (Ctrl+K)", self.menu)
        self.palette_action.triggered.connect(self.open_palette_requested.emit)
        self.menu.addAction(self.palette_action)

        self.menu.addSeparator()

        self.exit_action = QAction("Exit Jarvis", self.menu)
        self.exit_action.triggered.connect(self.exit_requested.emit)
        self.menu.addAction(self.exit_action)

        self._tray_icon: QSystemTrayIcon | None = None
        if create_native_tray and self.is_available:
            self._tray_icon = QSystemTrayIcon(self)
            self._tray_icon.setContextMenu(self.menu)
            self._tray_icon.activated.connect(self._on_activated)

        if self._theme_manager is not None:
            self._theme_manager.theme_changed.connect(self._on_theme_changed)

        self._refresh_visuals()

    @property
    def is_available(self) -> bool:
        try:
            return bool(self._available_probe())
        except Exception:
            return False

    @property
    def is_visible(self) -> bool:
        return bool(self._tray_icon is not None and self._tray_icon.isVisible())

    @property
    def tray_icon(self) -> QSystemTrayIcon | None:
        return self._tray_icon

    @property
    def status_key(self) -> str:
        return self._status_key

    @property
    def status_text(self) -> str:
        return self.status_action.text()

    @property
    def tooltip_text(self) -> str:
        if self._tray_icon is not None:
            return self._tray_icon.toolTip()
        return self._build_tooltip()

    def _tokens(self) -> ThemeTokens:
        if self._theme_manager is not None:
            return self._theme_manager.tokens
        return get_theme_tokens("light")

    def _build_tooltip(self) -> str:
        label, _, _ = _STATUS_SPECS.get(self._status_key, _STATUS_SPECS["ready"])
        if self._status_detail:
            return f"Jarvis — {label}: {self._status_detail}"[:127]
        return f"Jarvis — {label}"

    def _build_tray_icon(self) -> QIcon:
        _, icon_name, role = _STATUS_SPECS.get(self._status_key, _STATUS_SPECS["ready"])
        tokens = self._tokens()
        base = app_icon()
        if base.isNull():
            base = make_themed_icon(icon_name, tokens, role=role)
        # Any state but Ready adds a small coloured dot, so the status still shows at a glance.
        dot = None
        if self._status_key != "ready":
            dot = QColor(getattr(tokens.colors, _DOT_COLORS.get(role, "accent"), tokens.colors.accent))
        # Standard Windows tray sizes, so 100% to 200% scaling all get a crisp icon.
        icon = QIcon()
        for px in (16, 20, 24, 32):
            pixmap = base.pixmap(QSize(px, px), 1.0)
            if dot is not None and not pixmap.isNull():
                pixmap = _with_status_dot(pixmap, dot)
            icon.addPixmap(pixmap)
        return icon

    def _refresh_visuals(self) -> None:
        label, _, _ = _STATUS_SPECS.get(self._status_key, _STATUS_SPECS["ready"])
        if self._status_detail:
            self.status_action.setText(f"Status: {label} ({self._status_detail})")
        else:
            self.status_action.setText(f"Status: {label}")
        if self._tray_icon is not None:
            self._tray_icon.setToolTip(self._build_tooltip())
            self._tray_icon.setIcon(self._build_tray_icon())

    @Slot(object)
    def _on_theme_changed(self, _tokens: object) -> None:
        self._refresh_visuals()

    @Slot(QSystemTrayIcon.ActivationReason)
    def _on_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (
            QSystemTrayIcon.ActivationReason.Trigger,
            QSystemTrayIcon.ActivationReason.DoubleClick,
        ):
            self.toggle_visibility_requested.emit()
        elif reason == QSystemTrayIcon.ActivationReason.MiddleClick:
            self.summon_compact_requested.emit()

    def set_status(self, state: str, detail: str = "") -> None:
        """Update the tray icon badge, tooltip, and status menu line."""
        key = state.strip().lower()
        if key not in _STATUS_SPECS:
            key = "ready"
        self._status_key = key
        self._status_detail = detail.strip()
        self._refresh_visuals()

    def set_window_visible(self, visible: bool) -> None:
        """Keep the Show/Hide menu action synchronized with main window visibility."""
        self._window_visible = bool(visible)
        self.toggle_action.setText("Hide Jarvis" if self._window_visible else "Show Jarvis")

    def set_hotkey_hint(self, spec: str) -> None:
        """Reflect the active global summon hotkey in the tray menu."""
        self._hotkey_hint = spec.strip()
        if self._hotkey_hint:
            self.summon_action.setText(f"Summon Compact Assistant ({self._hotkey_hint})")
        else:
            self.summon_action.setText("Summon Compact Assistant")

    def show(self) -> bool:
        """Show the system tray icon if supported by the current desktop."""
        if self._tray_icon is None:
            return False
        self._refresh_visuals()
        self._tray_icon.show()
        return self._tray_icon.isVisible()

    def hide(self) -> None:
        """Hide the system tray icon cleanly."""
        if self._tray_icon is not None:
            self._tray_icon.hide()

    def show_message(self, title: str, message: str, *, msecs: int = 3500) -> None:
        """Show a non-blocking Windows tray notification if the tray icon is visible."""
        if self._tray_icon is not None and self._tray_icon.isVisible():
            self._tray_icon.showMessage(
                title,
                message,
                QSystemTrayIcon.MessageIcon.Information,
                msecs,
            )

    def cleanup(self) -> None:
        """Idempotently hide and detach the tray icon during application shutdown."""
        if self._cleaned_up:
            return
        self._cleaned_up = True
        if self._tray_icon is not None:
            self._tray_icon.hide()
            self._tray_icon.setContextMenu(None)


def _with_status_dot(pixmap: QPixmap, color: QColor) -> QPixmap:
    result = QPixmap(pixmap)
    size = min(result.width(), result.height())
    diameter = max(5.0, size * 0.42)
    painter = QPainter(result)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(QColor(0, 0, 0, 160))
    painter.setBrush(color)
    painter.drawEllipse(QRectF(size - diameter - 0.5, size - diameter - 0.5, diameter, diameter))
    painter.end()
    return result
