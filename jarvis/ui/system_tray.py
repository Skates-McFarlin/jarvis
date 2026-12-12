"""Windows system tray icon and menu for the Jarvis window.

Provides compact summon, show/hide toggle, live runtime/voice status indicator,
and clean exit wired to QApplication.aboutToQuit teardown.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from PySide6.QtCore import QObject, QRectF, QSize, Signal, Slot
from PySide6.QtGui import QAction, QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import QApplication, QMenu, QStyle, QSystemTrayIcon

from .tokens import DARK_THEME, ThemeTokens


# The same icon as the desktop shortcut, so the tray and taskbar match it.
APP_ICON_PATH = Path(__file__).resolve().parent.parent / "assets" / "jarvis.ico"

_DOT_COLORS = {
    "info": "info_fg",
    "warning": "warning_fg",
    "danger": "danger_fg",
    "accent": "accent",
}


def app_icon() -> QIcon:
    """The Jarvis icon, or an empty icon when the file is missing."""
    return QIcon(str(APP_ICON_PATH)) if APP_ICON_PATH.is_file() else QIcon()


_STATUS_SPECS: dict[str, tuple[str, str]] = {
    # state_key: (display_label, color_role)
    "ready": ("Ready", "accent"),
    "running": ("Working…", "info"),
    "attention": ("Attention Required", "warning"),
    "error": ("Error", "danger"),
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
        tokens: ThemeTokens = DARK_THEME,
        *,
        tray_available_probe: Callable[[], bool] | None = None,
        create_native_tray: bool = True,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._tokens = tokens
        self._available_probe = tray_available_probe or QSystemTrayIcon.isSystemTrayAvailable
        self._status_key: str = "ready"
        self._status_detail: str = ""
        self._window_visible: bool = True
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

        self._refresh_visuals()

    @property
    def is_available(self) -> bool:
        try:
            return bool(self._available_probe())
        except Exception:
            return False

    @property
    def status_text(self) -> str:
        return self.status_action.text()

    def _build_tooltip(self) -> str:
        label, _ = _STATUS_SPECS[self._status_key]
        if self._status_detail:
            return f"Jarvis — {label}: {self._status_detail}"[:127]
        return f"Jarvis — {label}"

    def _build_tray_icon(self) -> QIcon:
        _, role = _STATUS_SPECS[self._status_key]
        colors = self._tokens.colors
        base = app_icon()
        if base.isNull():
            base = QApplication.style().standardIcon(QStyle.StandardPixmap.SP_ComputerIcon)
        # Any state but Ready adds a small coloured dot, so the status still shows at a glance.
        dot = None
        if self._status_key != "ready":
            dot = QColor(getattr(colors, _DOT_COLORS[role]))
        # Standard Windows tray sizes, so 100% to 200% scaling all get a crisp icon.
        icon = QIcon()
        for px in (16, 20, 24, 32):
            pixmap = base.pixmap(QSize(px, px), 1.0)
            if dot is not None and not pixmap.isNull():
                pixmap = _with_status_dot(pixmap, dot)
            icon.addPixmap(pixmap)
        return icon

    def _refresh_visuals(self) -> None:
        label, _ = _STATUS_SPECS[self._status_key]
        if self._status_detail:
            self.status_action.setText(f"Status: {label} ({self._status_detail})")
        else:
            self.status_action.setText(f"Status: {label}")
        if self._tray_icon is not None:
            self._tray_icon.setToolTip(self._build_tooltip())
            self._tray_icon.setIcon(self._build_tray_icon())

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

    def show(self) -> bool:
        """Show the system tray icon if supported by the current desktop."""
        if self._tray_icon is None:
            return False
        self._refresh_visuals()
        self._tray_icon.show()
        return self._tray_icon.isVisible()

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
