"""Reusable accessible PySide6 core UI primitives for Jarvis.

All primitives:
- Rely on the compiled application-level QSS + QPalette (zero inline setStyleSheet).
- Set explicit accessibleName and accessibleDescription defaults.
- Configure logical keyboard FocusPolicy and visible focus rings.
- Render crisp DPI-independent SVG icons that recolor when the theme changes.
"""

from __future__ import annotations

from typing import Literal

from PySide6.QtCore import (
    QAbstractAnimation,
    QEvent,
    QPropertyAnimation,
    QSize,
    Qt,
    Signal,
    Slot,
)
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from .icons import make_themed_icon
from .theme import ThemeManager, repolish
from .tokens import LIGHT_THEME, ThemeTokens
from .typography import apply_document_line_height, make_font

ButtonVariant = Literal["primary", "secondary", "ghost", "danger"]
ButtonSize = Literal["sm", "md"]
BadgeTone = Literal["neutral", "accent", "success", "warning", "danger"]
BannerTone = Literal["info", "success", "warning", "danger"]

_QWIDGETSIZE_MAX = 16777215


def _current_tokens(theme_manager: ThemeManager | None) -> ThemeTokens:
    return theme_manager.tokens if theme_manager is not None else LIGHT_THEME


class JarvisLabel(QLabel):
    """Semantic typography label driven by the `textRole` QSS property."""

    def __init__(
        self,
        text: str = "",
        *,
        role: Literal[
            "display", "title", "section", "body", "prose", "secondary", "caption", "mono"
        ] = "body",
        word_wrap: bool = False,
        accessible_name: str | None = None,
        accessible_description: str | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(text, parent)
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setProperty("textRole", role)
        self.setWordWrap(word_wrap)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setAccessibleName(accessible_name or text or f"{role} label")
        if accessible_description:
            self.setAccessibleDescription(accessible_description)
        repolish(self)


class JarvisButton(QPushButton):
    """Accessible button with semantic variant, size, and optional themed SVG icon."""

    def __init__(
        self,
        text: str,
        *,
        variant: ButtonVariant = "secondary",
        size: ButtonSize = "md",
        icon_name: str | None = None,
        theme_manager: ThemeManager | None = None,
        accessible_name: str | None = None,
        accessible_description: str | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(text, parent)
        self._variant: ButtonVariant = variant
        self._size: ButtonSize = size
        self._icon_name = icon_name
        self._theme_manager = theme_manager

        self.setProperty("jarvisPrimitive", "button")
        self.setProperty("variant", variant)
        self.setProperty("size", size)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setIconSize(QSize(14, 14) if size == "sm" else QSize(16, 16))
        self.setAccessibleName(accessible_name or text)
        self.setAccessibleDescription(
            accessible_description or f"{variant.capitalize()} action button: {text}"
        )

        if self._theme_manager is not None:
            self._theme_manager.theme_changed.connect(self.apply_tokens)
        self.apply_tokens(_current_tokens(self._theme_manager))
        repolish(self)

    def set_variant(self, variant: ButtonVariant) -> None:
        self._variant = variant
        self.setProperty("variant", variant)
        self.apply_tokens(_current_tokens(self._theme_manager))
        repolish(self)

    def set_icon_name(self, icon_name: str | None) -> None:
        self._icon_name = icon_name
        self.apply_tokens(_current_tokens(self._theme_manager))

    @Slot(object)
    def apply_tokens(self, tokens: ThemeTokens) -> None:
        if not self._icon_name:
            return
        icon_role = {
            "primary": "on_accent",
            "danger": "on_danger",
            "secondary": "default",
            "ghost": "default",
        }.get(self._variant, "default")
        self.setIcon(make_themed_icon(self._icon_name, tokens, role=icon_role))


class IconButton(QPushButton):
    """Compact icon-only button requiring an explicit accessible_name."""

    def __init__(
        self,
        icon_name: str,
        *,
        accessible_name: str,
        accessible_description: str | None = None,
        tooltip: str | None = None,
        theme_manager: ThemeManager | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__("", parent)
        self._icon_name = icon_name
        self._theme_manager = theme_manager

        self.setProperty("jarvisPrimitive", "iconButton")
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setIconSize(QSize(16, 16))
        self.setAccessibleName(accessible_name)
        self.setAccessibleDescription(accessible_description or accessible_name)
        self.setToolTip(tooltip or accessible_name)

        if self._theme_manager is not None:
            self._theme_manager.theme_changed.connect(self.apply_tokens)
        self.apply_tokens(_current_tokens(self._theme_manager))
        repolish(self)

    @Slot(object)
    def apply_tokens(self, tokens: ThemeTokens) -> None:
        self.setIcon(make_themed_icon(self._icon_name, tokens, role="default"))


class JarvisLineEdit(QLineEdit):
    """Single-line text input with validation state and explicit accessibility defaults."""

    def __init__(
        self,
        *,
        placeholder: str = "",
        accessible_name: str = "Text input",
        accessible_description: str = "Single-line text input field",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setProperty("jarvisPrimitive", "lineEdit")
        self.setProperty("invalid", False)
        self.setPlaceholderText(placeholder)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName(accessible_name)
        self.setAccessibleDescription(accessible_description)
        repolish(self)

    def set_invalid(self, invalid: bool, *, error_message: str | None = None) -> None:
        self.setProperty("invalid", bool(invalid))
        if invalid and error_message:
            self.setAccessibleDescription(error_message)
            self.setToolTip(error_message)
        elif not invalid:
            self.setToolTip("")
        repolish(self)


class JarvisSearchInput(QFrame):
    """Composite search field with SVG search icon, clear button, and Escape-to-clear."""

    textChanged = Signal(str)
    submitted = Signal(str)

    def __init__(
        self,
        *,
        placeholder: str = "Search...",
        accessible_name: str = "Search",
        accessible_description: str = "Type to filter items; press Escape to clear",
        theme_manager: ThemeManager | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._theme_manager = theme_manager

        self.setProperty("jarvisPrimitive", "searchInput")
        self.setProperty("focused", False)
        self.setAccessibleName(accessible_name)
        self.setAccessibleDescription(accessible_description)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 0, 4, 0)
        layout.setSpacing(6)

        self._icon_label = QLabel(self)
        self._icon_label.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._icon_label.setFixedSize(16, 16)
        layout.addWidget(self._icon_label)

        self.line_edit = QLineEdit(self)
        self.line_edit.setProperty("jarvisRole", "searchField")
        self.line_edit.setPlaceholderText(placeholder)
        self.line_edit.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.line_edit.setAccessibleName(accessible_name)
        self.line_edit.setAccessibleDescription(accessible_description)
        self.line_edit.installEventFilter(self)
        layout.addWidget(self.line_edit, 1)

        self.clear_button = IconButton(
            "close",
            accessible_name="Clear search",
            accessible_description="Clear the search query",
            theme_manager=theme_manager,
            parent=self,
        )
        self.clear_button.setVisible(False)
        self.clear_button.clicked.connect(self.clear)
        layout.addWidget(self.clear_button)

        self.setFocusProxy(self.line_edit)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self.line_edit.textChanged.connect(self._on_text_changed)
        self.line_edit.returnPressed.connect(lambda: self.submitted.emit(self.line_edit.text()))

        if self._theme_manager is not None:
            self._theme_manager.theme_changed.connect(self.apply_tokens)
        self.apply_tokens(_current_tokens(self._theme_manager))
        repolish(self)

    def text(self) -> str:
        return self.line_edit.text()

    def setText(self, value: str) -> None:
        self.line_edit.setText(value)

    def clear(self) -> None:
        self.line_edit.clear()
        self.line_edit.setFocus(Qt.FocusReason.OtherFocusReason)

    def _on_text_changed(self, value: str) -> None:
        self.clear_button.setVisible(bool(value))
        self.textChanged.emit(value)

    def eventFilter(self, watched, event) -> bool:  # type: ignore[override]
        if watched is self.line_edit:
            etype = event.type()
            if etype == QEvent.Type.FocusIn:
                self.setProperty("focused", True)
                repolish(self)
            elif etype == QEvent.Type.FocusOut:
                self.setProperty("focused", False)
                repolish(self)
            elif etype == QEvent.Type.KeyPress and isinstance(event, QKeyEvent):
                if event.key() == Qt.Key.Key_Escape and self.line_edit.text():
                    self.clear()
                    return True
        return super().eventFilter(watched, event)

    def changeEvent(self, event: QEvent) -> None:  # type: ignore[override]
        if event.type() == QEvent.Type.DevicePixelRatioChange:
            self.apply_tokens(_current_tokens(self._theme_manager))
        super().changeEvent(event)

    @Slot(object)
    def apply_tokens(self, tokens: ThemeTokens) -> None:
        icon = make_themed_icon("search", tokens, role="muted")
        self._icon_label.setPixmap(icon.pixmap(QSize(15, 15), self.devicePixelRatioF()))


class JarvisTextEdit(QPlainTextEdit):
    """Multi-line prose or monospace code editor with DPI-crisp typography."""

    def __init__(
        self,
        *,
        role: Literal["prose", "mono"] = "prose",
        placeholder: str = "",
        read_only: bool = False,
        accessible_name: str = "Text editor",
        accessible_description: str | None = None,
        theme_manager: ThemeManager | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._role = role
        self._theme_manager = theme_manager

        self.setProperty("jarvisPrimitive", "textEdit")
        self.setProperty("textRole", role)
        self.setPlaceholderText(placeholder)
        self.setReadOnly(read_only)
        self.setTabChangesFocus(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName(accessible_name)
        self.setAccessibleDescription(
            accessible_description
            or ("Monospace code editor" if role == "mono" else "Multi-line prose editor")
        )

        if self._theme_manager is not None:
            self._theme_manager.theme_changed.connect(self.apply_tokens)
        self.apply_tokens(_current_tokens(self._theme_manager))
        repolish(self)

    def setPlainText(self, text: str) -> None:
        super().setPlainText(text)
        tokens = _current_tokens(self._theme_manager)
        pct = (
            tokens.typography.mono_line_height_pct
            if self._role == "mono"
            else tokens.typography.prose_line_height_pct
        )
        apply_document_line_height(self.document(), pct)

    @Slot(object)
    def apply_tokens(self, tokens: ThemeTokens) -> None:
        self.setFont(make_font(self._role, tokens.typography))
        pct = (
            tokens.typography.mono_line_height_pct
            if self._role == "mono"
            else tokens.typography.prose_line_height_pct
        )
        apply_document_line_height(self.document(), pct)


class JarvisListWidget(QListWidget):
    """Clean keyboard-navigable list primitive with optional themed SVG icons."""

    def __init__(
        self,
        *,
        accessible_name: str = "Item list",
        accessible_description: str = "Use Up and Down arrow keys to navigate items",
        theme_manager: ThemeManager | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._theme_manager = theme_manager
        self._item_icons: list[tuple[QListWidgetItem, str]] = []

        self.setProperty("jarvisPrimitive", "list")
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAlternatingRowColors(False)
        self.setUniformItemSizes(False)
        self.setSpacing(1)
        self.setIconSize(QSize(15, 15))
        self.setAccessibleName(accessible_name)
        self.setAccessibleDescription(accessible_description)

        if self._theme_manager is not None:
            self._theme_manager.theme_changed.connect(self.apply_tokens)
        repolish(self)

    def add_entry(
        self,
        label: str,
        *,
        icon_name: str | None = None,
        data: object | None = None,
        tooltip: str | None = None,
    ) -> QListWidgetItem:
        item = QListWidgetItem(label)
        if data is not None:
            item.setData(Qt.ItemDataRole.UserRole, data)
        if tooltip:
            item.setToolTip(tooltip)
        if icon_name:
            self._item_icons.append((item, icon_name))
            item.setIcon(
                make_themed_icon(icon_name, _current_tokens(self._theme_manager), role="default")
            )
        self.addItem(item)
        return item

    @Slot(object)
    def apply_tokens(self, tokens: ThemeTokens) -> None:
        for item, icon_name in self._item_icons:
            item.setIcon(make_themed_icon(icon_name, tokens, role="default"))


class JarvisSplitter(QSplitter):
    """Quiet hairline splitter with non-collapsible safety defaults."""

    def __init__(
        self,
        orientation: Qt.Orientation = Qt.Orientation.Horizontal,
        *,
        accessible_name: str = "Pane splitter",
        accessible_description: str = "Drag to resize adjacent panes",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(orientation, parent)
        self.setProperty("jarvisPrimitive", "splitter")
        self.setChildrenCollapsible(False)
        self.setHandleWidth(4)
        self.setAccessibleName(accessible_name)
        self.setAccessibleDescription(accessible_description)
        repolish(self)


class JarvisBadge(QLabel):
    """Restrained pill badge for status or category metadata."""

    def __init__(
        self,
        text: str,
        *,
        tone: BadgeTone = "neutral",
        accessible_name: str | None = None,
        accessible_description: str | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(text, parent)
        self.setTextFormat(Qt.TextFormat.PlainText)
        self._tone: BadgeTone = tone
        self.setProperty("jarvisPrimitive", "badge")
        self.setProperty("tone", tone)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self.setAccessibleName(accessible_name or f"{tone} badge: {text}")
        self.setAccessibleDescription(
            accessible_description or f"Status indicator ({tone}): {text}"
        )
        repolish(self)

    def set_tone(self, tone: BadgeTone) -> None:
        self._tone = tone
        self.setProperty("tone", tone)
        repolish(self)


class JarvisBanner(QFrame):
    """Inline status banner with semantic icon, title, body, optional action, and dismiss."""

    action_triggered = Signal()
    dismissed = Signal()

    _TONE_ICON: dict[BannerTone, str] = {
        "info": "info",
        "success": "check",
        "warning": "warning",
        "danger": "error",
    }

    def __init__(
        self,
        title: str,
        body: str = "",
        *,
        tone: BannerTone = "info",
        action_label: str | None = None,
        dismissible: bool = False,
        theme_manager: ThemeManager | None = None,
        accessible_name: str | None = None,
        accessible_description: str | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._tone: BannerTone = tone
        self._theme_manager = theme_manager

        self.setProperty("jarvisPrimitive", "banner")
        self.setProperty("tone", tone)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setAccessibleName(accessible_name or f"{tone.capitalize()} banner: {title}")
        self.setAccessibleDescription(accessible_description or body or title)

        root = QHBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(10)

        self._icon_label = QLabel(self)
        self._icon_label.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._icon_label.setFixedSize(18, 18)
        root.addWidget(self._icon_label, 0, Qt.AlignmentFlag.AlignTop)

        text_col = QVBoxLayout()
        text_col.setContentsMargins(0, 0, 0, 0)
        text_col.setSpacing(2)

        self.title_label = QLabel(title, self)
        self.title_label.setTextFormat(Qt.TextFormat.PlainText)
        self.title_label.setProperty("jarvisRole", "bannerTitle")
        self.title_label.setWordWrap(True)
        text_col.addWidget(self.title_label)

        self.body_label = QLabel(body, self)
        self.body_label.setTextFormat(Qt.TextFormat.PlainText)
        self.body_label.setProperty("jarvisRole", "bannerBody")
        self.body_label.setWordWrap(True)
        self.body_label.setVisible(bool(body))
        text_col.addWidget(self.body_label)

        root.addLayout(text_col, 1)

        self.action_button: JarvisButton | None = None
        if action_label:
            self.action_button = JarvisButton(
                action_label,
                variant="secondary",
                size="sm",
                theme_manager=theme_manager,
                accessible_name=action_label,
                parent=self,
            )
            self.action_button.clicked.connect(self.action_triggered.emit)
            root.addWidget(self.action_button, 0, Qt.AlignmentFlag.AlignVCenter)

        self.dismiss_button: IconButton | None = None
        if dismissible:
            self.dismiss_button = IconButton(
                "close",
                accessible_name="Dismiss banner",
                accessible_description=f"Dismiss {title}",
                theme_manager=theme_manager,
                parent=self,
            )
            self.dismiss_button.clicked.connect(self._handle_dismiss)
            root.addWidget(self.dismiss_button, 0, Qt.AlignmentFlag.AlignTop)

        if self._theme_manager is not None:
            self._theme_manager.theme_changed.connect(self.apply_tokens)
        self.apply_tokens(_current_tokens(self._theme_manager))
        repolish(self)

    def set_message(self, title: str, body: str = "", *, tone: str | None = None) -> None:
        self.title_label.setText(title)
        self.body_label.setText(body)
        self.body_label.setVisible(bool(body))
        if tone is not None and tone in self._TONE_ICON:
            self._tone = tone
            self.setProperty("tone", tone)
            self.apply_tokens(_current_tokens(self._theme_manager))
            repolish(self)

    def _handle_dismiss(self) -> None:
        self.setVisible(False)
        self.dismissed.emit()

    def changeEvent(self, event: QEvent) -> None:  # type: ignore[override]
        if event.type() == QEvent.Type.DevicePixelRatioChange:
            self.apply_tokens(_current_tokens(self._theme_manager))
        super().changeEvent(event)

    @Slot(object)
    def apply_tokens(self, tokens: ThemeTokens) -> None:
        icon_name = self._TONE_ICON[self._tone]
        icon = make_themed_icon(icon_name, tokens, role=self._tone)
        self._icon_label.setPixmap(icon.pixmap(QSize(16, 16), self.devicePixelRatioF()))


class JarvisEmptyState(QFrame):
    """Quiet centered empty state without heavy card chrome."""

    action_triggered = Signal()

    def __init__(
        self,
        title: str,
        description: str,
        *,
        icon_name: str = "folder",
        action_label: str | None = None,
        theme_manager: ThemeManager | None = None,
        accessible_name: str | None = None,
        accessible_description: str | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._icon_name = icon_name
        self._theme_manager = theme_manager

        self.setProperty("jarvisPrimitive", "emptyState")
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setAccessibleName(accessible_name or f"Empty state: {title}")
        self.setAccessibleDescription(accessible_description or description)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 28, 24, 28)
        layout.setSpacing(8)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self._icon_label = QLabel(self)
        self._icon_label.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._icon_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self._icon_label)

        self.title_label = JarvisLabel(title, role="section", parent=self)
        self.title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.title_label)

        self.description_label = JarvisLabel(
            description, role="secondary", word_wrap=True, parent=self
        )
        self.description_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.description_label.setMaximumWidth(380)
        layout.addWidget(self.description_label)

        self.action_button: JarvisButton | None = None
        if action_label:
            layout.addSpacing(4)
            self.action_button = JarvisButton(
                action_label,
                variant="primary",
                size="md",
                theme_manager=theme_manager,
                accessible_name=action_label,
                parent=self,
            )
            self.action_button.clicked.connect(self.action_triggered.emit)
            layout.addWidget(self.action_button, 0, Qt.AlignmentFlag.AlignCenter)

        if self._theme_manager is not None:
            self._theme_manager.theme_changed.connect(self.apply_tokens)
        self.apply_tokens(_current_tokens(self._theme_manager))
        repolish(self)

    def changeEvent(self, event: QEvent) -> None:  # type: ignore[override]
        if event.type() == QEvent.Type.DevicePixelRatioChange:
            self.apply_tokens(_current_tokens(self._theme_manager))
        super().changeEvent(event)

    @Slot(object)
    def apply_tokens(self, tokens: ThemeTokens) -> None:
        icon = make_themed_icon(self._icon_name, tokens, role="muted")
        self._icon_label.setPixmap(icon.pixmap(QSize(26, 26), self.devicePixelRatioF()))


class CollapsibleDrawer(QFrame):
    """Collapsible disclosure drawer with reduced-motion-aware QPropertyAnimation."""

    toggled = Signal(bool)

    def __init__(
        self,
        title: str,
        *,
        expanded: bool = False,
        theme_manager: ThemeManager | None = None,
        accessible_name: str | None = None,
        accessible_description: str | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._title = title
        self._expanded = bool(expanded)
        self._theme_manager = theme_manager
        self._base_description = accessible_description or f"Toggle {title} section"

        self.setProperty("jarvisPrimitive", "drawer")
        self.setAccessibleName(accessible_name or title)
        self.setAccessibleDescription(self._base_description)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self.header_button = QPushButton(title, self)
        self.header_button.setProperty("jarvisRole", "drawerHeader")
        self.header_button.setCheckable(True)
        self.header_button.setChecked(self._expanded)
        self.header_button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.header_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.header_button.setIconSize(QSize(14, 14))
        self.header_button.clicked.connect(self._on_header_clicked)
        root.addWidget(self.header_button)

        self._body_container = QWidget(self)
        self._body_container.setProperty("jarvisRole", "drawerBody")
        self._body_layout = QVBoxLayout(self._body_container)
        self._body_layout.setContentsMargins(12, 4, 12, 12)
        self._body_layout.setSpacing(8)
        root.addWidget(self._body_container)

        self._animation: QPropertyAnimation = QPropertyAnimation(
            self._body_container, b"maximumHeight", self
        )
        self._animation.finished.connect(self._on_animation_finished)

        if not self._expanded:
            self._body_container.setMaximumHeight(0)
            self._body_container.setVisible(False)
        else:
            self._body_container.setMaximumHeight(_QWIDGETSIZE_MAX)
            self._body_container.setVisible(True)

        self._sync_accessible_state()
        if self._theme_manager is not None:
            self._theme_manager.theme_changed.connect(self.apply_tokens)
        self.apply_tokens(_current_tokens(self._theme_manager))
        repolish(self)

    @property
    def is_expanded(self) -> bool:
        return self._expanded

    @property
    def is_animating(self) -> bool:
        return self._animation.state() == QAbstractAnimation.State.Running

    @property
    def animation(self) -> QPropertyAnimation:
        return self._animation

    def content_layout(self) -> QVBoxLayout:
        return self._body_layout

    def set_content_widget(self, widget: QWidget) -> None:
        while self._body_layout.count():
            item = self._body_layout.takeAt(0)
            if item.widget() is not None:
                item.widget().setParent(None)
        self._body_layout.addWidget(widget)

    def set_expanded(self, expanded: bool, *, animate: bool = True) -> None:
        target_expanded = bool(expanded)
        if target_expanded == self._expanded and not self.is_animating:
            return

        self._expanded = target_expanded
        self.header_button.setChecked(self._expanded)
        self._sync_accessible_state()
        self.apply_tokens(_current_tokens(self._theme_manager))

        self._animation.stop()

        reduced_motion = (
            self._theme_manager.reduced_motion if self._theme_manager is not None else False
        )
        duration_ms = (
            0
            if (not animate or reduced_motion)
            else _current_tokens(self._theme_manager).motion.normal_ms
        )

        if duration_ms <= 0:
            # Instant completion when reduced motion is active or animate=False.
            self._animation.setDuration(0)
            self._body_container.setVisible(self._expanded)
            self._body_container.setMaximumHeight(
                _QWIDGETSIZE_MAX if self._expanded else 0
            )
            self.toggled.emit(self._expanded)
            return

        self._body_container.setVisible(True)
        content_height = max(1, self._body_container.sizeHint().height())
        start_height = self._body_container.height() if self._body_container.isVisible() else 0
        if not self._expanded and start_height == 0:
            start_height = content_height
        end_height = content_height if self._expanded else 0

        self._animation.setDuration(duration_ms)
        self._animation.setStartValue(start_height)
        self._animation.setEndValue(end_height)
        self._animation.start()
        self.toggled.emit(self._expanded)

    def toggle(self) -> None:
        self.set_expanded(not self._expanded)

    def _on_header_clicked(self) -> None:
        self.set_expanded(self.header_button.isChecked())

    def _on_animation_finished(self) -> None:
        if self._expanded:
            self._body_container.setMaximumHeight(_QWIDGETSIZE_MAX)
        else:
            self._body_container.setMaximumHeight(0)
            self._body_container.setVisible(False)

    def _sync_accessible_state(self) -> None:
        state_word = "Expanded" if self._expanded else "Collapsed"
        self.header_button.setAccessibleName(f"{self._title} ({state_word})")
        self.header_button.setAccessibleDescription(
            f"{self._base_description}. Currently {state_word.lower()}."
        )

    @Slot(object)
    def apply_tokens(self, tokens: ThemeTokens) -> None:
        chevron = "chevron_down" if self._expanded else "chevron_right"
        self.header_button.setIcon(make_themed_icon(chevron, tokens, role="default"))
