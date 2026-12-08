"""Frameless modal Command Palette (Ctrl+K) for Jarvis.

Features:
- Frameless modal QDialog styled strictly via Phase 3 QSS tokens (zero inline setStyleSheet).
- Debounced fuzzy filtering over live PaletteRegistry items (conversations, knowledge,
  projects, artifacts, task inspection, registered tools, AppInteraction, shell commands).
- Full keyboard-only navigation (Up/Down/PageUp/PageDown/Home/End/Enter/Esc).
- Warm reuse (hidden rather than destroyed) for sub-10ms reopen latency.
"""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import (
    QEvent,
    QModelIndex,
    QRect,
    QSize,
    Qt,
    QTimer,
    Signal,
    Slot,
)
from PySide6.QtGui import QColor, QFont, QFontMetrics, QKeyEvent, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLineEdit,
    QListView,
    QStyle,
    QStyleOptionViewItem,
    QStyledItemDelegate,
    QVBoxLayout,
    QWidget,
)

from .command_palette_model import (
    PaletteItem,
    PaletteListModel,
    PaletteRegistry,
    filter_palette_items,
)
from .icons import render_svg_pixmap
from .layout_state import available_screen_geometries, validate_rect_on_screens
from .primitives import JarvisLabel
from .theme import ThemeManager, repolish
from .tokens import LIGHT_THEME, ThemeTokens


_ROW_HEIGHT = 54
_PALETTE_WIDTH = 640
_PALETTE_MAX_HEIGHT = 460


def _badge_colors(tokens: ThemeTokens, tone: str) -> tuple[str, str, str]:
    c = tokens.colors
    if tone == "accent":
        return c.accent_subtle, c.accent_border, c.accent
    if tone == "success":
        return c.success_bg, c.success_border, c.success_fg
    if tone == "warning":
        return c.warning_bg, c.warning_border, c.warning_fg
    if tone == "danger":
        return c.danger_bg, c.danger_border, c.danger_fg
    return c.bg_subtle, c.border_subtle, c.text_secondary


class PaletteItemDelegate(QStyledItemDelegate):
    """High-DPI themed item delegate for CommandPalette rows."""

    def __init__(
        self,
        theme_manager: ThemeManager | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._theme_manager = theme_manager
        self._tokens: ThemeTokens = theme_manager.tokens if theme_manager else LIGHT_THEME
        if theme_manager is not None:
            theme_manager.theme_changed.connect(self._on_theme_changed)

    @Slot(object)
    def _on_theme_changed(self, tokens: ThemeTokens) -> None:
        self._tokens = tokens

    def sizeHint(self, option: QStyleOptionViewItem, index: QModelIndex) -> QSize:  # type: ignore[override]
        return QSize(max(240, option.rect.width()), _ROW_HEIGHT)

    def paint(
        self,
        painter: QPainter,
        option: QStyleOptionViewItem,
        index: QModelIndex,
    ) -> None:  # type: ignore[override]
        item: PaletteItem | None = index.data(PaletteListModel.ITEM_ROLE)
        if item is None:
            super().paint(painter, option, index)
            return

        tokens = self._tokens
        c = tokens.colors
        r = tokens.radii
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        hovered = bool(option.state & QStyle.StateFlag.State_MouseOver)

        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        card_rect = option.rect.adjusted(6, 2, -6, -2)
        if selected:
            painter.setBrush(QColor(c.bg_selected))
            border_color = c.focus_ring if tokens.is_high_contrast else c.accent_border
            painter.setPen(QPen(QColor(border_color), tokens.active_border_width))
            painter.drawRoundedRect(card_rect, r.md, r.md)
        elif hovered:
            painter.setBrush(QColor(c.bg_hover))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawRoundedRect(card_rect, r.md, r.md)

        fg_primary = c.text_on_accent if (selected and tokens.is_high_contrast) else (
            c.text_primary if item.enabled else c.text_disabled
        )
        fg_secondary = c.text_on_accent if (selected and tokens.is_high_contrast) else (
            c.text_secondary if item.enabled else c.text_disabled
        )
        fg_muted = c.text_on_accent if (selected and tokens.is_high_contrast) else c.text_muted

        # Left icon
        icon_size = 16
        icon_x = card_rect.left() + 12
        icon_y = card_rect.top() + (card_rect.height() - icon_size) // 2
        dpr = float(painter.device().devicePixelRatioF()) if painter.device() else 1.0
        try:
            pixmap = render_svg_pixmap(item.icon_name, fg_primary, icon_size, icon_size, dpr)
            painter.drawPixmap(icon_x, icon_y, icon_size, icon_size, pixmap)
        except KeyError:
            pass

        # Right-aligned shortcut and badge pills
        right_edge = card_rect.right() - 12
        caption_font = QFont(option.font)
        caption_font.setPointSizeF(tokens.typography.caption_pt)
        caption_fm = QFontMetrics(caption_font)

        if item.shortcut:
            sc_text = item.shortcut
            sc_w = caption_fm.horizontalAdvance(sc_text) + 12
            sc_h = 20
            sc_rect = QRect(right_edge - sc_w, card_rect.top() + (card_rect.height() - sc_h) // 2, sc_w, sc_h)
            painter.setBrush(QColor(c.bg_subtle))
            painter.setPen(QPen(QColor(c.border_subtle), 1))
            painter.drawRoundedRect(sc_rect, r.sm, r.sm)
            painter.setFont(caption_font)
            painter.setPen(QColor(fg_muted))
            painter.drawText(sc_rect, Qt.AlignmentFlag.AlignCenter, sc_text)
            right_edge = sc_rect.left() - 6

        if item.badge:
            bg_hex, border_hex, text_hex = _badge_colors(tokens, item.badge_tone)
            b_w = caption_fm.horizontalAdvance(item.badge) + 14
            b_h = 20
            b_rect = QRect(right_edge - b_w, card_rect.top() + (card_rect.height() - b_h) // 2, b_w, b_h)
            painter.setBrush(QColor(bg_hex))
            painter.setPen(QPen(QColor(border_hex), 1))
            painter.drawRoundedRect(b_rect, r.pill, r.pill)
            painter.setFont(caption_font)
            painter.setPen(QColor(text_hex))
            painter.drawText(b_rect, Qt.AlignmentFlag.AlignCenter, item.badge)
            right_edge = b_rect.left() - 8

        # Category tag (compact, right of badges)
        if item.category:
            cat_w = caption_fm.horizontalAdvance(item.category) + 10
            cat_rect = QRect(right_edge - cat_w, card_rect.top() + 8, cat_w, 18)
            painter.setFont(caption_font)
            painter.setPen(QColor(fg_muted))
            painter.drawText(cat_rect, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, item.category)
            right_edge = cat_rect.left() - 8

        # Title + Subtitle
        text_left = icon_x + icon_size + 12
        text_width = max(40, right_edge - text_left)

        title_font = QFont(option.font)
        title_font.setPointSizeF(tokens.typography.body_pt)
        title_font.setWeight(QFont.Weight.DemiBold)
        title_fm = QFontMetrics(title_font)
        title_text = title_fm.elidedText(item.title, Qt.TextElideMode.ElideRight, text_width)
        painter.setFont(title_font)
        painter.setPen(QColor(fg_primary))
        painter.drawText(
            QRect(text_left, card_rect.top() + 7, text_width, 20),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            title_text,
        )

        sub_font = QFont(option.font)
        sub_font.setPointSizeF(tokens.typography.caption_pt)
        sub_fm = QFontMetrics(sub_font)
        sub_text = sub_fm.elidedText(item.subtitle, Qt.TextElideMode.ElideRight, text_width)
        painter.setFont(sub_font)
        painter.setPen(QColor(fg_secondary))
        painter.drawText(
            QRect(text_left, card_rect.top() + 28, text_width, 18),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            sub_text,
        )

        painter.restore()


class CommandPalette(QDialog):
    """Frameless modal command palette with debounced fuzzy filtering and keyboard navigation."""

    item_activated = Signal(object)  # emits PaletteItem
    item_rejected = Signal(object)  # emits PaletteItem (when disabled/restricted)
    filter_applied = Signal(str, int)  # emits (query, result_count)

    def __init__(
        self,
        registry: PaletteRegistry,
        *,
        theme_manager: ThemeManager | None = None,
        debounce_ms: int = 35,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._registry = registry
        self._theme_manager = theme_manager
        self._debounce_ms = max(0, int(debounce_ms))
        self._cached_base_items: list[PaletteItem] = []

        self.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.Dialog)
        self.setWindowModality(Qt.WindowModality.ApplicationModal)
        self.setProperty("jarvisPrimitive", "commandPalette")
        self.setAccessibleName("Command palette")
        self.setAccessibleDescription(
            "Search conversations, project knowledge, projects, artifacts, tasks, tools, and commands."
        )
        self.resize(_PALETTE_WIDTH, _PALETTE_MAX_HEIGHT)

        self._debounce_timer = QTimer(self)
        self._debounce_timer.setSingleShot(True)
        self._debounce_timer.timeout.connect(self._apply_filter)

        self._build_ui()

        if self._theme_manager is not None:
            self._theme_manager.theme_changed.connect(self._on_theme_changed)

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self.surface = QFrame(self)
        self.surface.setProperty("jarvisRole", "paletteSurface")
        surface_layout = QVBoxLayout(self.surface)
        surface_layout.setContentsMargins(0, 0, 0, 0)
        surface_layout.setSpacing(0)

        # Header / Search input row
        input_row = QFrame(self.surface)
        input_row.setProperty("jarvisRole", "paletteHeader")
        header_layout = QHBoxLayout(input_row)
        header_layout.setContentsMargins(14, 10, 14, 10)
        header_layout.setSpacing(8)

        self.search_input = QLineEdit(input_row)
        self.search_input.setProperty("jarvisRole", "paletteInput")
        self.search_input.setPlaceholderText(
            "Search conversations, knowledge, projects, artifacts, tasks, tools, or commands..."
        )
        self.search_input.setClearButtonEnabled(True)
        self.search_input.setAccessibleName("Command palette search")
        self.search_input.setAccessibleDescription("Type to filter commands, conversations, knowledge, and tools")
        self.search_input.textChanged.connect(self._on_query_text_changed)
        self.search_input.installEventFilter(self)
        header_layout.addWidget(self.search_input, 1)

        self.result_count_label = JarvisLabel("0", role="caption", parent=input_row)
        header_layout.addWidget(self.result_count_label)
        surface_layout.addWidget(input_row)

        # Divider
        divider_top = QFrame(self.surface)
        divider_top.setProperty("divider", "horizontal")
        surface_layout.addWidget(divider_top)

        # Virtualized results QListView
        self.model = PaletteListModel(self)
        self.delegate = PaletteItemDelegate(theme_manager=self._theme_manager, parent=self)
        self.results_view = QListView(self.surface)
        self.results_view.setProperty("jarvisPrimitive", "paletteList")
        self.results_view.setModel(self.model)
        self.results_view.setItemDelegate(self.delegate)
        self.results_view.setUniformItemSizes(True)
        self.results_view.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.results_view.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.results_view.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.results_view.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.results_view.setMouseTracking(True)
        self.results_view.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.results_view.setAccessibleName("Command palette results")
        self.results_view.clicked.connect(self._on_index_clicked)
        surface_layout.addWidget(self.results_view, 1)

        # Empty-state notice (shown when 0 results match)
        self.empty_label = JarvisLabel(
            "No matching commands, conversations, knowledge, or tools.",
            role="secondary",
            parent=self.surface,
        )
        self.empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_label.setContentsMargins(16, 24, 16, 24)
        self.empty_label.setVisible(False)
        surface_layout.addWidget(self.empty_label)

        # Footer with keyboard hints & inline feedback
        divider_bottom = QFrame(self.surface)
        divider_bottom.setProperty("divider", "horizontal")
        surface_layout.addWidget(divider_bottom)

        footer = QFrame(self.surface)
        footer.setProperty("jarvisRole", "paletteFooter")
        footer_layout = QHBoxLayout(footer)
        footer_layout.setContentsMargins(14, 7, 14, 7)
        footer_layout.setSpacing(12)

        self.hint_label = JarvisLabel(
            "Up/Down Navigate   ·   Enter Run   ·   Esc Close",
            role="caption",
            parent=footer,
        )
        footer_layout.addWidget(self.hint_label, 1)

        self.feedback_label = JarvisLabel("", role="caption", parent=footer)
        footer_layout.addWidget(self.feedback_label)
        surface_layout.addWidget(footer)

        outer.addWidget(self.surface)
        repolish(self)

    @Slot(object)
    def _on_theme_changed(self, _tokens: ThemeTokens) -> None:
        repolish(self)
        self.results_view.viewport().update()

    # ------------------------------------------------------------------
    # Open, position, filter, and navigate
    # ------------------------------------------------------------------
    def open_palette(self, initial_query: str = "") -> None:
        """Refresh registry snapshot, position over parent, and show modally (non-blocking)."""
        self._debounce_timer.stop()
        self.feedback_label.setText("")
        # Snapshot non-knowledge items once per open for ultra-fast keystroke filtering.
        self._cached_base_items = self._registry.collect_items("")
        self.search_input.blockSignals(True)
        self.search_input.setText(initial_query)
        self.search_input.blockSignals(False)
        self._apply_filter()
        self._position_over_parent()
        self.show()
        self.raise_()
        self.activateWindow()
        self.search_input.setFocus(Qt.FocusReason.ShortcutFocusReason)
        self.search_input.selectAll()

    def _position_over_parent(self) -> None:
        parent = self.parentWidget()
        width = min(_PALETTE_WIDTH, max(420, (parent.width() - 48) if parent else _PALETTE_WIDTH))
        height = _PALETTE_MAX_HEIGHT
        if parent is not None and parent.isVisible():
            p_rect = parent.frameGeometry()
            x = p_rect.left() + (p_rect.width() - width) // 2
            y = p_rect.top() + max(48, min(96, p_rect.height() // 7))
            desired = QRect(x, y, width, height)
        else:
            desired = QRect(120, 100, width, height)

        screens = available_screen_geometries()
        validated = validate_rect_on_screens(desired, screens, default_size=QSize(width, height))
        self.setGeometry(validated)

    @Slot(str)
    def _on_query_text_changed(self, _text: str) -> None:
        self.feedback_label.setText("")
        if self._debounce_ms <= 0:
            self._apply_filter()
        else:
            self._debounce_timer.start(self._debounce_ms)

    def flush_filter(self) -> int:
        """Immediately apply any pending debounced filter and return result count."""
        if self._debounce_timer.isActive():
            self._debounce_timer.stop()
        return self._apply_filter()

    def _apply_filter(self) -> int:
        query = self.search_input.text()
        if query.strip():
            # Combine warm cached items with live FTS5 knowledge search hits.
            base = [it for it in self._cached_base_items if it.category != "Knowledge"]
            try:
                knowledge_hits = self._registry._collect_knowledge_items(
                    self._registry._state_provider(), query
                )
            except Exception:
                knowledge_hits = []
            filtered = filter_palette_items(query, [*base, *knowledge_hits], limit=80)
        else:
            filtered = filter_palette_items("", self._cached_base_items, limit=80)

        self.model.set_items(filtered)
        count = len(filtered)
        self.result_count_label.setText(f"{count} result" if count == 1 else f"{count} results")
        self.results_view.setVisible(count > 0)
        self.empty_label.setVisible(count == 0)

        if count > 0:
            self.select_row(0)
        else:
            self.results_view.clearSelection()

        self.filter_applied.emit(query, count)
        return count

    def selected_row(self) -> int:
        idx = self.results_view.currentIndex()
        return idx.row() if idx.isValid() else -1

    def selected_item(self) -> PaletteItem | None:
        return self.model.item_at(self.selected_row())

    def select_row(self, row: int) -> None:
        count = self.model.rowCount()
        if count <= 0:
            return
        wrapped = row % count
        idx = self.model.index(wrapped, 0)
        self.results_view.setCurrentIndex(idx)
        self.results_view.scrollTo(idx, QAbstractItemView.ScrollHint.EnsureVisible)

    def move_selection(self, delta: int) -> None:
        count = self.model.rowCount()
        if count <= 0:
            return
        current = self.selected_row()
        if current < 0:
            self.select_row(0 if delta >= 0 else count - 1)
        else:
            self.select_row(current + delta)

    def activate_selected(self) -> PaletteItem | None:
        item = self.selected_item()
        if item is None:
            return None
        if not item.enabled:
            self.feedback_label.setText(f"{item.title} is {item.badge.lower() or 'unavailable'}.")
            self.item_rejected.emit(item)
            return None
        self._debounce_timer.stop()
        self.hide()
        self.item_activated.emit(item)
        return item

    @Slot(QModelIndex)
    def _on_index_clicked(self, index: QModelIndex) -> None:
        if not index.isValid():
            return
        self.select_row(index.row())
        self.activate_selected()

    def eventFilter(self, watched: Any, event: QEvent) -> bool:  # type: ignore[override]
        if watched is self.search_input and event.type() == QEvent.Type.KeyPress:
            if isinstance(event, QKeyEvent):
                return self._handle_navigation_key(event)
        return super().eventFilter(watched, event)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # type: ignore[override]
        if self._handle_navigation_key(event):
            return
        super().keyPressEvent(event)

    def _handle_navigation_key(self, event: QKeyEvent) -> bool:
        key = event.key()
        if key == Qt.Key.Key_Down:
            self.move_selection(1)
            return True
        if key == Qt.Key.Key_Up:
            self.move_selection(-1)
            return True
        if key == Qt.Key.Key_PageDown:
            self.move_selection(6)
            return True
        if key == Qt.Key.Key_PageUp:
            self.move_selection(-6)
            return True
        if key == Qt.Key.Key_Home and (event.modifiers() & Qt.KeyboardModifier.ControlModifier):
            self.select_row(0)
            return True
        if key == Qt.Key.Key_End and (event.modifiers() & Qt.KeyboardModifier.ControlModifier):
            self.select_row(max(0, self.model.rowCount() - 1))
            return True
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.flush_filter()
            self.activate_selected()
            return True
        if key == Qt.Key.Key_Escape:
            self._debounce_timer.stop()
            self.hide()
            return True
        return False
