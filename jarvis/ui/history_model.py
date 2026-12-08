"""High-performance searchable conversation & task history model and view.

Uses QAbstractListModel + QSortFilterProxyModel + QListView(setUniformItemSizes(True))
with a lightweight QStyledItemDelegate so 5,000+ items load and scroll in <10 ms.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from PySide6.QtCore import (
    QAbstractListModel,
    QModelIndex,
    QPersistentModelIndex,
    QRect,
    QSize,
    QSortFilterProxyModel,
    Qt,
    Signal,
    Slot,
)
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractItemView,
    QListView,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QWidget,
)

from .theme import ThemeManager, repolish
from .tokens import LIGHT_THEME, ThemeTokens
from .typography import make_font


ROLE_LABELS: dict[str, str] = {
    "admin": "General",
    "marketing": "Marketing",
    "vision": "Screen review",
    "spec_prep": "Specification",
}

STATUS_LABELS: dict[str, str] = {
    "active": "Active",
    "waiting": "Waiting",
    "completed": "Completed",
    "canceled": "Canceled",
}


@dataclass(frozen=True, slots=True)
class HistoryItem:
    """Immutable conversation or task history entry."""

    task_id: int
    goal: str
    role: str = "admin"
    status: str = "active"
    project: str = ""
    kind: str = "conversation"
    subtitle: str = ""
    search_text: str = ""

    @classmethod
    def from_task_row(cls, row: dict[str, Any], *, project: str = "") -> HistoryItem:
        task_id = int(row["id"])
        goal = str(row.get("goal") or "").strip() or f"Conversation #{task_id}"
        role = str(row.get("role") or "admin")
        status = str(row.get("status") or "active")
        role_label = ROLE_LABELS.get(role, role)
        status_label = STATUS_LABELS.get(status, status.capitalize())
        subtitle = f"{role_label} · {status_label}"
        search_text = f"{goal} {role} {role_label} {status} {status_label} #{task_id} {project}".lower()
        return cls(
            task_id=task_id,
            goal=goal,
            role=role,
            status=status,
            project=project,
            kind="task" if status in {"waiting", "completed"} else "conversation",
            subtitle=subtitle,
            search_text=search_text,
        )


class HistoryListModel(QAbstractListModel):
    """Flat list model backed by an immutable Python list for O(1) bulk reset."""

    TaskIdRole = int(Qt.ItemDataRole.UserRole) + 1
    RoleRole = int(Qt.ItemDataRole.UserRole) + 2
    StatusRole = int(Qt.ItemDataRole.UserRole) + 3
    ProjectRole = int(Qt.ItemDataRole.UserRole) + 4
    KindRole = int(Qt.ItemDataRole.UserRole) + 5
    SubtitleRole = int(Qt.ItemDataRole.UserRole) + 6
    SearchTextRole = int(Qt.ItemDataRole.UserRole) + 7
    ItemRole = int(Qt.ItemDataRole.UserRole) + 8
    RoleLabelRole = int(Qt.ItemDataRole.UserRole) + 9
    StatusLabelRole = int(Qt.ItemDataRole.UserRole) + 10

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._items: list[HistoryItem] = []
        self._row_by_task_id: dict[int, int] | None = None

    def roleNames(self) -> dict[int, bytes]:  # type: ignore[override]
        return {
            int(Qt.ItemDataRole.DisplayRole): b"title",
            int(Qt.ItemDataRole.ToolTipRole): b"toolTip",
            self.TaskIdRole: b"taskId",
            self.RoleRole: b"roleTag",
            self.RoleLabelRole: b"roleLabel",
            self.StatusRole: b"status",
            self.StatusLabelRole: b"statusLabel",
            self.ProjectRole: b"project",
            self.KindRole: b"kind",
            self.SubtitleRole: b"subtitle",
            self.SearchTextRole: b"searchText",
        }

    def rowCount(self, parent: QModelIndex | QPersistentModelIndex = QModelIndex()) -> int:
        if parent.isValid():
            return 0
        return len(self._items)

    def data(
        self,
        index: QModelIndex | QPersistentModelIndex,
        role: int = int(Qt.ItemDataRole.DisplayRole),
    ) -> Any:
        if not index.isValid():
            return None
        row = index.row()
        if row < 0 or row >= len(self._items):
            return None
        item = self._items[row]
        if role == Qt.ItemDataRole.DisplayRole:
            return item.goal
        if role == Qt.ItemDataRole.ToolTipRole:
            return f"{item.goal}\n{item.subtitle}" if item.subtitle else item.goal
        if role == self.SearchTextRole:
            return item.search_text or item.goal
        if role == self.SubtitleRole:
            return item.subtitle
        if role == self.TaskIdRole:
            return item.task_id
        if role == self.RoleRole:
            return item.role
        if role == self.RoleLabelRole:
            return ROLE_LABELS.get(item.role, item.role)
        if role == self.StatusRole:
            return item.status
        if role == self.StatusLabelRole:
            return STATUS_LABELS.get(item.status, item.status.capitalize())
        if role == self.ProjectRole:
            return item.project
        if role == self.KindRole:
            return item.kind
        if role == self.ItemRole:
            return item
        if role == Qt.ItemDataRole.AccessibleTextRole:
            status = STATUS_LABELS.get(item.status, item.status)
            return f"{item.goal} ({status})"
        if role == Qt.ItemDataRole.AccessibleDescriptionRole:
            role_label = ROLE_LABELS.get(item.role, item.role)
            parts = [p for p in (item.subtitle, role_label, item.project) if p]
            return " — ".join(parts)
        return None

    def set_items(self, items: Sequence[HistoryItem]) -> None:
        """Replace all items in a single model reset."""
        self.beginResetModel()
        self._items = items if isinstance(items, list) else list(items)
        self._row_by_task_id = None
        self.endResetModel()

    def load_from_state(self, state: Any) -> int:
        """Load real tasks from State (newest first) without mocking data."""
        if state is None:
            self.set_items([])
            return 0
        project = getattr(state, "project", "")
        rows = state.list_tasks()
        items = [HistoryItem.from_task_row(row, project=project) for row in reversed(rows)]
        self.set_items(items)
        return len(items)

    def item_at(self, row: int) -> HistoryItem | None:
        if 0 <= row < len(self._items):
            return self._items[row]
        return None

    def row_for_task_id(self, task_id: int) -> int:
        if self._row_by_task_id is None:
            self._row_by_task_id = {item.task_id: idx for idx, item in enumerate(self._items)}
        return self._row_by_task_id.get(task_id, -1)

    def items(self) -> tuple[HistoryItem, ...]:
        return tuple(self._items)


class HistoryFilterProxyModel(QSortFilterProxyModel):
    """Fast C++-backed case-insensitive substring filter over precomputed search_text."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFilterRole(HistoryListModel.SearchTextRole)
        self.setFilterCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        self.setDynamicSortFilter(False)
        self._query = ""

    @property
    def query(self) -> str:
        return self._query

    @Slot(str)
    def set_query(self, text: str) -> None:
        normalized = text.strip()
        if normalized == self._query:
            return
        self._query = normalized
        self.setFilterFixedString(normalized)


class HistoryItemDelegate(QStyledItemDelegate):
    """Uniform-height delegate painting elided title and metadata without child widgets."""

    ROW_HEIGHT = 48

    def __init__(
        self,
        theme_manager: ThemeManager | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._theme_manager = theme_manager
        self._tokens: ThemeTokens = (
            theme_manager.tokens if theme_manager is not None else LIGHT_THEME
        )
        self._title_font: QFont = make_font("body", self._tokens.typography)
        self._title_font.setWeight(QFont.Weight.Medium)
        self._meta_font: QFont = make_font("caption", self._tokens.typography)
        if self._theme_manager is not None:
            self._theme_manager.theme_changed.connect(self.apply_tokens)

    @Slot(object)
    def apply_tokens(self, tokens: ThemeTokens) -> None:
        self._tokens = tokens
        self._title_font = make_font("body", tokens.typography)
        self._title_font.setWeight(QFont.Weight.Medium)
        self._meta_font = make_font("caption", tokens.typography)

    def sizeHint(
        self,
        option: QStyleOptionViewItem,
        index: QModelIndex | QPersistentModelIndex,
    ) -> QSize:
        return QSize(option.rect.width(), self.ROW_HEIGHT)

    def paint(
        self,
        painter: QPainter,
        option: QStyleOptionViewItem,
        index: QModelIndex | QPersistentModelIndex,
    ) -> None:
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        c = self._tokens.colors
        r = self._tokens.radii
        is_selected = bool(option.state & QStyle.StateFlag.State_Selected)
        is_hovered = bool(option.state & QStyle.StateFlag.State_MouseOver)

        card_rect = option.rect.adjusted(2, 2, -2, -2)
        if is_selected:
            painter.setBrush(QColor(c.bg_selected))
            border_color = c.accent_border if not self._tokens.is_high_contrast else c.border_strong
            painter.setPen(QPen(QColor(border_color), self._tokens.active_border_width))
            painter.drawRoundedRect(card_rect, r.sm, r.sm)
        elif is_hovered:
            painter.setBrush(QColor(c.bg_hover))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawRoundedRect(card_rect, r.sm, r.sm)

        text_left = card_rect.left() + 10
        text_right = card_rect.right() - 10
        text_width = max(20, text_right - text_left)

        title = str(index.data(Qt.ItemDataRole.DisplayRole) or "")
        subtitle = str(index.data(HistoryListModel.SubtitleRole) or "")
        status = str(index.data(HistoryListModel.StatusRole) or "active")

        title_color = (
            QColor(c.text_on_accent)
            if (is_selected and self._tokens.is_high_contrast)
            else QColor(c.text_primary)
        )
        meta_color = (
            QColor(c.text_on_accent)
            if (is_selected and self._tokens.is_high_contrast)
            else QColor(c.text_muted)
        )

        # Status dot on the left of the subtitle row.
        dot_color = {
            "active": c.accent,
            "waiting": c.warning_fg,
            "completed": c.success_fg,
            "canceled": c.text_muted,
        }.get(status, c.text_muted)

        painter.setFont(self._title_font)
        painter.setPen(title_color)
        title_metrics = QFontMetrics(self._title_font)
        elided_title = title_metrics.elidedText(title, Qt.TextElideMode.ElideRight, text_width)
        title_rect = QRect(text_left, card_rect.top() + 5, text_width, 20)
        painter.drawText(title_rect, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, elided_title)

        if subtitle:
            dot_y = card_rect.top() + 30
            painter.setBrush(QColor(dot_color))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(text_left, dot_y, 6, 6)

            painter.setFont(self._meta_font)
            painter.setPen(meta_color)
            meta_metrics = QFontMetrics(self._meta_font)
            meta_left = text_left + 12
            meta_width = max(10, text_right - meta_left)
            elided_meta = meta_metrics.elidedText(subtitle, Qt.TextElideMode.ElideRight, meta_width)
            meta_rect = QRect(meta_left, card_rect.top() + 24, meta_width, 18)
            painter.drawText(meta_rect, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, elided_meta)

        painter.restore()


class HistoryListView(QListView):
    """Virtualized uniform-size QListView wired to HistoryListModel + HistoryFilterProxyModel."""

    item_activated = Signal(object)  # emits HistoryItem

    def __init__(
        self,
        *,
        theme_manager: ThemeManager | None = None,
        accessible_name: str = "Conversation and task history",
        accessible_description: str = "Searchable list of conversations and tasks. Use arrow keys and Enter to open.",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._theme_manager = theme_manager
        self.source_model = HistoryListModel(self)
        self.proxy_model = HistoryFilterProxyModel(self)
        self.proxy_model.setSourceModel(self.source_model)
        self.delegate = HistoryItemDelegate(theme_manager=theme_manager, parent=self)

        self.setProperty("jarvisPrimitive", "historyList")
        self.setModel(self.proxy_model)
        self.setItemDelegate(self.delegate)
        self.setUniformItemSizes(True)
        self.setWordWrap(False)
        self.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.setAccessibleName(accessible_name)
        self.setAccessibleDescription(accessible_description)

        self.clicked.connect(self._on_index_activated)
        self.activated.connect(self._on_index_activated)
        if self._theme_manager is not None:
            self._theme_manager.theme_changed.connect(self._on_theme_changed)
        repolish(self)

    @Slot(object)
    def _on_theme_changed(self, _tokens: ThemeTokens) -> None:
        self.viewport().update()

    @Slot(QModelIndex)
    def _on_index_activated(self, proxy_index: QModelIndex) -> None:
        if not proxy_index.isValid():
            return
        item = proxy_index.data(HistoryListModel.ItemRole)
        if isinstance(item, HistoryItem):
            self.item_activated.emit(item)

    def set_filter_query(self, query: str) -> None:
        self.proxy_model.set_query(query)

    def select_task_id(self, task_id: int | None) -> bool:
        if task_id is None:
            self.clearSelection()
            return False
        source_row = self.source_model.row_for_task_id(task_id)
        if source_row < 0:
            return False
        source_index = self.source_model.index(source_row, 0)
        proxy_index = self.proxy_model.mapFromSource(source_index)
        if not proxy_index.isValid():
            return False
        self.setCurrentIndex(proxy_index)
        self.scrollTo(proxy_index, QAbstractItemView.ScrollHint.EnsureVisible)
        return True

    def selected_item(self) -> HistoryItem | None:
        index = self.currentIndex()
        if not index.isValid():
            return None
        item = index.data(HistoryListModel.ItemRole)
        return item if isinstance(item, HistoryItem) else None
