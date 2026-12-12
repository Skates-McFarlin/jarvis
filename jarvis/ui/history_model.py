"""Searchable conversation history model used by the QML sidebar."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from PySide6.QtCore import (
    QAbstractListModel,
    QModelIndex,
    QObject,
    QPersistentModelIndex,
    QSortFilterProxyModel,
    Qt,
    Slot,
)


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

    def __init__(self, parent: QObject | None = None) -> None:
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

    def items(self) -> tuple[HistoryItem, ...]:
        return tuple(self._items)


class HistoryFilterProxyModel(QSortFilterProxyModel):
    """Fast C++-backed case-insensitive substring filter over precomputed search_text."""

    def __init__(self, parent: QObject | None = None) -> None:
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
