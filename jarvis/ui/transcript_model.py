"""Conversation transcript list model used by the QML chat view."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Sequence
from uuid import uuid4

from PySide6.QtCore import QAbstractListModel, QModelIndex, QObject, QPersistentModelIndex, Qt

from .turn_elements import (
    CitationItem,
    PermissionCard,
    PermissionStatus,
    ToolActivityItem,
    ToolActivitySummary,
)


MessageRole = Literal["user", "assistant", "system"]

_ROLE_LABELS: dict[str, str] = {
    "user": "You",
    "assistant": "Jarvis",
    "system": "System",
}

# Layout geometry constants (logical pixels)


@dataclass(slots=True)
class TranscriptMessage:
    """Mutable-only-while-streaming conversation message record."""

    uid: str
    role: MessageRole
    text: str
    turn_id: str | None = None
    status: str = ""
    is_streaming: bool = False
    version: int = 0
    citations: list[CitationItem] = field(default_factory=list)
    tool_activity: ToolActivitySummary | None = None
    permission: PermissionCard | None = None
    # Set once the turn is saved. Siblings are the other versions of the same turn, oldest first.
    turn_db_id: int | None = None
    sibling_ids: tuple[int, ...] = ()

    def attach_saved_turn(self, turn: dict[str, Any]) -> None:
        """Record which saved turn this message shows, from one State.history() row."""
        if turn.get("id") is None:
            return
        self.turn_db_id = int(turn["id"])
        self.sibling_ids = tuple(int(s) for s in turn.get("sibling_ids") or (self.turn_db_id,))

    @classmethod
    def create(
        cls,
        role: MessageRole,
        text: str,
        *,
        uid: str | None = None,
        turn_id: str | None = None,
        status: str = "",
        is_streaming: bool = False,
        citations: Sequence[CitationItem] = (),
        tool_activity: ToolActivitySummary | None = None,
        permission: PermissionCard | None = None,
    ) -> TranscriptMessage:
        return cls(
            uid=uid or uuid4().hex,
            role=role,
            text=text,
            turn_id=turn_id,
            status=status,
            is_streaming=is_streaming,
            version=0,
            citations=list(citations),
            tool_activity=tool_activity,
            permission=permission,
        )


class TranscriptListModel(QAbstractListModel):
    """Flat virtualized model storing conversation messages."""

    MessageRole = int(Qt.ItemDataRole.UserRole) + 1
    UidRole = int(Qt.ItemDataRole.UserRole) + 2
    SenderRole = int(Qt.ItemDataRole.UserRole) + 3
    TextRole = int(Qt.ItemDataRole.UserRole) + 4
    StatusRole = int(Qt.ItemDataRole.UserRole) + 5
    StreamingRole = int(Qt.ItemDataRole.UserRole) + 6
    VersionRole = int(Qt.ItemDataRole.UserRole) + 7

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._messages: list[TranscriptMessage] = []
        self._streaming_row_by_turn: dict[str, int] = {}
        self._streaming_chunks_by_turn: dict[str, list[str]] = {}

    def roleNames(self) -> dict[int, bytes]:  # type: ignore[override]
        return {
            int(Qt.ItemDataRole.DisplayRole): b"display",
            self.UidRole: b"uid",
            self.SenderRole: b"sender",
            self.TextRole: b"text",
            self.StatusRole: b"status",
            self.StreamingRole: b"isStreaming",
            self.VersionRole: b"version",
        }

    def rowCount(self, parent: QModelIndex | QPersistentModelIndex = QModelIndex()) -> int:
        if parent.isValid():
            return 0
        return len(self._messages)

    def data(
        self,
        index: QModelIndex | QPersistentModelIndex,
        role: int = int(Qt.ItemDataRole.DisplayRole),
    ) -> Any:
        if not index.isValid():
            return None
        row = index.row()
        if row < 0 or row >= len(self._messages):
            return None
        msg = self._messages[row]
        if role == self.MessageRole:
            return msg
        if role == Qt.ItemDataRole.DisplayRole:
            return msg.text
        if role == Qt.ItemDataRole.AccessibleTextRole:
            sender = _ROLE_LABELS.get(msg.role, msg.role)
            if msg.status:
                return f"{sender} ({msg.status}): {msg.text}"
            return f"{sender}: {msg.text}"
        if role == self.UidRole:
            return msg.uid
        if role == self.SenderRole:
            return msg.role
        if role == self.TextRole:
            return msg.text
        if role == self.StatusRole:
            return msg.status
        if role == self.StreamingRole:
            return msg.is_streaming
        if role == self.VersionRole:
            return msg.version
        return None

    def message_at(self, row: int) -> TranscriptMessage | None:
        if 0 <= row < len(self._messages):
            return self._messages[row]
        return None

    def messages(self) -> tuple[TranscriptMessage, ...]:
        return tuple(self._messages)

    def clear(self) -> None:
        self.set_messages([])

    def set_messages(self, messages: Sequence[TranscriptMessage]) -> None:
        """Replace all messages in a single O(1) model reset."""
        self.beginResetModel()
        self._messages = messages if isinstance(messages, list) else list(messages)
        self._streaming_row_by_turn.clear()
        self._streaming_chunks_by_turn.clear()
        self.endResetModel()

    def load_from_turns(self, turns: Sequence[dict[str, Any]]) -> int:
        """Convert State.history(task_id) rows into alternating user/assistant messages."""
        built: list[TranscriptMessage] = []
        for idx, turn in enumerate(turns):
            first = len(built)
            user_text = str(turn.get("user_text") or "")
            final_text = str(turn.get("final_text") or "")
            turn_db_id = turn.get("id")
            citations = [
                c
                for raw in (turn.get("links") or ())
                if (c := CitationItem.from_any(raw)) is not None
            ]
            uid_prefix = f"hist-{turn_db_id}" if turn_db_id is not None else f"hist-{idx}"
            if user_text:
                built.append(
                    TranscriptMessage.create(
                        "user",
                        user_text,
                        uid=f"{uid_prefix}-u",
                    )
                )
            if final_text or citations:
                built.append(
                    TranscriptMessage.create(
                        "assistant",
                        final_text,
                        uid=f"{uid_prefix}-a",
                        citations=citations,
                    )
                )
            for message in built[first:]:
                message.attach_saved_turn(turn)
        self.set_messages(built)
        return len(built)

    def truncate(self, row: int) -> None:
        """Drop the message at *row* and everything after it."""
        if not 0 <= row < len(self._messages):
            return
        self.beginRemoveRows(QModelIndex(), row, len(self._messages) - 1)
        del self._messages[row:]
        for turn_id, at in list(self._streaming_row_by_turn.items()):
            if at >= row:
                del self._streaming_row_by_turn[turn_id]
                self._streaming_chunks_by_turn.pop(turn_id, None)
        self.endRemoveRows()

    def append_message(self, msg: TranscriptMessage) -> int:
        row = len(self._messages)
        self.beginInsertRows(QModelIndex(), row, row)
        self._messages.append(msg)
        self.endInsertRows()
        return row

    def set_text(self, row: int, text: str) -> None:
        self._messages[row].text = text
        idx = self.index(row, 0)
        self.dataChanged.emit(idx, idx, [self.TextRole])

    def start_streaming_assistant(
        self,
        turn_id: str,
        *,
        initial_status: str = "Preparing",
    ) -> int:
        """Append an empty active streaming assistant message for turn_id."""
        existing = self._streaming_row_by_turn.get(turn_id)
        if existing is not None and 0 <= existing < len(self._messages):
            return existing
        msg = TranscriptMessage.create(
            "assistant",
            "",
            uid=f"stream-{turn_id}",
            turn_id=turn_id,
            status=initial_status,
            is_streaming=True,
        )
        row = self.append_message(msg)
        self._streaming_row_by_turn[turn_id] = row
        self._streaming_chunks_by_turn[turn_id] = []
        return row

    def streaming_row_for(self, turn_id: str) -> int:
        row = self._streaming_row_by_turn.get(turn_id, -1)
        if 0 <= row < len(self._messages) and self._messages[row].turn_id == turn_id:
            return row
        return -1

    def append_streaming_delta(self, turn_id: str, delta: str) -> int:
        """Append a coalesced token delta ONLY to the active streaming message."""
        row = self.streaming_row_for(turn_id)
        if row < 0 or not delta:
            return row
        msg = self._messages[row]
        chunks = self._streaming_chunks_by_turn.setdefault(turn_id, [])
        chunks.append(delta)
        # Keep raw text accurate for copy actions; amortize join only when needed or small
        msg.text = "".join(chunks) if len(chunks) <= 16 else msg.text + delta
        if len(chunks) > 16:
            chunks[:] = [msg.text]
        msg.version += 1
        return row

    def update_streaming_status(self, turn_id: str, status: str) -> int:
        row = self.streaming_row_for(turn_id)
        if row < 0:
            return -1
        msg = self._messages[row]
        if msg.status == status:
            return row
        msg.status = status
        msg.version += 1
        idx = self.index(row, 0)
        self.dataChanged.emit(idx, idx, [self.StatusRole, self.VersionRole])
        return row

    def finish_streaming(
        self,
        turn_id: str,
        *,
        final_text: str | None = None,
        status: str = "",
    ) -> int:
        row = self.streaming_row_for(turn_id)
        self._streaming_row_by_turn.pop(turn_id, None)
        self._streaming_chunks_by_turn.pop(turn_id, None)
        if row < 0:
            return -1
        msg = self._messages[row]
        if final_text is not None and final_text and final_text != msg.text:
            msg.text = final_text
        msg.is_streaming = False
        msg.status = status
        if msg.tool_activity is not None:
            msg.tool_activity.settle()
        msg.version += 1
        idx = self.index(row, 0)
        self.dataChanged.emit(
            idx,
            idx,
            [self.TextRole, self.StatusRole, self.StreamingRole, self.VersionRole],
        )
        return row

    # ------------------------------------------------------------------
    # Rich turn element view-model updates (UI state only; never mutates SQLite)
    # ------------------------------------------------------------------
    def _bump_row(self, row: int) -> int:
        if row < 0 or row >= len(self._messages):
            return -1
        self._messages[row].version += 1
        idx = self.index(row, 0)
        self.dataChanged.emit(idx, idx, [self.MessageRole, self.VersionRole])
        return row

    def row_for_turn(self, turn_id: str) -> int:
        row = self.streaming_row_for(turn_id)
        if row >= 0:
            return row
        for idx in range(len(self._messages) - 1, -1, -1):
            if self._messages[idx].turn_id == turn_id:
                return idx
        return -1

    def row_for_permission(self, request_id: str) -> int:
        for idx in range(len(self._messages) - 1, -1, -1):
            perm = self._messages[idx].permission
            if perm is not None and perm.request_id == request_id:
                return idx
        return -1

    def attach_citations(self, row: int, links: Sequence[Any]) -> int:
        if row < 0 or row >= len(self._messages) or not links:
            return -1
        msg = self._messages[row]
        existing = {(c.label, c.target) for c in msg.citations}
        added = 0
        for raw in links:
            item = CitationItem.from_any(raw)
            if item is not None and (item.label, item.target) not in existing:
                msg.citations.append(item)
                existing.add((item.label, item.target))
                added += 1
        return self._bump_row(row) if added else row

    def record_tool_activity(self, row: int, item: ToolActivityItem) -> int:
        if row < 0 or row >= len(self._messages):
            return -1
        msg = self._messages[row]
        if msg.tool_activity is None:
            msg.tool_activity = ToolActivitySummary()
        msg.tool_activity.add_item(item)
        return self._bump_row(row)

    def toggle_tool_activity(self, row: int) -> None:
        msg = self.message_at(row)
        if msg is not None and msg.tool_activity is not None:
            activity = msg.tool_activity
            activity.expanded = not (msg.is_streaming if activity.expanded is None else activity.expanded)
            self._bump_row(row)

    def attach_permission_card(self, row: int, card: PermissionCard) -> int:
        if row < 0 or row >= len(self._messages):
            return -1
        self._messages[row].permission = card
        return self._bump_row(row)

    def resolve_permission_card(
        self,
        request_id: str,
        decision: PermissionStatus,
        reason: str = "",
    ) -> int:
        row = self.row_for_permission(request_id)
        if row < 0:
            return -1
        card = self._messages[row].permission
        if card is None:
            return -1
        card.status = decision
        card.decision_reason = reason
        return self._bump_row(row)

    def toggle_permission_diff(self, row: int) -> bool:
        if row < 0 or row >= len(self._messages):
            return False
        card = self._messages[row].permission
        if card is None or not (card.file_changes or card.details):
            return False
        card.diff_expanded = not card.diff_expanded
        self._bump_row(row)
        return True
