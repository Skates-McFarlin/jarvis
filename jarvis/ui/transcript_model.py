"""Virtualized conversation transcript Model/View, delegate, and streaming layout engine.

Architecture:
- TranscriptListModel (QAbstractListModel): flat list of lightweight TranscriptMessage
  entries with O(1) bulk reset and O(delta) active streaming message updates.
- TranscriptItemDelegate (QStyledItemDelegate): paints styled message cards,
  Markdown prose/tables/lists/blockquotes, syntax-highlighted fenced code blocks,
  per-message Copy buttons, and per-code-block Copy buttons without creating child
  widgets (zero setIndexWidget() calls).
- Bounded LRU caches (_BlockDocCache & _MessageLayoutCache) keep memory flat at
  5,000+ messages and during long streaming turns.
- TranscriptListView (QListView): smooth per-pixel scrolling, auto-scroll-to-bottom
  only when pinned, hover/click hit-testing for copy actions, and Ctrl+C support.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import math
from typing import Any, Literal, Sequence
from uuid import uuid4

from PySide6.QtCore import (
    QAbstractListModel,
    QEvent,
    QModelIndex,
    QPersistentModelIndex,
    QPoint,
    QRect,
    QRectF,
    QSize,
    Qt,
    QTimer,
    Signal,
    Slot,
)
from PySide6.QtGui import (
    QAbstractTextDocumentLayout,
    QColor,
    QFont,
    QFontMetrics,
    QGuiApplication,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPen,
    QTextBlockFormat,
    QTextCharFormat,
    QTextCursor,
    QTextDocument,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QListView,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QWidget,
)

from .icons import render_svg_pixmap
from .markdown_stream import (
    IncrementalMarkdownParser,
    MarkdownBlock,
    parse_markdown,
    wrap_block_document_html,
)
from .theme import ThemeManager, repolish
from .tokens import LIGHT_THEME, ThemeTokens
from .turn_elements import (
    ArtifactCard,
    BoundedImageCache,
    BranchMeta,
    CitationItem,
    ImageAttachment,
    PermissionCard,
    PermissionStatus,
    ProposedFileChange,
    ToolActivityItem,
    ToolActivitySummary,
)
from .typography import make_font


MessageRole = Literal["user", "assistant", "system"]

_ROLE_LABELS: dict[str, str] = {
    "user": "You",
    "assistant": "Jarvis",
    "system": "System",
}

# Layout geometry constants (logical pixels)
_OUTER_MARGIN_X = 12
_OUTER_MARGIN_Y = 5
_CARD_PAD_X = 14
_CARD_PAD_TOP = 10
_CARD_PAD_BOTTOM = 12
_HEADER_HEIGHT = 24
_HEADER_GAP = 6
_BLOCK_GAP = 8
_CODE_HEADER_HEIGHT = 26
_CODE_PAD_X = 10
_CODE_PAD_Y = 8
_COPY_BTN_W = 68
_COPY_BTN_H = 22
_SMALL_BTN_H = 22
_EDIT_BTN_W = 56
_REGEN_BTN_W = 92
_BRANCH_NAV_BTN_W = 20
_BRANCH_LABEL_W = 36
_CHIP_H = 24
_CHIP_GAP = 6
_SECTION_GAP = 8
_ARTIFACT_CARD_H = 54
_TOOL_HEADER_H = 30
_TOOL_ROW_H = 22
_IMAGE_THUMB_MAX_W = 260
_IMAGE_THUMB_MAX_H = 156
_IMAGE_CARD_HEADER_H = 24
_DIFF_PREVIEW_MAX_LINES = 8
_PERM_ACTION_H = 28
_WIDTH_BUCKET_PX = 8


def _bucket_width(width: int) -> int:
    clamped = max(240, min(1400, int(width)))
    return (clamped // _WIDTH_BUCKET_PX) * _WIDTH_BUCKET_PX


def _text_metrics_hint(text: str) -> tuple[int, int, int]:
    """Return (char_count, line_count, fence_count) in a single fast pass."""
    if not text:
        return 0, 1, 0
    return len(text), text.count("\n") + 1, text.count("```") // 2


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
    char_count: int = 0
    line_count: int = 1
    fence_count: int = 0
    citations: list[CitationItem] = field(default_factory=list)
    images: list[ImageAttachment] = field(default_factory=list)
    artifacts: list[ArtifactCard] = field(default_factory=list)
    tool_activity: ToolActivitySummary | None = None
    file_changes: list[ProposedFileChange] = field(default_factory=list)
    permission: PermissionCard | None = None
    branch: BranchMeta | None = None

    @property
    def has_rich_elements(self) -> bool:
        return bool(
            self.citations
            or self.images
            or self.artifacts
            or (self.tool_activity is not None and self.tool_activity.items)
            or self.file_changes
            or self.permission is not None
        )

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
        images: Sequence[ImageAttachment] = (),
        artifacts: Sequence[ArtifactCard] = (),
        tool_activity: ToolActivitySummary | None = None,
        file_changes: Sequence[ProposedFileChange] = (),
        permission: PermissionCard | None = None,
        branch: BranchMeta | None = None,
    ) -> TranscriptMessage:
        chars, lines, fences = _text_metrics_hint(text)
        return cls(
            uid=uid or uuid4().hex,
            role=role,
            text=text,
            turn_id=turn_id,
            status=status,
            is_streaming=is_streaming,
            version=0,
            char_count=chars,
            line_count=lines,
            fence_count=fences,
            citations=list(citations),
            images=list(images),
            artifacts=list(artifacts),
            tool_activity=tool_activity,
            file_changes=list(file_changes),
            permission=permission,
            branch=branch,
        )


@dataclass(frozen=True, slots=True)
class CopyHit:
    """Identifies a copy button hit inside a transcript row."""

    row: int
    uid: str
    kind: Literal["message", "code"]
    code_index: int | None
    text: str
    rect: QRect


ActionKind = Literal[
    "copy_message",
    "copy_code",
    "edit",
    "regenerate",
    "branch_prev",
    "branch_next",
    "citation",
    "image",
    "artifact",
    "tool_toggle",
    "inspect_diff",
    "permission_diff_toggle",
    "permission_approve",
    "permission_deny",
]


@dataclass(frozen=True, slots=True)
class ActionHit:
    """Identifies any interactive hit target inside a virtualized transcript row."""

    row: int
    uid: str
    kind: ActionKind
    rect: QRect
    key: str
    payload: Any = None
    code_index: int | None = None


class TranscriptListModel(QAbstractListModel):
    """Flat virtualized model storing conversation messages for TranscriptListView."""

    MessageRole = int(Qt.ItemDataRole.UserRole) + 1
    UidRole = int(Qt.ItemDataRole.UserRole) + 2
    SenderRole = int(Qt.ItemDataRole.UserRole) + 3
    TextRole = int(Qt.ItemDataRole.UserRole) + 4
    StatusRole = int(Qt.ItemDataRole.UserRole) + 5
    StreamingRole = int(Qt.ItemDataRole.UserRole) + 6
    VersionRole = int(Qt.ItemDataRole.UserRole) + 7

    def __init__(self, parent: QWidget | None = None) -> None:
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
            user_text = str(turn.get("user_text") or "")
            final_text = str(turn.get("final_text") or "")
            turn_db_id = turn.get("id")
            branch: BranchMeta | None = None
            if turn_db_id is not None:
                raw_siblings = turn.get("sibling_ids") or [int(turn_db_id)]
                sibling_ids = tuple(int(s) for s in raw_siblings)
                branch = BranchMeta(
                    turn_db_id=int(turn_db_id),
                    parent_turn_id=(
                        int(turn["parent_turn_id"])
                        if turn.get("parent_turn_id") is not None
                        else None
                    ),
                    sibling_ids=sibling_ids,
                    sibling_index=int(turn.get("sibling_index", 0)),
                    sibling_count=int(turn.get("sibling_count", len(sibling_ids))),
                )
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
                        branch=branch,
                    )
                )
            if final_text or citations:
                built.append(
                    TranscriptMessage.create(
                        "assistant",
                        final_text,
                        uid=f"{uid_prefix}-a",
                        citations=citations,
                        branch=branch,
                    )
                )
        self.set_messages(built)
        return len(built)

    def append_message(self, msg: TranscriptMessage) -> int:
        row = len(self._messages)
        self.beginInsertRows(QModelIndex(), row, row)
        self._messages.append(msg)
        self.endInsertRows()
        return row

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
        msg.char_count += len(delta)
        msg.line_count += delta.count("\n")
        if "`" in delta:
            msg.fence_count = msg.text.count("```") // 2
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
            msg.char_count, msg.line_count, msg.fence_count = _text_metrics_hint(final_text)
        msg.is_streaming = False
        msg.status = status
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

    def attach_image(self, row: int, attachment: ImageAttachment) -> int:
        if row < 0 or row >= len(self._messages):
            return -1
        msg = self._messages[row]
        if any(existing.attachment_id == attachment.attachment_id for existing in msg.images):
            return row
        msg.images.append(attachment)
        return self._bump_row(row)

    def attach_artifact(self, row: int, artifact: ArtifactCard) -> int:
        if row < 0 or row >= len(self._messages):
            return -1
        msg = self._messages[row]
        if any(existing.artifact_id == artifact.artifact_id for existing in msg.artifacts):
            return row
        msg.artifacts.append(artifact)
        return self._bump_row(row)

    def record_tool_activity(self, row: int, item: ToolActivityItem) -> int:
        if row < 0 or row >= len(self._messages):
            return -1
        msg = self._messages[row]
        if msg.tool_activity is None:
            msg.tool_activity = ToolActivitySummary()
        msg.tool_activity.add_item(item)
        return self._bump_row(row)

    def toggle_tool_activity(self, row: int) -> bool:
        if row < 0 or row >= len(self._messages):
            return False
        msg = self._messages[row]
        if msg.tool_activity is None or not msg.tool_activity.items:
            return False
        msg.tool_activity.expanded = not msg.tool_activity.expanded
        self._bump_row(row)
        return True

    def attach_file_changes(self, row: int, changes: Sequence[ProposedFileChange]) -> int:
        if row < 0 or row >= len(self._messages) or not changes:
            return -1
        msg = self._messages[row]
        msg.file_changes.extend(changes)
        return self._bump_row(row)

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


# ---------------------------------------------------------------------------
# Bounded LRU Document & Layout Caches
# ---------------------------------------------------------------------------
class _BlockDocCache:
    """Strictly bounded LRU cache and object pool of QTextDocument instances."""

    def __init__(self, maxsize: int = 96) -> None:
        self._maxsize = max(8, int(maxsize))
        self._docs: OrderedDict[tuple[Any, ...], QTextDocument] = OrderedDict()
        self._pool: list[QTextDocument] = []

    def acquire(self) -> QTextDocument:
        if self._pool:
            doc = self._pool.pop()
            doc.clear()
            return doc
        doc = QTextDocument()
        doc.setDocumentMargin(0.0)
        return doc

    def get(self, key: tuple[Any, ...]) -> QTextDocument | None:
        doc = self._docs.get(key)
        if doc is not None:
            self._docs.move_to_end(key)
        return doc

    def put(self, key: tuple[Any, ...], doc: QTextDocument) -> None:
        old = self._docs.pop(key, None)
        if old is not None and old is not doc:
            old.clear()
            if len(self._pool) < self._maxsize:
                self._pool.append(old)
        self._docs[key] = doc
        while len(self._docs) > self._maxsize:
            _, evicted = self._docs.popitem(last=False)
            evicted.clear()
            if len(self._pool) < self._maxsize:
                self._pool.append(evicted)

    def clear(self) -> None:
        for doc in self._docs.values():
            doc.clear()
            if len(self._pool) < self._maxsize:
                self._pool.append(doc)
        self._docs.clear()

    def __len__(self) -> int:
        return len(self._docs)


@dataclass(slots=True)
class _LaidOutBlock:
    block: MarkdownBlock
    block_index: int
    top: int
    height: int
    code_index: int | None = None
    code_copy_rect: QRect | None = None


@dataclass(frozen=True, slots=True)
class _ActionRect:
    kind: ActionKind
    rect: QRect
    key: str
    payload: Any = None
    code_index: int | None = None


@dataclass(slots=True)
class _RichSection:
    kind: Literal["tool", "images", "citations", "artifacts", "file_changes", "permission"]
    top: int
    height: int
    data: Any = None


@dataclass(slots=True)
class _MessageLayout:
    uid: str
    version: int
    width: int
    theme_name: str
    total_height: int
    card_height: int
    copy_message_rect: QRect
    blocks: list[_LaidOutBlock]
    rich_sections: list[_RichSection] = field(default_factory=list)
    actions: list[_ActionRect] = field(default_factory=list)


class _StreamingLayoutState:
    """Incrementally maintained layout for the single active streaming message.

    - Committed blocks are parsed once, measured once, and their QTextDocuments live
      in the shared bounded _BlockDocCache (so memory stays O(1) even on huge turns).
    - The single open tail block reuses ONE QTextDocument in-place on every 25 ms batch.
    """

    def __init__(self, tokens: ThemeTokens) -> None:
        self.uid: str = ""
        self.turn_id: str = ""
        self.width: int = 0
        self.tokens: ThemeTokens = tokens
        self.parser: IncrementalMarkdownParser = IncrementalMarkdownParser(tokens=tokens)
        self.committed_blocks: list[_LaidOutBlock] = []
        self.committed_cursor_y: int = _CARD_PAD_TOP + _HEADER_HEIGHT + _HEADER_GAP
        self.committed_code_count: int = 0
        self.tail_doc: QTextDocument = QTextDocument()
        self.tail_doc.setDocumentMargin(0.0)
        self.tail_block: _LaidOutBlock | None = None
        self.total_height: int = _OUTER_MARGIN_Y * 2 + _CARD_PAD_TOP + _HEADER_HEIGHT + _CARD_PAD_BOTTOM + 24

    def reset(self, *, uid: str = "", turn_id: str = "", width: int = 600, tokens: ThemeTokens | None = None) -> None:
        if tokens is not None:
            self.tokens = tokens
        self.uid = uid
        self.turn_id = turn_id
        self.width = max(240, width)
        self.parser.reset(tokens=self.tokens)
        self.committed_blocks.clear()
        self.committed_cursor_y = _CARD_PAD_TOP + _HEADER_HEIGHT + _HEADER_GAP
        self.committed_code_count = 0
        self.tail_doc.clear()
        self.tail_block = None
        self._recompute_total_height()

    def clear(self) -> None:
        self.reset(uid="", turn_id="", width=self.width or 600, tokens=self.tokens)

    def _recompute_total_height(self) -> None:
        body_bottom = self.committed_cursor_y
        if self.tail_block is not None:
            body_bottom = self.tail_block.top + self.tail_block.height
        elif not self.committed_blocks:
            body_bottom = _CARD_PAD_TOP + _HEADER_HEIGHT + _HEADER_GAP + 20
        card_h = body_bottom + _CARD_PAD_BOTTOM
        self.total_height = card_h + _OUTER_MARGIN_Y * 2


def _make_line_height_format(line_height_pct: float) -> QTextBlockFormat:
    fmt = QTextBlockFormat()
    fmt.setLineHeight(
        line_height_pct,
        int(QTextBlockFormat.LineHeightTypes.ProportionalHeight.value),
    )
    return fmt


def _configure_document(
    doc: QTextDocument,
    block: MarkdownBlock,
    text_width: float,
    tokens: ThemeTokens,
    *,
    prose_font: QFont,
    mono_font: QFont,
    prose_fmt: QTextBlockFormat,
    mono_fmt: QTextBlockFormat,
) -> int:
    doc.setDocumentMargin(0.0)
    if block.kind == "code":
        doc.setDefaultFont(mono_font)
        doc.setHtml(block.html_body)
        cursor = QTextCursor(doc)
        cursor.select(QTextCursor.SelectionType.Document)
        cursor.mergeBlockFormat(mono_fmt)
    else:
        doc.setDefaultFont(prose_font)
        doc.setHtml(wrap_block_document_html(block.html_body, tokens))
        cursor = QTextCursor(doc)
        cursor.select(QTextCursor.SelectionType.Document)
        cursor.mergeBlockFormat(prose_fmt)
    doc.setTextWidth(max(80.0, text_width))
    return max(16, int(math.ceil(doc.size().height())))


# ---------------------------------------------------------------------------
# Virtualized Transcript Delegate
# ---------------------------------------------------------------------------
class TranscriptItemDelegate(QStyledItemDelegate):
    """Custom delegate rendering Markdown messages, code blocks, and copy controls."""

    def __init__(
        self,
        theme_manager: ThemeManager | None = None,
        *,
        max_cached_layouts: int = 48,
        max_cached_docs: int = 96,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._theme_manager = theme_manager
        self._tokens: ThemeTokens = (
            theme_manager.tokens if theme_manager is not None else LIGHT_THEME
        )
        self._role_font: QFont = make_font("caption", self._tokens.typography)
        self._role_font.setWeight(QFont.Weight.DemiBold)
        self._meta_font: QFont = make_font("caption", self._tokens.typography)
        self._code_lang_font: QFont = make_font("mono_small", self._tokens.typography)
        self._prose_font: QFont = make_font("prose", self._tokens.typography)
        self._mono_font: QFont = make_font("mono", self._tokens.typography)
        self._prose_block_fmt: QTextBlockFormat = _make_line_height_format(
            self._tokens.typography.prose_line_height_pct
        )
        self._mono_block_fmt: QTextBlockFormat = _make_line_height_format(
            self._tokens.typography.mono_line_height_pct
        )
        self._prose_line_h: int = max(
            18,
            int(
                round(
                    QFontMetrics(self._prose_font).lineSpacing()
                    * (self._tokens.typography.prose_line_height_pct / 100.0)
                )
            ),
        )

        self._doc_cache = _BlockDocCache(maxsize=max_cached_docs)
        self._image_cache = BoundedImageCache(maxsize=32)
        self._layout_cache: OrderedDict[tuple[str, int, int, str], _MessageLayout] = OrderedDict()
        self._max_cached_layouts = max(12, int(max_cached_layouts))
        self._height_cache: dict[tuple[str, int, int, str], int] = {}
        self._max_height_cache = 8192

        self._streaming = _StreamingLayoutState(self._tokens)

        # Hover & copy feedback state (updated by TranscriptListView)
        self._hover_key: tuple[str, int | None] | None = None
        self._hover_action_key: str | None = None
        self._copied_key: tuple[str, int | None] | None = None

        # In-conversation search highlight state (zero overhead when empty)
        self._search_query: str = ""
        self._active_search_row: int = -1

        # Deferred sizeHint updates discovered during paint()
        self._pending_size_rows: set[int] = set()
        self._size_flush_scheduled: bool = False
        self._model_ref: TranscriptListModel | None = None

        # Viewport width hint provided by TranscriptListView
        self._viewport_width: int = 680

        if self._theme_manager is not None:
            self._theme_manager.theme_changed.connect(self.apply_tokens)

    @property
    def doc_cache_size(self) -> int:
        return len(self._doc_cache)

    @property
    def layout_cache_size(self) -> int:
        return len(self._layout_cache)

    @property
    def streaming_parser(self) -> IncrementalMarkdownParser:
        return self._streaming.parser

    def bind_model(self, model: TranscriptListModel) -> None:
        self._model_ref = model

    def set_viewport_width(self, width: int) -> bool:
        bucket = _bucket_width(width)
        if bucket == self._viewport_width:
            return False
        self._viewport_width = bucket
        if self._streaming.uid:
            self._reflow_streaming(bucket)
        return True

    def set_hover_key(self, key: tuple[str, int | None] | None) -> bool:
        if key == self._hover_key:
            return False
        self._hover_key = key
        return True

    def set_hover_action_key(self, key: str | None) -> bool:
        if key == self._hover_action_key:
            return False
        self._hover_action_key = key
        return True

    def set_copied_key(self, key: tuple[str, int | None] | None) -> bool:
        if key == self._copied_key:
            return False
        self._copied_key = key
        return True

    def set_search_highlight(self, query: str, active_row: int = -1) -> bool:
        clean = query.strip()
        if clean == self._search_query and active_row == self._active_search_row:
            return False
        self._search_query = clean
        self._active_search_row = active_row
        return True

    @Slot(object)
    def apply_tokens(self, tokens: ThemeTokens) -> None:
        self._tokens = tokens
        self._role_font = make_font("caption", tokens.typography)
        self._role_font.setWeight(QFont.Weight.DemiBold)
        self._meta_font = make_font("caption", tokens.typography)
        self._code_lang_font = make_font("mono_small", tokens.typography)
        self._prose_font = make_font("prose", tokens.typography)
        self._mono_font = make_font("mono", tokens.typography)
        self._prose_block_fmt = _make_line_height_format(tokens.typography.prose_line_height_pct)
        self._mono_block_fmt = _make_line_height_format(tokens.typography.mono_line_height_pct)
        self._prose_line_h = max(
            18,
            int(
                round(
                    QFontMetrics(self._prose_font).lineSpacing()
                    * (tokens.typography.prose_line_height_pct / 100.0)
                )
            ),
        )
        self._doc_cache.clear()
        self._layout_cache.clear()
        self._height_cache.clear()
        if self._streaming.uid:
            self._streaming.tokens = tokens
            self._reflow_streaming(self._viewport_width)

    def clear_caches(self) -> None:
        self._doc_cache.clear()
        self._image_cache.clear()
        self._layout_cache.clear()
        self._height_cache.clear()
        self._streaming.clear()
        self._pending_size_rows.clear()

    # ------------------------------------------------------------------
    # Active streaming message incremental layout (O(delta) per batch)
    # ------------------------------------------------------------------
    def begin_streaming(self, uid: str, turn_id: str) -> None:
        self._streaming.reset(
            uid=uid,
            turn_id=turn_id,
            width=self._viewport_width,
            tokens=self._tokens,
        )

    def append_streaming_delta(self, uid: str, delta: str) -> tuple[bool, int]:
        """Incrementally parse & measure ONLY the active streaming message delta.

        Returns ``(height_changed, new_total_height)``.
        """
        if not uid or self._streaming.uid != uid:
            return False, self._streaming.total_height
        prev_height = self._streaming.total_height
        newly_committed, _ = self._streaming.parser.append(delta)

        content_w = self._content_width_for(self._streaming.width)
        if newly_committed > 0:
            committed = self._streaming.parser.committed_blocks
            start_idx = len(self._streaming.committed_blocks)
            for idx in range(start_idx, len(committed)):
                block = committed[idx]
                self._append_committed_streaming_block(block, idx, content_w)

        self._update_streaming_tail(content_w)
        self._streaming._recompute_total_height()
        new_height = self._streaming.total_height
        return new_height != prev_height, new_height

    def end_streaming(self, uid: str) -> None:
        if self._streaming.uid == uid:
            self._streaming.clear()

    def _reflow_streaming(self, width: int) -> None:
        if not self._streaming.uid or self._model_ref is None:
            return
        row = self._model_ref.streaming_row_for(self._streaming.turn_id)
        msg = self._model_ref.message_at(row) if row >= 0 else None
        raw_text = msg.text if msg is not None else ""
        uid = self._streaming.uid
        turn_id = self._streaming.turn_id
        self._streaming.reset(uid=uid, turn_id=turn_id, width=width, tokens=self._tokens)
        if raw_text:
            self.append_streaming_delta(uid, raw_text)

    def _configure_doc(self, doc: QTextDocument, block: MarkdownBlock, text_width: float) -> int:
        return _configure_document(
            doc,
            block,
            text_width,
            self._tokens,
            prose_font=self._prose_font,
            mono_font=self._mono_font,
            prose_fmt=self._prose_block_fmt,
            mono_fmt=self._mono_block_fmt,
        )

    def _append_committed_streaming_block(
        self,
        block: MarkdownBlock,
        block_index: int,
        content_w: int,
    ) -> None:
        top = self._streaming.committed_cursor_y
        doc_key = (
            self._streaming.uid,
            "stream",
            block_index,
            self._streaming.width,
            self._tokens.name.value,
        )
        doc = self._doc_cache.acquire()
        if block.kind == "code":
            doc_h = self._configure_doc(doc, block, float(content_w - _CODE_PAD_X * 2))
            block_h = _CODE_HEADER_HEIGHT + _CODE_PAD_Y * 2 + doc_h
            code_idx = self._streaming.committed_code_count
            self._streaming.committed_code_count += 1
            copy_rect = QRect(
                _CARD_PAD_X + content_w - _COPY_BTN_W - 6,
                top + (_CODE_HEADER_HEIGHT - _COPY_BTN_H) // 2,
                _COPY_BTN_W,
                _COPY_BTN_H,
            )
        else:
            doc_h = self._configure_doc(doc, block, float(content_w))
            block_h = doc_h
            code_idx = None
            copy_rect = None

        self._doc_cache.put(doc_key, doc)
        self._streaming.committed_blocks.append(
            _LaidOutBlock(
                block=block,
                block_index=block_index,
                top=top,
                height=block_h,
                code_index=code_idx,
                code_copy_rect=copy_rect,
            )
        )
        self._streaming.committed_cursor_y = top + block_h + _BLOCK_GAP

    def _update_streaming_tail(self, content_w: int) -> None:
        tail = self._streaming.parser.tail_block
        if tail is None:
            self._streaming.tail_block = None
            return
        top = self._streaming.committed_cursor_y
        block_index = len(self._streaming.committed_blocks)
        if tail.kind == "code":
            doc_h = self._configure_doc(
                self._streaming.tail_doc,
                tail,
                float(content_w - _CODE_PAD_X * 2),
            )
            block_h = _CODE_HEADER_HEIGHT + _CODE_PAD_Y * 2 + doc_h
            code_idx = self._streaming.committed_code_count
            copy_rect = QRect(
                _CARD_PAD_X + content_w - _COPY_BTN_W - 6,
                top + (_CODE_HEADER_HEIGHT - _COPY_BTN_H) // 2,
                _COPY_BTN_W,
                _COPY_BTN_H,
            )
        else:
            doc_h = self._configure_doc(
                self._streaming.tail_doc,
                tail,
                float(content_w),
            )
            block_h = doc_h
            code_idx = None
            copy_rect = None

        self._streaming.tail_block = _LaidOutBlock(
            block=tail,
            block_index=block_index,
            top=top,
            height=block_h,
            code_index=code_idx,
            code_copy_rect=copy_rect,
        )

    # ------------------------------------------------------------------
    # Fast O(1) height estimation & exact layout builder for visible rows
    # ------------------------------------------------------------------
    @staticmethod
    def _content_width_for(viewport_width: int) -> int:
        return max(180, viewport_width - (_OUTER_MARGIN_X * 2) - (_CARD_PAD_X * 2))

    def _estimate_height(self, msg: TranscriptMessage, viewport_width: int) -> int:
        content_w = self._content_width_for(viewport_width)
        chars_per_line = max(24, content_w // 8)
        wrapped_lines = max(msg.line_count, (msg.char_count // chars_per_line) + msg.line_count)
        code_extra = msg.fence_count * (_CODE_HEADER_HEIGHT + _CODE_PAD_Y * 2 + _BLOCK_GAP)
        body_h = max(self._prose_line_h, wrapped_lines * self._prose_line_h) + code_extra
        rich_extra = 0
        if msg.tool_activity and msg.tool_activity.items:
            rich_extra += _SECTION_GAP + _TOOL_HEADER_H
            if msg.tool_activity.expanded:
                rich_extra += len(msg.tool_activity.items) * _TOOL_ROW_H + 8
        if msg.images:
            rich_extra += _SECTION_GAP + len(msg.images) * (_IMAGE_THUMB_MAX_H + _IMAGE_CARD_HEADER_H + 20)
        if msg.citations:
            rich_extra += _SECTION_GAP + _CHIP_H + 8
        if msg.artifacts:
            rich_extra += _SECTION_GAP + len(msg.artifacts) * (_ARTIFACT_CARD_H + 6)
        if msg.file_changes:
            rich_extra += _SECTION_GAP + 44 + len(msg.file_changes) * 26
        if msg.permission is not None:
            rich_extra += _SECTION_GAP + 108
            if msg.permission.diff_expanded:
                rich_extra += 120
        return (
            _OUTER_MARGIN_Y * 2
            + _CARD_PAD_TOP
            + _HEADER_HEIGHT
            + _HEADER_GAP
            + body_h
            + rich_extra
            + _CARD_PAD_BOTTOM
        )

    def _build_header_actions(
        self,
        msg: TranscriptMessage,
        content_w: int,
    ) -> tuple[QRect, list[_ActionRect]]:
        btn_y = _CARD_PAD_TOP + (_HEADER_HEIGHT - _SMALL_BTN_H) // 2
        right_x = _CARD_PAD_X + content_w
        actions: list[_ActionRect] = []

        # 1. Copy button (rightmost)
        copy_rect = QRect(right_x - _COPY_BTN_W, btn_y, _COPY_BTN_W, _COPY_BTN_H)
        actions.append(_ActionRect("copy_message", copy_rect, f"{msg.uid}:copy_msg", payload=msg.text))
        right_x = copy_rect.left() - 6

        if not msg.is_streaming:
            # 2. Edit (user) or Regenerate (assistant)
            if msg.role == "user":
                edit_rect = QRect(right_x - _EDIT_BTN_W, btn_y, _EDIT_BTN_W, _SMALL_BTN_H)
                actions.append(_ActionRect("edit", edit_rect, f"{msg.uid}:edit"))
                right_x = edit_rect.left() - 6
            elif msg.role == "assistant":
                regen_rect = QRect(right_x - _REGEN_BTN_W, btn_y, _REGEN_BTN_W, _SMALL_BTN_H)
                actions.append(_ActionRect("regenerate", regen_rect, f"{msg.uid}:regen"))
                right_x = regen_rect.left() - 6

            # 3. Sibling branch switcher (< 1/2 >) when siblings exist
            if msg.branch is not None and msg.branch.has_siblings:
                next_rect = QRect(right_x - _BRANCH_NAV_BTN_W, btn_y, _BRANCH_NAV_BTN_W, _SMALL_BTN_H)
                label_left = next_rect.left() - _BRANCH_LABEL_W
                prev_rect = QRect(label_left - _BRANCH_NAV_BTN_W, btn_y, _BRANCH_NAV_BTN_W, _SMALL_BTN_H)
                prev_id = msg.branch.prev_sibling_id()
                next_id = msg.branch.next_sibling_id()
                if prev_id is not None:
                    actions.append(
                        _ActionRect("branch_prev", prev_rect, f"{msg.uid}:branch_prev", payload=prev_id)
                    )
                if next_id is not None:
                    actions.append(
                        _ActionRect("branch_next", next_rect, f"{msg.uid}:branch_next", payload=next_id)
                    )

        return copy_rect, actions

    def _layout_rich_sections(
        self,
        msg: TranscriptMessage,
        start_y: int,
        content_w: int,
        actions: list[_ActionRect],
    ) -> tuple[list[_RichSection], int]:
        sections: list[_RichSection] = []
        cursor_y = start_y
        meta_fm = QFontMetrics(self._meta_font)

        # 1. Collapsible Tool Activity Summary
        if msg.tool_activity is not None and msg.tool_activity.items:
            cursor_y += _SECTION_GAP
            sec_top = cursor_y
            rows_h = len(msg.tool_activity.items) * _TOOL_ROW_H + 8 if msg.tool_activity.expanded else 0
            sec_h = _TOOL_HEADER_H + rows_h
            header_rect = QRect(_CARD_PAD_X, sec_top, content_w, _TOOL_HEADER_H)
            actions.append(_ActionRect("tool_toggle", header_rect, f"{msg.uid}:tool_toggle"))
            sections.append(_RichSection("tool", sec_top, sec_h, data=msg.tool_activity))
            cursor_y += sec_h

        # 2. Images & Screenshot Attachments
        if msg.images:
            cursor_y += _SECTION_GAP
            sec_top = cursor_y
            item_layouts: list[tuple[ImageAttachment, QRect, QRect]] = []
            inner_y = sec_top
            for idx, img in enumerate(msg.images):
                thumb_w = min(_IMAGE_THUMB_MAX_W, content_w - 20)
                thumb_h = _IMAGE_THUMB_MAX_H
                if img.width > 0 and img.height > 0:
                    scale = min(thumb_w / img.width, thumb_h / img.height, 1.0)
                    thumb_h = max(48, min(_IMAGE_THUMB_MAX_H, int(round(img.height * scale))))
                card_h = _IMAGE_CARD_HEADER_H + thumb_h + 16
                card_rect = QRect(_CARD_PAD_X, inner_y, content_w, card_h)
                thumb_rect = QRect(_CARD_PAD_X + 10, inner_y + _IMAGE_CARD_HEADER_H + 4, thumb_w, thumb_h)
                item_layouts.append((img, card_rect, thumb_rect))
                actions.append(_ActionRect("image", card_rect, f"{msg.uid}:img:{idx}", payload=img))
                inner_y += card_h + 6
            sec_h = max(0, inner_y - sec_top - 6)
            sections.append(_RichSection("images", sec_top, sec_h, data=item_layouts))
            cursor_y = sec_top + sec_h

        # 3. Source Citations (wrapped pill row)
        if msg.citations:
            cursor_y += _SECTION_GAP
            sec_top = cursor_y
            chip_x = _CARD_PAD_X
            chip_y = sec_top
            max_x = _CARD_PAD_X + content_w
            chip_layouts: list[tuple[CitationItem, QRect]] = []
            for idx, cite in enumerate(msg.citations):
                chip_w = min(content_w, max(76, meta_fm.horizontalAdvance(cite.label) + 28))
                if chip_x > _CARD_PAD_X and chip_x + chip_w > max_x:
                    chip_x = _CARD_PAD_X
                    chip_y += _CHIP_H + _CHIP_GAP
                rect = QRect(chip_x, chip_y, chip_w, _CHIP_H)
                chip_layouts.append((cite, rect))
                actions.append(_ActionRect("citation", rect, f"{msg.uid}:cite:{idx}", payload=cite))
                chip_x += chip_w + _CHIP_GAP
            sec_h = (chip_y + _CHIP_H) - sec_top
            sections.append(_RichSection("citations", sec_top, sec_h, data=chip_layouts))
            cursor_y = sec_top + sec_h

        # 4. Generated Artifact Cards (clickable to open in secondary workspace)
        if msg.artifacts:
            cursor_y += _SECTION_GAP
            sec_top = cursor_y
            art_layouts: list[tuple[ArtifactCard, QRect]] = []
            inner_y = sec_top
            for idx, art in enumerate(msg.artifacts):
                rect = QRect(_CARD_PAD_X, inner_y, content_w, _ARTIFACT_CARD_H)
                art_layouts.append((art, rect))
                actions.append(_ActionRect("artifact", rect, f"{msg.uid}:art:{idx}", payload=art))
                inner_y += _ARTIFACT_CARD_H + 6
            sec_h = max(0, inner_y - sec_top - 6)
            sections.append(_RichSection("artifacts", sec_top, sec_h, data=art_layouts))
            cursor_y = sec_top + sec_h

        # 5. Proposed File Changes (standalone diff summary card)
        if msg.file_changes:
            cursor_y += _SECTION_GAP
            sec_top = cursor_y
            header_h = 30
            rows_h = len(msg.file_changes) * 24 + 8
            sec_h = header_h + rows_h
            inspect_w = 94
            inspect_rect = QRect(
                _CARD_PAD_X + content_w - inspect_w - 8,
                sec_top + 4,
                inspect_w,
                _SMALL_BTN_H,
            )
            actions.append(
                _ActionRect("inspect_diff", inspect_rect, f"{msg.uid}:inspect_changes", payload=list(msg.file_changes))
            )
            sections.append(
                _RichSection("file_changes", sec_top, sec_h, data=(list(msg.file_changes), inspect_rect))
            )
            cursor_y = sec_top + sec_h

        # 6. Inline Permission / Approval Card (wired to Phase 2A PermissionGate)
        if msg.permission is not None:
            cursor_y += _SECTION_GAP
            sec_top = cursor_y
            perm = msg.permission
            inner_h = 56  # header + summary
            if perm.file_changes:
                inner_h += len(perm.file_changes) * 20 + 6
            diff_lines: list[str] = []
            if perm.diff_expanded:
                raw_diff = perm.combined_diff()
                if raw_diff:
                    diff_lines = raw_diff.splitlines()[:_DIFF_PREVIEW_MAX_LINES]
                    inner_h += len(diff_lines) * 16 + 14
            # Action buttons row
            btn_row_y = sec_top + inner_h
            btn_x = _CARD_PAD_X + 10
            perm_buttons: dict[str, QRect] = {}
            if perm.is_pending:
                approve_rect = QRect(btn_x, btn_row_y, 82, _PERM_ACTION_H)
                actions.append(
                    _ActionRect(
                        "permission_approve",
                        approve_rect,
                        f"{msg.uid}:perm_approve:{perm.request_id}",
                        payload=perm.request_id,
                    )
                )
                perm_buttons["approve"] = approve_rect
                btn_x = approve_rect.right() + 8

                deny_rect = QRect(btn_x, btn_row_y, 72, _PERM_ACTION_H)
                actions.append(
                    _ActionRect(
                        "permission_deny",
                        deny_rect,
                        f"{msg.uid}:perm_deny:{perm.request_id}",
                        payload=perm.request_id,
                    )
                )
                perm_buttons["deny"] = deny_rect
                btn_x = deny_rect.right() + 8

            if perm.file_changes or perm.details:
                toggle_w = 88
                toggle_rect = QRect(btn_x, btn_row_y, toggle_w, _PERM_ACTION_H)
                actions.append(
                    _ActionRect(
                        "permission_diff_toggle",
                        toggle_rect,
                        f"{msg.uid}:perm_diff_toggle:{perm.request_id}",
                        payload=perm.request_id,
                    )
                )
                perm_buttons["toggle_diff"] = toggle_rect
                btn_x = toggle_rect.right() + 8

                inspect_w = 96
                inspect_rect = QRect(btn_x, btn_row_y, inspect_w, _PERM_ACTION_H)
                diff_payload = list(perm.file_changes) if perm.file_changes else perm.details
                actions.append(
                    _ActionRect(
                        "inspect_diff",
                        inspect_rect,
                        f"{msg.uid}:perm_inspect:{perm.request_id}",
                        payload=diff_payload,
                    )
                )
                perm_buttons["inspect_diff"] = inspect_rect

            sec_h = inner_h + _PERM_ACTION_H + 12
            sections.append(
                _RichSection("permission", sec_top, sec_h, data=(perm, perm_buttons, diff_lines))
            )
            cursor_y = sec_top + sec_h

        return sections, cursor_y

    def _get_or_build_layout(self, msg: TranscriptMessage, viewport_width: int) -> _MessageLayout:
        width = _bucket_width(viewport_width)
        theme_name = self._tokens.name.value
        key = (msg.uid, msg.version, width, theme_name)
        cached = self._layout_cache.get(key)
        if cached is not None:
            self._layout_cache.move_to_end(key)
            return cached

        content_w = self._content_width_for(width)
        blocks = parse_markdown(msg.text, self._tokens) if msg.text else []
        cursor_y = _CARD_PAD_TOP + _HEADER_HEIGHT + _HEADER_GAP
        laid_out: list[_LaidOutBlock] = []
        code_idx_counter = 0

        copy_msg_rect, actions = self._build_header_actions(msg, content_w)

        for block_idx, block in enumerate(blocks):
            doc_key = (msg.uid, msg.version, block_idx, width, theme_name)
            doc = self._doc_cache.get(doc_key)
            if doc is None:
                doc = self._doc_cache.acquire()
                target_w = float(content_w - _CODE_PAD_X * 2) if block.kind == "code" else float(content_w)
                doc_h = self._configure_doc(doc, block, target_w)
                self._doc_cache.put(doc_key, doc)
            else:
                doc_h = max(16, int(math.ceil(doc.size().height())))

            if block.kind == "code":
                block_h = _CODE_HEADER_HEIGHT + _CODE_PAD_Y * 2 + doc_h
                code_idx = code_idx_counter
                code_idx_counter += 1
                copy_rect = QRect(
                    _CARD_PAD_X + content_w - _COPY_BTN_W - 6,
                    cursor_y + (_CODE_HEADER_HEIGHT - _COPY_BTN_H) // 2,
                    _COPY_BTN_W,
                    _COPY_BTN_H,
                )
                actions.append(
                    _ActionRect(
                        "copy_code",
                        copy_rect,
                        f"{msg.uid}:code:{code_idx}",
                        payload=block.code_text,
                        code_index=code_idx,
                    )
                )
            else:
                block_h = doc_h
                code_idx = None
                copy_rect = None

            laid_out.append(
                _LaidOutBlock(
                    block=block,
                    block_index=block_idx,
                    top=cursor_y,
                    height=block_h,
                    code_index=code_idx,
                    code_copy_rect=copy_rect,
                )
            )
            cursor_y += block_h + _BLOCK_GAP

        if laid_out:
            body_bottom = laid_out[-1].top + laid_out[-1].height
        elif msg.has_rich_elements:
            body_bottom = _CARD_PAD_TOP + _HEADER_HEIGHT
        else:
            body_bottom = _CARD_PAD_TOP + _HEADER_HEIGHT + _HEADER_GAP + self._prose_line_h

        rich_sections, rich_bottom = self._layout_rich_sections(msg, body_bottom, content_w, actions)
        card_h = max(body_bottom, rich_bottom) + _CARD_PAD_BOTTOM
        total_h = card_h + _OUTER_MARGIN_Y * 2
        layout = _MessageLayout(
            uid=msg.uid,
            version=msg.version,
            width=width,
            theme_name=theme_name,
            total_height=total_h,
            card_height=card_h,
            copy_message_rect=copy_msg_rect,
            blocks=laid_out,
            rich_sections=rich_sections,
            actions=actions,
        )
        self._layout_cache[key] = layout
        while len(self._layout_cache) > self._max_cached_layouts:
            self._layout_cache.popitem(last=False)

        self._store_height(key, total_h)
        return layout

    def _store_height(self, key: tuple[str, int, int, str], height: int) -> None:
        if len(self._height_cache) >= self._max_height_cache:
            # Drop oldest quarter cleanly without scanning
            drop_n = self._max_height_cache // 4
            for old_key in list(self._height_cache.keys())[:drop_n]:
                self._height_cache.pop(old_key, None)
        self._height_cache[key] = height

    def _schedule_size_hint_flush(self, row: int) -> None:
        self._pending_size_rows.add(row)
        if not self._size_flush_scheduled:
            self._size_flush_scheduled = True
            QTimer.singleShot(0, self._flush_pending_size_hints)

    @Slot()
    def _flush_pending_size_hints(self) -> None:
        self._size_flush_scheduled = False
        if not self._pending_size_rows or self._model_ref is None:
            self._pending_size_rows.clear()
            return
        rows = sorted(self._pending_size_rows)
        self._pending_size_rows.clear()
        total = self._model_ref.rowCount()
        for row in rows:
            if 0 <= row < total:
                self.sizeHintChanged.emit(self._model_ref.index(row, 0))

    # ------------------------------------------------------------------
    # QStyledItemDelegate overrides
    # ------------------------------------------------------------------
    def _streaming_rich_layout(
        self,
        msg: TranscriptMessage,
        content_w: int,
    ) -> tuple[list[_RichSection], list[_ActionRect], int]:
        if not msg.has_rich_elements:
            return [], [], self._streaming.total_height
        body_bottom = self._streaming.committed_cursor_y
        if self._streaming.tail_block is not None:
            body_bottom = self._streaming.tail_block.top + self._streaming.tail_block.height
        elif not self._streaming.committed_blocks:
            body_bottom = _CARD_PAD_TOP + _HEADER_HEIGHT + _HEADER_GAP
        actions: list[_ActionRect] = []
        sections, rich_bottom = self._layout_rich_sections(msg, body_bottom, content_w, actions)
        card_h = max(body_bottom, rich_bottom) + _CARD_PAD_BOTTOM
        return sections, actions, card_h + _OUTER_MARGIN_Y * 2

    def sizeHint(
        self,
        option: QStyleOptionViewItem,
        index: QModelIndex | QPersistentModelIndex,
    ) -> QSize:
        msg: TranscriptMessage | None = index.data(TranscriptListModel.MessageRole)
        width = _bucket_width(option.rect.width() if option.rect.width() > 0 else self._viewport_width)
        if msg is None:
            return QSize(width, 64)

        if msg.is_streaming and self._streaming.uid == msg.uid:
            if msg.has_rich_elements:
                _, _, total_h = self._streaming_rich_layout(msg, self._content_width_for(width))
                return QSize(width, total_h)
            return QSize(width, self._streaming.total_height)

        key = (msg.uid, msg.version, width, self._tokens.name.value)
        cached_h = self._height_cache.get(key)
        if cached_h is not None:
            return QSize(width, cached_h)
        return QSize(width, self._estimate_height(msg, width))

    def _draw_document(
        self,
        painter: QPainter,
        doc: QTextDocument,
        clip_rect: QRectF,
        row: int,
    ) -> None:
        if not self._search_query:
            doc.drawContents(painter, clip_rect)
            return
        selections: list[QAbstractTextDocumentLayout.Selection] = []
        c = self._tokens.colors
        is_active_row = row == self._active_search_row
        fmt = QTextCharFormat()
        fmt.setBackground(QColor(c.accent if is_active_row else c.warning_bg))
        fmt.setForeground(QColor(c.text_on_accent if is_active_row else c.warning_fg))
        cursor = QTextCursor(doc)
        while True:
            found = doc.find(self._search_query, cursor)
            if found.isNull():
                break
            sel = QAbstractTextDocumentLayout.Selection()
            sel.cursor = found
            sel.format = fmt
            selections.append(sel)
            cursor = found
        if not selections:
            doc.drawContents(painter, clip_rect)
            return
        ctx = QAbstractTextDocumentLayout.PaintContext()
        ctx.clip = clip_rect
        ctx.selections = selections
        doc.documentLayout().draw(painter, ctx)

    def paint(
        self,
        painter: QPainter,
        option: QStyleOptionViewItem,
        index: QModelIndex | QPersistentModelIndex,
    ) -> None:
        msg: TranscriptMessage | None = index.data(TranscriptListModel.MessageRole)
        if msg is None:
            return

        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        width = _bucket_width(option.rect.width() if option.rect.width() > 0 else self._viewport_width)
        content_w = self._content_width_for(width)
        is_selected = bool(option.state & QStyle.StateFlag.State_Selected)

        if msg.is_streaming and self._streaming.uid == msg.uid:
            blocks = list(self._streaming.committed_blocks)
            if self._streaming.tail_block is not None:
                blocks.append(self._streaming.tail_block)
            rich_sections, _, total_h = self._streaming_rich_layout(msg, content_w)
            card_h = max(48, total_h - _OUTER_MARGIN_Y * 2)
            copy_msg_rect, header_actions = self._build_header_actions(msg, content_w)
            is_streaming_active = True
        else:
            key = (msg.uid, msg.version, width, self._tokens.name.value)
            prev_h = self._height_cache.get(key)
            layout = self._get_or_build_layout(msg, width)
            if prev_h != layout.total_height and abs(option.rect.height() - layout.total_height) > 2:
                self._schedule_size_hint_flush(index.row())
            blocks = layout.blocks
            rich_sections = layout.rich_sections
            card_h = layout.card_height
            copy_msg_rect = layout.copy_message_rect
            header_actions = layout.actions
            is_streaming_active = False

        card_rect = QRect(
            option.rect.left() + _OUTER_MARGIN_X,
            option.rect.top() + _OUTER_MARGIN_Y,
            max(200, option.rect.width() - _OUTER_MARGIN_X * 2),
            min(card_h, max(48, option.rect.height() - _OUTER_MARGIN_Y * 2)),
        )

        self._paint_card_background(painter, card_rect, msg.role, is_selected)
        self._paint_card_header(painter, card_rect, msg, copy_msg_rect, header_actions)

        # Paint blocks and rich sections in card-local coordinates
        painter.save()
        painter.translate(card_rect.left(), card_rect.top())
        row = index.row()
        for item in blocks:
            if item.block.kind == "code":
                doc = self._resolve_block_doc(msg, item, width, content_w, is_streaming_active)
                self._paint_code_block(painter, msg.uid, item, content_w, doc, row)
            else:
                doc = self._resolve_block_doc(msg, item, width, content_w, is_streaming_active)
                painter.save()
                painter.translate(_CARD_PAD_X, item.top)
                self._draw_document(
                    painter,
                    doc,
                    QRectF(0.0, 0.0, float(content_w), float(item.height + 4)),
                    row,
                )
                painter.restore()

        for section in rich_sections:
            self._paint_rich_section(painter, msg, section, content_w)
        painter.restore()
        painter.restore()

    def _resolve_block_doc(
        self,
        msg: TranscriptMessage,
        item: _LaidOutBlock,
        width: int,
        content_w: int,
        is_streaming_active: bool,
    ) -> QTextDocument:
        if is_streaming_active and self._streaming.tail_block is item:
            return self._streaming.tail_doc
        doc_key = (
            msg.uid,
            "stream" if is_streaming_active else msg.version,
            item.block_index,
            width,
            self._tokens.name.value,
        )
        doc = self._doc_cache.get(doc_key)
        if doc is None:
            doc = self._doc_cache.acquire()
            target_w = float(content_w - _CODE_PAD_X * 2) if item.block.kind == "code" else float(content_w)
            self._configure_doc(doc, item.block, target_w)
            self._doc_cache.put(doc_key, doc)
        return doc

    def _paint_card_background(
        self,
        painter: QPainter,
        card_rect: QRect,
        role: MessageRole,
        is_selected: bool,
    ) -> None:
        c = self._tokens.colors
        r = self._tokens.radii
        bw = self._tokens.active_border_width

        if role == "user":
            bg = c.accent_subtle if not self._tokens.is_high_contrast else c.bg_surface
            border = c.accent_border if not is_selected else c.focus_ring
        else:
            bg = c.bg_surface
            border = c.border_subtle if not is_selected else c.focus_ring

        if self._tokens.is_high_contrast and not is_selected:
            border = c.border_default

        painter.setBrush(QColor(bg))
        painter.setPen(QPen(QColor(border), max(bw, 2 if is_selected else bw)))
        painter.drawRoundedRect(card_rect, r.lg, r.lg)

    def _paint_card_header(
        self,
        painter: QPainter,
        card_rect: QRect,
        msg: TranscriptMessage,
        copy_rect_local: QRect,
        actions: Sequence[_ActionRect] = (),
    ) -> None:
        c = self._tokens.colors
        r = self._tokens.radii

        role_text = _ROLE_LABELS.get(msg.role, msg.role.capitalize())
        painter.setFont(self._role_font)
        role_color = c.accent if msg.role == "user" else c.text_secondary
        painter.setPen(QColor(role_color))
        role_x = card_rect.left() + _CARD_PAD_X
        role_y = card_rect.top() + _CARD_PAD_TOP
        role_metrics = QFontMetrics(self._role_font)
        role_w = role_metrics.horizontalAdvance(role_text) + 4
        painter.drawText(
            QRect(role_x, role_y, role_w, _HEADER_HEIGHT),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            role_text,
        )

        # Optional truthful execution status pill (only when runtime reports a status)
        if msg.status:
            painter.setFont(self._meta_font)
            st_metrics = QFontMetrics(self._meta_font)
            st_w = min(220, st_metrics.horizontalAdvance(msg.status) + 16)
            st_rect = QRect(role_x + role_w + 8, role_y + 2, st_w, _HEADER_HEIGHT - 4)
            lower = msg.status.lower()
            if "error" in lower or "failed" in lower:
                pill_bg, pill_border, pill_fg = c.danger_bg, c.danger_border, c.danger_fg
            elif "cancel" in lower:
                pill_bg, pill_border, pill_fg = c.bg_subtle, c.border_default, c.text_muted
            else:
                pill_bg, pill_border, pill_fg = c.accent_subtle, c.accent_border, c.accent
            painter.setBrush(QColor(pill_bg))
            painter.setPen(QPen(QColor(pill_border), self._tokens.active_border_width))
            painter.drawRoundedRect(st_rect, r.pill, r.pill)
            painter.setPen(QColor(pill_fg))
            elided = st_metrics.elidedText(msg.status, Qt.TextElideMode.ElideRight, st_w - 12)
            painter.drawText(st_rect, Qt.AlignmentFlag.AlignCenter, elided)

        # Header interactive controls (branch switcher, edit/regenerate, copy)
        for act in actions:
            if act.kind == "edit":
                self._paint_action_pill(
                    painter,
                    act.rect.translated(card_rect.left(), card_rect.top()),
                    "Edit",
                    icon_name="edit",
                    hovered=(self._hover_action_key == act.key),
                )
            elif act.kind == "regenerate":
                self._paint_action_pill(
                    painter,
                    act.rect.translated(card_rect.left(), card_rect.top()),
                    "Regenerate",
                    icon_name="refresh",
                    hovered=(self._hover_action_key == act.key),
                )
            elif act.kind == "branch_prev":
                self._paint_action_pill(
                    painter,
                    act.rect.translated(card_rect.left(), card_rect.top()),
                    "",
                    icon_name="chevron_left",
                    hovered=(self._hover_action_key == act.key),
                )
            elif act.kind == "branch_next":
                self._paint_action_pill(
                    painter,
                    act.rect.translated(card_rect.left(), card_rect.top()),
                    "",
                    icon_name="chevron_right",
                    hovered=(self._hover_action_key == act.key),
                )

        # Sibling branch counter label (e.g. "2/3") when siblings exist
        if not msg.is_streaming and msg.branch is not None and msg.branch.has_siblings:
            btn_y = card_rect.top() + _CARD_PAD_TOP + (_HEADER_HEIGHT - _SMALL_BTN_H) // 2
            # Position between prev and next arrows (left of Edit/Regenerate + Copy)
            extra_w = _EDIT_BTN_W + 6 if msg.role == "user" else (_REGEN_BTN_W + 6 if msg.role == "assistant" else 0)
            next_left = card_rect.left() + copy_rect_local.left() - 6 - extra_w - _BRANCH_NAV_BTN_W
            label_rect = QRect(next_left - _BRANCH_LABEL_W, btn_y, _BRANCH_LABEL_W, _SMALL_BTN_H)
            painter.setFont(self._meta_font)
            painter.setPen(QColor(c.text_muted))
            painter.drawText(
                label_rect,
                Qt.AlignmentFlag.AlignCenter,
                f"{msg.branch.sibling_index + 1}/{msg.branch.sibling_count}",
            )

        # Per-message Copy button
        btn_rect = copy_rect_local.translated(card_rect.left(), card_rect.top())
        btn_key = (msg.uid, None)
        self._paint_copy_button(
            painter,
            btn_rect,
            is_hovered=(self._hover_key == btn_key or self._hover_action_key == f"{msg.uid}:copy_msg"),
            is_copied=(self._copied_key == btn_key),
        )

    def _paint_action_pill(
        self,
        painter: QPainter,
        rect: QRect,
        label: str,
        *,
        icon_name: str | None = None,
        hovered: bool = False,
        tone: Literal["neutral", "primary", "danger", "success"] = "neutral",
    ) -> None:
        c = self._tokens.colors
        r = self._tokens.radii
        bw = self._tokens.active_border_width
        if tone == "primary":
            bg = c.accent_hover if hovered else c.accent
            border = c.accent
            fg = c.text_on_accent
        elif tone == "danger":
            bg = c.danger_bg if not hovered else c.danger_border
            border = c.danger_border
            fg = c.danger_fg
        elif tone == "success":
            bg, border, fg = c.success_bg, c.success_border, c.success_fg
        else:
            bg = c.bg_hover if hovered else c.bg_surface
            border = c.border_strong if hovered else c.border_subtle
            fg = c.text_primary if hovered else c.text_secondary

        painter.setBrush(QColor(bg))
        painter.setPen(QPen(QColor(border), bw))
        painter.drawRoundedRect(rect, r.sm, r.sm)

        dpr = painter.device().devicePixelRatioF() if painter.device() is not None else 1.0
        if icon_name and not label:
            pix = render_svg_pixmap(icon_name, fg, 12, 12, dpr)
            painter.drawPixmap(rect.left() + (rect.width() - 12) // 2, rect.top() + (rect.height() - 12) // 2, pix)
            return

        left_pad = 6
        if icon_name:
            pix = render_svg_pixmap(icon_name, fg, 12, 12, dpr)
            painter.drawPixmap(rect.left() + 6, rect.top() + (rect.height() - 12) // 2, pix)
            left_pad = 21

        painter.setFont(self._meta_font)
        painter.setPen(QColor(fg))
        align = (Qt.AlignmentFlag.AlignLeft if icon_name else Qt.AlignmentFlag.AlignCenter) | Qt.AlignmentFlag.AlignVCenter
        text_rect = QRect(rect.left() + left_pad, rect.top(), max(8, rect.width() - left_pad - 6), rect.height())
        painter.drawText(text_rect, align, label)

    def _paint_rich_section(
        self,
        painter: QPainter,
        msg: TranscriptMessage,
        section: _RichSection,
        content_w: int,
    ) -> None:
        if section.kind == "tool":
            self._paint_tool_activity(painter, msg.uid, section, content_w)
        elif section.kind == "images":
            self._paint_images(painter, msg.uid, section)
        elif section.kind == "citations":
            self._paint_citations(painter, msg.uid, section)
        elif section.kind == "artifacts":
            self._paint_artifacts(painter, msg.uid, section)
        elif section.kind == "file_changes":
            self._paint_file_changes(painter, msg.uid, section, content_w)
        elif section.kind == "permission":
            self._paint_permission_card(painter, msg.uid, section, content_w)

    def _paint_tool_activity(
        self,
        painter: QPainter,
        msg_uid: str,
        section: _RichSection,
        content_w: int,
    ) -> None:
        summary: ToolActivitySummary = section.data
        c = self._tokens.colors
        r = self._tokens.radii
        bw = self._tokens.active_border_width
        dpr = painter.device().devicePixelRatioF() if painter.device() is not None else 1.0

        box = QRect(_CARD_PAD_X, section.top, content_w, section.height)
        hovered = self._hover_action_key == f"{msg_uid}:tool_toggle"
        painter.setBrush(QColor(c.bg_hover if hovered else c.bg_subtle))
        painter.setPen(QPen(QColor(c.border_default), bw))
        painter.drawRoundedRect(box, r.md, r.md)

        chev_name = "chevron_down" if summary.expanded else "chevron_right"
        painter.drawPixmap(box.left() + 8, box.top() + (_TOOL_HEADER_H - 12) // 2, render_svg_pixmap(chev_name, c.text_secondary, 12, 12, dpr))
        painter.drawPixmap(box.left() + 24, box.top() + (_TOOL_HEADER_H - 12) // 2, render_svg_pixmap("tool", c.accent, 12, 12, dpr))

        painter.setFont(self._meta_font)
        painter.setPen(QColor(c.text_primary))
        fm = QFontMetrics(self._meta_font)
        header_text = fm.elidedText(summary.summary_label(), Qt.TextElideMode.ElideRight, max(40, content_w - 50))
        painter.drawText(
            QRect(box.left() + 42, box.top(), content_w - 50, _TOOL_HEADER_H),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            header_text,
        )

        if summary.expanded:
            painter.setPen(QPen(QColor(c.divider), bw))
            painter.drawLine(box.left() + 8, box.top() + _TOOL_HEADER_H, box.right() - 8, box.top() + _TOOL_HEADER_H)
            row_y = box.top() + _TOOL_HEADER_H + 4
            painter.setFont(self._code_lang_font)
            row_fm = QFontMetrics(self._code_lang_font)
            for item in summary.items:
                parts = [item.tool.replace("_", " ")]
                if item.stage:
                    parts.append(item.stage)
                if item.status:
                    parts.append(item.status)
                if item.target:
                    parts.append(item.target)
                elif item.detail:
                    parts.append(item.detail)
                line = " · ".join(parts)
                painter.setPen(QColor(c.text_secondary))
                painter.drawText(
                    QRect(box.left() + 14, row_y, content_w - 24, _TOOL_ROW_H),
                    Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                    row_fm.elidedText(line, Qt.TextElideMode.ElideRight, max(40, content_w - 24)),
                )
                row_y += _TOOL_ROW_H

    def _paint_images(self, painter: QPainter, msg_uid: str, section: _RichSection) -> None:
        c = self._tokens.colors
        r = self._tokens.radii
        bw = self._tokens.active_border_width
        dpr = painter.device().devicePixelRatioF() if painter.device() is not None else 1.0
        fm = QFontMetrics(self._meta_font)

        for idx, (img, card_rect, thumb_rect) in enumerate(section.data):
            hovered = self._hover_action_key == f"{msg_uid}:img:{idx}"
            painter.setBrush(QColor(c.bg_hover if hovered else c.bg_subtle))
            painter.setPen(QPen(QColor(c.border_strong if hovered else c.border_default), bw))
            painter.drawRoundedRect(card_rect, r.md, r.md)

            painter.drawPixmap(
                card_rect.left() + 10,
                card_rect.top() + (_IMAGE_CARD_HEADER_H - 12) // 2,
                render_svg_pixmap("image", c.accent, 12, 12, dpr),
            )
            painter.setFont(self._role_font)
            painter.setPen(QColor(c.text_primary))
            title = img.title or ("Screenshot" if img.is_screenshot else "Image")
            painter.drawText(
                QRect(card_rect.left() + 26, card_rect.top(), card_rect.width() - 36, _IMAGE_CARD_HEADER_H),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                fm.elidedText(title, Qt.TextElideMode.ElideRight, max(40, card_rect.width() - 36)),
            )

            pix = self._image_cache.get_thumbnail(img, thumb_rect.width(), thumb_rect.height(), dpr)
            if pix is not None and not pix.isNull():
                painter.drawPixmap(thumb_rect.left(), thumb_rect.top(), pix)
            else:
                painter.setBrush(QColor(c.bg_surface))
                painter.setPen(QPen(QColor(c.border_subtle), bw))
                painter.drawRoundedRect(thumb_rect, r.sm, r.sm)
                painter.setFont(self._meta_font)
                painter.setPen(QColor(c.text_muted))
                painter.drawText(thumb_rect, Qt.AlignmentFlag.AlignCenter, "Preview unavailable")

            # Caption + dimensions beside thumbnail when space allows
            info_x = thumb_rect.right() + 12
            info_w = card_rect.right() - info_x - 10
            if info_w >= 80:
                painter.setFont(self._meta_font)
                painter.setPen(QColor(c.text_secondary))
                details = []
                if img.is_screenshot:
                    details.append("Screenshot attachment")
                if img.width > 0 and img.height > 0:
                    details.append(f"{img.width} × {img.height} px")
                if img.caption:
                    details.append(img.caption)
                if img.regions_summary:
                    details.append(img.regions_summary)
                text_y = thumb_rect.top() + 4
                for line in details[:4]:
                    painter.drawText(
                        QRect(info_x, text_y, info_w, 18),
                        Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                        fm.elidedText(line, Qt.TextElideMode.ElideRight, info_w),
                    )
                    text_y += 20

    def _paint_citations(self, painter: QPainter, msg_uid: str, section: _RichSection) -> None:
        c = self._tokens.colors
        r = self._tokens.radii
        bw = self._tokens.active_border_width
        dpr = painter.device().devicePixelRatioF() if painter.device() is not None else 1.0
        fm = QFontMetrics(self._meta_font)

        for idx, (cite, rect) in enumerate(section.data):
            hovered = self._hover_action_key == f"{msg_uid}:cite:{idx}"
            painter.setBrush(QColor(c.accent_subtle if hovered else c.bg_subtle))
            painter.setPen(QPen(QColor(c.accent_border if hovered else c.border_default), bw))
            painter.drawRoundedRect(rect, r.pill, r.pill)

            painter.drawPixmap(
                rect.left() + 8,
                rect.top() + (rect.height() - 12) // 2,
                render_svg_pixmap("sources", c.accent, 12, 12, dpr),
            )
            painter.setFont(self._meta_font)
            painter.setPen(QColor(c.accent if hovered else c.text_primary))
            painter.drawText(
                QRect(rect.left() + 24, rect.top(), max(16, rect.width() - 32), rect.height()),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                fm.elidedText(cite.label, Qt.TextElideMode.ElideRight, max(16, rect.width() - 32)),
            )

    def _paint_artifacts(self, painter: QPainter, msg_uid: str, section: _RichSection) -> None:
        c = self._tokens.colors
        r = self._tokens.radii
        bw = self._tokens.active_border_width
        dpr = painter.device().devicePixelRatioF() if painter.device() is not None else 1.0
        fm = QFontMetrics(self._meta_font)

        for idx, (art, rect) in enumerate(section.data):
            hovered = self._hover_action_key == f"{msg_uid}:art:{idx}"
            painter.setBrush(QColor(c.bg_hover if hovered else c.bg_subtle))
            painter.setPen(QPen(QColor(c.accent_border if hovered else c.border_default), bw))
            painter.drawRoundedRect(rect, r.md, r.md)

            painter.drawPixmap(
                rect.left() + 12,
                rect.top() + (rect.height() - 16) // 2,
                render_svg_pixmap("artifacts", c.accent, 16, 16, dpr),
            )
            badge_w = 108
            text_w = max(40, rect.width() - badge_w - 50)
            painter.setFont(self._role_font)
            painter.setPen(QColor(c.text_primary))
            painter.drawText(
                QRect(rect.left() + 36, rect.top() + 8, text_w, 18),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                fm.elidedText(art.title, Qt.TextElideMode.ElideRight, text_w),
            )
            sub = art.path or art.summary or art.kind
            painter.setFont(self._meta_font)
            painter.setPen(QColor(c.text_muted))
            painter.drawText(
                QRect(rect.left() + 36, rect.top() + 28, text_w, 16),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                fm.elidedText(sub, Qt.TextElideMode.ElideRight, text_w),
            )
            open_rect = QRect(rect.right() - badge_w - 8, rect.top() + (rect.height() - _SMALL_BTN_H) // 2, badge_w, _SMALL_BTN_H)
            self._paint_action_pill(painter, open_rect, "Open Workspace", hovered=hovered)

    def _paint_file_changes(
        self,
        painter: QPainter,
        msg_uid: str,
        section: _RichSection,
        content_w: int,
    ) -> None:
        changes, inspect_rect = section.data
        c = self._tokens.colors
        r = self._tokens.radii
        bw = self._tokens.active_border_width
        dpr = painter.device().devicePixelRatioF() if painter.device() is not None else 1.0
        fm = QFontMetrics(self._code_lang_font)

        box = QRect(_CARD_PAD_X, section.top, content_w, section.height)
        painter.setBrush(QColor(c.bg_subtle))
        painter.setPen(QPen(QColor(c.border_default), bw))
        painter.drawRoundedRect(box, r.md, r.md)

        painter.drawPixmap(box.left() + 10, box.top() + 9, render_svg_pixmap("diffs", c.accent, 12, 12, dpr))
        painter.setFont(self._role_font)
        painter.setPen(QColor(c.text_primary))
        count = len(changes)
        noun = "file" if count == 1 else "files"
        painter.drawText(
            QRect(box.left() + 28, box.top(), content_w - 132, 30),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            f"Proposed changes · {count} {noun}",
        )
        self._paint_action_pill(
            painter,
            inspect_rect,
            "Inspect Diff",
            icon_name="diffs",
            hovered=(self._hover_action_key == f"{msg_uid}:inspect_changes"),
        )
        row_y = box.top() + 34
        for ch in changes:
            painter.setFont(self._code_lang_font)
            painter.setPen(QColor(c.text_secondary))
            stats = f"+{ch.added_lines} -{ch.removed_lines}"
            painter.drawText(
                QRect(box.left() + 14, row_y, content_w - 104, 22),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                fm.elidedText(ch.path, Qt.TextElideMode.ElideRight, max(40, content_w - 104)),
            )
            painter.setPen(QColor(c.text_muted))
            painter.drawText(
                QRect(box.right() - 86, row_y, 76, 22),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                stats,
            )
            row_y += 24

    def _paint_permission_card(
        self,
        painter: QPainter,
        msg_uid: str,
        section: _RichSection,
        content_w: int,
    ) -> None:
        perm, buttons, diff_lines = section.data
        c = self._tokens.colors
        r = self._tokens.radii
        bw = self._tokens.active_border_width
        dpr = painter.device().devicePixelRatioF() if painter.device() is not None else 1.0
        fm = QFontMetrics(self._meta_font)

        box = QRect(_CARD_PAD_X, section.top, content_w, section.height)
        if perm.status == "approved":
            card_bg, card_border = c.success_bg, c.success_border
            status_label, status_fg = "Approved", c.success_fg
        elif perm.status == "denied":
            card_bg, card_border = c.danger_bg, c.danger_border
            status_label, status_fg = "Denied", c.danger_fg
        elif perm.status == "canceled":
            card_bg, card_border = c.bg_subtle, c.border_default
            status_label, status_fg = "Canceled", c.text_muted
        else:
            card_bg, card_border = c.warning_bg, c.warning_border
            status_label, status_fg = "Approval required", c.warning_fg

        painter.setBrush(QColor(card_bg))
        painter.setPen(QPen(QColor(card_border), max(bw, 1)))
        painter.drawRoundedRect(box, r.md, r.md)

        painter.drawPixmap(box.left() + 10, box.top() + 10, render_svg_pixmap("shield", status_fg, 14, 14, dpr))
        painter.setFont(self._role_font)
        painter.setPen(QColor(status_fg))
        tool_label = perm.tool.replace("_", " ")
        painter.drawText(
            QRect(box.left() + 30, box.top() + 6, content_w - 150, 20),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            fm.elidedText(f"{status_label} · {tool_label}", Qt.TextElideMode.ElideRight, max(40, content_w - 150)),
        )

        # Summary line
        painter.setFont(self._meta_font)
        painter.setPen(QColor(c.text_primary))
        summary_text = perm.summary
        if not perm.is_pending and perm.decision_reason:
            summary_text = f"{summary_text} — {perm.decision_reason}"
        painter.drawText(
            QRect(box.left() + 12, box.top() + 28, content_w - 24, 20),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            fm.elidedText(summary_text, Qt.TextElideMode.ElideRight, max(40, content_w - 24)),
        )

        cursor_y = box.top() + 52
        if perm.file_changes:
            painter.setFont(self._code_lang_font)
            for ch in perm.file_changes:
                painter.setPen(QColor(c.text_secondary))
                painter.drawText(
                    QRect(box.left() + 14, cursor_y, content_w - 28, 18),
                    Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                    f"{ch.path} (+{ch.added_lines} -{ch.removed_lines})",
                )
                cursor_y += 20
            cursor_y += 4

        if perm.diff_expanded and diff_lines:
            diff_box = QRect(box.left() + 10, cursor_y, content_w - 20, len(diff_lines) * 16 + 8)
            painter.setBrush(QColor(c.bg_code))
            painter.setPen(QPen(QColor(c.border_default), bw))
            painter.drawRoundedRect(diff_box, r.sm, r.sm)
            painter.setFont(self._code_lang_font)
            dfm = QFontMetrics(self._code_lang_font)
            dy = diff_box.top() + 4
            for line in diff_lines:
                if line.startswith("+") and not line.startswith("+++"):
                    painter.setPen(QColor(c.success_fg))
                elif line.startswith("-") and not line.startswith("---"):
                    painter.setPen(QColor(c.danger_fg))
                else:
                    painter.setPen(QColor(c.text_secondary))
                painter.drawText(
                    QRect(diff_box.left() + 8, dy, diff_box.width() - 16, 16),
                    Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                    dfm.elidedText(line, Qt.TextElideMode.ElideRight, max(40, diff_box.width() - 16)),
                )
                dy += 16

        if "approve" in buttons:
            self._paint_action_pill(
                painter,
                buttons["approve"],
                "Approve",
                icon_name="check",
                hovered=(self._hover_action_key == f"{msg_uid}:perm_approve:{perm.request_id}"),
                tone="primary",
            )
        if "deny" in buttons:
            self._paint_action_pill(
                painter,
                buttons["deny"],
                "Deny",
                icon_name="close",
                hovered=(self._hover_action_key == f"{msg_uid}:perm_deny:{perm.request_id}"),
                tone="danger",
            )
        if "toggle_diff" in buttons:
            self._paint_action_pill(
                painter,
                buttons["toggle_diff"],
                "Hide Diff" if perm.diff_expanded else "Show Diff",
                hovered=(self._hover_action_key == f"{msg_uid}:perm_diff_toggle:{perm.request_id}"),
            )
        if "inspect_diff" in buttons:
            self._paint_action_pill(
                painter,
                buttons["inspect_diff"],
                "Inspect Diff",
                icon_name="diffs",
                hovered=(self._hover_action_key == f"{msg_uid}:perm_inspect:{perm.request_id}"),
            )

    def _paint_code_block(
        self,
        painter: QPainter,
        msg_uid: str,
        item: _LaidOutBlock,
        content_w: int,
        doc: QTextDocument,
        row: int = -1,
    ) -> None:
        c = self._tokens.colors
        r = self._tokens.radii
        bw = self._tokens.active_border_width

        box_rect = QRect(_CARD_PAD_X, item.top, content_w, item.height)
        painter.setBrush(QColor(c.bg_code))
        painter.setPen(QPen(QColor(c.border_default), bw))
        painter.drawRoundedRect(box_rect, r.md, r.md)

        # Code header strip
        header_rect = QRect(box_rect.left(), box_rect.top(), box_rect.width(), _CODE_HEADER_HEIGHT)
        painter.setBrush(QColor(c.bg_subtle))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRoundedRect(header_rect, r.md, r.md)
        painter.setPen(QPen(QColor(c.divider), bw))
        painter.drawLine(
            header_rect.left() + 1,
            header_rect.bottom(),
            header_rect.right() - 1,
            header_rect.bottom(),
        )

        # Language label
        lang_label = (item.block.language or "code").strip()
        painter.setFont(self._code_lang_font)
        painter.setPen(QColor(c.text_muted))
        painter.drawText(
            QRect(header_rect.left() + 10, header_rect.top(), header_rect.width() - _COPY_BTN_W - 24, _CODE_HEADER_HEIGHT),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            lang_label,
        )

        # Per-code-block Copy button
        if item.code_copy_rect is not None:
            btn_key = (msg_uid, item.code_index)
            self._paint_copy_button(
                painter,
                item.code_copy_rect,
                is_hovered=(self._hover_key == btn_key),
                is_copied=(self._copied_key == btn_key),
            )

        # Syntax-highlighted code body
        painter.save()
        painter.translate(box_rect.left() + _CODE_PAD_X, box_rect.top() + _CODE_HEADER_HEIGHT + _CODE_PAD_Y)
        self._draw_document(
            painter,
            doc,
            QRectF(
                0.0,
                0.0,
                float(content_w - _CODE_PAD_X * 2),
                float(max(16, item.height - _CODE_HEADER_HEIGHT - _CODE_PAD_Y)),
            ),
            row,
        )
        painter.restore()

    def _paint_copy_button(
        self,
        painter: QPainter,
        rect: QRect,
        *,
        is_hovered: bool,
        is_copied: bool,
    ) -> None:
        c = self._tokens.colors
        r = self._tokens.radii
        bw = self._tokens.active_border_width

        if is_copied:
            bg, border, fg = c.success_bg, c.success_border, c.success_fg
            icon_name = "check"
            label = "Copied"
        elif is_hovered:
            bg, border, fg = c.bg_hover, c.border_strong, c.text_primary
            icon_name = "copy"
            label = "Copy"
        else:
            bg, border, fg = c.bg_surface, c.border_subtle, c.text_secondary
            icon_name = "copy"
            label = "Copy"

        painter.setBrush(QColor(bg))
        painter.setPen(QPen(QColor(border), bw))
        painter.drawRoundedRect(rect, r.sm, r.sm)

        dpr = painter.device().devicePixelRatioF() if painter.device() is not None else 1.0
        pixmap = render_svg_pixmap(icon_name, fg, 12, 12, dpr)
        icon_y = rect.top() + (rect.height() - 12) // 2
        painter.drawPixmap(rect.left() + 6, icon_y, pixmap)

        painter.setFont(self._meta_font)
        painter.setPen(QColor(fg))
        text_rect = QRect(rect.left() + 20, rect.top(), rect.width() - 24, rect.height())
        painter.drawText(text_rect, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, label)

    # ------------------------------------------------------------------
    # Hit-testing for Copy actions
    # ------------------------------------------------------------------
    def hit_test_action(
        self,
        index: QModelIndex | QPersistentModelIndex,
        item_rect: QRect,
        pos: QPoint,
    ) -> ActionHit | None:
        """Hit-test all interactive controls inside a transcript row (copy, edit, regenerate, branch, rich cards)."""
        if not index.isValid():
            return None
        msg: TranscriptMessage | None = index.data(TranscriptListModel.MessageRole)
        if msg is None:
            return None

        width = _bucket_width(item_rect.width() if item_rect.width() > 0 else self._viewport_width)
        content_w = self._content_width_for(width)
        card_left = item_rect.left() + _OUTER_MARGIN_X
        card_top = item_rect.top() + _OUTER_MARGIN_Y
        local_pos = QPoint(pos.x() - card_left, pos.y() - card_top)

        if msg.is_streaming and self._streaming.uid == msg.uid:
            _, actions = self._build_header_actions(msg, content_w)
            blocks = list(self._streaming.committed_blocks)
            if self._streaming.tail_block is not None:
                blocks.append(self._streaming.tail_block)
            for item in blocks:
                if item.block.kind == "code" and item.code_copy_rect is not None:
                    actions.append(
                        _ActionRect(
                            "copy_code",
                            item.code_copy_rect,
                            f"{msg.uid}:code:{item.code_index}",
                            payload=item.block.code_text,
                            code_index=item.code_index,
                        )
                    )
            _, rich_actions, _ = self._streaming_rich_layout(msg, content_w)
            actions.extend(rich_actions)
        else:
            layout = self._get_or_build_layout(msg, width)
            actions = layout.actions

        for act in actions:
            if act.rect.contains(local_pos):
                return ActionHit(
                    row=index.row(),
                    uid=msg.uid,
                    kind=act.kind,
                    rect=act.rect.translated(card_left, card_top),
                    key=act.key,
                    payload=act.payload,
                    code_index=act.code_index,
                )
        return None

    def hit_test(
        self,
        index: QModelIndex | QPersistentModelIndex,
        item_rect: QRect,
        pos: QPoint,
    ) -> CopyHit | None:
        hit = self.hit_test_action(index, item_rect, pos)
        if hit is None:
            return None
        if hit.kind == "copy_message":
            return CopyHit(
                row=hit.row,
                uid=hit.uid,
                kind="message",
                code_index=None,
                text=str(hit.payload or ""),
                rect=hit.rect,
            )
        if hit.kind == "copy_code":
            return CopyHit(
                row=hit.row,
                uid=hit.uid,
                kind="code",
                code_index=hit.code_index,
                text=str(hit.payload or ""),
                rect=hit.rect,
            )
        return None


# ---------------------------------------------------------------------------
# Virtualized Transcript QListView
# ---------------------------------------------------------------------------
class TranscriptListView(QListView):
    """Virtualized QListView for conversation transcripts (zero setIndexWidget calls)."""

    message_copied = Signal(str, str)  # (uid, raw_markdown_text)
    code_copied = Signal(str, int, str)  # (uid, code_block_index, raw_code_text)
    citation_clicked = Signal(str, object)  # (uid, CitationItem)
    image_clicked = Signal(str, object)  # (uid, ImageAttachment)
    artifact_clicked = Signal(str, object)  # (uid, ArtifactCard)
    diff_inspect_requested = Signal(str, object)  # (uid, list[ProposedFileChange] | str)
    permission_decision_requested = Signal(str, bool)  # (request_id, approved)
    edit_requested = Signal(int)  # (row)
    regenerate_requested = Signal(int)  # (row)
    branch_switch_requested = Signal(int)  # (target_turn_db_id)

    def __init__(
        self,
        *,
        theme_manager: ThemeManager | None = None,
        accessible_name: str = "Conversation transcript",
        accessible_description: str = "Virtualized list of conversation messages with Markdown and code blocks",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._theme_manager = theme_manager
        self.transcript_model = TranscriptListModel(self)
        self.delegate = TranscriptItemDelegate(theme_manager=theme_manager, parent=self)
        self.delegate.bind_model(self.transcript_model)

        self.setProperty("jarvisPrimitive", "transcriptList")
        self.setModel(self.transcript_model)
        self.setItemDelegate(self.delegate)
        self.setUniformItemSizes(False)
        self.setLayoutMode(QListView.LayoutMode.SinglePass)
        self.setResizeMode(QListView.ResizeMode.Adjust)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.viewport().setMouseTracking(True)
        self.setAccessibleName(accessible_name)
        self.setAccessibleDescription(accessible_description)

        self._stick_to_bottom: bool = True
        self._copy_feedback_timer = QTimer(self)
        self._copy_feedback_timer.setSingleShot(True)
        self._copy_feedback_timer.setInterval(1500)
        self._copy_feedback_timer.timeout.connect(self._clear_copy_feedback)

        vbar = self.verticalScrollBar()
        vbar.valueChanged.connect(self._on_scroll_value_changed)

        if self._theme_manager is not None:
            self._theme_manager.theme_changed.connect(self._on_theme_changed)

        repolish(self)

    @property
    def stick_to_bottom(self) -> bool:
        return self._stick_to_bottom

    @Slot(int)
    def _on_scroll_value_changed(self, value: int) -> None:
        vbar = self.verticalScrollBar()
        self._stick_to_bottom = (vbar.maximum() - value) <= 32

    @Slot(object)
    def _on_theme_changed(self, _tokens: ThemeTokens) -> None:
        self.doItemsLayout()
        self.viewport().update()

    @Slot()
    def _clear_copy_feedback(self) -> None:
        if self.delegate.set_copied_key(None):
            self.viewport().update()

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        vw = self.viewport().width()
        if vw > 0 and self.delegate.set_viewport_width(vw):
            self.scheduleDelayedItemsLayout()

    def scroll_to_bottom(self, *, force: bool = False) -> None:
        if not force and not self._stick_to_bottom:
            return
        count = self.transcript_model.rowCount()
        if count <= 0:
            return
        last = self.transcript_model.index(count - 1, 0)
        self.scrollTo(last, QAbstractItemView.ScrollHint.PositionAtBottom)

    # ------------------------------------------------------------------
    # Streaming update entry points (update ONLY the active last row)
    # ------------------------------------------------------------------
    def start_streaming_message(self, turn_id: str, initial_status: str = "Preparing") -> int:
        row = self.transcript_model.start_streaming_assistant(
            turn_id,
            initial_status=initial_status,
        )
        msg = self.transcript_model.message_at(row)
        if msg is not None:
            vw = self.viewport().width()
            if vw > 0:
                self.delegate.set_viewport_width(vw)
            self.delegate.begin_streaming(msg.uid, turn_id)
        self.scroll_to_bottom(force=True)
        return row

    def append_streaming_delta(self, turn_id: str, delta: str) -> bool:
        """Apply a coalesced Phase 2A token batch to ONLY the active streaming row."""
        row = self.transcript_model.append_streaming_delta(turn_id, delta)
        if row < 0:
            return False
        msg = self.transcript_model.message_at(row)
        if msg is None:
            return False

        height_changed, _ = self.delegate.append_streaming_delta(msg.uid, delta)
        idx = self.transcript_model.index(row, 0)
        if height_changed:
            self.delegate.sizeHintChanged.emit(idx)
            if self._stick_to_bottom:
                self.scroll_to_bottom()
        else:
            rect = self.visualRect(idx)
            if rect.isValid():
                self.viewport().update(rect)
            else:
                self.viewport().update()
        return True

    def update_streaming_status(self, turn_id: str, status: str) -> None:
        row = self.transcript_model.update_streaming_status(turn_id, status)
        if row >= 0:
            idx = self.transcript_model.index(row, 0)
            rect = self.visualRect(idx)
            if rect.isValid():
                self.viewport().update(rect)

    def finish_streaming_message(
        self,
        turn_id: str,
        *,
        final_text: str | None = None,
        status: str = "",
    ) -> int:
        row = self.transcript_model.streaming_row_for(turn_id)
        uid = ""
        if row >= 0:
            msg = self.transcript_model.message_at(row)
            if msg is not None:
                uid = msg.uid
        finished_row = self.transcript_model.finish_streaming(
            turn_id,
            final_text=final_text,
            status=status,
        )
        if uid:
            self.delegate.end_streaming(uid)
        if finished_row >= 0:
            idx = self.transcript_model.index(finished_row, 0)
            self.delegate.sizeHintChanged.emit(idx)
            if self._stick_to_bottom:
                self.scroll_to_bottom()
        return finished_row

    # ------------------------------------------------------------------
    # Copy actions (mouse hit-testing + programmatic + Ctrl+C)
    # ------------------------------------------------------------------
    def _trigger_copy(self, hit: CopyHit) -> None:
        clipboard = QGuiApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(hit.text)
        self.delegate.set_copied_key((hit.uid, hit.code_index))
        self._copy_feedback_timer.start()
        self.viewport().update(hit.rect.adjusted(-4, -4, 4, 4))
        if hit.kind == "code" and hit.code_index is not None:
            self.code_copied.emit(hit.uid, hit.code_index, hit.text)
        else:
            self.message_copied.emit(hit.uid, hit.text)

    def copy_message(self, row: int) -> bool:
        """Programmatically copy raw Markdown text for the given message row."""
        msg = self.transcript_model.message_at(row)
        if msg is None:
            return False
        hit = CopyHit(
            row=row,
            uid=msg.uid,
            kind="message",
            code_index=None,
            text=msg.text,
            rect=self.viewport().rect(),
        )
        self._trigger_copy(hit)
        return True

    def copy_code_block(self, row: int, code_index: int) -> bool:
        """Programmatically copy raw code text for a specific fenced code block in row."""
        msg = self.transcript_model.message_at(row)
        if msg is None:
            return False
        blocks = [b for b in parse_markdown(msg.text, self.delegate._tokens) if b.kind == "code"]
        if code_index < 0 or code_index >= len(blocks):
            return False
        hit = CopyHit(
            row=row,
            uid=msg.uid,
            kind="code",
            code_index=code_index,
            text=blocks[code_index].code_text,
            rect=self.viewport().rect(),
        )
        self._trigger_copy(hit)
        return True

    def set_search_highlight(self, query: str, active_row: int = -1) -> None:
        if self.delegate.set_search_highlight(query, active_row):
            self.viewport().update()

    def toggle_tool_summary(self, row: int) -> bool:
        if not self.transcript_model.toggle_tool_activity(row):
            return False
        idx = self.transcript_model.index(row, 0)
        self.delegate.sizeHintChanged.emit(idx)
        self.viewport().update()
        return True

    def toggle_permission_diff(self, row: int) -> bool:
        if not self.transcript_model.toggle_permission_diff(row):
            return False
        idx = self.transcript_model.index(row, 0)
        self.delegate.sizeHintChanged.emit(idx)
        self.viewport().update()
        return True

    def _trigger_action(self, hit: ActionHit) -> None:
        if hit.kind == "copy_message":
            self._trigger_copy(
                CopyHit(hit.row, hit.uid, "message", None, str(hit.payload or ""), hit.rect)
            )
        elif hit.kind == "copy_code":
            self._trigger_copy(
                CopyHit(hit.row, hit.uid, "code", hit.code_index, str(hit.payload or ""), hit.rect)
            )
        elif hit.kind == "edit":
            self.edit_requested.emit(hit.row)
        elif hit.kind == "regenerate":
            self.regenerate_requested.emit(hit.row)
        elif hit.kind in ("branch_prev", "branch_next") and isinstance(hit.payload, int):
            self.branch_switch_requested.emit(hit.payload)
        elif hit.kind == "citation":
            self.citation_clicked.emit(hit.uid, hit.payload)
        elif hit.kind == "image":
            self.image_clicked.emit(hit.uid, hit.payload)
        elif hit.kind == "artifact":
            self.artifact_clicked.emit(hit.uid, hit.payload)
        elif hit.kind == "tool_toggle":
            self.toggle_tool_summary(hit.row)
        elif hit.kind == "permission_diff_toggle":
            self.toggle_permission_diff(hit.row)
        elif hit.kind == "inspect_diff":
            self.diff_inspect_requested.emit(hit.uid, hit.payload)
        elif hit.kind == "permission_approve" and isinstance(hit.payload, str):
            self.permission_decision_requested.emit(hit.payload, True)
        elif hit.kind == "permission_deny" and isinstance(hit.payload, str):
            self.permission_decision_requested.emit(hit.payload, False)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # type: ignore[override]
        pos = event.position().toPoint()
        index = self.indexAt(pos)
        hit = self.delegate.hit_test_action(index, self.visualRect(index), pos) if index.isValid() else None
        copy_hover_key = (
            (hit.uid, hit.code_index)
            if hit is not None and hit.kind in ("copy_message", "copy_code")
            else None
        )
        action_hover_key = hit.key if hit is not None else None
        changed_copy = self.delegate.set_hover_key(copy_hover_key)
        changed_act = self.delegate.set_hover_action_key(action_hover_key)
        if changed_copy or changed_act:
            self.viewport().setCursor(
                Qt.CursorShape.PointingHandCursor if hit is not None else Qt.CursorShape.ArrowCursor
            )
            self.viewport().update()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event: QEvent) -> None:  # type: ignore[override]
        c1 = self.delegate.set_hover_key(None)
        c2 = self.delegate.set_hover_action_key(None)
        if c1 or c2:
            self.viewport().setCursor(Qt.CursorShape.ArrowCursor)
            self.viewport().update()
        super().leaveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # type: ignore[override]
        if event.button() == Qt.MouseButton.LeftButton:
            pos = event.position().toPoint()
            index = self.indexAt(pos)
            if index.isValid():
                hit = self.delegate.hit_test_action(index, self.visualRect(index), pos)
                if hit is not None:
                    self._trigger_action(hit)
                    event.accept()
                    return
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # type: ignore[override]
        if (
            event.key() == Qt.Key.Key_C
            and bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier)
        ):
            idx = self.currentIndex()
            if idx.isValid() and self.copy_message(idx.row()):
                event.accept()
                return
        super().keyPressEvent(event)
