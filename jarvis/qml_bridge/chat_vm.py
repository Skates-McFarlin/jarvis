"""Conversation stream, structured block parser, and history view-model for QML."""

from __future__ import annotations

from collections import OrderedDict
import sqlite3
from typing import Any, Callable

from PySide6.QtCore import Property, QModelIndex, QObject, QPersistentModelIndex, Qt, Signal, Slot
from PySide6.QtGui import QGuiApplication
from PySide6.QtQml import QmlElement, QmlSingleton

from ..agent_steps import chat_tool_state, plain_tool_name, rule_label
from ..app_context import ShellContext
from ..config import JarvisError
from ..context_budget import estimate_tokens
from ..steering import with_steering
from ..ui.history_model import HistoryFilterProxyModel, HistoryListModel
from ..ui.markdown_stream import parse_markdown
from ..ui.tokens import DARK_THEME, HIGH_CONTRAST_THEME, LIGHT_THEME, ThemeTokens
from ..ui.transcript_model import TranscriptListModel, TranscriptMessage
from ..ui.turn_elements import PermissionCard, ToolActivityItem

# Shown under a reply that stopped at the output token limit. ChatStream.qml matches this text.
CUT_OFF_STATUS = "Cut off at the length limit"

QML_IMPORT_NAME = "Jarvis.Bridge"
QML_IMPORT_MAJOR_VERSION = 1


def _theme_tokens_for(theme_mode: str) -> ThemeTokens:
    if theme_mode == "light":
        return LIGHT_THEME
    if theme_mode == "high_contrast":
        return HIGH_CONTRAST_THEME
    return DARK_THEME


def parse_structured_blocks(text: str, *, theme_mode: str = "dark") -> list[dict[str, Any]]:
    """Parse Markdown into QML-friendly structured blocks (prose vs code).

    Uses the existing `jarvis.ui.markdown_stream.parse_markdown` syntax highlighter
    so QML renders syntax-highlighted code blocks with language headers and Copy
    buttons without relying on QML Text.MarkdownText limitations.
    """
    if not text:
        return []
    tokens = _theme_tokens_for(theme_mode)
    parsed = parse_markdown(text, tokens=tokens)
    blocks: list[dict[str, Any]] = []
    code_idx = 0
    for block in parsed:
        if block.kind == "code":
            blocks.append(
                {
                    "kind": "code",
                    "language": block.language or "text",
                    # Without the fence lines, which are neither shown nor copied.
                    "rawText": block.code_text or block.raw_text,
                    "htmlBody": block.html_body,
                    "codeIndex": code_idx,
                    "lineCount": max(1, block.raw_text.count("\n") + 1),
                }
            )
            code_idx += 1
        else:
            blocks.append(
                {
                    "kind": "prose",
                    "subKind": block.kind,
                    "language": "",
                    "rawText": block.raw_text,
                    "htmlBody": block.html_body,
                    "codeIndex": -1,
                    "lineCount": max(1, block.raw_text.count("\n") + 1),
                }
            )
    return blocks


class QmlTranscriptModel(TranscriptListModel):
    """Subclass of TranscriptListModel adding QML roles for structured blocks, citations, and approvals.

    All delegate visual state (hovered, approval diffExpanded, toolActivity expanded)
    lives strictly in this Python model so recycled QML delegates never lose state.
    """

    BlocksRole = int(Qt.ItemDataRole.UserRole) + 20
    CitationsRole = int(Qt.ItemDataRole.UserRole) + 21
    PermissionRole = int(Qt.ItemDataRole.UserRole) + 22
    HasPermissionRole = int(Qt.ItemDataRole.UserRole) + 23
    HoveredRole = int(Qt.ItemDataRole.UserRole) + 24
    RoutingSummaryRole = int(Qt.ItemDataRole.UserRole) + 25
    ToolActivityRole = int(Qt.ItemDataRole.UserRole) + 26
    VersionCountRole = int(Qt.ItemDataRole.UserRole) + 27
    VersionNumberRole = int(Qt.ItemDataRole.UserRole) + 28

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._theme_mode: str = "dark"
        self._hovered_uid: str = ""
        self._block_cache: OrderedDict[tuple[str, int, str], list[dict[str, Any]]] = OrderedDict()
        self._max_block_cache = 128

    def set_theme_mode(self, mode: str) -> None:
        if mode == self._theme_mode:
            return
        self._theme_mode = mode
        self._block_cache.clear()
        if self.rowCount() > 0:
            self.dataChanged.emit(
                self.index(0, 0),
                self.index(self.rowCount() - 1, 0),
                [self.BlocksRole],
            )

    def set_hovered_uid(self, uid: str) -> None:
        if uid == self._hovered_uid:
            return
        old_uid = self._hovered_uid
        self._hovered_uid = uid
        for idx, msg in enumerate(self._messages):
            if msg.uid == old_uid or msg.uid == uid:
                qidx = self.index(idx, 0)
                self.dataChanged.emit(qidx, qidx, [self.HoveredRole])

    def roleNames(self) -> dict[int, bytes]:  # type: ignore[override]
        names = super().roleNames()
        names.update(
            {
                self.BlocksRole: b"blocks",
                self.CitationsRole: b"citations",
                self.PermissionRole: b"permission",
                self.HasPermissionRole: b"hasPermission",
                self.HoveredRole: b"isHovered",
                self.RoutingSummaryRole: b"routingSummary",
                self.ToolActivityRole: b"toolActivity",
                self.VersionCountRole: b"versionCount",
                self.VersionNumberRole: b"versionNumber",
            }
        )
        return names

    def _blocks_for(self, msg: TranscriptMessage) -> list[dict[str, Any]]:
        if msg.role == "user":
            return [{"kind": "prose", "subKind": "paragraph", "rawText": msg.text, "htmlBody": "", "language": ""}]
        key = (msg.uid, msg.version, self._theme_mode)
        cached = self._block_cache.get(key)
        if cached is not None:
            self._block_cache.move_to_end(key)
            return cached
        blocks = parse_structured_blocks(msg.text, theme_mode=self._theme_mode)
        self._block_cache[key] = blocks
        while len(self._block_cache) > self._max_block_cache:
            self._block_cache.popitem(last=False)
        return blocks

    def _serialize_citations(self, msg: TranscriptMessage) -> list[dict[str, Any]]:
        return [
            {
                "label": c.label,
                "target": c.target,
                "location": c.location,
                "isLocal": c.is_local,
                "diff": c.diff,
            }
            for c in msg.citations
        ]

    def _serialize_permission(self, msg: TranscriptMessage) -> dict[str, Any]:
        card = msg.permission
        if card is None:
            return {}
        return {
            "requestId": card.request_id,
            "runId": str(getattr(card, "run_id", "") or ""),
            "tool": card.tool,
            "title": str(getattr(card, "title", "") or card.summary or card.tool),
            "summary": card.summary,
            "details": card.details,
            "status": card.status,
            "decisionReason": card.decision_reason,
            "diffExpanded": card.diff_expanded,
            "hasArtifact": card.has_artifact,
            "preview": card.preview,
            "alwaysLabel": rule_label(card.always_rule) if card.always_rule else "",
            "fileChanges": [
                {
                    "path": fc.path,
                    "operation": str(getattr(fc, "operation", "modify") or "modify"),
                    "summary": fc.summary,
                    "diffText": fc.diff_text,
                    "addedLines": fc.added_lines,
                    "removedLines": fc.removed_lines,
                }
                for fc in card.file_changes
            ],
        }

    def _serialize_tool_activity(self, msg: TranscriptMessage) -> dict[str, Any]:
        ta = msg.tool_activity
        if ta is None or not ta.items:
            return {"count": 0, "expanded": False, "items": []}
        return {
            "count": len(ta.items),
            "expanded": msg.is_streaming if ta.expanded is None else ta.expanded,
            "failed": sum(item.status == "failed" for item in ta.items),
            "items": [
                {
                    "tool": item.tool,
                    "label": item.detail or plain_tool_name(item.tool),
                    "status": item.status,
                }
                for item in ta.items
            ],
        }

    def _routing_summary(self, msg: TranscriptMessage) -> str:
        parts: list[str] = []
        if msg.status:
            parts.append(msg.status)
        if n := sum(not c.diff for c in msg.citations):
            parts.append(f"{n} {'doc' if n == 1 else 'docs'} cited")
        return " · ".join(parts)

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
        if role == self.BlocksRole:
            return self._blocks_for(msg)
        if role == self.CitationsRole:
            return self._serialize_citations(msg)
        if role == self.PermissionRole:
            return self._serialize_permission(msg)
        if role == self.HasPermissionRole:
            return msg.permission is not None
        if role == self.HoveredRole:
            return msg.uid == self._hovered_uid
        if role == self.RoutingSummaryRole:
            return self._routing_summary(msg)
        if role == self.ToolActivityRole:
            return self._serialize_tool_activity(msg)
        if role == self.VersionCountRole:
            return len(msg.sibling_ids)
        if role == self.VersionNumberRole:
            return msg.sibling_ids.index(msg.turn_db_id) + 1 if msg.turn_db_id in msg.sibling_ids else 0
        return super().data(index, role)

    def append_streaming_delta(self, turn_id: str, delta: str) -> int:
        row = super().append_streaming_delta(turn_id, delta)
        if row >= 0:
            idx = self.index(row, 0)
            self.dataChanged.emit(idx, idx, [self.TextRole, self.BlocksRole, self.VersionRole])
        return row

    def finish_streaming(
        self,
        turn_id: str,
        *,
        final_text: str | None = None,
        status: str = "",
    ) -> int:
        row = super().finish_streaming(turn_id, final_text=final_text, status=status)
        if row >= 0:
            idx = self.index(row, 0)
            self.dataChanged.emit(
                idx,
                idx,
                [self.TextRole, self.BlocksRole, self.StatusRole, self.StreamingRole, self.RoutingSummaryRole,
                 self.ToolActivityRole],
            )
        return row

    def _bump_row(self, row: int) -> int:
        res = super()._bump_row(row)
        if res >= 0:
            idx = self.index(res, 0)
            self.dataChanged.emit(
                idx,
                idx,
                [
                    self.BlocksRole,
                    self.CitationsRole,
                    self.PermissionRole,
                    self.HasPermissionRole,
                    self.RoutingSummaryRole,
                    self.ToolActivityRole,
                    self.VersionCountRole,
                    self.VersionNumberRole,
                ],
            )
        return res

    def row_for_uid(self, uid: str) -> int:
        return next((row for row, msg in enumerate(self._messages) if msg.uid == uid), -1)

    def attach_saved_turn(self, turn_id: str, turn: dict[str, Any]) -> None:
        """Give a live turn's question and answer the saved turn they became."""
        for row, msg in enumerate(self._messages):
            if msg.turn_id == turn_id:
                msg.attach_saved_turn(turn)
                self._bump_row(row)


def title_for(prompt: str) -> str:
    return " ".join(prompt.strip().split())[:72] or "New conversation"


@QmlElement
@QmlSingleton
class ChatVM(QObject):
    """View-model managing the active conversation, history proxy, citations, and inline approvals."""

    activeTaskIdChanged = Signal()
    activeTitleChanged = Signal()
    historyQueryChanged = Signal()
    historyCountChanged = Signal()
    sectionsChanged = Signal()
    messageCountChanged = Signal()
    citationOpened = Signal(str, str, str)  # label, target, location
    editMessageRequested = Signal(str, int)  # text for the composer, saved turn it replaces (-1 for none)
    editFailed = Signal(str, int)  # the same pair, when an edited message got no answer
    regenerateRequested = Signal(str, int)  # prompt, saved turn to answer again (-1 for none)
    scrollToBottomRequested = Signal(bool)  # force: jump even if the user scrolled up
    conversationDeleted = Signal(int)  # task_id

    def __init__(
        self,
        context: ShellContext | None = None,
        app_state: Any | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._context = context
        self._app_state = app_state
        self._active_task_id: int | None = None
        self._active_title: str = "New conversation"
        self._history_query: str = ""
        self._background_run_turn_ids: set[str] = set()
        # Turns that replace an earlier one: turn_id -> (prompt, replaced turn, came from Edit)
        self._replacing_turns: dict[str, tuple[str, int, bool]] = {}

        # Reuse existing virtualized models directly!
        self._history_source = HistoryListModel(self)
        self._history_proxy = HistoryFilterProxyModel(self)
        self._history_proxy.setSourceModel(self._history_source)

        self._transcript_model = QmlTranscriptModel(self)

        if self._app_state is not None:
            self._app_state.themeModeChanged.connect(self._on_theme_changed)

        if self._context is not None:
            self._wire_context(self._context)
            self.refreshHistory()

    def _wire_context(self, context: ShellContext) -> None:
        adapter = context.adapter
        adapter.run_started.connect(self._on_run_started)
        adapter.phase_changed.connect(self._on_phase_changed)
        adapter.token_delta.connect(self._on_token_delta)
        adapter.evidence_ready.connect(self._on_evidence_ready)
        adapter.tool_progress.connect(self._on_tool_progress)
        adapter.permission_requested.connect(self._on_permission_requested)
        adapter.permission_resolved.connect(self._on_permission_resolved)
        adapter.run_completed.connect(self._on_run_completed)
        adapter.run_canceled.connect(self._on_run_canceled)
        adapter.run_error.connect(self._on_run_error)
        adapter.voice_turn_completed.connect(self._on_voice_turn_completed)

    @Slot()
    def _on_theme_changed(self) -> None:
        if self._app_state is not None:
            self._transcript_model.set_theme_mode(self._app_state.themeMode)

    # -- Properties --------------------------------------------------------

    @Property(QObject, constant=True)
    def historyModel(self) -> HistoryFilterProxyModel:
        return self._history_proxy

    @Property(QObject, constant=True)
    def transcriptModel(self) -> QmlTranscriptModel:
        return self._transcript_model

    @Property(int, notify=activeTaskIdChanged)
    def activeTaskId(self) -> int:
        return -1 if self._active_task_id is None else int(self._active_task_id)

    @Property(str, notify=activeTitleChanged)
    def activeTitle(self) -> str:
        return self._active_title

    @Property(str, notify=historyQueryChanged)
    def historyQuery(self) -> str:
        return self._history_query

    @Property(int, notify=historyCountChanged)
    def historyCount(self) -> int:
        # A search lists chats only. Without one, the rows include headings and leave out collapsed chats.
        return self._history_proxy.rowCount() if self._history_query else self._history_source.chat_count()

    @Property("QVariantList", notify=sectionsChanged)
    def sections(self) -> list[dict[str, Any]]:
        return [{"sectionId": section.section_id, "name": section.name} for section in self._history_source.sections()]

    @Property(int, notify=messageCountChanged)
    def messageCount(self) -> int:
        return self._transcript_model.rowCount()

    # -- History & Conversation Slots --------------------------------------

    @Slot()
    def refreshHistory(self) -> None:
        if self._context is None or self._context.state is None:
            return
        before = self._history_source.sections()
        self._history_source.load_from_state(self._context.state)
        self.historyCountChanged.emit()
        if self._history_source.sections() != before:
            self.sectionsChanged.emit()

    @Slot(str)
    def setHistoryQuery(self, query: str) -> None:
        cleaned = query.strip()
        if cleaned == self._history_query:
            return
        self._history_query = cleaned
        self._history_source.set_flat(bool(cleaned))
        self._history_proxy.set_query(cleaned)
        self.historyQueryChanged.emit()
        self.historyCountChanged.emit()

    def _change_sections(self, change: Callable[[Any], Any]) -> str:
        """Save a change to the sections and show it. Returns what went wrong, or an empty string."""
        if self._context is None or self._context.state is None:
            return "Chats are not available."
        error = ""
        try:
            change(self._context.state)
        except JarvisError as exc:
            error = str(exc)
        except sqlite3.Error:
            error = "The change could not be saved. Try again."
        else:
            self.refreshHistory()
        return error

    def _change_sections_or_warn(self, change: Callable[[Any], Any]) -> None:
        error = self._change_sections(change)
        if error:
            self._show_banner(error, "warning")

    @Slot(str, int, result=str)
    def createSection(self, name: str, task_id: int) -> str:
        """Add a section, holding the given chat unless task_id is -1. Returns an error for the dialog, or ""."""
        return self._change_sections(
            lambda state: state.create_chat_section(name, task_id if task_id >= 0 else None))

    @Slot(int, str, result=str)
    def renameSection(self, section_id: int, name: str) -> str:
        return self._change_sections(lambda state: state.rename_chat_section(section_id, name))

    @Slot(int)
    def deleteSection(self, section_id: int) -> None:
        self._change_sections_or_warn(lambda state: state.delete_chat_section(section_id))

    @Slot(int, bool)
    def setSectionCollapsed(self, section_id: int, collapsed: bool) -> None:
        self._change_sections_or_warn(lambda state: state.collapse_chat_section(section_id, collapsed))

    @Slot(int, int)
    def shiftSection(self, section_id: int, step: int) -> None:
        self._change_sections_or_warn(lambda state: state.shift_chat_section(section_id, step))

    @Slot(int, int)
    def moveChatToSection(self, task_id: int, section_id: int) -> None:
        """Section 0 takes the chat out of its section."""
        self._change_sections_or_warn(lambda state: state.move_chat(task_id, section_id or None))

    def _flush_memory_on_switch(self, new_task_id: int | None) -> None:
        if self._context is None:
            return
        controller = getattr(getattr(self._context, "adapter", None), "controller", None)
        suggester = getattr(controller, "memory_suggester", None)
        if suggester is not None and hasattr(suggester, "on_conversation_switch"):
            try:
                suggester.on_conversation_switch(new_task_id)
            except Exception:
                pass

    @Slot(int)
    def openConversation(self, task_id: int) -> None:
        if task_id < 0 or self._context is None or self._context.state is None:
            return
        prev_task_id = self._active_task_id
        self._active_task_id = int(task_id)
        if prev_task_id is not None and prev_task_id != int(task_id):
            self._flush_memory_on_switch(int(task_id))
        try:
            task = self._context.state.status(task_id)
            title = str(task.get("goal") or f"Conversation #{task_id}").strip()
        except Exception:
            title = f"Conversation #{task_id}"
        self._active_title = title
        try:
            turns = self._context.state.history(task_id)
        except Exception:
            turns = []
        self._transcript_model.load_from_turns(turns)
        self.activeTaskIdChanged.emit()
        self.activeTitleChanged.emit()
        self.messageCountChanged.emit()
        self.scrollToBottomRequested.emit(True)
        self._recompute_context_budget()

    @Slot()
    def startNewConversation(self) -> None:
        prev_task_id = self._active_task_id
        self._active_task_id = None
        if prev_task_id is not None:
            self._flush_memory_on_switch(None)
        self._active_title = "New conversation"
        self._transcript_model.clear()
        self.activeTaskIdChanged.emit()
        self.activeTitleChanged.emit()
        self.messageCountChanged.emit()
        self._recompute_context_budget()

    @Slot(int, result=bool)
    def deleteConversation(self, task_id: int) -> bool:
        if task_id < 0 or self._context is None or self._context.state is None:
            return False
        # Run handles carry no task, and a finishing turn writes to its conversation.
        voice_turn = getattr(self._context.voice, "active", None)  # stays set after the turn ends
        voice_busy = voice_turn is not None and not voice_turn.finished.is_set()
        if voice_busy or any(run.kind not in ("knowledge_sync", "model_switch") for run in self._context.adapter.active_runs()):
            self._show_banner("Wait for the current reply to finish, or stop it, before deleting a chat.", "warning")
            return False
        try:
            self._context.state.delete_task(int(task_id))
        except JarvisError as exc:
            self._show_banner(str(exc), "warning")
            return False
        except sqlite3.Error:
            self._show_banner("The chat could not be deleted. Try again.", "danger")
            return False
        if self._active_task_id == int(task_id):
            self.startNewConversation()
        self.refreshHistory()
        self.conversationDeleted.emit(int(task_id))
        self._show_banner("Chat deleted", "info")
        return True

    def _show_banner(self, text: str, tone: str) -> None:
        if self._app_state is not None:
            self._app_state.showBanner(text, tone)

    def ensure_active_task(self, prompt: str, role: str = "admin") -> int | None:
        if self._active_task_id is not None:
            return self._active_task_id
        if self._context is None or self._context.state is None:
            return None
        goal = title_for(prompt)
        task_id = int(self._context.state.create(role, goal))
        self._active_task_id = task_id
        self._active_title = goal
        self.activeTaskIdChanged.emit()
        self.activeTitleChanged.emit()
        self.refreshHistory()
        return task_id

    def begin_replacement(self, prompt: str, replaced_id: int, turn_id: str, *, edited: bool) -> int | None:
        """Clear the chat from a saved turn onward, ready for a new version. Returns the turn before it.

        Raises JarvisError when the turn is not in the open chat. The old version stays saved.
        """
        if self._context is None or self._active_task_id is None:
            raise JarvisError("Open the chat that holds this message first.")
        parent = self._context.state.turn_lineage(self._active_task_id, replaced_id)["parent_turn_id"]
        row = next((r for r, m in enumerate(self._transcript_model.messages()) if m.turn_db_id == replaced_id), -1)
        if row < 0:
            raise JarvisError("That message is no longer in this chat.")
        if edited and parent is None:
            self._retitle(self._transcript_model.message_at(row).text, prompt)
        self._transcript_model.truncate(row)
        self._replacing_turns[turn_id] = (prompt, replaced_id, edited)
        self.messageCountChanged.emit()
        return parent

    def _retitle(self, old_prompt: str, new_prompt: str) -> None:
        """A chat is named after its first message, and the model reads that name as the objective."""
        if title_for(old_prompt) != self._active_title or self._active_task_id is None:
            return
        try:
            self._context.state.rename(self._active_task_id, title_for(new_prompt))
        except JarvisError:
            return
        self._active_title = title_for(new_prompt)
        self.activeTitleChanged.emit()
        self.refreshHistory()

    def _restore_replaced(self, turn_id: str) -> bool:
        """Show the old version again when its replacement failed or was stopped."""
        prompt, replaced_id, edited = self._replacing_turns.pop(turn_id, ("", -1, False))
        if replaced_id < 0:
            return False
        if self._transcript_model.row_for_turn(turn_id) >= 0 and self._active_task_id is not None:
            if edited:
                old = self._context.state.turn_lineage(self._active_task_id, replaced_id)
                if old["parent_turn_id"] is None:
                    self._retitle(prompt, old["user_text"])
            self.openConversation(self._active_task_id)
            if edited:
                self.editFailed.emit(prompt, replaced_id)
        return True

    def _link_saved_turn(self, turn_id: str) -> None:
        """Attach the saved turn and its versions to the messages that were just streamed."""
        messages = [m for m in self._transcript_model.messages() if m.turn_id == turn_id]
        prompt = next((m.text for m in messages if m.role == "user"), None)
        if prompt is None or self._context is None or self._active_task_id is None:
            return
        try:
            latest = self._context.state.history(self._active_task_id, limit=1)
        except JarvisError:
            return
        shown = {m.turn_db_id for m in self._transcript_model.messages()}
        if latest and latest[-1]["user_text"] == prompt and latest[-1]["id"] not in shown:
            self._transcript_model.attach_saved_turn(turn_id, latest[-1])

    def show_elsewhere(self, turn_id: str) -> None:
        """Leave a turn out of the open chat while the quick overlay shows it."""
        self._background_run_turn_ids.add(turn_id)

    def refresh_after(self, task_id: int) -> None:
        """Pick up a turn that was saved without being shown here."""
        if self._active_task_id == task_id and not any(m.is_streaming for m in self._transcript_model.messages()):
            self.openConversation(task_id)
        self.refreshHistory()

    def append_user_message(self, text: str, turn_id: str | None = None) -> None:
        msg = TranscriptMessage.create("user", text, turn_id=turn_id)
        self._transcript_model.append_message(msg)
        self.messageCountChanged.emit()
        self.scrollToBottomRequested.emit(True)
        self._recompute_context_budget()

    def add_to_user_message(self, turn_id: str, texts: Any) -> None:
        """Show what the user added to a request while it ran, the way the turn is saved."""
        for row, msg in enumerate(self._transcript_model.messages()):
            if msg.turn_id == turn_id and msg.role == "user":
                self._transcript_model.set_text(row, with_steering(msg.text, texts))
                return

    def _recompute_context_budget(self) -> None:
        if self._app_state is None:
            return
        history_tok = sum(estimate_tokens(m.text) for m in self._transcript_model.messages())
        system_tok = 320
        objective_tok = estimate_tokens(self._active_title) if self._active_task_id is not None else 0
        knowledge_tok = 0
        for m in self._transcript_model.messages():
            knowledge_tok += sum(not c.diff for c in m.citations) * 140
        max_tok = self._app_state.contextMaxTokens or 4096
        self._app_state.updateContextBudget(system_tok, objective_tok, knowledge_tok, history_tok, max_tok)

    # -- Delegate interaction slots (stateless QML delegates call these) ---

    @Slot(str)
    def setHoveredUid(self, uid: str) -> None:
        self._transcript_model.set_hovered_uid(uid)

    @Slot(str)
    def copyText(self, text: str) -> None:
        clipboard = QGuiApplication.clipboard()
        if clipboard is not None and text:
            clipboard.setText(text)
            if self._app_state is not None:
                self._app_state.showBanner("Copied to clipboard", "info")

    @Slot(str)
    def editMessage(self, uid: str) -> None:
        msg = self._transcript_model.message_at(self._transcript_model.row_for_uid(uid))
        if msg is not None and msg.text:
            self.editMessageRequested.emit(msg.text, -1 if msg.turn_db_id is None else msg.turn_db_id)

    @Slot(str)
    def regenerateMessage(self, uid: str) -> None:
        """Answer the same question again, as a new version of the turn."""
        row = self._transcript_model.row_for_uid(uid)
        prompt = next((m for m in reversed(self._transcript_model.messages()[:row + 1])
                       if m.role == "user" and m.text.strip()), None)
        if prompt is not None:
            self.regenerateRequested.emit(prompt.text, -1 if prompt.turn_db_id is None else prompt.turn_db_id)

    @Slot(str, int)
    def switchVersion(self, uid: str, step: int) -> None:
        """Show the previous or next version of a turn, with the messages that followed it."""
        msg = self._transcript_model.message_at(self._transcript_model.row_for_uid(uid))
        if msg is None or msg.turn_db_id not in msg.sibling_ids or self._context is None:
            return
        target = msg.sibling_ids.index(msg.turn_db_id) + step
        if not 0 <= target < len(msg.sibling_ids):
            return
        if any(m.is_streaming for m in self._transcript_model.messages()):
            self._show_banner("Wait for the current reply to finish, or stop it, before changing versions.", "warning")
            return
        try:
            turns = self._context.state.select_branch(self._active_task_id, msg.sibling_ids[target])
            old = self._context.state.turn_lineage(self._active_task_id, msg.turn_db_id)
            new = next((t for t in turns if t["id"] == msg.sibling_ids[target]), None)
            if new is not None and old["parent_turn_id"] is None:
                self._retitle(old["user_text"], new["user_text"])
        except JarvisError as exc:
            self._show_banner(str(exc), "warning")
            return
        self.openConversation(self._active_task_id)

    @Slot(str, str, str)
    def openCitation(self, label: str, target: str, location: str) -> None:
        self.citationOpened.emit(label, target, location)
        if self._app_state is not None:
            self._app_state.openWorkspaceTab("knowledge")

    @Slot(int)
    def togglePermissionDiff(self, row: int) -> None:
        self._transcript_model.toggle_permission_diff(row)

    @Slot(str)
    def approvePermission(self, request_id: str) -> None:
        if self._context is None or not request_id:
            return
        self._context.adapter.approve_permission(request_id)

    @Slot(str)
    def approvePermissionAlways(self, request_id: str) -> None:
        """Approve, and let the coding agent do the same kind of action for the rest of its session."""
        row = self._transcript_model.row_for_permission(request_id)
        card = self._transcript_model.messages()[row].permission if row >= 0 else None
        if self._context is not None and card is not None and card.always_rule:
            self._context.adapter.approve_permission(request_id, "", {"always": True})

    @Slot(int)
    def toggleToolActivity(self, row: int) -> None:
        self._transcript_model.toggle_tool_activity(row)

    @Slot(str)
    def denyPermission(self, request_id: str) -> None:
        if self._context is None or not request_id:
            return
        self._context.adapter.deny_permission(request_id)

    # -- QtRuntimeAdapter event handlers -----------------------------------

    @Slot(object)
    def _on_run_started(self, event: Any) -> None:
        turn_id = str(getattr(event, "turn_id", "") or "")
        kind = str(getattr(event, "kind", "") or "")
        if kind in ("knowledge_sync", "workspace", "mail_triage"):  # shown in the workspace drawer
            if turn_id:
                self._background_run_turn_ids.add(turn_id)
        if turn_id in self._background_run_turn_ids:
            return
        if not turn_id:
            return
        self._transcript_model.start_streaming_assistant(turn_id, initial_status="Thinking")
        self.messageCountChanged.emit()
        self.scrollToBottomRequested.emit(False)

    @Slot(object)
    def _on_phase_changed(self, event: Any) -> None:
        turn_id = str(getattr(event, "turn_id", "") or "")
        if turn_id in self._background_run_turn_ids:
            return
        label = str(getattr(event, "label", "") or getattr(event, "phase", "") or "")
        if turn_id and label:
            self._transcript_model.update_streaming_status(turn_id, label)

    @Slot(object)
    def _on_token_delta(self, event: Any) -> None:
        turn_id = str(getattr(event, "turn_id", "") or "")
        if turn_id in self._background_run_turn_ids:
            return
        text = str(getattr(event, "text", "") or "")
        if not turn_id or not text:
            return
        if self._transcript_model.streaming_row_for(turn_id) < 0:
            self._transcript_model.start_streaming_assistant(turn_id, initial_status="Streaming")
            self.messageCountChanged.emit()
        self._transcript_model.append_streaming_delta(turn_id, text)
        self.scrollToBottomRequested.emit(False)

    @Slot(object)
    def _on_evidence_ready(self, event: Any) -> None:
        turn_id = str(getattr(event, "turn_id", "") or "")
        if turn_id in self._background_run_turn_ids:
            return
        row = self._transcript_model.row_for_turn(turn_id) if turn_id else self._transcript_model.rowCount() - 1
        links = getattr(event, "links", None) or getattr(event, "sources", None) or ()
        if row >= 0 and links:
            self._transcript_model.attach_citations(row, links)
            self._recompute_context_budget()

    @Slot(object)
    def _on_tool_progress(self, event: Any) -> None:
        turn_id = str(getattr(event, "turn_id", "") or "")
        if turn_id in self._background_run_turn_ids:
            return
        row = self._transcript_model.row_for_turn(turn_id) if turn_id else self._transcript_model.rowCount() - 1
        item = self.timeline_item(event)
        if row >= 0 and item is not None:
            self._transcript_model.record_tool_activity(row, item)

    @staticmethod
    def timeline_item(event: Any) -> ToolActivityItem | None:
        """One row of the step list, or None for bookkeeping such as the choice of a tool."""
        tool, stage, status = event.tool, event.stage, event.status
        if not tool or stage in ("route", "answer", "history") or (stage, status) == ("proposal", "repaired"):
            return None
        target = str(event.target or "")
        if stage in ("step", "skill_run"):  # These events name their own label and state.
            label, state = event.detail, status
            if stage == "skill_run" and state != "running":
                state = chat_tool_state(state)
        else:
            label = plain_tool_name(tool)
            if stage == "progress":
                label = f"{label}: {event.detail}" if event.detail else label
            elif stage == "outcome" and target:
                label = f"{label} · {target}"
            working = stage in ("progress", "execute", "confirm") or status in ("received", "parsed")
            state = "running" if working else chat_tool_state(status)
            if state == "failed":
                label = f"{label} · {status.replace('_', ' ')}"
        return ToolActivityItem(tool=tool, stage=stage, status=state, target=target, detail=label,
                                call_id=str(event.tool_call_id or ""))

    @Slot(object)
    def _on_permission_requested(self, event: Any) -> None:
        turn_id = str(getattr(event, "turn_id", "") or "")
        if turn_id in self._background_run_turn_ids:
            return
        row = self._transcript_model.row_for_turn(turn_id) if turn_id else self._transcript_model.rowCount() - 1
        if row < 0:
            row = self._transcript_model.start_streaming_assistant(
                turn_id or f"perm-{getattr(event, 'request_id', '')}",
                initial_status="Awaiting Approval",
            )
            self.messageCountChanged.emit()
        card = PermissionCard.from_event(event)
        self._transcript_model.attach_permission_card(row, card)
        self.scrollToBottomRequested.emit(False)

    @Slot(object)
    def _on_permission_resolved(self, event: Any) -> None:
        req_id = str(getattr(event, "request_id", "") or "")
        decision = str(getattr(event, "decision", "denied") or "denied")
        reason = str(getattr(event, "reason", "") or "")
        if req_id:
            status = "approved" if decision == "approved" else ("canceled" if decision == "canceled" else "denied")
            self._transcript_model.resolve_permission_card(req_id, status, reason=reason)  # type: ignore[arg-type]
        if event.run_id.startswith("voice:"):
            # Voice runs send no completion event, so the row that held the card ends here.
            self._transcript_model.finish_streaming(event.turn_id)

    @Slot(object)
    def _on_run_completed(self, event: Any) -> None:
        turn_id = str(getattr(event, "turn_id", "") or "")
        if turn_id in self._background_run_turn_ids:
            self._background_run_turn_ids.discard(turn_id)
            return
        final_text = getattr(event, "text", None) or getattr(event, "final_text", None)
        result = getattr(event, "result", None)
        status = CUT_OFF_STATUS if getattr(result, "cut_off", False) is True else ""
        if turn_id:
            self._transcript_model.finish_streaming(turn_id, final_text=final_text, status=status)
            self._replacing_turns.pop(turn_id, None)
            self._link_saved_turn(turn_id)
        usage = getattr(result, "usage", None) if result is not None else None
        has_usage = isinstance(usage, dict) and bool(
            usage.get("total_tokens")
            or usage.get("prompt_tokens")
            or usage.get("prompt_eval_count")
        )
        if not has_usage:
            self._recompute_context_budget()
        self.refreshHistory()

    @Slot(object)
    def _on_voice_turn_completed(self, event: Any) -> None:
        """Show a finished spoken turn. Voice runs send no token events to the transcript."""
        if event.task_id is not None and self._active_task_id in (None, event.task_id):
            if any(m.is_streaming for m in self._transcript_model.messages()):
                # Reloading would drop the typed reply that is still arriving.
                self._transcript_model.append_message(TranscriptMessage.create("user", event.transcript))
                self._transcript_model.append_message(TranscriptMessage.create("assistant", event.text))
                self.messageCountChanged.emit()
            else:
                self.openConversation(event.task_id)
        self.refreshHistory()

    @Slot(object)
    def _on_run_canceled(self, event: Any) -> None:
        turn_id = str(getattr(event, "turn_id", "") or "")
        if turn_id in self._background_run_turn_ids:
            self._background_run_turn_ids.discard(turn_id)
            return
        if turn_id and not self._restore_replaced(turn_id):
            self._transcript_model.finish_streaming(turn_id, status="Canceled")

    @Slot(object)
    def _on_run_error(self, event: Any) -> None:
        turn_id = str(getattr(event, "turn_id", "") or "")
        if turn_id in self._background_run_turn_ids:
            self._background_run_turn_ids.discard(turn_id)
            return
        msg = str(getattr(event, "user_message", "") or getattr(event, "detail", "") or "Error")
        if turn_id and not self._restore_replaced(turn_id):
            self._transcript_model.finish_streaming(turn_id, final_text=f"Error: {msg}", status="Error")
