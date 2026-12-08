"""Central conversation workspace wiring virtualized transcript, rich elements, and runtime events.

Connects TranscriptListView + ConversationSearchBar + PromptEditBar + ExecutionStatusBar +
JarvisEmptyState to the Phase 2 QtRuntimeAdapter so saved conversation history, rich turn
elements, inline permission approvals, branching, and in-conversation search all work
without mutating persisted history from the UI.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any, Sequence

from PySide6.QtCore import QEvent, Qt, QTimer, Signal, Slot
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFrame,
    QHBoxLayout,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ..qt_adapter import QtRuntimeAdapter
from ..runtime_events import (
    EvidenceReadyEvent,
    PermissionRequestedEvent,
    PermissionResolvedEvent,
    PhaseChangedEvent,
    RunCanceledEvent,
    RunCompletedEvent,
    RunErrorEvent,
    RunStartedEvent,
    TokenDeltaEvent,
    ToolProgressEvent,
)
from ..screen_review import ScreenResult
from ..tool_flow import Receipt
from ..workspace import Outcome
from .execution_status import ExecutionStatusBar, format_runtime_status
from .primitives import (
    IconButton,
    JarvisButton,
    JarvisEmptyState,
    JarvisLabel,
    JarvisSearchInput,
    JarvisTextEdit,
)
from .theme import ThemeManager, repolish
from .transcript_model import TranscriptListModel, TranscriptListView, TranscriptMessage
from .turn_elements import (
    ArtifactCard,
    ImageAttachment,
    PermissionCard,
    ToolActivityItem,
    TranscriptSearchState,
    parse_file_changes_from_payload,
)


class ConversationSearchBar(QFrame):
    """Collapsible in-conversation search bar with next/previous jump and match count."""

    query_changed = Signal(str)
    next_requested = Signal()
    prev_requested = Signal()
    closed = Signal()

    def __init__(
        self,
        *,
        theme_manager: ThemeManager | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setProperty("shellSurface", "header")
        self.setAccessibleName("In-conversation search bar")

        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 6, 10, 6)
        layout.setSpacing(6)

        self.search_input = JarvisSearchInput(
            placeholder="Find in conversation...",
            accessible_name="Find in conversation",
            accessible_description="Search messages in the active conversation (Enter for next, Shift+Enter for previous)",
            theme_manager=theme_manager,
            parent=self,
        )
        self.search_input.textChanged.connect(self.query_changed.emit)
        self.search_input.line_edit.installEventFilter(self)
        layout.addWidget(self.search_input, 1)

        self.match_label = JarvisLabel(
            "",
            role="caption",
            accessible_name="Search match count",
            parent=self,
        )
        layout.addWidget(self.match_label)

        self.prev_button = IconButton(
            "chevron_up",
            accessible_name="Previous match",
            accessible_description="Jump to previous search match (Shift+Enter)",
            tooltip="Previous match (Shift+Enter)",
            theme_manager=theme_manager,
            parent=self,
        )
        self.prev_button.clicked.connect(self.prev_requested.emit)
        layout.addWidget(self.prev_button)

        self.next_button = IconButton(
            "chevron_down",
            accessible_name="Next match",
            accessible_description="Jump to next search match (Enter)",
            tooltip="Next match (Enter)",
            theme_manager=theme_manager,
            parent=self,
        )
        self.next_button.clicked.connect(self.next_requested.emit)
        layout.addWidget(self.next_button)

        self.close_button = IconButton(
            "close",
            accessible_name="Close search",
            accessible_description="Close in-conversation search (Escape)",
            tooltip="Close search (Escape)",
            theme_manager=theme_manager,
            parent=self,
        )
        self.close_button.clicked.connect(self.closed.emit)
        layout.addWidget(self.close_button)

        self.setVisible(False)
        repolish(self)

    def set_match_status(self, active_index: int, total: int, query: str) -> None:
        if not query.strip():
            self.match_label.setText("")
        elif total <= 0:
            self.match_label.setText("No matches")
        else:
            self.match_label.setText(f"{active_index + 1} of {total}")
        has_matches = total > 0
        self.prev_button.setEnabled(has_matches)
        self.next_button.setEnabled(has_matches)

    def focus_input(self) -> None:
        self.search_input.line_edit.setFocus(Qt.FocusReason.ShortcutFocusReason)
        self.search_input.line_edit.selectAll()

    def eventFilter(self, watched, event) -> bool:  # type: ignore[override]
        if watched is self.search_input.line_edit and event.type() == QEvent.Type.KeyPress:
            if isinstance(event, QKeyEvent):
                if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                    if bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier):
                        self.prev_requested.emit()
                    else:
                        self.next_requested.emit()
                    return True
                if event.key() == Qt.Key.Key_Escape:
                    self.closed.emit()
                    return True
        return super().eventFilter(watched, event)


class PromptEditBar(QFrame):
    """Inline prompt edit-and-resubmit editor outside the virtualized list (zero setIndexWidget)."""

    submitted = Signal(object, object, str)  # (turn_db_id, parent_turn_id, edited_text)
    canceled = Signal()

    def __init__(
        self,
        *,
        theme_manager: ThemeManager | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._turn_db_id: int | None = None
        self._parent_turn_id: int | None = None
        self.setProperty("shellSurface", "composer")
        self.setAccessibleName("Edit prompt editor")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(6)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        self.title_label = JarvisLabel(
            "Edit prompt (creates a new conversation branch)",
            role="caption",
            parent=self,
        )
        header.addWidget(self.title_label, 1)
        layout.addLayout(header)

        self.editor = JarvisTextEdit(
            role="prose",
            placeholder="Edit your prompt...",
            accessible_name="Edit prompt input",
            accessible_description="Modify the prompt and click Save & Resubmit (Ctrl+Enter)",
            theme_manager=theme_manager,
            parent=self,
        )
        self.editor.setFixedHeight(64)
        self.editor.installEventFilter(self)
        layout.addWidget(self.editor)

        btn_row = QHBoxLayout()
        btn_row.setContentsMargins(0, 0, 0, 0)
        btn_row.setSpacing(6)
        btn_row.addStretch(1)

        self.cancel_button = JarvisButton(
            "Cancel",
            variant="secondary",
            size="sm",
            theme_manager=theme_manager,
            accessible_name="Cancel editing prompt",
            parent=self,
        )
        self.cancel_button.clicked.connect(self.cancel)
        btn_row.addWidget(self.cancel_button)

        self.submit_button = JarvisButton(
            "Save & Resubmit",
            variant="primary",
            size="sm",
            icon_name="send",
            theme_manager=theme_manager,
            accessible_name="Save and resubmit edited prompt",
            parent=self,
        )
        self.submit_button.clicked.connect(self.submit)
        btn_row.addWidget(self.submit_button)
        layout.addLayout(btn_row)

        self.setVisible(False)
        repolish(self)

    def open_for(self, text: str, *, turn_db_id: int | None, parent_turn_id: int | None) -> None:
        self._turn_db_id = turn_db_id
        self._parent_turn_id = parent_turn_id
        self.editor.setPlainText(text)
        self.setVisible(True)
        self.editor.setFocus(Qt.FocusReason.ShortcutFocusReason)
        self.editor.selectAll()

    def submit(self) -> None:
        edited = self.editor.toPlainText().strip()
        if not edited:
            return
        turn_db_id = self._turn_db_id
        parent_turn_id = self._parent_turn_id
        self.setVisible(False)
        self.submitted.emit(turn_db_id, parent_turn_id, edited)

    def cancel(self) -> None:
        self.setVisible(False)
        self.canceled.emit()

    def eventFilter(self, watched, event) -> bool:  # type: ignore[override]
        if watched is self.editor and event.type() == QEvent.Type.KeyPress:
            if isinstance(event, QKeyEvent):
                if (
                    event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
                    and bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier)
                ):
                    self.submit()
                    return True
                if event.key() == Qt.Key.Key_Escape:
                    self.cancel()
                    return True
        return super().eventFilter(watched, event)


class ConversationWorkspace(QWidget):
    """Central conversation viewport combining search, virtualized transcript, rich controls, and status."""

    message_copied = Signal(str, str)  # (uid, raw_markdown_text)
    code_copied = Signal(str, int, str)  # (uid, code_block_index, raw_code_text)
    turn_state_changed = Signal(bool)  # True when a turn is active, False when idle
    citation_opened = Signal(str, object)  # (uid, CitationItem)
    image_opened = Signal(str, object)  # (uid, ImageAttachment)
    artifact_opened = Signal(str, object)  # (uid, ArtifactCard)
    diff_inspect_requested = Signal(str, object)  # (uid, list[ProposedFileChange] | str)
    edit_resubmit_requested = Signal(object, object, str)  # (turn_db_id, parent_turn_id, new_prompt)
    regenerate_requested = Signal(object, object, str)  # (turn_db_id, parent_turn_id, original_prompt)
    branch_switch_requested = Signal(int)  # (target_turn_db_id)

    def __init__(
        self,
        adapter: QtRuntimeAdapter | None = None,
        *,
        theme_manager: ThemeManager | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._adapter: QtRuntimeAdapter | None = None
        self._theme_manager = theme_manager
        self._active_turn_id: str | None = None
        self._search_state = TranscriptSearchState()

        self.setAccessibleName("Conversation workspace content")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        # Collapsible in-conversation search bar
        self.search_bar = ConversationSearchBar(theme_manager=theme_manager, parent=self)
        self.search_bar.query_changed.connect(self._on_search_query_changed)
        self.search_bar.next_requested.connect(self.next_search_match)
        self.search_bar.prev_requested.connect(self.prev_search_match)
        self.search_bar.closed.connect(self.close_search)
        layout.addWidget(self.search_bar, 0)

        self.stack = QStackedWidget(self)
        self.empty_state = JarvisEmptyState(
            "Ready when you are",
            "Select a conversation from history or enter a command below to start working with Jarvis.",
            icon_name="sparkle",
            theme_manager=theme_manager,
            accessible_name="Empty conversation view",
            parent=self.stack,
        )
        self.transcript_view = TranscriptListView(
            theme_manager=theme_manager,
            parent=self.stack,
        )
        self.transcript_view.message_copied.connect(self._on_message_copied)
        self.transcript_view.code_copied.connect(self._on_code_copied)
        self.transcript_view.citation_clicked.connect(self.citation_opened.emit)
        self.transcript_view.image_clicked.connect(self.image_opened.emit)
        self.transcript_view.artifact_clicked.connect(self.artifact_opened.emit)
        self.transcript_view.diff_inspect_requested.connect(self.diff_inspect_requested.emit)
        self.transcript_view.permission_decision_requested.connect(self._on_permission_decision)
        self.transcript_view.edit_requested.connect(self.begin_edit_prompt)
        self.transcript_view.regenerate_requested.connect(self.request_regenerate)
        self.transcript_view.branch_switch_requested.connect(self.branch_switch_requested.emit)

        self.stack.addWidget(self.empty_state)
        self.stack.addWidget(self.transcript_view)
        self.stack.setCurrentWidget(self.empty_state)
        layout.addWidget(self.stack, 1)

        # Collapsible prompt edit-and-resubmit bar
        self.prompt_edit_bar = PromptEditBar(theme_manager=theme_manager, parent=self)
        self.prompt_edit_bar.submitted.connect(self.edit_resubmit_requested.emit)
        layout.addWidget(self.prompt_edit_bar, 0)

        self.execution_status_bar = ExecutionStatusBar(self)
        layout.addWidget(self.execution_status_bar, 0)

        self._copy_toast_timer = QTimer(self)
        self._copy_toast_timer.setSingleShot(True)
        self._copy_toast_timer.setInterval(1500)
        self._copy_toast_timer.timeout.connect(self._clear_copy_notice)
        self._showing_copy_notice: bool = False

        if adapter is not None:
            self.attach_adapter(adapter)

    @property
    def model(self) -> TranscriptListModel:
        return self.transcript_view.transcript_model

    @property
    def active_turn_id(self) -> str | None:
        return self._active_turn_id

    @property
    def search_state(self) -> TranscriptSearchState:
        return self._search_state

    def attach_adapter(self, adapter: QtRuntimeAdapter) -> None:
        if self._adapter is adapter:
            return
        self._adapter = adapter
        adapter.run_started.connect(self._on_run_started)
        adapter.phase_changed.connect(self._on_phase_changed)
        adapter.tool_progress.connect(self._on_tool_progress)
        adapter.evidence_ready.connect(self._on_evidence_ready)
        adapter.permission_requested.connect(self._on_permission_requested)
        adapter.permission_resolved.connect(self._on_permission_resolved)
        adapter.token_delta.connect(self._on_token_delta)
        adapter.run_completed.connect(self._on_run_completed)
        adapter.run_canceled.connect(self._on_run_canceled)
        adapter.run_error.connect(self._on_run_error)

    # ------------------------------------------------------------------
    # In-conversation search with next/previous jump & match highlighting
    # ------------------------------------------------------------------
    def open_search(self, initial_query: str = "") -> None:
        self.search_bar.setVisible(True)
        if initial_query:
            self.search_bar.search_input.setText(initial_query)
        self.search_bar.focus_input()

    def close_search(self) -> None:
        self._search_state.clear()
        self.search_bar.search_input.clear()
        self.search_bar.set_match_status(-1, 0, "")
        self.search_bar.setVisible(False)
        self.transcript_view.set_search_highlight("", -1)

    @Slot(str)
    def _on_search_query_changed(self, query: str) -> None:
        self.search_conversation(query)

    def search_conversation(self, query: str) -> int:
        count = self._search_state.update(query, self.model.messages())
        self.search_bar.set_match_status(self._search_state.active_index, count, query)
        active = self._search_state.active_match()
        if active is not None:
            self._jump_to_match(active.row)
        else:
            self.transcript_view.set_search_highlight(query, -1)
        return count

    @Slot()
    def next_search_match(self) -> int:
        match = self._search_state.next_match()
        self.search_bar.set_match_status(
            self._search_state.active_index,
            self._search_state.match_count,
            self._search_state.query,
        )
        if match is not None:
            self._jump_to_match(match.row)
            return match.row
        return -1

    @Slot()
    def prev_search_match(self) -> int:
        match = self._search_state.prev_match()
        self.search_bar.set_match_status(
            self._search_state.active_index,
            self._search_state.match_count,
            self._search_state.query,
        )
        if match is not None:
            self._jump_to_match(match.row)
            return match.row
        return -1

    def _jump_to_match(self, row: int) -> None:
        self.transcript_view.set_search_highlight(self._search_state.query, row)
        idx = self.model.index(row, 0)
        if idx.isValid():
            self.transcript_view.setCurrentIndex(idx)
            self.transcript_view.scrollTo(idx, QAbstractItemView.ScrollHint.PositionAtCenter)

    # ------------------------------------------------------------------
    # Prompt edit-and-resubmit & answer regeneration
    # ------------------------------------------------------------------
    @Slot(int)
    def begin_edit_prompt(self, row: int) -> bool:
        if self._active_turn_id is not None:
            return False
        msg = self.model.message_at(row)
        if msg is None or msg.role != "user":
            return False
        turn_db_id = msg.branch.turn_db_id if msg.branch is not None else None
        parent_turn_id = msg.branch.parent_turn_id if msg.branch is not None else None
        self.prompt_edit_bar.open_for(
            msg.text,
            turn_db_id=turn_db_id,
            parent_turn_id=parent_turn_id,
        )
        return True

    @Slot(int)
    def request_regenerate(self, row: int) -> bool:
        if self._active_turn_id is not None:
            return False
        msg = self.model.message_at(row)
        if msg is None or msg.role != "assistant":
            return False
        turn_db_id = msg.branch.turn_db_id if msg.branch is not None else None
        parent_turn_id = msg.branch.parent_turn_id if msg.branch is not None else None
        prompt_text = ""
        for prev_idx in range(row - 1, -1, -1):
            prev_msg = self.model.message_at(prev_idx)
            if prev_msg is not None and prev_msg.role == "user":
                prompt_text = prev_msg.text
                if turn_db_id is None and prev_msg.branch is not None:
                    turn_db_id = prev_msg.branch.turn_db_id
                    parent_turn_id = prev_msg.branch.parent_turn_id
                break
        if not prompt_text and turn_db_id is None:
            return False
        self.regenerate_requested.emit(turn_db_id, parent_turn_id, prompt_text)
        return True

    # ------------------------------------------------------------------
    # History & conversation lifecycle
    # ------------------------------------------------------------------
    def clear(self) -> None:
        self._active_turn_id = None
        self.prompt_edit_bar.setVisible(False)
        self.close_search()
        self.transcript_view.delegate.clear_caches()
        self.model.clear()
        self.execution_status_bar.clear_status()
        self.stack.setCurrentWidget(self.empty_state)

    def load_turns(self, turns: Sequence[dict[str, Any]]) -> int:
        self._active_turn_id = None
        self.prompt_edit_bar.setVisible(False)
        self.transcript_view.delegate.clear_caches()
        count = self.model.load_from_turns(turns)
        self.execution_status_bar.clear_status()
        if count > 0:
            self.stack.setCurrentWidget(self.transcript_view)
            self.transcript_view.scroll_to_bottom(force=True)
        else:
            self.stack.setCurrentWidget(self.empty_state)
        if self._search_state.query:
            self.search_conversation(self._search_state.query)
        return count

    def set_messages(self, messages: Sequence[TranscriptMessage]) -> int:
        self._active_turn_id = None
        self.prompt_edit_bar.setVisible(False)
        self.transcript_view.delegate.clear_caches()
        self.model.set_messages(messages)
        count = self.model.rowCount()
        self.execution_status_bar.clear_status()
        if count > 0:
            self.stack.setCurrentWidget(self.transcript_view)
        else:
            self.stack.setCurrentWidget(self.empty_state)
        if self._search_state.query:
            self.search_conversation(self._search_state.query)
        return count

    def begin_user_turn(self, prompt: str, turn_id: str) -> None:
        """Append the user prompt and open a streaming assistant placeholder for turn_id."""
        self._active_turn_id = turn_id
        self._showing_copy_notice = False
        self.prompt_edit_bar.setVisible(False)
        self.model.append_message(TranscriptMessage.create("user", prompt))
        self.transcript_view.start_streaming_message(turn_id, initial_status="Preparing")
        self.stack.setCurrentWidget(self.transcript_view)
        self.execution_status_bar.set_status("Preparing", "accent")
        self.turn_state_changed.emit(True)

    # ------------------------------------------------------------------
    # Phase 2 QtRuntimeAdapter event handlers
    # ------------------------------------------------------------------
    def _matches_active(self, turn_id: str) -> bool:
        return self._active_turn_id is not None and turn_id == self._active_turn_id

    def _ensure_turn_row(self, turn_id: str, *, initial_status: str = "Preparing") -> int:
        row = self.model.row_for_turn(turn_id)
        if row >= 0:
            return row
        self._active_turn_id = turn_id
        row = self.transcript_view.start_streaming_message(turn_id, initial_status=initial_status)
        self.stack.setCurrentWidget(self.transcript_view)
        return row

    def _notify_row_resized(self, row: int) -> None:
        if row < 0 or row >= self.model.rowCount():
            return
        idx = self.model.index(row, 0)
        self.transcript_view.delegate.sizeHintChanged.emit(idx)
        self.transcript_view.viewport().update()
        if self.transcript_view.stick_to_bottom:
            self.transcript_view.scroll_to_bottom()

    @Slot(object)
    def _on_run_started(self, event: RunStartedEvent) -> None:
        if self._active_turn_id is None and event.kind in ("turn", "workspace", "app_interaction", "screen_review", "tool"):
            self._active_turn_id = event.turn_id
            if event.prompt and event.kind in ("turn", "screen_review"):
                self.model.append_message(TranscriptMessage.create("user", event.prompt))
            self.transcript_view.start_streaming_message(event.turn_id, initial_status="Preparing")
            self.stack.setCurrentWidget(self.transcript_view)
        if not self._matches_active(event.turn_id):
            return
        self._showing_copy_notice = False
        status = self.execution_status_bar.apply_event(event)
        self.transcript_view.update_streaming_status(event.turn_id, status)
        self.turn_state_changed.emit(True)

    @Slot(object)
    def _on_phase_changed(self, event: PhaseChangedEvent) -> None:
        if not self._matches_active(event.turn_id):
            return
        self._showing_copy_notice = False
        status = self.execution_status_bar.apply_event(event)
        self.transcript_view.update_streaming_status(event.turn_id, status)

    @Slot(object)
    def _on_tool_progress(self, event: ToolProgressEvent) -> None:
        if not self._matches_active(event.turn_id):
            return
        self._showing_copy_notice = False
        status = self.execution_status_bar.apply_event(event)
        self.transcript_view.update_streaming_status(event.turn_id, status)
        row = self.model.row_for_turn(event.turn_id)
        if row >= 0:
            self.model.record_tool_activity(row, ToolActivityItem.from_progress_event(event))
            self._notify_row_resized(row)

    @Slot(object)
    def _on_evidence_ready(self, event: EvidenceReadyEvent) -> None:
        if not self._matches_active(event.turn_id):
            return
        self._showing_copy_notice = False
        status = self.execution_status_bar.apply_event(event)
        self.transcript_view.update_streaming_status(event.turn_id, status)
        row = self.model.row_for_turn(event.turn_id)
        if row >= 0 and event.links:
            self.model.attach_citations(row, event.links)
            self._notify_row_resized(row)

    @Slot(object)
    def _on_permission_requested(self, event: PermissionRequestedEvent) -> None:
        row = self._ensure_turn_row(event.turn_id, initial_status="Awaiting approval")
        card = PermissionCard.from_event(event)
        self.model.attach_permission_card(row, card)
        self.transcript_view.update_streaming_status(event.turn_id, "Awaiting approval")
        self.execution_status_bar.set_status("Awaiting approval", "warning")
        self._notify_row_resized(row)

    @Slot(object)
    def _on_permission_resolved(self, event: PermissionResolvedEvent) -> None:
        row = self.model.resolve_permission_card(event.request_id, event.decision, event.reason)
        if row >= 0:
            self._notify_row_resized(row)

    @Slot(str, bool)
    def _on_permission_decision(self, request_id: str, approved: bool) -> None:
        """Route inline Approve/Deny directly through the Phase 2A permission-response channel."""
        if self._adapter is None:
            return
        if approved:
            self._adapter.approve_permission(request_id)
        else:
            self._adapter.deny_permission(request_id)

    @Slot(object)
    def _on_token_delta(self, event: TokenDeltaEvent) -> None:
        if not self._matches_active(event.turn_id):
            return
        self._showing_copy_notice = False
        if self.execution_status_bar.status_text != "Generating":
            self.execution_status_bar.apply_event(event)
            self.transcript_view.update_streaming_status(event.turn_id, "Generating")
        self.transcript_view.append_streaming_delta(event.turn_id, event.text)

    @Slot(object)
    def _on_run_completed(self, event: RunCompletedEvent) -> None:
        if not self._matches_active(event.turn_id):
            return
        row = self.model.row_for_turn(event.turn_id)
        if row >= 0:
            if event.links:
                self.model.attach_citations(row, event.links)
            self._attach_result_elements(row, event.result)
        self.transcript_view.finish_streaming_message(
            event.turn_id,
            final_text=event.text or None,
            status="",
        )
        self.execution_status_bar.clear_status()
        self._active_turn_id = None
        self.turn_state_changed.emit(False)

    def _attach_result_elements(self, row: int, result: Any) -> None:
        if result is None:
            return
        if isinstance(result, Receipt):
            self.model.record_tool_activity(
                row,
                ToolActivityItem(
                    tool=result.tool,
                    stage="outcome",
                    status=result.status,
                    target=result.target or "",
                ),
            )
            if result.tool == "draft_create" and result.target:
                self.model.attach_artifact(
                    row,
                    ArtifactCard.create(
                        title=Path(result.target).name,
                        path=result.target,
                        kind="draft",
                        summary=f"Created draft ({result.status})",
                    ),
                )
        elif isinstance(result, ScreenResult):
            png_bytes = b""
            audit_path = result.audit_path
            if isinstance(audit_path, Path) and audit_path.is_file():
                try:
                    data = json.loads(audit_path.read_text(encoding="utf-8"))
                    b64 = data.get("image_png_base64")
                    if isinstance(b64, str) and b64:
                        png_bytes = base64.b64decode(b64)
                except Exception:
                    png_bytes = b""
                self.model.attach_artifact(
                    row,
                    ArtifactCard.create(
                        title=f"Screen Audit ({audit_path.name})",
                        path=str(audit_path),
                        kind="screen_audit",
                        summary=f"Source: {result.source}",
                    ),
                )
            self.model.attach_image(
                row,
                ImageAttachment.from_screen_result(result, image_bytes=png_bytes),
            )
        elif isinstance(result, Outcome):
            changes = parse_file_changes_from_payload(result)
            if changes:
                self.model.attach_file_changes(row, changes)
            for landed_path in result.landed:
                self.model.attach_artifact(
                    row,
                    ArtifactCard.create(
                        title=Path(landed_path).name,
                        path=str(landed_path),
                        kind="edited_file",
                        summary=result.detail,
                    ),
                )

    @Slot(object)
    def _on_run_canceled(self, event: RunCanceledEvent) -> None:
        if not self._matches_active(event.turn_id):
            return
        self.transcript_view.finish_streaming_message(
            event.turn_id,
            final_text=event.partial_text or None,
            status="Canceled",
        )
        self.execution_status_bar.apply_event(event)
        self._active_turn_id = None
        self.turn_state_changed.emit(False)

    @Slot(object)
    def _on_run_error(self, event: RunErrorEvent) -> None:
        if not self._matches_active(event.turn_id):
            return
        mapped = format_runtime_status(event)
        label = mapped[0] if mapped is not None else "Error"
        self.transcript_view.finish_streaming_message(
            event.turn_id,
            status=label,
        )
        self.execution_status_bar.apply_event(event)
        self._active_turn_id = None
        self.turn_state_changed.emit(False)

    # ------------------------------------------------------------------
    # Copy feedback coordination
    # ------------------------------------------------------------------
    @Slot(str, str)
    def _on_message_copied(self, uid: str, text: str) -> None:
        self.message_copied.emit(uid, text)
        if self._active_turn_id is None:
            self._showing_copy_notice = True
            self.execution_status_bar.set_status("Copied message to clipboard", "success")
            self._copy_toast_timer.start()

    @Slot(str, int, str)
    def _on_code_copied(self, uid: str, code_index: int, code_text: str) -> None:
        self.code_copied.emit(uid, code_index, code_text)
        if self._active_turn_id is None:
            self._showing_copy_notice = True
            self.execution_status_bar.set_status("Copied code block to clipboard", "success")
            self._copy_toast_timer.start()

    @Slot()
    def _clear_copy_notice(self) -> None:
        if self._showing_copy_notice and self._active_turn_id is None:
            self._showing_copy_notice = False
            self.execution_status_bar.clear_status()
