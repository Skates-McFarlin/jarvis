"""Transparent Knowledge & Memory Workspace for Jarvis's PySide6 secondary workspace.

Clearly separates four distinct tabs:
  1. Project Knowledge
  2. Persistent Memories & Preferences
  3. Active Turn Context
  4. Conversation History

Backed strictly by existing `Knowledge`, `Memory`, and `State` services.
Never triggers hidden LLM calls from the UI and uses zero inline setStyleSheet().
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Sequence

from PySide6.QtCore import QModelIndex, Qt, Signal, Slot
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QListView,
    QPlainTextEdit,
    QSplitter,
    QTableView,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..config import JarvisError
from ..knowledge import Knowledge
from ..memory import Memory
from ..qt_adapter import QtRuntimeAdapter
from ..state import State
from .knowledge_workspace_model import (
    ActiveTurnContextModel,
    ConversationHistoryTableModel,
    IndexedDocumentsModel,
    KnowledgeStatusSnapshot,
    MemoryRecordRow,
    MemoryRecordsModel,
    RetrievalHitRow,
    RetrievalResultsModel,
    load_active_turn_context,
    load_conversation_history,
    load_knowledge_status_and_docs,
    load_memory_records,
    run_knowledge_search,
)
from .primitives import (
    JarvisBadge,
    JarvisBanner,
    JarvisButton,
    JarvisLabel,
    JarvisLineEdit,
    JarvisSearchInput,
    JarvisSplitter,
)
from .theme import ThemeManager, repolish
from .tokens import LIGHT_THEME, ThemeTokens

KNOWLEDGE_TAB_TITLES: tuple[str, ...] = (
    "Project Knowledge",
    "Persistent Memories & Preferences",
    "Active Turn Context",
    "Conversation History",
)

_SYNC_STATUS_TONES: dict[str, str] = {
    "ready": "success",
    "syncing": "accent",
    "indexing": "accent",
    "warnings": "warning",
    "retrying": "warning",
    "unavailable": "danger",
    "error": "danger",
    "idle": "neutral",
}


class KnowledgeMemoryWorkspace(QFrame):
    """Transparent Knowledge & Memory Workspace mounted in the secondary workspace drawer."""

    knowledge_synced = Signal(object)  # emits KnowledgeStatusSnapshot
    memory_mutated = Signal(str, str)  # emits (action: "edit"|"delete", key)
    conversation_open_requested = Signal(int)  # emits task_id
    retrieval_hit_selected = Signal(object)  # emits RetrievalHitRow

    def __init__(
        self,
        *,
        state_provider: Callable[[], State | None],
        knowledge_provider: Callable[[], Knowledge | None] | None = None,
        fallback_root_provider: Callable[[], Path | None] | None = None,
        adapter: QtRuntimeAdapter | None = None,
        theme_manager: ThemeManager | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._state_provider = state_provider
        self._knowledge_provider = knowledge_provider
        self._fallback_root_provider = fallback_root_provider
        self._adapter = adapter
        self._theme_manager = theme_manager
        self._tokens: ThemeTokens = theme_manager.tokens if theme_manager else LIGHT_THEME

        self._active_task_id: int | None = None
        self._live_evidence: list[dict[str, Any]] = []
        self._last_status: KnowledgeStatusSnapshot = KnowledgeStatusSnapshot()
        self._selected_memory: MemoryRecordRow | None = None
        self._active_sync_runs: set[str] = set()

        self.setProperty("jarvisPrimitive", "knowledgeWorkspace")
        self.setAccessibleName("Knowledge and Memory Workspace")
        self.setAccessibleDescription(
            "Inspect indexed project knowledge, persistent memories and preferences, active turn context, and conversation history."
        )

        self._build_ui()
        if self._adapter is not None:
            self._adapter.run_started.connect(self._on_run_started)
            self._adapter.phase_changed.connect(self._on_phase_changed)
            self._adapter.evidence_ready.connect(self._on_evidence_ready)
            self._adapter.run_completed.connect(self._on_run_completed)
            self._adapter.run_error.connect(self._on_run_error)
            self._adapter.run_canceled.connect(self._on_run_canceled)
        if self._theme_manager is not None:
            self._theme_manager.theme_changed.connect(self.apply_tokens)
        self.refresh_all()
        repolish(self)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _state(self) -> State | None:
        return self._state_provider()

    def _knowledge(self) -> Knowledge | None:
        if self._knowledge_provider is not None:
            kn = self._knowledge_provider()
            if kn is not None:
                return kn
        st = self._state()
        return Knowledge(st) if st is not None else None

    def _fallback_root(self) -> Path | None:
        return self._fallback_root_provider() if self._fallback_root_provider is not None else None

    @property
    def last_status(self) -> KnowledgeStatusSnapshot:
        return self._last_status

    # ------------------------------------------------------------------
    # UI Construction (4 clearly separated tabs)
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        self.feedback_banner = JarvisBanner("", tone="info", parent=self)
        self.feedback_banner.setVisible(False)
        root.addWidget(self.feedback_banner)

        self.tabs = QTabWidget(self)
        self.tabs.setAccessibleName("Knowledge and Memory sections")
        self.tabs.setUsesScrollButtons(True)
        self.tabs.setElideMode(Qt.TextElideMode.ElideRight)

        self.project_knowledge_tab = self._build_project_knowledge_tab()
        self.memories_tab = self._build_memories_tab()
        self.active_context_tab = self._build_active_context_tab()
        self.history_tab = self._build_conversation_history_tab()

        self.tabs.addTab(self.project_knowledge_tab, KNOWLEDGE_TAB_TITLES[0])
        self.tabs.addTab(self.memories_tab, KNOWLEDGE_TAB_TITLES[1])
        self.tabs.addTab(self.active_context_tab, KNOWLEDGE_TAB_TITLES[2])
        self.tabs.addTab(self.history_tab, KNOWLEDGE_TAB_TITLES[3])
        self.tabs.tabBar().setAccessibleTabName(1, "Persistent Memories and Preferences")

        root.addWidget(self.tabs, 1)

    def _build_project_knowledge_tab(self) -> QWidget:
        page = QWidget(self.tabs)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        # Live sync/indexing status strip
        status_row = QHBoxLayout()
        status_row.setSpacing(6)
        self.sync_status_badge = JarvisBadge("idle", tone="neutral", parent=page)
        self.sync_status_badge.setAccessibleName("Knowledge sync status")
        status_row.addWidget(self.sync_status_badge)

        self.doc_count_badge = JarvisBadge("0 docs", tone="neutral", parent=page)
        status_row.addWidget(self.doc_count_badge)

        self.knowledge_issue_badge = JarvisBadge("0 issues", tone="warning", parent=page)
        self.knowledge_issue_badge.setVisible(False)
        status_row.addWidget(self.knowledge_issue_badge)

        self.knowledge_outdated_badge = JarvisBadge("Outdated root", tone="warning", parent=page)
        self.knowledge_outdated_badge.setVisible(False)
        status_row.addWidget(self.knowledge_outdated_badge)

        status_row.addStretch(1)

        self.select_folder_btn = JarvisButton(
            "Folder...",
            variant="ghost",
            icon_name="folder",
            theme_manager=self._theme_manager,
            accessible_name="Select knowledge folder",
            parent=page,
        )
        self.select_folder_btn.clicked.connect(self._on_select_folder_clicked)
        status_row.addWidget(self.select_folder_btn)

        self.sync_now_btn = JarvisButton(
            "Sync",
            variant="secondary",
            icon_name="refresh",
            theme_manager=self._theme_manager,
            accessible_name="Sync knowledge index",
            parent=page,
        )
        self.sync_now_btn.clicked.connect(lambda: self.sync_folder())
        status_row.addWidget(self.sync_now_btn)
        layout.addLayout(status_row)

        self.folder_meta_label = JarvisLabel("No knowledge folder selected.", role="caption", parent=page)
        self.folder_meta_label.setWordWrap(True)
        layout.addWidget(self.folder_meta_label)

        # Splitter: top = indexed documents table, bottom = explainable retrieval search
        splitter = JarvisSplitter(Qt.Orientation.Vertical, parent=page)

        # Indexed documents (virtualized QTableView)
        docs_box = QWidget(splitter)
        docs_layout = QVBoxLayout(docs_box)
        docs_layout.setContentsMargins(0, 0, 0, 0)
        docs_layout.setSpacing(4)
        docs_layout.addWidget(JarvisLabel("Indexed Documents", role="caption", parent=docs_box))

        self.documents_model = IndexedDocumentsModel(self)
        self.documents_view = QTableView(docs_box)
        self.documents_view.setModel(self.documents_model)
        self.documents_view.setAlternatingRowColors(True)
        self.documents_view.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.documents_view.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.documents_view.horizontalHeader().setStretchLastSection(True)
        self.documents_view.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self.documents_view.setAccessibleName("Indexed knowledge documents")
        docs_layout.addWidget(self.documents_view, 1)
        splitter.addWidget(docs_box)

        # Explainable Retrieval Search + Provenance Preview
        search_box = QWidget(splitter)
        search_layout = QVBoxLayout(search_box)
        search_layout.setContentsMargins(0, 0, 0, 0)
        search_layout.setSpacing(6)

        search_bar = QHBoxLayout()
        search_bar.setSpacing(6)
        self.knowledge_search_input = JarvisSearchInput(
            placeholder="Search indexed knowledge (FTS5)...",
            accessible_name="Search indexed project knowledge",
            parent=search_box,
        )
        self.knowledge_search_input.line_edit.returnPressed.connect(self.execute_knowledge_search)
        search_bar.addWidget(self.knowledge_search_input, 1)

        self.knowledge_search_btn = JarvisButton(
            "Search",
            variant="primary",
            accessible_name="Run knowledge search",
            parent=search_box,
        )
        self.knowledge_search_btn.clicked.connect(self.execute_knowledge_search)
        search_bar.addWidget(self.knowledge_search_btn)
        search_layout.addLayout(search_bar)

        self.retrieval_model = RetrievalResultsModel(self)
        self.retrieval_view = QListView(search_box)
        self.retrieval_view.setModel(self.retrieval_model)
        self.retrieval_view.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.retrieval_view.setAccessibleName("Knowledge retrieval results")
        self.retrieval_view.clicked.connect(self._on_retrieval_hit_clicked)
        if self.retrieval_view.selectionModel() is not None:
            self.retrieval_view.selectionModel().currentChanged.connect(self._on_retrieval_current_changed)
        search_layout.addWidget(self.retrieval_view, 1)

        self.passage_provenance_label = JarvisLabel("Select a result to inspect exact source provenance.", role="caption", parent=search_box)
        self.passage_provenance_label.setWordWrap(True)
        search_layout.addWidget(self.passage_provenance_label)

        self.passage_preview = QPlainTextEdit(search_box)
        self.passage_preview.setReadOnly(True)
        self.passage_preview.setProperty("jarvisPrimitive", "textEdit")
        self.passage_preview.setMaximumHeight(110)
        self.passage_preview.setAccessibleName("Retrieved passage preview")
        search_layout.addWidget(self.passage_preview)

        splitter.addWidget(search_box)
        layout.addWidget(splitter, 1)
        return page

    def _build_memories_tab(self) -> QWidget:
        page = QWidget(self.tabs)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        # Header badges (total, conflicts, outdated) + filter
        top_row = QHBoxLayout()
        top_row.setSpacing(6)

        self.memory_count_badge = JarvisBadge("0 records", tone="neutral", parent=page)
        top_row.addWidget(self.memory_count_badge)

        self.memory_conflict_badge = JarvisBadge("0 conflicts", tone="danger", parent=page)
        self.memory_conflict_badge.setAccessibleName("Memory conflict indicator")
        self.memory_conflict_badge.setVisible(False)
        top_row.addWidget(self.memory_conflict_badge)

        self.memory_outdated_badge = JarvisBadge("0 outdated", tone="warning", parent=page)
        self.memory_outdated_badge.setAccessibleName("Outdated memory indicator")
        self.memory_outdated_badge.setVisible(False)
        top_row.addWidget(self.memory_outdated_badge)

        top_row.addStretch(1)

        self.flagged_only_btn = JarvisButton(
            "Flagged Only",
            variant="secondary",
            accessible_name="Filter to conflicting or outdated memories",
            parent=page,
        )
        self.flagged_only_btn.setCheckable(True)
        self.flagged_only_btn.toggled.connect(self._on_memory_filter_changed)
        top_row.addWidget(self.flagged_only_btn)

        layout.addLayout(top_row)

        self.memory_search_input = JarvisSearchInput(
            placeholder="Filter memories & preferences...",
            accessible_name="Filter persistent memories",
            parent=page,
        )
        self.memory_search_input.textChanged.connect(self._on_memory_filter_changed)
        layout.addWidget(self.memory_search_input)

        # Virtualized QTableView for memory records
        self.memory_model = MemoryRecordsModel(self)
        self.memory_view = QTableView(page)
        self.memory_view.setModel(self.memory_model)
        self.memory_view.setAlternatingRowColors(True)
        self.memory_view.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.memory_view.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.memory_view.horizontalHeader().setStretchLastSection(True)
        self.memory_view.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self.memory_view.setAccessibleName("Persistent memories and preferences table")
        self.memory_view.clicked.connect(self._on_memory_row_clicked)
        if self.memory_view.selectionModel() is not None:
            self.memory_view.selectionModel().currentChanged.connect(self._on_memory_current_changed)
        layout.addWidget(self.memory_view, 1)

        # Inline Inspect / Edit / Delete Editor (routed strictly through State / Memory)
        editor_box = QFrame(page)
        editor_box.setProperty("jarvisRole", "workbenchCard")
        ed_layout = QVBoxLayout(editor_box)
        ed_layout.setContentsMargins(10, 10, 10, 10)
        ed_layout.setSpacing(6)

        ed_header = QHBoxLayout()
        ed_header.addWidget(JarvisLabel("Inspect / Edit Memory Record", role="section", parent=editor_box), 1)
        self.selected_memory_flag_badge = JarvisBadge("ready", tone="neutral", parent=editor_box)
        ed_header.addWidget(self.selected_memory_flag_badge)
        ed_layout.addLayout(ed_header)

        self.memory_inspect_detail = JarvisLabel(
            "Select a record to inspect provenance and history, or enter a dotted key to add one.",
            role="caption",
            parent=editor_box,
        )
        self.memory_inspect_detail.setWordWrap(True)
        ed_layout.addWidget(self.memory_inspect_detail)

        key_row = QHBoxLayout()
        key_row.addWidget(JarvisLabel("Key:", role="caption", parent=editor_box))
        self.memory_key_input = JarvisLineEdit(
            placeholder="e.g. preference.tone or product.name",
            accessible_name="Memory key",
            parent=editor_box,
        )
        key_row.addWidget(self.memory_key_input, 1)
        ed_layout.addLayout(key_row)

        val_row = QHBoxLayout()
        val_row.addWidget(JarvisLabel("Value:", role="caption", parent=editor_box))
        self.memory_value_input = JarvisLineEdit(
            placeholder="Memory or preference value",
            accessible_name="Memory value",
            parent=editor_box,
        )
        val_row.addWidget(self.memory_value_input, 1)
        ed_layout.addLayout(val_row)

        src_row = QHBoxLayout()
        src_row.addWidget(JarvisLabel("Source:", role="caption", parent=editor_box))
        self.memory_source_input = JarvisLineEdit(
            placeholder="ui.memory.edit",
            accessible_name="Memory edit source",
            parent=editor_box,
        )
        self.memory_source_input.setText("ui.memory.edit")
        src_row.addWidget(self.memory_source_input, 1)
        ed_layout.addLayout(src_row)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)
        self.memory_save_btn = JarvisButton(
            "Save Record",
            variant="primary",
            accessible_name="Save memory record",
            parent=editor_box,
        )
        self.memory_save_btn.clicked.connect(self._on_save_memory_clicked)
        btn_row.addWidget(self.memory_save_btn)

        self.memory_delete_btn = JarvisButton(
            "Delete",
            variant="danger",
            accessible_name="Delete memory record",
            parent=editor_box,
        )
        self.memory_delete_btn.clicked.connect(self._on_delete_memory_clicked)
        btn_row.addWidget(self.memory_delete_btn)

        self.memory_clear_btn = JarvisButton(
            "New",
            variant="ghost",
            accessible_name="Clear memory editor",
            parent=editor_box,
        )
        self.memory_clear_btn.clicked.connect(self._clear_memory_editor)
        btn_row.addWidget(self.memory_clear_btn)
        btn_row.addStretch(1)
        ed_layout.addLayout(btn_row)

        layout.addWidget(editor_box)
        return page

    def _build_active_context_tab(self) -> QWidget:
        page = QWidget(self.tabs)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        hdr = QHBoxLayout()
        self.active_context_label = JarvisLabel("Active Turn Context", role="section", parent=page)
        hdr.addWidget(self.active_context_label, 1)
        self.context_count_badge = JarvisBadge("0 items", tone="neutral", parent=page)
        hdr.addWidget(self.context_count_badge)
        self.context_conflict_badge = JarvisBadge("Conflicts present", tone="danger", parent=page)
        self.context_conflict_badge.setVisible(False)
        hdr.addWidget(self.context_conflict_badge)
        layout.addLayout(hdr)

        caption = JarvisLabel(
            "Shows grounded task state, attached citations, and active memory records supplied to the current turn (internal model reasoning is never exposed).",
            role="caption",
            parent=page,
        )
        caption.setWordWrap(True)
        layout.addWidget(caption)

        self.context_model = ActiveTurnContextModel(self)
        self.context_view = QListView(page)
        self.context_view.setModel(self.context_model)
        self.context_view.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.context_view.setAccessibleName("Active turn context items")
        layout.addWidget(self.context_view, 1)
        return page

    def _build_conversation_history_tab(self) -> QWidget:
        page = QWidget(self.tabs)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        bar = QHBoxLayout()
        bar.setSpacing(6)
        self.history_search_input = JarvisSearchInput(
            placeholder="Search conversation history...",
            accessible_name="Search conversation history",
            parent=page,
        )
        self.history_search_input.textChanged.connect(lambda q: self.history_model.set_filter(q))
        bar.addWidget(self.history_search_input, 1)

        self.open_conversation_btn = JarvisButton(
            "Open Conversation",
            variant="primary",
            accessible_name="Open selected conversation",
            parent=page,
        )
        self.open_conversation_btn.clicked.connect(self._on_open_selected_conversation)
        bar.addWidget(self.open_conversation_btn)
        layout.addLayout(bar)

        self.history_model = ConversationHistoryTableModel(self)
        self.history_table_view = QTableView(page)
        self.history_table_view.setModel(self.history_model)
        self.history_table_view.setAlternatingRowColors(True)
        self.history_table_view.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.history_table_view.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.history_table_view.horizontalHeader().setStretchLastSection(True)
        self.history_table_view.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self.history_table_view.setAccessibleName("Conversation history table")
        self.history_table_view.doubleClicked.connect(lambda _idx: self._on_open_selected_conversation())
        layout.addWidget(self.history_table_view, 1)
        return page

    # ------------------------------------------------------------------
    # Public Refresh & Live Knowledge Event API
    # ------------------------------------------------------------------

    def refresh_all(self) -> None:
        self.refresh_knowledge()
        self.refresh_memories()
        self.refresh_active_context()
        self.refresh_conversation_history()

    def reset_for_project_switch(self) -> None:
        self._active_task_id = None
        self._live_evidence.clear()
        self._selected_memory = None
        self.feedback_banner.setVisible(False)
        self.retrieval_model.set_hits([])
        self.passage_preview.clear()
        self._clear_memory_editor()
        self.refresh_all()

    def set_active_task(self, task_id: int | None, *, evidence: Sequence[dict[str, Any]] | None = None) -> None:
        self._active_task_id = task_id
        if evidence is not None:
            self._live_evidence = [dict(item) for item in evidence]
        self.refresh_active_context()

    def on_knowledge_event(self, event: dict[str, Any] | tuple[str, Any]) -> None:
        """Handle live Knowledge sync/indexing status events in real time.

        Accepts both structured dicts (e.g. ``{"status": "syncing", "detail": ...}``)
        and ``KnowledgeSync`` watcher tuples (``("syncing", folder)``,
        ``("status", info_dict)``, ``("error", message)``).
        """
        if isinstance(event, tuple) and len(event) == 2:
            kind, payload = event
            if kind == "syncing":
                status = "syncing"
                detail = f"Indexing {payload}..." if payload else "Indexing knowledge folder..."
            elif kind == "status" and isinstance(payload, dict):
                status = str(payload.get("status") or "idle")
                detail = str(payload.get("watch_message") or payload.get("detail") or "")
            elif kind == "error":
                status = "error"
                detail = str(payload or "Knowledge sync failed.")
            else:
                status = str(kind or "idle")
                detail = str(payload or "")
        elif isinstance(event, dict):
            status = str(event.get("status") or "idle")
            detail = str(event.get("detail") or "")
        else:
            return

        self._apply_sync_status_badge(status, detail)
        if status in ("ready", "warnings", "retrying", "unavailable", "idle"):
            snap = self.refresh_knowledge()
            if detail and not snap.detail:
                self.folder_meta_label.setText(f"{self.folder_meta_label.text()} · {detail}")
        elif status == "error":
            if detail:
                self.folder_meta_label.setText(detail)
                self._show_feedback(detail, tone="warning")
        elif detail:
            self.folder_meta_label.setText(detail)

    def sync_folder(self, root: Path | None = None, *, select: bool = False) -> KnowledgeStatusSnapshot | None:
        """Run Knowledge.sync() with live status transitions."""
        kn = self._knowledge()
        if kn is None:
            return None
        target = root if root is not None else self._fallback_root()
        self.on_knowledge_event({"status": "syncing", "detail": f"Indexing {target or 'selected folder'}..."})
        try:
            kn.sync(target, select=select)
        except JarvisError as exc:
            self._show_feedback(str(exc), tone="warning")
        snap = self.refresh_knowledge()
        self.knowledge_synced.emit(snap)
        return snap

    def refresh_knowledge(self) -> KnowledgeStatusSnapshot:
        st = self._state()
        if st is None:
            return self._last_status
        snap, docs = load_knowledge_status_and_docs(
            st,
            self._knowledge(),
            fallback_root=self._fallback_root(),
        )
        self._last_status = snap
        self.documents_model.set_rows(docs)
        self._apply_sync_status_badge(snap.status, snap.detail)

        noun = "doc" if snap.document_count == 1 else "docs"
        self.doc_count_badge.setText(f"{snap.document_count} {noun}")

        self.knowledge_issue_badge.setText(f"{snap.issue_count} issue" + ("" if snap.issue_count == 1 else "s"))
        self.knowledge_issue_badge.setVisible(snap.issue_count > 0)
        self.knowledge_outdated_badge.setVisible(snap.root_outdated)

        meta_parts: list[str] = []
        if snap.root_outdated:
            meta_parts.append(f"Selected: {snap.selected_root}")
            meta_parts.append(f"Indexed: {snap.indexed_root}")
        elif snap.indexed_root:
            meta_parts.append(f"Indexed: {snap.indexed_root}")
        elif snap.selected_root:
            meta_parts.append(f"Selected: {snap.selected_root}")
        else:
            meta_parts.append("No knowledge folder selected.")
        if snap.last_success:
            meta_parts.append(f"Last synced: {snap.last_success}")
        if snap.detail:
            meta_parts.append(snap.detail)
        self.folder_meta_label.setText(" · ".join(meta_parts))
        return snap

    def _apply_sync_status_badge(self, status: str, detail: str = "") -> None:
        tone = _SYNC_STATUS_TONES.get(status.lower(), "neutral")
        self.sync_status_badge.setText(status)
        self.sync_status_badge.set_tone(tone)  # type: ignore[arg-type]
        if detail:
            self.sync_status_badge.setToolTip(detail)

    def execute_knowledge_search(self, query: str | None = None) -> list[RetrievalHitRow]:
        st = self._state()
        if st is None:
            return []
        q = query if query is not None else self.knowledge_search_input.text()
        if query is not None and self.knowledge_search_input.text() != query:
            self.knowledge_search_input.setText(query)
        hits = run_knowledge_search(st, q, knowledge=self._knowledge())
        self.retrieval_model.set_hits(hits)
        if hits:
            self.retrieval_view.setCurrentIndex(self.retrieval_model.index(0, 0))
            self._show_retrieval_hit(hits[0])
        else:
            self.passage_provenance_label.setText("No matching passages found." if q.strip() else "Enter a query to search indexed knowledge.")
            self.passage_preview.clear()
        return hits

    def show_knowledge_passage(self, hit: dict[str, Any]) -> None:
        """Display a passage directly in the Project Knowledge tab (drawer compatibility)."""
        self.tabs.setCurrentWidget(self.project_knowledge_tab)
        path = str(hit.get("path") or "")
        heading = str(hit.get("heading") or Path(path).stem or "Knowledge Passage")
        location = str(hit.get("location") or f"lines {hit.get('first_line', 1)}–{hit.get('last_line', 1)}")
        self.passage_provenance_label.setText(f"Source: {path} · Section: {heading} · {location}")
        self.passage_preview.setPlainText(str(hit.get("body") or ""))

    def refresh_memories(self) -> list[MemoryRecordRow]:
        st = self._state()
        if st is None:
            return []
        records = load_memory_records(st)
        self.memory_model.set_records(records)
        conflict_count = sum(1 for r in records if r.flag == "conflict")
        outdated_count = sum(1 for r in records if r.flag == "outdated")
        self.memory_count_badge.setText(f"{len(records)} record" + ("" if len(records) == 1 else "s"))
        self.memory_conflict_badge.setText(f"{conflict_count} conflict" + ("" if conflict_count == 1 else "s"))
        self.memory_conflict_badge.setVisible(conflict_count > 0)
        self.memory_outdated_badge.setText(f"{outdated_count} outdated")
        self.memory_outdated_badge.setVisible(outdated_count > 0)
        return records

    def edit_memory_record(self, key: str, value: str, source: str = "ui.memory.edit") -> dict[str, Any]:
        """Edit or create a persistent memory/preference record strictly through State/Memory."""
        st = self._state()
        if st is None:
            raise JarvisError("No active project state.")
        result = Memory(st).edit(key.strip(), value.strip(), source.strip() or "ui.memory.edit")
        self.refresh_memories()
        self.refresh_active_context()
        self._show_feedback(f"Saved memory record '{key.strip()}'.", tone="success")
        self.memory_mutated.emit("edit", key.strip())
        return result

    def delete_memory_record(self, key: str, source: str = "ui.memory.forget") -> dict[str, Any]:
        """Delete (explicitly forget) a persistent memory record strictly through State/Memory."""
        st = self._state()
        if st is None:
            raise JarvisError("No active project state.")
        result = Memory(st).edit(key.strip(), None, source.strip() or "ui.memory.forget")
        self._clear_memory_editor()
        self.refresh_memories()
        self.refresh_active_context()
        self._show_feedback(f"Deleted memory record '{key.strip()}'.", tone="info")
        self.memory_mutated.emit("delete", key.strip())
        return result

    def refresh_active_context(self) -> None:
        st = self._state()
        if st is None:
            return
        entries = load_active_turn_context(st, self._active_task_id, live_evidence=self._live_evidence)
        self.context_model.set_entries(entries)
        self.context_count_badge.setText(f"{len(entries)} item" + ("" if len(entries) == 1 else "s"))
        has_conflict = any(e.flag == "conflict" for e in entries)
        self.context_conflict_badge.setVisible(has_conflict)
        if self._active_task_id is not None:
            self.active_context_label.setText(f"Active Turn Context · Task #{self._active_task_id}")
        else:
            self.active_context_label.setText("Active Turn Context")

    def refresh_conversation_history(self) -> None:
        st = self._state()
        if st is None:
            return
        rows = load_conversation_history(st)
        self.history_model.set_rows(rows)

    # ------------------------------------------------------------------
    # Slots & Internal Helpers
    # ------------------------------------------------------------------

    def _show_feedback(self, message: str, *, tone: str = "info") -> None:
        self.feedback_banner.set_message(message, "", tone=tone)
        self.feedback_banner.setVisible(bool(message))

    def _show_retrieval_hit(self, hit: RetrievalHitRow) -> None:
        self.passage_provenance_label.setText(
            f"Source: {hit.path} · Section: {hit.heading} · {hit.location}"
        )
        self.passage_preview.setPlainText(hit.body)
        self.retrieval_hit_selected.emit(hit)

    @Slot(QModelIndex)
    def _on_retrieval_hit_clicked(self, index: QModelIndex) -> None:
        hit = self.retrieval_model.hit_at(index.row())
        if hit is not None:
            self._show_retrieval_hit(hit)

    @Slot(QModelIndex, QModelIndex)
    def _on_retrieval_current_changed(self, current: QModelIndex, _previous: QModelIndex) -> None:
        if current.isValid():
            self._on_retrieval_hit_clicked(current)

    @Slot()
    def _on_select_folder_clicked(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "Select Project Knowledge Folder")
        if chosen:
            self.sync_folder(Path(chosen), select=True)

    @Slot()
    def _on_memory_filter_changed(self) -> None:
        self.memory_model.set_filter(
            self.memory_search_input.text(),
            only_flagged=self.flagged_only_btn.isChecked(),
        )

    @Slot(QModelIndex)
    def _on_memory_row_clicked(self, index: QModelIndex) -> None:
        rec = self.memory_model.record_at(index.row())
        if rec is None:
            return
        self._selected_memory = rec
        self.memory_key_input.setText(rec.key)
        self.memory_value_input.setText("" if rec.flag == "conflict" else rec.value)
        self.memory_source_input.setText("ui.memory.resolve" if rec.flag == "conflict" else "ui.memory.edit")

        tone = "danger" if rec.flag == "conflict" else "warning" if rec.flag == "outdated" else "success"
        self.selected_memory_flag_badge.setText(rec.flag.upper() if rec.flag in ("conflict", "outdated") else "ACTIVE")
        self.selected_memory_flag_badge.set_tone(tone)  # type: ignore[arg-type]

        detail_lines = [
            f"{rec.flag_detail} · Authority: {rec.authority} · Gen {rec.generation}/{rec.current_generation} · {rec.revision_count} rev(s)"
        ]
        if rec.conflicting_values:
            detail_lines.append("Competing values: " + " | ".join(rec.conflicting_values))
        self.memory_inspect_detail.setText("\n".join(detail_lines))

    @Slot(QModelIndex, QModelIndex)
    def _on_memory_current_changed(self, current: QModelIndex, _previous: QModelIndex) -> None:
        if current.isValid():
            self._on_memory_row_clicked(current)

    @Slot()
    def _on_save_memory_clicked(self) -> None:
        key = self.memory_key_input.text().strip()
        value = self.memory_value_input.text().strip()
        source = self.memory_source_input.text().strip() or "ui.memory.edit"
        try:
            self.edit_memory_record(key, value, source)
        except JarvisError as exc:
            self._show_feedback(str(exc), tone="warning")

    @Slot()
    def _on_delete_memory_clicked(self) -> None:
        key = self.memory_key_input.text().strip()
        if not key:
            self._show_feedback("Select or enter a memory key to delete.", tone="warning")
            return
        try:
            self.delete_memory_record(key)
        except JarvisError as exc:
            self._show_feedback(str(exc), tone="warning")

    def _clear_memory_editor(self) -> None:
        self._selected_memory = None
        self.memory_key_input.clear()
        self.memory_value_input.clear()
        self.memory_source_input.setText("ui.memory.edit")
        self.selected_memory_flag_badge.setText("ready")
        self.selected_memory_flag_badge.set_tone("neutral")
        self.memory_inspect_detail.setText(
            "Select a record to inspect provenance and history, or enter a dotted key to add one."
        )

    @Slot()
    def _on_open_selected_conversation(self) -> None:
        idx = self.history_table_view.currentIndex()
        rec = self.history_model.row_at(idx.row()) if idx.isValid() else None
        if rec is not None:
            self.conversation_open_requested.emit(rec.task_id)

    @Slot(object)
    def _on_run_started(self, event: Any) -> None:
        if getattr(event, "kind", "") == "knowledge_sync":
            run_id = str(getattr(event, "run_id", "") or "")
            if run_id:
                self._active_sync_runs.add(run_id)
            folder = str(getattr(event, "prompt", "") or "")
            self.on_knowledge_event(
                {"status": "syncing", "detail": f"Indexing {folder}..." if folder else "Indexing knowledge folder..."}
            )

    @Slot(object)
    def _on_phase_changed(self, event: Any) -> None:
        run_id = str(getattr(event, "run_id", "") or "")
        if run_id and run_id in self._active_sync_runs:
            phase = str(getattr(event, "phase", "") or "Syncing knowledge")
            self.on_knowledge_event({"status": "syncing", "detail": phase})

    @Slot(object)
    def _on_evidence_ready(self, event: Any) -> None:
        items = getattr(event, "items", None) or getattr(event, "citations", None) or []
        parsed: list[dict[str, Any]] = []
        for item in items:
            if isinstance(item, dict):
                parsed.append(dict(item))
            else:
                parsed.append(
                    {
                        "label": str(getattr(item, "label", "") or ""),
                        "target": str(getattr(item, "target", "") or ""),
                        "location": str(getattr(item, "location", "") or ""),
                    }
                )
        if parsed:
            self._live_evidence = parsed
            self.refresh_active_context()

    @Slot(object)
    def _on_run_completed(self, event: Any) -> None:
        run_id = str(getattr(event, "run_id", "") or "")
        if run_id and run_id in self._active_sync_runs:
            self._active_sync_runs.discard(run_id)
            snap = self.refresh_knowledge()
            self.knowledge_synced.emit(snap)
            return
        self.refresh_memories()
        self.refresh_active_context()
        self.refresh_conversation_history()

    @Slot(object)
    def _on_run_error(self, event: Any) -> None:
        run_id = str(getattr(event, "run_id", "") or "")
        if run_id and run_id in self._active_sync_runs:
            self._active_sync_runs.discard(run_id)
            message = str(getattr(event, "message", "") or "Knowledge sync failed.")
            self.on_knowledge_event({"status": "error", "detail": message})

    @Slot(object)
    def _on_run_canceled(self, event: Any) -> None:
        run_id = str(getattr(event, "run_id", "") or "")
        if run_id and run_id in self._active_sync_runs:
            self._active_sync_runs.discard(run_id)
            self.refresh_knowledge()
            reason = str(getattr(event, "reason", "") or "Knowledge sync canceled.")
            self._show_feedback(reason, tone="info")

    @Slot(object)
    def apply_tokens(self, tokens: ThemeTokens) -> None:
        self._tokens = tokens
