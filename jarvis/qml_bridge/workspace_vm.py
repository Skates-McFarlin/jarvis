"""Workspace drawer view-model (Knowledge, Memory, Tasks, approvals, Diagnostics)."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import threading
from typing import Any
from uuid import uuid4

from PySide6.QtCore import Property, QObject, QTimer, Signal, Slot
from PySide6.QtQml import QmlElement, QmlSingleton

from ..app_context import ShellContext
from ..diagnostics import export_diagnostic_bundle, request_dump_summary
from ..config import JarvisError
from ..entities import Entities
from ..knowledge import Knowledge
from ..memory import Memory
from ..runtime_events import (PermissionRequestedEvent, PermissionResolvedEvent, RunCanceledEvent, RunCompletedEvent,
                              RunErrorEvent, RunStartedEvent)
from ..ui.knowledge_workspace_model import (
    KnowledgeFolderGroup,
    MemoryRecordsModel,
    RetrievalResultsModel,
    group_docs_by_top_level_folder,
    load_knowledge_status_and_docs,
    load_memory_records,
    run_knowledge_search,
)
from .app_state import format_relative_time

QML_IMPORT_NAME = "Jarvis.Bridge"
QML_IMPORT_MAJOR_VERSION = 1


@QmlElement
@QmlSingleton
class WorkspaceVM(QObject):
    """View-model powering the right WorkspaceRail and WorkspaceDrawer."""

    knowledgeMetaChanged = Signal()
    knowledgeFoldersChanged = Signal()
    knowledgeSubViewChanged = Signal()
    knowledgeSyncProgressChanged = Signal()
    knowledgeAutoSyncFinished = Signal(bool)  # False when the sync should be tried again later
    selectedCitationChanged = Signal()
    memoryChanged = Signal()
    memorySuggestionsReady = Signal()  # Emitted from the suggestion worker thread; delivered queued.
    tasksChanged = Signal()
    approvalsChanged = Signal()
    requestArrived = Signal(str, str)  # request_id and turn_id of a run in this window
    diagnosticsChanged = Signal()
    selectKnowledgeFolderRequested = Signal()
    codeEditChanged = Signal()
    selectCodeFolderRequested = Signal()
    interruptedRunsChanged = Signal()
    exportDiagnosticsRequested = Signal(str)  # suggested file path

    def __init__(
        self,
        context: ShellContext | None = None,
        app_state: Any | None = None,
        chat_vm: Any | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._context = context
        self._app_state = app_state
        self._chat_vm = chat_vm

        # Reuse existing virtualized models with roleNames()
        self._retrieval_model = RetrievalResultsModel(self)
        self._memory_model = MemoryRecordsModel(self)

        # Knowledge state (pre-formatted paths & relative timestamps in Python)
        self._knowledge_folder_name: str = "Not indexed"
        self._knowledge_folder_full: str = ""
        self._knowledge_sync_label: str = "Never synced"
        self._knowledge_status: str = "idle"
        self._knowledge_doc_count: int = 0
        self._knowledge_query: str = ""
        self._knowledge_subview: str = "docs"  # "docs" | "search" | "citation"
        self._active_knowledge_sync_run_id: str | None = None
        self._auto_sync_run_id: str | None = None
        self._auto_sync_paused: bool = False
        self._knowledge_sync_active: bool = False
        self._knowledge_sync_progress: float = 0.0
        self._knowledge_sync_stage: str = ""
        self._knowledge_folder_groups: list[KnowledgeFolderGroup] = []
        self._collapsed_knowledge_folders: set[str] = set()
        self._knowledge_folders: list[dict[str, Any]] = []
        self._knowledge_tree_rows: list[dict[str, Any]] = []
        self._knowledge_roots: list[dict[str, Any]] = []
        self._pending_search_query: str = ""
        self._search_timer = QTimer(self)
        self._search_timer.setSingleShot(True)
        self._search_timer.setInterval(180)
        self._search_timer.timeout.connect(self._run_pending_knowledge_search)
        # "Sync complete" shows briefly, then the bar goes away.
        self._sync_done_timer = QTimer(self)
        self._sync_done_timer.setSingleShot(True)
        self._sync_done_timer.setInterval(3000)
        self._sync_done_timer.timeout.connect(self._clear_finished_sync)

        # Inspected citation passage
        self._citation_title: str = ""
        self._citation_path: str = ""
        self._citation_location: str = ""
        self._citation_excerpt: str = ""

        # Memory filter state
        self._memory_query: str = ""
        self._memory_only_flagged: bool = False
        self._memory_suggestions: list[dict[str, Any]] = []
        self._entity_merges: list[dict[str, Any]] = []
        self.memorySuggestionsReady.connect(self.refreshMemory)

        self._tasks: list[dict[str, Any]] = []
        self._approvals: list[dict[str, Any]] = []
        # The editable content of each listed request, by request_id.
        self.request_artifacts: dict[str, dict[str, Any]] = {}
        self._interrupted: list[dict[str, Any]] = []

        # Code edits: the folder is remembered, and one edit runs at a time
        saved = app_state.window_layout.get("code_folder") if app_state is not None else None
        self._code_folder: str = saved if isinstance(saved, str) else ""
        self._code_run_id: str = ""
        # The folder of the current or last run, which a resumed run may have chosen instead of the user.
        self._code_run_folder: str = ""
        self._code_stage: str = ""
        self._code_result: str = ""
        self._triage_run_id: str = ""

        # Diagnostics summary
        self._diagnostics_rows: list[dict[str, str]] = []

        if self._chat_vm is not None:
            self._chat_vm.citationOpened.connect(self.inspectCitation)
            self._chat_vm.conversationDeleted.connect(self._on_conversation_deleted)

        if self._app_state is not None:
            self._app_state.telemetryChanged.connect(self.refreshDiagnostics)
            self._app_state.drawerOpenChanged.connect(self._on_drawer_state_changed)
            self._app_state.activeWorkspaceTabChanged.connect(self._on_drawer_state_changed)

        if self._context is not None:
            self._wire_context(self._context)
            self.refreshAll()
            self._load_saved_runs()

    @Slot()
    def _on_drawer_state_changed(self) -> None:
        if self._app_state is None or not self._app_state.drawerOpen:
            return
        tab = self._app_state.activeWorkspaceTab
        if tab == "knowledge":
            self.refreshKnowledge()
        elif tab == "memory":
            self.refreshMemory()
            self._compare_entities()  # Names saved elsewhere, such as by a sprint job or the command line.
        elif tab == "tasks":
            self.refreshTasks()
        elif tab == "diagnostics":
            self.refreshDiagnostics()

    def _wire_context(self, context: ShellContext) -> None:
        adapter = context.adapter
        adapter.permission_requested.connect(self._on_permission_requested)
        adapter.permission_resolved.connect(self._on_permission_resolved)
        adapter.phase_changed.connect(self._on_phase_changed)
        adapter.tool_progress.connect(self._on_tool_progress)
        adapter.recovery_completed.connect(self._load_saved_runs)
        adapter.remote_event.connect(self._on_remote_event)
        adapter.run_completed.connect(self._on_run_completed)
        adapter.run_error.connect(self._on_run_error)
        adapter.run_canceled.connect(self._on_run_canceled)
        suggester = getattr(getattr(adapter, "controller", None), "memory_suggester", None)
        if suggester is not None:
            suggester.listeners.append(lambda _staged: self.memorySuggestionsReady.emit())

    def _set_sync_progress(self, active: bool, progress: float, stage: str) -> None:
        clamped = max(0.0, min(1.0, float(progress)))
        if (
            self._knowledge_sync_active == active
            and abs(self._knowledge_sync_progress - clamped) < 0.002
            and self._knowledge_sync_stage == stage
        ):
            return
        self._knowledge_sync_active = active
        self._knowledge_sync_progress = clamped
        self._knowledge_sync_stage = stage
        if not active and stage == "Done":
            self._sync_done_timer.start()
        else:
            self._sync_done_timer.stop()
        self.knowledgeSyncProgressChanged.emit()

    def _clear_finished_sync(self) -> None:
        if not self._knowledge_sync_active and self._knowledge_sync_stage == "Done":
            self._set_sync_progress(False, 0.0, "")

    def _on_phase_changed(self, event: Any) -> None:
        run_id = getattr(event, "run_id", None)
        if self._code_run_id and run_id == self._code_run_id:
            self._set_code_stage(str(getattr(event, "phase", "") or "Working"))
            return
        if not self._active_knowledge_sync_run_id or run_id != self._active_knowledge_sync_run_id:
            return
        raw_detail = str(getattr(event, "detail", "") or "")
        phase = str(getattr(event, "phase", "") or "Syncing…")
        frac = self._knowledge_sync_progress
        stage = phase
        if raw_detail.startswith("{"):
            try:
                payload = json.loads(raw_detail)
                if isinstance(payload, dict):
                    if run_id == self._auto_sync_run_id and payload.get("stage") != "embedding":
                        return  # Routine checks stay out of sight until there is real work to show.
                    frac = float(payload.get("fraction", frac))
                    stage = str(payload.get("detail") or phase)
            except Exception:
                pass
        elif run_id == self._auto_sync_run_id:
            return
        self._set_sync_progress(True, frac, stage)

    def _finish_auto_sync(self, event: Any, *, result: Any = None) -> bool:
        """Settle an automatic sync quietly. Returns False for any other run."""
        run_id = getattr(event, "run_id", None)
        if not self._auto_sync_run_id or run_id != self._auto_sync_run_id:
            return False
        self._auto_sync_run_id = None
        replaced = run_id != self._active_knowledge_sync_run_id
        if not replaced:
            self._active_knowledge_sync_run_id = None
            self._set_sync_progress(False, 0.0, "")
            self.refreshKnowledge()
        self.knowledgeAutoSyncFinished.emit(not (isinstance(result, dict) and result.get("status") == "retrying"))
        return True

    def _on_run_completed(self, event: Any) -> None:
        if self._finish_auto_sync(event, result=getattr(event, "result", None)):
            return
        self.refreshTasks()
        if self._finish_code_edit(event, str(getattr(event, "text", "") or "")):
            return
        if self._triage_run_id and event.run_id == self._triage_run_id:
            self._triage_run_id = ""
            self._refresh_chat(event.run_id)
            self._show_banner(event.text.rpartition("\n\n")[2], "info")
            return
        run_id = getattr(event, "run_id", None)
        if self._active_knowledge_sync_run_id and run_id == self._active_knowledge_sync_run_id:
            self._active_knowledge_sync_run_id = None
            self._set_sync_progress(False, 1.0, "Done")
            self.refreshKnowledge()
            if self._app_state is not None:
                result = getattr(event, "result", None)
                if isinstance(result, dict) and result.get("skipped"):
                    reason = str(result.get("reason") or "")
                    if reason == "no_files":
                        self._app_state.showBanner(
                            f"Nothing to sync — {self._knowledge_folder_name} has 0 files.",
                            "info",
                        )
                    else:
                        self._app_state.showBanner(
                            f"{self._knowledge_folder_name} is already up to date — nothing to sync.",
                            "info",
                        )
                else:
                    self._app_state.showBanner(
                        f"Indexed {self._knowledge_folder_name} ({self._knowledge_doc_count} docs)",
                        "info",
                    )

    def _on_run_error(self, event: Any) -> None:
        if self._finish_auto_sync(event):
            return
        if self._finish_code_edit(event, str(getattr(event, "user_message", "") or "The code edit failed.")):
            return
        run_id = getattr(event, "run_id", None)
        if self._active_knowledge_sync_run_id and run_id == self._active_knowledge_sync_run_id:
            self._active_knowledge_sync_run_id = None
            self._set_sync_progress(False, 0.0, "")
            self.refreshKnowledge()
            if self._app_state is not None:
                msg = getattr(event, "message", "") or getattr(event, "user_message", "") or "Knowledge sync failed."
                self._app_state.showBanner(f"Knowledge sync failed: {msg}", "danger")

    def _on_run_canceled(self, event: Any) -> None:
        if self._finish_auto_sync(event):
            return
        if self._finish_code_edit(event, "Stopped. Any file already written is kept."):
            return
        run_id = getattr(event, "run_id", None)
        if self._active_knowledge_sync_run_id and run_id == self._active_knowledge_sync_run_id:
            self._active_knowledge_sync_run_id = None
            self._set_sync_progress(False, 0.0, "Canceled")
            self.refreshKnowledge()
            if self._app_state is not None:
                self._app_state.showBanner("Knowledge sync canceled.", "warning")

    # -- Model properties --------------------------------------------------

    @Property(QObject, constant=True)
    def retrievalModel(self) -> RetrievalResultsModel:
        return self._retrieval_model

    @Property(QObject, constant=True)
    def memoryModel(self) -> MemoryRecordsModel:
        return self._memory_model

    # -- Knowledge properties ----------------------------------------------

    @Property(str, notify=knowledgeMetaChanged)
    def knowledgeFolderName(self) -> str:
        return self._knowledge_folder_name

    @Property(str, notify=knowledgeMetaChanged)
    def knowledgeFolderFull(self) -> str:
        return self._knowledge_folder_full

    @Property(str, notify=knowledgeMetaChanged)
    def knowledgeSyncLabel(self) -> str:
        return self._knowledge_sync_label

    @Property(int, notify=knowledgeMetaChanged)
    def knowledgeDocCount(self) -> int:
        return self._knowledge_doc_count

    @Property(str, notify=knowledgeSubViewChanged)
    def knowledgeSubView(self) -> str:
        return self._knowledge_subview

    @Property("QVariantList", notify=knowledgeFoldersChanged)
    def knowledgeFolders(self) -> list[dict[str, Any]]:
        return list(self._knowledge_folders)

    @Property("QVariantList", notify=knowledgeFoldersChanged)
    def knowledgeTreeRows(self) -> list[dict[str, Any]]:
        return list(self._knowledge_tree_rows)

    @Property(int, notify=knowledgeFoldersChanged)
    def knowledgeFolderCount(self) -> int:
        return len(self._knowledge_folders)

    @Property("QVariantList", notify=knowledgeMetaChanged)
    def knowledgeRoots(self) -> list[dict[str, Any]]:
        return list(self._knowledge_roots)

    @Property(int, notify=knowledgeMetaChanged)
    def knowledgeRootCount(self) -> int:
        return len(self._knowledge_roots)

    @Property(bool, notify=knowledgeSyncProgressChanged)
    def knowledgeSyncActive(self) -> bool:
        return self._knowledge_sync_active

    @Property(float, notify=knowledgeSyncProgressChanged)
    def knowledgeSyncProgress(self) -> float:
        return self._knowledge_sync_progress

    @Property(str, notify=knowledgeSyncProgressChanged)
    def knowledgeSyncStage(self) -> str:
        return self._knowledge_sync_stage

    @Property(str, notify=selectedCitationChanged)
    def citationTitle(self) -> str:
        return self._citation_title

    @Property(str, notify=selectedCitationChanged)
    def citationPath(self) -> str:
        return self._citation_path

    @Property(str, notify=selectedCitationChanged)
    def citationLocation(self) -> str:
        return self._citation_location

    @Property(str, notify=selectedCitationChanged)
    def citationExcerpt(self) -> str:
        return self._citation_excerpt

    # -- Memory, Tasks, Approvals, Diagnostics properties ------------------

    @Property(bool, notify=memoryChanged)
    def memoryOnlyFlagged(self) -> bool:
        return self._memory_only_flagged

    @Property("QVariantList", notify=memoryChanged)
    def memorySuggestions(self) -> list[dict[str, Any]]:
        return list(self._memory_suggestions)

    @Property(int, notify=memoryChanged)
    def memorySuggestionCount(self) -> int:
        return len(self._memory_suggestions)

    @Property("QVariantList", notify=memoryChanged)
    def entityMerges(self) -> list[dict[str, Any]]:
        return list(self._entity_merges)

    @Property(int, notify=memoryChanged)
    def entityMergeCount(self) -> int:
        return len(self._entity_merges)

    @Property("QVariantList", notify=tasksChanged)
    def tasks(self) -> list[dict[str, Any]]:
        return list(self._tasks)

    @Property("QVariantList", notify=approvalsChanged)
    def approvals(self) -> list[dict[str, Any]]:
        return list(self._approvals)

    @Property(int, notify=approvalsChanged)
    def pendingApprovalCount(self) -> int:
        return sum(1 for a in self._approvals if a.get("status") == "pending")

    @Property(str, notify=codeEditChanged)
    def codeFolder(self) -> str:
        return self._code_folder

    @Property(str, notify=codeEditChanged)
    def codeFolderName(self) -> str:
        return Path(self._code_folder).name or self._code_folder

    @Property(bool, notify=codeEditChanged)
    def codeEditActive(self) -> bool:
        return bool(self._code_run_id)

    @Property(str, notify=codeEditChanged)
    def codeEditStage(self) -> str:
        return self._code_stage

    @Property(str, notify=codeEditChanged)
    def codeEditResult(self) -> str:
        return self._code_result

    @Property("QVariantList", notify=interruptedRunsChanged)
    def interruptedRuns(self) -> list[dict[str, Any]]:
        return list(self._interrupted)

    @Property("QVariantList", notify=diagnosticsChanged)
    def diagnosticsRows(self) -> list[dict[str, str]]:
        return list(self._diagnostics_rows)

    # -- Slots -------------------------------------------------------------

    @Slot()
    def refreshAll(self) -> None:
        self.refreshKnowledge()
        self.refreshMemory()
        self.refreshTasks()
        self.refreshDiagnostics()

    def _rebuild_knowledge_tree(self) -> None:
        folders: list[dict[str, Any]] = []
        tree_rows: list[dict[str, Any]] = []
        for group in self._knowledge_folder_groups:
            expanded = group.name not in self._collapsed_knowledge_folders
            doc_dicts = [
                {
                    "kind": "doc",
                    "folder": group.name,
                    "docPath": d.path,
                    "displayPath": d.display_path,
                    "sectionCount": d.section_count,
                    "flag": d.flag,
                    "flagDetail": d.flag_detail or (f"sha256:{d.sha256_short}" if d.sha256_short else ""),
                }
                for d in group.docs
            ]
            folders.append(
                {
                    "name": group.name,
                    "isRoot": group.is_root,
                    "docCount": len(group.docs),
                    "issueCount": group.issue_count,
                    "expanded": expanded,
                    "docs": doc_dicts,
                }
            )
            tree_rows.append(
                {
                    "kind": "folder",
                    "name": group.name,
                    "isRoot": group.is_root,
                    "docCount": len(group.docs),
                    "issueCount": group.issue_count,
                    "expanded": expanded,
                }
            )
            if expanded:
                tree_rows.extend(doc_dicts)
        self._knowledge_folders = folders
        self._knowledge_tree_rows = tree_rows
        self.knowledgeFoldersChanged.emit()

    @Slot(str)
    def toggleKnowledgeFolder(self, folder_name: str) -> None:
        if folder_name in self._collapsed_knowledge_folders:
            self._collapsed_knowledge_folders.discard(folder_name)
        else:
            self._collapsed_knowledge_folders.add(folder_name)
        self._rebuild_knowledge_tree()

    @Slot()
    def refreshKnowledge(self) -> None:
        if self._context is None or self._context.state is None:
            return
        try:
            snap, docs = load_knowledge_status_and_docs(self._context.state)
            self._knowledge_folder_groups = group_docs_by_top_level_folder(docs)
            valid_names = {g.name for g in self._knowledge_folder_groups}
            self._collapsed_knowledge_folders.intersection_update(valid_names)
            self._rebuild_knowledge_tree()
            self._knowledge_roots = [
                {
                    "path": str(r.get("path") or ""),
                    "label": str(r.get("label") or Path(str(r.get("path") or "")).name or ""),
                    "indexed": bool(r.get("indexed", False)),
                }
                for r in snap.roots
                if r.get("path")
            ]
            if len(self._knowledge_roots) > 1:
                names = [r["label"] for r in self._knowledge_roots]
                self._knowledge_folder_name = f"{len(names)} folders"
                self._knowledge_folder_full = "\n".join(r["path"] for r in self._knowledge_roots)
            elif len(self._knowledge_roots) == 1:
                self._knowledge_folder_name = self._knowledge_roots[0]["label"]
                self._knowledge_folder_full = self._knowledge_roots[0]["path"]
            else:
                raw_root = snap.selected_root or snap.indexed_root
                if raw_root:
                    p = Path(raw_root)
                    self._knowledge_folder_name = p.name or str(p)
                    self._knowledge_folder_full = str(p)
                else:
                    self._knowledge_folder_name = "Not indexed"
                    self._knowledge_folder_full = ""
            self._knowledge_status = snap.status
            self._knowledge_doc_count = snap.document_count
            if snap.last_success:
                self._knowledge_sync_label = f"Synced {format_relative_time(snap.last_success)}"
            else:
                self._knowledge_sync_label = "Not synced yet"
        except Exception:
            self._knowledge_sync_label = "Unavailable"
        self.knowledgeMetaChanged.emit()

    @Slot(str)
    def setKnowledgeSubView(self, view: str) -> None:
        normalized = view.strip().lower()
        if normalized not in ("docs", "search", "citation") or normalized == self._knowledge_subview:
            return
        self._knowledge_subview = normalized
        self.knowledgeSubViewChanged.emit()

    @Slot(str)
    def scheduleKnowledgeSearch(self, query: str) -> None:
        self._pending_search_query = query
        if not query.strip():
            self._search_timer.stop()
            self.searchKnowledge("")
            return
        self._search_timer.start()

    @Slot()
    def _run_pending_knowledge_search(self) -> None:
        self.searchKnowledge(self._pending_search_query)

    @Slot(str)
    def searchKnowledge(self, query: str) -> None:
        self._search_timer.stop()
        self._knowledge_query = query.strip()
        if self._context is None or self._context.state is None:
            return
        if not self._knowledge_query:
            self._retrieval_model.set_hits([])
            return
        try:
            hits = run_knowledge_search(self._context.state, self._knowledge_query, limit=25)
            self._retrieval_model.set_hits(hits)
            if self._knowledge_subview != "search":
                self._knowledge_subview = "search"
                self.knowledgeSubViewChanged.emit()
        except Exception:
            self._retrieval_model.set_hits([])

    @Slot(str, str, str)
    def inspectCitation(self, label: str, target: str, location: str) -> None:
        self._citation_title = label or Path(target).name or "Source"
        self._citation_path = target
        self._citation_location = location
        excerpt = ""
        if self._context is not None and self._context.state is not None and (label or target):
            try:
                hits = run_knowledge_search(self._context.state, label or Path(target).stem, limit=5)
                for h in hits:
                    if not target or target in h.path or Path(target).name in h.path:
                        excerpt = h.body
                        if not self._citation_location:
                            self._citation_location = h.location
                        break
                if not excerpt and hits:
                    excerpt = hits[0].body
            except Exception:
                pass
        self._citation_excerpt = excerpt or f"Source: {target}\nLocation: {location or 'N/A'}"
        self.selectedCitationChanged.emit()
        self.setKnowledgeSubView("citation")

    @Slot()
    def triggerSelectKnowledgeFolder(self) -> None:
        self.selectKnowledgeFolderRequested.emit()

    def _cancel_active_knowledge_sync(self) -> None:
        if self._context is None or not self._active_knowledge_sync_run_id:
            return
        prior_id = self._active_knowledge_sync_run_id
        self._active_knowledge_sync_run_id = None
        try:
            self._context.adapter.cancel_run(prior_id)
        except Exception:
            pass

    @Slot()
    def cancelKnowledgeSync(self) -> None:
        if self._context is None or not self._active_knowledge_sync_run_id:
            return
        self._cancel_active_knowledge_sync()
        # Respect the cancel: wait for the next manual sync before working in the background again.
        self._auto_sync_paused = True
        self._set_sync_progress(False, 0.0, "Canceled")
        self.refreshKnowledge()
        if self._app_state is not None:
            self._app_state.showBanner("Knowledge sync canceled.", "warning")

    @Slot(str)
    def addKnowledgeFolder(self, folder_path: str) -> None:
        cleaned = folder_path.strip()
        if not cleaned or self._context is None or self._context.state is None:
            return
        target = Path(cleaned)
        if not target.is_dir():
            if self._app_state is not None:
                self._app_state.showBanner("Selected knowledge folder does not exist.", "warning")
            return
        kn = Knowledge(self._context.state)
        if not kn.has_syncable_files(target):
            if self._app_state is not None:
                self._app_state.showBanner(
                    f"Nothing to sync — {target.name or str(target)} has 0 files.",
                    "info",
                )
            return
        self._cancel_active_knowledge_sync()
        self._knowledge_status = "syncing"
        self._knowledge_sync_label = "Syncing…"
        self.knowledgeMetaChanged.emit()
        self._set_sync_progress(True, 0.02, f"Starting sync for {target.name or str(target)}…")
        self._auto_sync_paused = False
        handle = self._context.adapter.submit_knowledge_sync(kn, target, add=True)
        self._active_knowledge_sync_run_id = handle.run_id
        if self._app_state is not None:
            self._app_state.showBanner(f"Indexing {target.name}…", "info")

    @Slot(str)
    def removeKnowledgeFolder(self, folder_path: str) -> None:
        cleaned = folder_path.strip()
        if not cleaned or self._context is None or self._context.state is None:
            return
        target = Path(cleaned)
        self._cancel_active_knowledge_sync()
        kn = Knowledge(self._context.state)
        self._knowledge_status = "syncing"
        self._knowledge_sync_label = "Updating…"
        self.knowledgeMetaChanged.emit()
        self._set_sync_progress(True, 0.05, f"Removing {target.name or cleaned}…")
        self._auto_sync_paused = False
        handle = self._context.adapter.submit_knowledge_sync(kn, target, remove=True)
        self._active_knowledge_sync_run_id = handle.run_id
        if self._app_state is not None:
            self._app_state.showBanner(f"Removing {target.name or cleaned}…", "info")

    @Slot(str)
    def setKnowledgeFolder(self, folder_path: str) -> None:
        cleaned = folder_path.strip()
        if not cleaned or self._context is None or self._context.state is None:
            return
        target = Path(cleaned)
        if not target.is_dir():
            if self._app_state is not None:
                self._app_state.showBanner("Selected knowledge folder does not exist.", "warning")
            return
        kn = Knowledge(self._context.state)
        if not kn.has_syncable_files(target):
            if self._app_state is not None:
                self._app_state.showBanner(
                    f"Nothing to sync — {target.name or str(target)} has 0 files.",
                    "info",
                )
            return
        self._cancel_active_knowledge_sync()
        self._knowledge_folder_name = target.name or str(target)
        self._knowledge_folder_full = str(target)
        self._knowledge_status = "syncing"
        self._knowledge_sync_label = "Syncing…"
        self.knowledgeMetaChanged.emit()
        self._set_sync_progress(True, 0.02, f"Starting sync for {target.name or str(target)}…")
        self._auto_sync_paused = False
        handle = self._context.adapter.submit_knowledge_sync(kn, target, select=True)
        self._active_knowledge_sync_run_id = handle.run_id
        if self._app_state is not None:
            self._app_state.showBanner(f"Indexing {target.name}…", "info")

    def autoSyncKnowledge(self) -> bool:
        """Start a quiet background sync. Returns False when it should be asked again later."""
        if self._context is None or self._context.state is None or not self._knowledge_roots:
            return True
        if self._auto_sync_paused or self._context.adapter.controller.active_runs():
            return False
        target = None if len(self._knowledge_roots) > 1 else Path(self._knowledge_folder_full)
        handle = self._context.adapter.submit_knowledge_sync(
            Knowledge(self._context.state), target, journaled=False)
        self._active_knowledge_sync_run_id = self._auto_sync_run_id = handle.run_id
        return True

    @Slot()
    def syncKnowledge(self) -> None:
        if self._context is None or self._context.state is None:
            return
        if not self._knowledge_roots and not self._knowledge_folder_full:
            self.selectKnowledgeFolderRequested.emit()
            return
        kn = Knowledge(self._context.state)
        target = None if len(self._knowledge_roots) > 1 else Path(self._knowledge_folder_full)
        if target is not None and self._knowledge_doc_count == 0 and target.is_dir() and not kn.has_syncable_files(target):
            if self._app_state is not None:
                self._app_state.showBanner(
                    f"Nothing to sync — {self._knowledge_folder_name} has 0 files.",
                    "info",
                )
            return
        self._cancel_active_knowledge_sync()
        self._knowledge_status = "syncing"
        self._knowledge_sync_label = "Syncing…"
        self.knowledgeMetaChanged.emit()
        self._set_sync_progress(True, 0.02, f"Syncing {self._knowledge_folder_name}…")
        self._auto_sync_paused = False
        handle = self._context.adapter.submit_knowledge_sync(kn, target)
        self._active_knowledge_sync_run_id = handle.run_id
        if self._app_state is not None:
            self._app_state.showBanner(f"Syncing {self._knowledge_folder_name}…", "info")

    @Slot()
    def refreshMemory(self) -> None:
        if self._context is None or self._context.state is None:
            return
        try:
            records = load_memory_records(self._context.state, include_forgotten=False)
            self._memory_model.set_records(records)
            self._memory_model.set_filter(self._memory_query, only_flagged=self._memory_only_flagged)
        except Exception:
            self._memory_model.set_records([])
        try:
            self._memory_suggestions = [
                {
                    "suggestionId": int(row["id"]),
                    "memKey": row["key"],
                    "memValue": row["value"],
                    "quote": row["quote"],
                    "replacesKey": row["replaces_key"] or "",
                    "replacesValue": row["replaces_value"] or "",
                    "conflictsText": "; ".join(f"{item['key']}: {item['value']}" for item in row["conflicts"]),
                    "provenance": f"{row['source']}, {row['captured_at'][:16]}",
                }
                for row in Memory(self._context.state).pending()
            ]
        except Exception:
            self._memory_suggestions = []
        try:
            self._entity_merges = [merge_view(row) for row in Entities(self._context.state).pending()]
        except Exception:
            self._entity_merges = []
        self.memoryChanged.emit()

    def _compare_entities(self) -> None:
        """Look for known entities a new name may be, off the UI thread: the embedding model can take a while to load."""
        state = self._context.state if self._context is not None else None
        if state is None:
            return

        def run() -> None:
            try:
                found = Entities(state).compare_new()
            except Exception:  # A failed comparison only means no suggestion this time.
                return
            if found:
                self.memorySuggestionsReady.emit()

        threading.Thread(target=run, name="jarvis-entity-compare", daemon=True).start()

    @Slot(int)
    def acceptEntityMerge(self, merge_id: int) -> None:
        self._decide_merge(merge_id, True)

    @Slot(int)
    def dismissEntityMerge(self, merge_id: int) -> None:
        self._decide_merge(merge_id, False)

    def _decide_merge(self, merge_id: int, accept: bool) -> None:
        if self._context is None or self._context.state is None:
            return
        entities = Entities(self._context.state)
        try:
            if accept:
                result = entities.accept(int(merge_id))
                self._show_banner(f"Merged into {result['name']}.", "info")
            else:
                entities.dismiss(int(merge_id))
        except JarvisError as exc:
            self._show_banner(str(exc), "warning")
        self.refreshMemory()

    @Slot(int, str)
    def acceptMemorySuggestion(self, suggestion_id: int, value: str) -> None:
        """Save a suggestion, with *value* as the edited text when it is not empty."""
        if self._context is None or self._context.state is None:
            return
        try:
            Memory(self._context.state).accept(int(suggestion_id), value.strip() or None)
            message, tone = "Saved to memory. Jarvis uses it from your next message.", "info"
            self._compare_entities()
        except JarvisError as exc:
            message, tone = str(exc), "warning"
        if self._app_state is not None:
            self._app_state.showBanner(message, tone)
        self.refreshMemory()

    @Slot(int)
    def dismissMemorySuggestion(self, suggestion_id: int) -> None:
        if self._context is None or self._context.state is None:
            return
        try:
            Memory(self._context.state).dismiss(int(suggestion_id))
        except JarvisError as exc:
            if self._app_state is not None:
                self._app_state.showBanner(str(exc), "warning")
        self.refreshMemory()

    @Slot(str, result="QVariantMap")
    def explainMemory(self, key: str) -> dict[str, Any]:
        """Why Jarvis holds *key*: the exact source of the fact, with the chat or file to open."""
        if self._context is None or self._context.state is None:
            return {"text": "", "taskId": -1, "path": ""}
        try:
            return explanation_view(Memory(self._context.state).explain(key))
        except JarvisError as exc:
            return {"text": str(exc), "taskId": -1, "path": ""}

    @Slot(str, str, result=bool)
    def saveMemory(self, key: str, value: str) -> bool:
        """Add a fact, or change the one already saved under *key*."""
        if not value.strip():
            self._show_banner("Enter what Jarvis should remember.", "warning")
            return False
        return self._edit_memory(key, value.strip(), "Saved to memory.")

    @Slot(str)
    def forgetMemory(self, key: str) -> None:
        self._edit_memory(key, None, f"Forgot {key}.")

    def _edit_memory(self, key: str, value: str | None, message: str) -> bool:
        if self._context is None or self._context.state is None:
            return False
        name = "_".join(key.strip().lower().split())
        if name and "." not in name:
            name = f"note.{name}"  # stored names need a group; a plain word is fine to type
        try:
            Memory(self._context.state).edit(name, value, "Memory panel")
        except JarvisError as exc:
            self._show_banner(str(exc), "warning")
            return False
        self._show_banner(message, "info")
        self.refreshMemory()
        self._compare_entities()
        return True

    def _show_banner(self, text: str, tone: str) -> None:
        if self._app_state is not None:
            self._app_state.showBanner(text, tone)

    # -- Code edits --------------------------------------------------------

    @Slot()
    def chooseCodeFolder(self) -> None:
        self.selectCodeFolderRequested.emit()

    @Slot(str)
    def setCodeFolder(self, folder: str) -> None:
        if not folder.strip():
            return
        self._code_folder = str(Path(folder.strip()))
        if self._app_state is not None:
            self._app_state.window_layout.update({"code_folder": self._code_folder})
        self.codeEditChanged.emit()

    @Slot(str, result=bool)
    def startCodeEdit(self, goal: str) -> bool:
        """Ask the model for edits to the chosen folder. Nothing is written until the diff is approved."""
        if self._code_run_id:
            return False
        if not goal.strip():
            problem = "Describe the change you want."
        elif not self._code_folder or not Path(self._code_folder).is_dir():
            problem = "Choose the project folder to edit."
        else:
            problem = self._busy_reason()
        if problem:
            self._show_banner(problem, "warning")
            return False
        self._submit_code_edit(goal.strip(), self._code_folder)
        return True

    def _submit_code_edit(self, goal: str, folder: str) -> None:
        self._code_stage, self._code_result = "Starting", ""
        self._code_run_id, self._code_run_folder = uuid4().hex, folder
        self._context.adapter.submit_workspace_flow(
            self._context.config, self._context.state, self._context.runtime, Path(folder), goal,
            run_id=self._code_run_id)
        self.codeEditChanged.emit()

    def follow_code_edit(self, goal: str) -> bool:
        """Start another edit in the folder of the last one, for a message that run did not take."""
        if self._code_run_id or not Path(self._code_run_folder).is_dir() or self._busy_reason():
            return False
        self._submit_code_edit(goal, self._code_run_folder)
        return True

    def _busy_reason(self) -> str:
        """Why a run cannot start now, or an empty string."""
        if self._context is None or self._context.runtime is None:
            return "Local runtime backend is not configured."
        if self._app_state is not None and self._app_state.modelSwitching:
            return "Wait for the model to finish loading, then try again."
        if self._app_state is not None and self._app_state.isStreaming:
            return "Wait for the current reply to finish, or stop it, then try again."
        return ""

    @Slot()
    def stopCodeEdit(self) -> None:
        if self._code_run_id and self._context is not None:
            self._set_code_stage("Stopping")
            self._context.adapter.cancel_run(self._code_run_id)

    def _set_code_stage(self, stage: str) -> None:
        self._code_stage = stage
        self.codeEditChanged.emit()

    def _on_tool_progress(self, event: Any) -> None:
        if self._code_run_id and getattr(event, "run_id", None) == self._code_run_id:
            self._set_code_stage(str(getattr(event, "detail", "") or self._code_stage))

    def _finish_code_edit(self, event: Any, result: str) -> bool:
        if not self._code_run_id or getattr(event, "run_id", None) != self._code_run_id:
            return False
        self._code_run_id, self._code_stage, self._code_result = "", "", result
        self.codeEditChanged.emit()
        self.refreshTasks()
        if self._chat_vm is not None:
            self._chat_vm.refreshHistory()
        return True

    # -- Runs saved by an earlier session or another Jarvis process ---------

    @property
    def _journal(self) -> Any:
        return self._context.adapter.controller.journal if self._context is not None else None

    @Slot()
    def _load_saved_runs(self) -> None:
        if self._journal is not None:
            self._load_interrupted_runs()
            self._load_waiting_approvals()

    def _on_conversation_deleted(self, _task_id: int) -> None:
        self.refreshTasks()
        self._load_saved_runs()

    def _load_waiting_approvals(self) -> None:
        waiting = {item["request_id"]: item for item in self._journal.waiting_permissions()}
        self._approvals = [item for item in self._approvals if not item.get("runId") or item["status"] != "pending"
                           or item["requestId"] in waiting]
        known = {item["requestId"] for item in self._approvals}
        for request_id, item in waiting.items():
            if request_id not in known:
                self._approvals.insert(0, {
                    "requestId": request_id, "tool": item["tool"], "title": item["summary"],
                    "details": item["details"], "status": "pending", "expanded": True, "runId": item["run_id"]})
                if item["artifact"]:
                    self.request_artifacts[request_id] = json.loads(item["artifact"])
        self._approvals_updated()

    def _approvals_updated(self) -> None:
        """Keep every open request and the last answered ones."""
        answered = [item["requestId"] for item in self._approvals if item["status"] != "pending"][20:]
        self._approvals = [item for item in self._approvals if item["requestId"] not in answered]
        listed = {item["requestId"] for item in self._approvals}
        self.request_artifacts = {key: value for key, value in self.request_artifacts.items() if key in listed}
        self.approvalsChanged.emit()

    def _refresh_chat(self, run_id: str) -> None:
        run = self._journal.run(run_id) if self._journal is not None else None
        if self._chat_vm is not None and run is not None and run["task_id"] is not None:
            self._chat_vm.refresh_after(run["task_id"])

    @Slot(object)
    def _on_remote_event(self, event: Any) -> None:
        """Show what a run in another Jarvis process, such as a scheduled jarvis exec, did."""
        if isinstance(event, RunStartedEvent):
            self.refreshTasks()
        elif isinstance(event, PermissionRequestedEvent):
            self._load_saved_runs()
            if any(item["requestId"] == event.request_id for item in self._approvals):
                self._show_banner(f"Waiting for your approval in Artifacts: {event.summary}", "warning")
        elif isinstance(event, PermissionResolvedEvent):
            self._on_permission_resolved(event)
            self._load_saved_runs()
        elif isinstance(event, (RunCompletedEvent, RunCanceledEvent, RunErrorEvent)):
            self.refreshTasks()
            self._load_saved_runs()
            self._refresh_chat(event.run_id)
            if isinstance(event, RunErrorEvent):
                self._show_banner(f"A run outside this window stopped: {event.user_message}", "warning")

    def _answer_saved_request(self, item: dict[str, Any], approved: bool, changes: dict[str, Any] | None) -> None:
        """Record the answer to a request whose process has ended, then continue that run here."""
        problem = self._busy_reason()
        if problem:
            self._show_banner(problem, "warning")
            return
        if self._context.adapter.decide_waiting(item["requestId"], approved, changes) is None:
            self._show_banner("This request was already answered.", "warning")
            self._load_saved_runs()
            return
        item["status"], item["expanded"] = "approved" if approved else "denied", False
        self.approvalsChanged.emit()
        self._continue_run(item["runId"])

    def _continue_run(self, run_id: str) -> None:
        run = self._journal.run(run_id)
        if run is None:
            return
        chat = self._chat_vm if run["kind"] == "turn" else None
        if run["kind"] == "workspace":
            self._code_run_id, self._code_stage, self._code_result = run_id, "Resuming", ""
            self._code_run_folder = run["checkpoint"]["request"]["root"]
            self.codeEditChanged.emit()
        elif run["kind"] == "mail_triage":
            self._triage_run_id = run_id
        elif chat is not None:
            chat.openConversation(run["task_id"])
            chat.append_user_message(run["checkpoint"]["request"]["prompt"], run["turn_id"])
        try:
            self._context.adapter.continue_run(
                run_id, config=self._context.config, turns=self._context.turns, runtime=self._context.runtime)
        except JarvisError as exc:
            self._show_banner(str(exc), "warning")
            if run["kind"] == "workspace":
                self._code_run_id = self._code_stage = ""
                self.codeEditChanged.emit()
            elif chat is not None:
                chat.openConversation(run["task_id"])
        self._load_saved_runs()

    def _load_interrupted_runs(self) -> None:
        titles = {task["taskId"]: task["goal"] for task in self._tasks}
        kinds = {"turn": "Reply", "screen_review": "Screen review", "workspace": "Code edit",
                 "knowledge_sync": "Knowledge sync", "tool": "Tool action", "mail_triage": "Mail triage"}
        rows: list[dict[str, Any]] = []
        for run in self._journal.interrupted_runs():
            folder = str((run.checkpoint or {}).get("folder") or "")
            resumable = bool(run.can_resume and (run.durable or run.kind == "knowledge_sync" and folder))
            if resumable:
                detail = "Continues after the last finished step." if run.durable else "Safe to run again."
            elif run.side_effect_committed:
                detail = "It may have changed something before Jarvis closed. Check before you repeat it."
            else:
                detail = "It did not finish. Ask again to get an answer."
            subject = titles.get(run.task_id) or ("" if folder == "None" else Path(folder).name)
            kind = kinds.get(run.kind, run.kind)
            if subject == kind:
                subject = ""
            rows.append({
                "runId": run.run_id,
                "taskId": -1 if run.task_id is None else int(run.task_id),
                "title": f"{kind}: {subject}" if subject else kind,
                "detail": detail,
                "canResume": resumable,
            })
        self._interrupted = rows
        self.interruptedRunsChanged.emit()

    @Slot(str)
    def dismissInterruptedRun(self, run_id: str) -> None:
        try:
            self._journal.dismiss_run(run_id)
        except JarvisError as exc:
            self._show_banner(str(exc), "warning")
        self._load_interrupted_runs()

    @Slot(str)
    def resumeInterruptedRun(self, run_id: str) -> None:
        run = self._journal.run(run_id) if self._journal is not None else None
        if run is None:
            return
        if run["durable"]:
            problem = self._busy_reason()
            if problem:
                self._show_banner(problem, "warning")
            else:
                self._continue_run(run_id)
            return
        try:
            self._context.adapter.resume_interrupted_run(run_id, self._resume_sync)
        except JarvisError as exc:
            self._show_banner(str(exc), "warning")
        self._load_interrupted_runs()

    def _resume_sync(self, run: Any) -> Any:
        checkpoint = run.checkpoint or {}
        folder = str(checkpoint.get("folder") or "")
        if run.kind != "knowledge_sync" or not folder:
            raise JarvisError("This work cannot be resumed.")
        self._cancel_active_knowledge_sync()
        self._auto_sync_paused = False
        self._set_sync_progress(True, 0.02, "Resuming sync…")
        handle = self._context.adapter.submit_knowledge_sync(
            Knowledge(self._context.state),
            None if folder == "None" else Path(folder),  # "None" stands for every chosen folder
            select=bool(checkpoint.get("select")), add=bool(checkpoint.get("add")),
            remove=bool(checkpoint.get("remove")))
        self._active_knowledge_sync_run_id = handle.run_id
        return handle

    # -- Diagnostics report ------------------------------------------------

    @Slot()
    def requestDiagnosticsExport(self) -> None:
        if self._context is not None:
            name = f"jarvis-diagnostics-{datetime.now():%Y%m%d-%H%M%S}.zip"
            self.exportDiagnosticsRequested.emit(str(Path.home() / name))

    def exportDiagnostics(self, path: str) -> None:
        """Write a zip to attach to a bug report, with chat and document text removed."""
        ctx = self._context
        try:
            report = export_diagnostic_bundle(
                Path(path), config=ctx.config, state=ctx.state, governor=ctx.governor,
                recovery_report=ctx.adapter.last_recovery_report)
        except (JarvisError, OSError, ValueError) as exc:
            self._show_banner(f"The report could not be saved: {exc}", "danger")
            return
        self._show_banner(f"Saved {report.output_path.name}. Chat and document text was left out.", "info")

    @Slot(str)
    def setMemoryQuery(self, query: str) -> None:
        self._memory_query = query
        self._memory_model.set_filter(self._memory_query, only_flagged=self._memory_only_flagged)
        self.memoryChanged.emit()

    @Slot(bool)
    def setMemoryOnlyFlagged(self, flagged: bool) -> None:
        self._memory_only_flagged = bool(flagged)
        self._memory_model.set_filter(self._memory_query, only_flagged=self._memory_only_flagged)
        self.memoryChanged.emit()

    @Slot()
    def refreshTasks(self) -> None:
        if self._context is None or self._context.state is None:
            return
        try:
            rows = self._context.state.list_tasks()
            out: list[dict[str, Any]] = []
            for r in reversed(rows[-40:]):
                out.append(
                    {
                        "taskId": int(r["id"]),
                        "goal": str(r.get("goal") or f"Task #{r['id']}"),
                        "role": str(r.get("role") or "admin"),
                        "status": str(r.get("status") or "active"),
                    }
                )
            self._tasks = out
        except Exception:
            self._tasks = []
        self.tasksChanged.emit()

    @Slot()
    def refreshDiagnostics(self) -> None:
        rows: list[dict[str, str]] = []
        if self._context is not None:
            cfg = self._context.config
            registry = getattr(self._context, "model_registry", None)
            rows.append({"label": "Backend", "value": str(getattr(cfg, "backend", "llama"))})
            if registry is not None:
                try:
                    active = registry.active_profile
                    caps = active.effective_capabilities()
                    rows.append({"label": "Active Model", "value": str(active.name)})
                    rows.append({"label": "Architecture", "value": "MoE" if active.is_moe else "Dense"})
                    running = getattr(getattr(self._context, "model_switcher", None), "running_profile", None)
                    tuning = (running if running is not None and running.id == active.id else active).tuning
                    context_value = f"{int(tuning.context_length)} tok"
                    if tuning.context_length < active.tuning.context_length:
                        context_value += f" (lowered from {int(active.tuning.context_length)})"
                    rows.append({"label": "Context Window", "value": context_value})
                    kv_k, kv_v = tuning.kv_cache_k, tuning.kv_cache_v
                    rows.append({"label": "KV Cache", "value": kv_k if kv_k == kv_v else f"{kv_k}/{kv_v}"})
                    if active.quant:
                        rows.append({"label": "Quantization", "value": active.quant})
                    cap_tags: list[str] = []
                    if caps.vision:
                        cap_tags.append("Vision")
                    if caps.thinking_mode:
                        cap_tags.append("Thinking")
                    if caps.tool_calling:
                        cap_tags.append("Tools")
                    rows.append({"label": "Capabilities", "value": ", ".join(cap_tags) or "Text"})
                except Exception:
                    model_val = str(getattr(cfg, "model", "") or "")
                    if model_val:
                        rows.append({"label": "Model", "value": model_val})
            else:
                model_val = str(getattr(cfg, "model", "") or "")
                if model_val:
                    rows.append({"label": "Model", "value": model_val})
            rows.append({"label": "Project", "value": str(getattr(cfg, "project", "default"))})
            gov = self._context.governor
            if gov is not None:
                profile = getattr(gov, "active_profile", None)
                if profile is not None and registry is None:
                    rows.append({"label": "Profile", "value": str(getattr(profile, "label", profile.id))})
                    quant_val = str(getattr(profile, "quant", "") or "")
                    if quant_val:
                        rows.append({"label": "Quantization", "value": quant_val})
                    rows.append({"label": "Context Window", "value": f"{getattr(profile, 'context_size', 4096)} tok"})
                hw = getattr(gov, "hardware", None)
                if hw is not None:
                    gpu_name = str(getattr(hw, "gpu_name", "") or "CPU only")
                    rows.append({"label": "Hardware", "value": gpu_name})
                    total_vram = int(getattr(hw, "total_vram_mib", 0) or 0)
                    free_vram = int(getattr(hw, "free_vram_mib", 0) or 0)
                    if total_vram > 0:
                        rows.append(
                            {
                                "label": "VRAM",
                                "value": f"{(total_vram - free_vram) / 1024:.1f} / {total_vram / 1024:.1f} GB",
                            }
                        )
                    ram_avail = int(getattr(hw, "ram_available_mib", 0) or 0)
                    ram_total = int(getattr(hw, "ram_total_mib", 0) or 0)
                    if ram_total > 0:
                        rows.append(
                            {
                                "label": "System RAM",
                                "value": f"{ram_avail / 1024:.1f} GB free / {ram_total / 1024:.1f} GB",
                            }
                        )
            dumps = request_dump_summary(cfg)
            rows.append({
                "label": "Request dumps",
                "value": (f"On, {dumps['files']} of {dumps['keep']} kept in {dumps['folder']}"
                          if dumps["dump_requests"] else f"Off. Folder: {dumps['folder']}"),
            })
        self._diagnostics_rows = rows
        self.diagnosticsChanged.emit()

    @Slot(object)
    def _on_permission_requested(self, event: Any) -> None:
        req_id = str(getattr(event, "request_id", "") or "")
        if not req_id:
            return
        entry = {
            "requestId": req_id,
            "tool": str(getattr(event, "tool", "") or "action"),
            "title": str(getattr(event, "summary", "") or getattr(event, "tool", "") or "Approval Required"),
            "details": str(getattr(event, "details", "") or ""),
            "status": "pending",
            "expanded": True,
        }
        self._approvals = [a for a in self._approvals if a["requestId"] != req_id]
        self._approvals.insert(0, entry)
        if getattr(event, "artifact", None):
            self.request_artifacts[req_id] = event.artifact
        self._approvals_updated()
        self.requestArrived.emit(req_id, str(getattr(event, "turn_id", "") or ""))

    @Slot(object)
    def _on_permission_resolved(self, event: Any) -> None:
        req_id = str(getattr(event, "request_id", "") or "")
        decision = str(getattr(event, "decision", "denied") or "denied")
        changed = False
        for item in self._approvals:
            if item["requestId"] == req_id:
                item["status"] = decision
                item["expanded"] = False
                changed = True
        if changed:
            self.approvalsChanged.emit()

    def _saved_request(self, request_id: str) -> dict[str, Any] | None:
        return next((item for item in self._approvals if item["requestId"] == request_id and item.get("runId")
                     and item["status"] == "pending"), None)

    def answer_request(self, request_id: str, approved: bool, changes: dict[str, Any] | None = None) -> None:
        """changes is what the user edited or left out of the request's artifact."""
        if (saved := self._saved_request(request_id)) is not None:
            self._answer_saved_request(saved, approved, changes)
        elif self._context is None or not request_id:
            return
        elif approved:
            self._context.adapter.approve_permission(request_id, "", changes)
        else:
            self._context.adapter.deny_permission(request_id)

    @Slot(str)
    def approveRequest(self, request_id: str) -> None:
        self.answer_request(request_id, True)

    @Slot(str)
    def rejectRequest(self, request_id: str) -> None:
        self.answer_request(request_id, False)


EXPLAIN_CHARS = 4000
KIND_NAMES = {"user": "you", "project": "project", "organization": "organization", "contact": "contact",
              "other": "new name"}


def merge_view(row: dict[str, Any]) -> dict[str, Any]:
    """A merge suggestion for the Memory panel: which name may be which entity, and how alike they are."""
    same = row["alias"] == row["similar_to"]
    return {
        "mergeId": int(row["id"]),
        "entityName": row["entity_name"],
        "entityKind": KIND_NAMES.get(row["entity_kind"], row["entity_kind"]),
        "intoName": row["into_name"],
        "intoKind": KIND_NAMES.get(row["into_kind"], row["into_kind"]),
        "reason": (f"Both are called “{row['alias']}”" if same else
                   f"“{row['alias']}” is like “{row['similar_to']}” ({round(row['similarity'] * 100)}% similar)"),
    }
_CHECKS = {
    "turn": {"changed": "That message was edited after Jarvis read it.", "missing": "That chat turn no longer exists."},
    "file": {"changed": "The file has changed since then.", "missing": "The file is no longer there."},
    "edit": {"changed": "That objective's staged facts have changed since.", "missing": "That objective was deleted."},
}


def explanation_view(result: dict[str, Any]) -> dict[str, Any]:
    """Plain text for the Memory panel from Memory.explain(), with the chat or file the newest source opens."""
    lines, task_id, path = [], -1, ""
    for source in result["sources"]:
        kind, when = source["kind"], str(source["captured_at"])[:16]
        if kind == "turn":
            lines.append(f"From {source['label']}, {when}.")
            if source.get("quote"):
                lines.append(f"Quote: “{source['quote']}”")
            if source.get("text"):
                text = source["text"]
                lines.append("You said: “" + (text if len(text) <= EXPLAIN_CHARS else text[:EXPLAIN_CHARS] + "…") + "”")
            task_id = source["task_id"] if source.get("task_id") is not None else task_id
        elif kind == "file":
            lines.append(f"From the file {source['path']}, read {when}.")
            path = source["path"] if source["check"] != "missing" else path
        elif kind == "email":
            lines.append(f"From the Fastmail message {source['message_id']}, read {when}.")
        elif source.get("task_id") is not None:
            lines.append(f"You staged it on objective {source['task_id']}, {when}.")
        else:
            lines.append(f"You saved it yourself ({source['note']}), {when}.")
        note = _CHECKS.get(kind, {}).get(source["check"])
        if note:
            lines.append(note)
    if result["status"] == "conflict":
        lines.insert(0, "These sources disagree:")
    return {"text": "\n".join(lines), "taskId": task_id, "path": path}
