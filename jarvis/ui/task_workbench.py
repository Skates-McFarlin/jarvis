"""Task & Agent Workbench panel for the PySide6 secondary workspace drawer.

Strictly renders a live projection of real `ToolFlow`, `Runtime`, `State`,
`RunJournal`, and `QtRuntimeAdapter` events—zero duplicate UI-owned task state
machines, zero fabricated states, zero inline `setStyleSheet()` calls.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from PySide6.QtCore import Qt, QTimer, Signal, Slot
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QListWidgetItem,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ..config import JarvisError
from ..knowledge import Knowledge
from ..qt_adapter import QtRuntimeAdapter
from ..recovery import RecoveredRun, RecoveryReport
from ..runtime_events import RuntimeEvent
from ..tool_schema import TOOLS
from .primitives import (
    CollapsibleDrawer,
    IconButton,
    JarvisBadge,
    JarvisBanner,
    JarvisButton,
    JarvisEmptyState,
    JarvisLabel,
    JarvisListWidget,
    JarvisTextEdit,
)
from .task_workbench_model import (
    OPERATION_STAGE_ICONS,
    OPERATION_STAGE_TONES,
    OperationStage,
    TaskWorkbenchProjector,
    WorkbenchArtifact,
    WorkbenchError,
    WorkbenchOperation,
    WorkbenchPermission,
    WorkbenchRunSnapshot,
)
from .theme import ThemeManager, repolish
from .turn_elements import ArtifactCard

_STAGE_ORDER: tuple[OperationStage, ...] = ("Planned", "Proposed", "Executed", "Verified")


class TaskAgentWorkbench(QFrame):
    """Secondary workspace panel projecting real agent/task runs, permissions, and recovery."""

    artifact_opened = Signal(object)  # emits ArtifactCard
    approval_resolved = Signal(str, bool)  # emits (request_id, approved)
    run_cancel_requested = Signal(str)  # emits run_id
    run_recovery_requested = Signal(str)  # emits run_id
    run_recovered = Signal(str, object)  # emits (run_id, executor_result)
    attention_changed = Signal(int, int)  # emits (active_count, attention_count)

    def __init__(
        self,
        adapter: QtRuntimeAdapter,
        *,
        state_provider: Callable[[], Any | None] | None = None,
        tool_flow_provider: Callable[[], Any | None] | None = None,
        recovery_executor: Callable[[RecoveredRun], Any] | None = None,
        theme_manager: ThemeManager | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._adapter = adapter
        self._state_provider = state_provider
        self._tool_flow_provider = tool_flow_provider
        self._recovery_executor = recovery_executor
        self._theme_manager = theme_manager
        self._projector = TaskWorkbenchProjector()
        self._snapshots: tuple[WorkbenchRunSnapshot, ...] = ()
        self._selected_run_id: str | None = None
        self._task_filter: int | None = None
        self._user_pinned_selection: bool = False
        self._pending_approval_buttons: dict[str, tuple[JarvisButton, JarvisButton]] = {}

        self.setProperty("jarvisPrimitive", "taskWorkbench")
        self.setAccessibleName("Task and Agent Workbench")
        self.setAccessibleDescription(
            "Live projection of Jarvis runtime tasks, tool operations, permission gates, errors, and recovery."
        )

        # Lightweight elapsed-time refresh timer active ONLY while at least one run is live.
        self._elapsed_timer = QTimer(self)
        self._elapsed_timer.setInterval(500)
        self._elapsed_timer.timeout.connect(self._on_elapsed_tick)

        self._build_ui()
        self._connect_adapter()

        if self._adapter.last_recovery_report is not None:
            self._projector.set_recovery_report(self._adapter.last_recovery_report)
        self.refresh()

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        # Header row: live summary + refresh
        header_row = QHBoxLayout()
        header_row.setContentsMargins(0, 0, 0, 0)
        header_row.setSpacing(6)

        self.summary_label = JarvisLabel(
            "Agent runs",
            role="secondary",
            accessible_name="Workbench run summary",
            parent=self,
        )
        header_row.addWidget(self.summary_label, 1)

        self.active_count_badge = JarvisBadge(
            "0 active",
            tone="neutral",
            accessible_name="Active runs count",
            parent=self,
        )
        header_row.addWidget(self.active_count_badge)

        self.refresh_button = IconButton(
            "refresh",
            accessible_name="Refresh task workbench",
            accessible_description="Reload persisted workflow runs, tool events, and recovery state",
            tooltip="Refresh workbench",
            theme_manager=self._theme_manager,
            parent=self,
        )
        self.refresh_button.clicked.connect(self.refresh)
        header_row.addWidget(self.refresh_button)
        root.addLayout(header_row)

        # Crash/interruption recovery banner (hidden until interrupted runs exist)
        self.recovery_banner = JarvisBanner(
            "Interrupted runs detected",
            "",
            tone="warning",
            dismissible=False,
            theme_manager=self._theme_manager,
            accessible_name="Crash recovery notice",
            parent=self,
        )
        self.recovery_banner.setVisible(False)
        root.addWidget(self.recovery_banner)

        # Inline error/feedback banner for recovery or permission actions
        self.action_banner = JarvisBanner(
            "",
            "",
            tone="danger",
            dismissible=True,
            theme_manager=self._theme_manager,
            accessible_name="Workbench action notice",
            parent=self,
        )
        self.action_banner.setVisible(False)
        root.addWidget(self.action_banner)

        # Runs list
        self.runs_list = JarvisListWidget(
            accessible_name="Runtime tasks and agent runs",
            accessible_description="Select a run to inspect operations, approvals, errors, and artifacts",
            parent=self,
        )
        self.runs_list.setMaximumHeight(170)
        self.runs_list.setMinimumHeight(88)
        self.runs_list.currentRowChanged.connect(self._on_run_row_changed)
        root.addWidget(self.runs_list)

        # Empty state (visible when no runs/tasks exist)
        self.empty_state = JarvisEmptyState(
            "No agent runs yet",
            "Runtime tasks, tool proposals, approval gates, and recovery checkpoints will appear here automatically.",
            icon_name="tasks",
            theme_manager=self._theme_manager,
            accessible_name="Empty task workbench",
            parent=self,
        )
        root.addWidget(self.empty_state, 1)

        # Scrollable detail pane for selected run
        self.detail_scroll = QScrollArea(self)
        self.detail_scroll.setWidgetResizable(True)
        self.detail_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.detail_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.detail_scroll.setAccessibleName("Selected run details")

        self.detail_container = QWidget(self.detail_scroll)
        self.detail_container.setProperty("surface", "canvas")
        self._detail_layout = QVBoxLayout(self.detail_container)
        self._detail_layout.setContentsMargins(2, 4, 2, 8)
        self._detail_layout.setSpacing(8)

        # Detail header card
        self.detail_header = QFrame(self.detail_container)
        self.detail_header.setProperty("jarvisRole", "workbenchCard")
        dh_layout = QVBoxLayout(self.detail_header)
        dh_layout.setContentsMargins(10, 10, 10, 10)
        dh_layout.setSpacing(6)

        top_line = QHBoxLayout()
        top_line.setContentsMargins(0, 0, 0, 0)
        top_line.setSpacing(6)

        self.detail_title = JarvisLabel("", role="section", word_wrap=True, parent=self.detail_header)
        top_line.addWidget(self.detail_title, 1)

        self.detail_state_badge = JarvisBadge(
            "Queued",
            tone="neutral",
            accessible_name="Run state",
            parent=self.detail_header,
        )
        top_line.addWidget(self.detail_state_badge)
        dh_layout.addLayout(top_line)

        meta_line = QHBoxLayout()
        meta_line.setContentsMargins(0, 0, 0, 0)
        meta_line.setSpacing(8)

        self.detail_meta_label = JarvisLabel("", role="caption", word_wrap=True, parent=self.detail_header)
        meta_line.addWidget(self.detail_meta_label, 1)

        self.detail_elapsed_label = JarvisLabel("—", role="mono", parent=self.detail_header)
        self.detail_elapsed_label.setAccessibleName("Elapsed time")
        meta_line.addWidget(self.detail_elapsed_label)
        dh_layout.addLayout(meta_line)

        self.detail_phase_label = JarvisLabel("", role="secondary", word_wrap=True, parent=self.detail_header)
        dh_layout.addWidget(self.detail_phase_label)

        self.detail_idempotency_label = JarvisLabel("", role="mono", word_wrap=True, parent=self.detail_header)
        self.detail_idempotency_label.setVisible(False)
        dh_layout.addWidget(self.detail_idempotency_label)

        # Action controls row: Cancel + Recover/Resume
        controls_row = QHBoxLayout()
        controls_row.setContentsMargins(0, 2, 0, 0)
        controls_row.setSpacing(6)

        self.cancel_run_button = JarvisButton(
            "Cancel run",
            variant="danger",
            size="sm",
            icon_name="stop",
            theme_manager=self._theme_manager,
            accessible_name="Cancel selected run",
            accessible_description="Cooperatively cancel the active runtime task",
            parent=self.detail_header,
        )
        self.cancel_run_button.clicked.connect(self._on_cancel_clicked)
        self.cancel_run_button.setVisible(False)
        controls_row.addWidget(self.cancel_run_button)

        self.recover_run_button = JarvisButton(
            "Recover run",
            variant="primary",
            size="sm",
            icon_name="refresh",
            theme_manager=self._theme_manager,
            accessible_name="Recover interrupted run",
            accessible_description="Resume this interrupted run only if marked safely resumable and idempotent",
            parent=self.detail_header,
        )
        self.recover_run_button.clicked.connect(self._on_recover_clicked)
        self.recover_run_button.setVisible(False)
        controls_row.addWidget(self.recover_run_button)

        controls_row.addStretch(1)
        dh_layout.addLayout(controls_row)

        self.recovery_reason_label = JarvisLabel("", role="caption", word_wrap=True, parent=self.detail_header)
        self.recovery_reason_label.setVisible(False)
        dh_layout.addWidget(self.recovery_reason_label)

        self._detail_layout.addWidget(self.detail_header)

        # Dynamic sections container (Approvals, Operations by stage, Errors, Artifacts)
        self._approvals_host = QWidget(self.detail_container)
        self._approvals_layout = QVBoxLayout(self._approvals_host)
        self._approvals_layout.setContentsMargins(0, 0, 0, 0)
        self._approvals_layout.setSpacing(6)
        self._detail_layout.addWidget(self._approvals_host)

        self._operations_host = QWidget(self.detail_container)
        self._operations_layout = QVBoxLayout(self._operations_host)
        self._operations_layout.setContentsMargins(0, 0, 0, 0)
        self._operations_layout.setSpacing(6)
        self._detail_layout.addWidget(self._operations_host)

        self._errors_host = QWidget(self.detail_container)
        self._errors_layout = QVBoxLayout(self._errors_host)
        self._errors_layout.setContentsMargins(0, 0, 0, 0)
        self._errors_layout.setSpacing(6)
        self._detail_layout.addWidget(self._errors_host)

        self._artifacts_host = QWidget(self.detail_container)
        self._artifacts_layout = QVBoxLayout(self._artifacts_host)
        self._artifacts_layout.setContentsMargins(0, 0, 0, 0)
        self._artifacts_layout.setSpacing(6)
        self._detail_layout.addWidget(self._artifacts_host)

        self._detail_layout.addStretch(1)
        self.detail_scroll.setWidget(self.detail_container)
        root.addWidget(self.detail_scroll, 1)

        repolish(self)
        repolish(self.detail_header)

    def _connect_adapter(self) -> None:
        self._adapter.event_received.connect(self._on_runtime_event)
        self._adapter.recovery_completed.connect(self._on_recovery_completed)

    # ------------------------------------------------------------------
    # Public inspection & configuration API
    # ------------------------------------------------------------------
    @property
    def projector(self) -> TaskWorkbenchProjector:
        return self._projector

    @property
    def snapshots(self) -> tuple[WorkbenchRunSnapshot, ...]:
        return self._snapshots

    def selected_snapshot(self) -> WorkbenchRunSnapshot | None:
        if self._selected_run_id is None:
            return None
        for snap in self._snapshots:
            if snap.run_id == self._selected_run_id:
                return snap
        return None

    def snapshot_for(self, run_id: str) -> WorkbenchRunSnapshot | None:
        for snap in self._snapshots:
            if snap.run_id == run_id:
                return snap
        return None

    def select_run(self, run_id: str, *, pin: bool = True) -> bool:
        for idx, snap in enumerate(self._snapshots):
            if snap.run_id == run_id:
                self._selected_run_id = run_id
                self._user_pinned_selection = pin
                self.runs_list.blockSignals(True)
                self.runs_list.setCurrentRow(idx)
                self.runs_list.blockSignals(False)
                self._render_selected_detail(snap)
                return True
        return False

    def set_task_filter(self, task_id: int | None) -> None:
        self._task_filter = task_id
        self.refresh()

    def set_recovery_executor(self, executor: Callable[[RecoveredRun], Any] | None) -> None:
        self._recovery_executor = executor

    def reset_for_project_switch(self) -> None:
        self._projector.clear()
        self._selected_run_id = None
        self._task_filter = None
        self._user_pinned_selection = False
        self.action_banner.setVisible(False)
        self.refresh()

    def invoke_tool_action(
        self,
        tool_name: str,
        raw_args: str,
        *,
        task_id: int,
        intent_id: str | None = None,
        idempotency_key: str | None = None,
        summary: str = "",
    ) -> Any:
        """Route a tool invocation strictly through ToolFlow + QtRuntimeAdapter permission gates."""
        if tool_name not in TOOLS:
            raise JarvisError(f"Unknown tool: {tool_name}")
        tool_flow = self._tool_flow_provider() if self._tool_flow_provider is not None else None
        if tool_flow is None:
            raise JarvisError("ToolFlow is not available in the current context.")
        spec = TOOLS[tool_name]
        # Never skip permission gates for writes or explicit/consequential operations.
        require_permission = bool(spec.writes or spec.explicit)
        return self._adapter.submit_tool_action(
            tool_flow,
            task_id,
            tool_name,
            raw_args,
            intent_id=intent_id,
            idempotency_key=idempotency_key,
            require_permission=require_permission,
            summary=summary or f"{tool_name.replace('_', ' ').title()}: {spec.description}",
        )

    # ------------------------------------------------------------------
    # Live event & state projection
    # ------------------------------------------------------------------
    @Slot(object)
    def _on_runtime_event(self, event: RuntimeEvent) -> None:
        run_id = self._projector.record_event(event)
        if not self._user_pinned_selection:
            self._selected_run_id = run_id
        self.refresh()

    @Slot(object)
    def _on_recovery_completed(self, report: RecoveryReport) -> None:
        self._projector.set_recovery_report(report)
        self.refresh()

    @Slot()
    def _on_elapsed_tick(self) -> None:
        if not any(s.is_active for s in self._snapshots):
            self._elapsed_timer.stop()
            return
        self.refresh()

    @Slot()
    def refresh(self) -> tuple[WorkbenchRunSnapshot, ...]:
        """Re-project all snapshots from real RuntimeEvents + State + active RunHandles."""
        state = self._state_provider() if self._state_provider is not None else None
        active_runs = self._adapter.active_runs()
        self._snapshots = self._projector.project(
            state=state,
            active_runs=active_runs,
            task_filter=self._task_filter,
        )

        # Manage elapsed-time ticker strictly when active runs exist.
        has_active = any(s.is_active for s in self._snapshots)
        if has_active and not self._elapsed_timer.isActive():
            self._elapsed_timer.start()
        elif not has_active and self._elapsed_timer.isActive():
            self._elapsed_timer.stop()

        self._render_summary()
        self._render_recovery_banner()
        self._render_runs_list()

        selected = self.selected_snapshot()
        if selected is None and self._snapshots:
            selected = self._pick_default_snapshot(self._snapshots)
            self._selected_run_id = selected.run_id
            self._sync_list_selection(selected.run_id)

        has_runs = bool(self._snapshots)
        self.runs_list.setVisible(has_runs)
        self.detail_scroll.setVisible(has_runs and selected is not None)
        self.empty_state.setVisible(not has_runs)

        if selected is not None:
            self._render_selected_detail(selected)

        return self._snapshots

    @staticmethod
    def _pick_default_snapshot(snapshots: tuple[WorkbenchRunSnapshot, ...]) -> WorkbenchRunSnapshot:
        for snap in snapshots:
            if snap.state == "Awaiting Approval":
                return snap
        for snap in snapshots:
            if snap.is_active:
                return snap
        for snap in snapshots:
            if snap.state == "Interrupted" and snap.can_resume:
                return snap
        return snapshots[0]

    def _render_summary(self) -> None:
        active_count = sum(1 for s in self._snapshots if s.state in {"Queued", "Running", "Awaiting Approval"})
        pending_approvals = sum(len(s.pending_permissions) for s in self._snapshots)
        interrupted_count = sum(1 for s in self._snapshots if s.state == "Interrupted")
        attention_count = pending_approvals + interrupted_count

        total = len(self._snapshots)
        self.summary_label.setText(f"{total} run{'s' if total != 1 else ''}")

        if pending_approvals > 0:
            self.active_count_badge.setText(f"{pending_approvals} awaiting approval")
            self.active_count_badge.set_tone("warning")
        elif active_count > 0:
            self.active_count_badge.setText(f"{active_count} active")
            self.active_count_badge.set_tone("accent")
        elif interrupted_count > 0:
            self.active_count_badge.setText(f"{interrupted_count} interrupted")
            self.active_count_badge.set_tone("warning")
        else:
            self.active_count_badge.setText("Idle")
            self.active_count_badge.set_tone("neutral")

        self.attention_changed.emit(active_count, attention_count)

    def _render_recovery_banner(self) -> None:
        interrupted = [s for s in self._snapshots if s.state == "Interrupted"]
        if not interrupted:
            self.recovery_banner.setVisible(False)
            return
        resumable = [s for s in interrupted if s.can_resume]
        blocked = [s for s in interrupted if not s.can_resume]
        parts: list[str] = []
        if resumable:
            parts.append(f"{len(resumable)} safely resumable")
        if blocked:
            parts.append(f"{len(blocked)} require manual inspection (non-resumable or side-effect started)")
        self.recovery_banner.set_message(
            f"{len(interrupted)} interrupted run{'s' if len(interrupted) != 1 else ''}",
            " · ".join(parts),
            tone="warning",
        )
        self.recovery_banner.setVisible(True)

    def _render_runs_list(self) -> None:
        self.runs_list.blockSignals(True)
        self.runs_list.clear()
        selected_row = -1
        for idx, snap in enumerate(self._snapshots):
            label = f"[{snap.state}] {snap.title}"
            if snap.elapsed_label != "—":
                label = f"{label}  ·  {snap.elapsed_label}"
            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, snap.run_id)
            item.setToolTip(f"{snap.title}\nState: {snap.state}\nKind: {snap.kind}\nRun: {snap.run_id}")
            self.runs_list.addItem(item)
            if snap.run_id == self._selected_run_id:
                selected_row = idx
        if selected_row >= 0:
            self.runs_list.setCurrentRow(selected_row)
        self.runs_list.blockSignals(False)

    def _sync_list_selection(self, run_id: str) -> None:
        self.runs_list.blockSignals(True)
        for idx in range(self.runs_list.count()):
            item = self.runs_list.item(idx)
            if item is not None and item.data(Qt.ItemDataRole.UserRole) == run_id:
                self.runs_list.setCurrentRow(idx)
                break
        self.runs_list.blockSignals(False)

    @Slot(int)
    def _on_run_row_changed(self, row: int) -> None:
        if row < 0 or row >= len(self._snapshots):
            return
        snap = self._snapshots[row]
        self._selected_run_id = snap.run_id
        self._user_pinned_selection = True
        self._render_selected_detail(snap)

    # ------------------------------------------------------------------
    # Detail rendering
    # ------------------------------------------------------------------
    @staticmethod
    def _clear_layout(layout: QVBoxLayout) -> None:
        while layout.count():
            item = layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()

    def _render_selected_detail(self, snap: WorkbenchRunSnapshot) -> None:
        self.detail_title.setText(snap.title)
        self.detail_state_badge.setText(snap.state)
        self.detail_state_badge.set_tone(snap.state_tone)  # type: ignore[arg-type]
        self.detail_state_badge.setAccessibleName(f"Task state: {snap.state}")

        meta_parts = [f"Kind: {snap.kind}"]
        if snap.task_id is not None:
            meta_parts.append(f"Task #{snap.task_id}")
        meta_parts.append(f"Run {snap.run_id[:10]}")
        self.detail_meta_label.setText(" · ".join(meta_parts))
        self.detail_elapsed_label.setText(snap.elapsed_label)

        self.detail_phase_label.setText(snap.phase_detail or snap.outcome_text or "")
        self.detail_phase_label.setVisible(bool(snap.phase_detail or snap.outcome_text))

        if snap.idempotency_key:
            self.detail_idempotency_label.setText(f"Idempotency key: {snap.idempotency_key}")
            self.detail_idempotency_label.setVisible(True)
        else:
            self.detail_idempotency_label.setVisible(False)

        # Cancel button: active runs only
        self.cancel_run_button.setVisible(snap.can_cancel)
        self.cancel_run_button.setEnabled(snap.can_cancel)

        # Recover button: shown for Interrupted runs, enabled STRICTLY when can_resume is True
        is_interrupted = snap.state == "Interrupted"
        self.recover_run_button.setVisible(is_interrupted)
        self.recover_run_button.setEnabled(snap.can_resume)
        if is_interrupted:
            if snap.can_resume:
                self.recover_run_button.setToolTip("Resume this interrupted idempotent run via RunJournal")
                self.recovery_reason_label.setText(snap.resume_blocked_reason or "Eligible for safe recovery.")
            else:
                reason = snap.resume_blocked_reason or "Recovery disabled: run is not marked resumable."
                self.recover_run_button.setToolTip(reason)
                self.recovery_reason_label.setText(f"Recovery disabled: {reason}")
            self.recovery_reason_label.setVisible(True)
        else:
            self.recovery_reason_label.setVisible(False)

        self._render_approvals_section(snap)
        self._render_operations_section(snap)
        self._render_errors_section(snap)
        self._render_artifacts_section(snap)

    def _render_approvals_section(self, snap: WorkbenchRunSnapshot) -> None:
        self._clear_layout(self._approvals_layout)
        self._pending_approval_buttons.clear()
        if not snap.pending_permissions:
            self._approvals_host.setVisible(False)
            return

        self._approvals_host.setVisible(True)
        for perm in snap.pending_permissions:
            card = self._build_approval_card(perm)
            self._approvals_layout.addWidget(card)

    def _build_approval_card(self, perm: WorkbenchPermission) -> QFrame:
        card = QFrame(self._approvals_host)
        card.setProperty("jarvisRole", "workbenchApprovalCard")
        card.setAccessibleName(f"Approval required for {perm.tool}")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(6)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(6)
        badge = JarvisBadge("Proposed · Approval required", tone="warning", parent=card)
        header.addWidget(badge)
        tool_lbl = JarvisLabel(perm.tool, role="mono", parent=card)
        header.addWidget(tool_lbl, 1)
        layout.addLayout(header)

        summary_lbl = JarvisLabel(perm.summary or f"Approve {perm.tool}", role="body", word_wrap=True, parent=card)
        layout.addWidget(summary_lbl)

        if perm.idempotency_key:
            idem_lbl = JarvisLabel(f"Idempotency key: {perm.idempotency_key}", role="caption", word_wrap=True, parent=card)
            layout.addWidget(idem_lbl)

        if perm.details:
            details_box = JarvisTextEdit(
                role="mono",
                placeholder="",
                accessible_name=f"Proposed arguments for {perm.tool}",
                theme_manager=self._theme_manager,
                parent=card,
            )
            details_box.setReadOnly(True)
            details_box.setPlainText(perm.details)
            details_box.setMaximumHeight(120)
            layout.addWidget(details_box)

        btn_row = QHBoxLayout()
        btn_row.setContentsMargins(0, 2, 0, 0)
        btn_row.setSpacing(6)

        approve_btn = JarvisButton(
            "Approve",
            variant="primary",
            size="sm",
            icon_name="check",
            theme_manager=self._theme_manager,
            accessible_name=f"Approve {perm.tool}",
            parent=card,
        )
        approve_btn.clicked.connect(lambda _c=False, rid=perm.request_id: self.approve_permission(rid))
        btn_row.addWidget(approve_btn)

        deny_btn = JarvisButton(
            "Deny",
            variant="danger",
            size="sm",
            icon_name="close",
            theme_manager=self._theme_manager,
            accessible_name=f"Deny {perm.tool}",
            parent=card,
        )
        deny_btn.clicked.connect(lambda _c=False, rid=perm.request_id: self.deny_permission(rid))
        btn_row.addWidget(deny_btn)
        btn_row.addStretch(1)
        layout.addLayout(btn_row)

        self._pending_approval_buttons[perm.request_id] = (approve_btn, deny_btn)
        repolish(card)
        return card

    def _render_operations_section(self, snap: WorkbenchRunSnapshot) -> None:
        self._clear_layout(self._operations_layout)
        if not snap.operations:
            self._operations_host.setVisible(False)
            return

        self._operations_host.setVisible(True)
        section_lbl = JarvisLabel("Operations", role="caption", parent=self._operations_host)
        self._operations_layout.addWidget(section_lbl)

        # Stage count strip visually distinguishing Planned, Proposed, Executed, Verified
        counts_row = QHBoxLayout()
        counts_row.setContentsMargins(0, 0, 0, 2)
        counts_row.setSpacing(4)
        for stage in _STAGE_ORDER:
            stage_ops = snap.operations_by_stage(stage)
            if stage_ops:
                b = JarvisBadge(
                    f"{stage}: {len(stage_ops)}",
                    tone=OPERATION_STAGE_TONES[stage],  # type: ignore[arg-type]
                    accessible_name=f"{stage} operations count: {len(stage_ops)}",
                    parent=self._operations_host,
                )
                counts_row.addWidget(b)
        counts_row.addStretch(1)
        counts_wrap = QWidget(self._operations_host)
        counts_wrap.setLayout(counts_row)
        self._operations_layout.addWidget(counts_wrap)

        for stage in _STAGE_ORDER:
            stage_ops = snap.operations_by_stage(stage)
            if not stage_ops:
                continue
            for op in stage_ops:
                self._operations_layout.addWidget(self._build_operation_card(op))

    def _build_operation_card(self, op: WorkbenchOperation) -> QFrame:
        card = QFrame(self._operations_host)
        card.setProperty("jarvisRole", "workbenchOpCard")
        card.setProperty("operationStage", op.stage.lower())
        card.setAccessibleName(f"{op.stage} operation: {op.title}")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(8, 7, 8, 7)
        layout.setSpacing(4)

        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.setSpacing(6)

        stage_badge = JarvisBadge(
            op.stage,
            tone=OPERATION_STAGE_TONES[op.stage],  # type: ignore[arg-type]
            accessible_name=f"Operation stage: {op.stage}",
            parent=card,
        )
        top.addWidget(stage_badge)

        title_lbl = JarvisLabel(op.title, role="body", word_wrap=True, parent=card)
        top.addWidget(title_lbl, 1)

        if op.status:
            status_lbl = JarvisLabel(op.status, role="caption", parent=card)
            top.addWidget(status_lbl)
        layout.addLayout(top)

        if op.target:
            target_lbl = JarvisLabel(f"Target: {op.target}", role="mono", word_wrap=True, parent=card)
            layout.addWidget(target_lbl)

        if op.input_text:
            in_drawer = CollapsibleDrawer(
                "Input",
                expanded=False,
                theme_manager=self._theme_manager,
                parent=card,
            )
            in_box = JarvisTextEdit(role="mono", theme_manager=self._theme_manager, parent=in_drawer)
            in_box.setReadOnly(True)
            in_box.setPlainText(op.input_text)
            in_box.setMaximumHeight(110)
            in_drawer.set_content_widget(in_box)
            layout.addWidget(in_drawer)

        if op.output_text:
            out_drawer = CollapsibleDrawer(
                "Output",
                expanded=False,
                theme_manager=self._theme_manager,
                parent=card,
            )
            out_box = JarvisTextEdit(role="mono", theme_manager=self._theme_manager, parent=out_drawer)
            out_box.setReadOnly(True)
            out_box.setPlainText(op.output_text)
            out_box.setMaximumHeight(110)
            out_drawer.set_content_widget(out_box)
            layout.addWidget(out_drawer)

        repolish(card)
        return card

    def _render_errors_section(self, snap: WorkbenchRunSnapshot) -> None:
        self._clear_layout(self._errors_layout)
        if not snap.errors:
            self._errors_host.setVisible(False)
            return

        self._errors_host.setVisible(True)
        section_lbl = JarvisLabel("Structured Errors", role="caption", parent=self._errors_host)
        self._errors_layout.addWidget(section_lbl)

        for err in snap.errors:
            card = self._build_error_card(err)
            self._errors_layout.addWidget(card)

    def _build_error_card(self, err: WorkbenchError) -> QFrame:
        card = QFrame(self._errors_host)
        card.setProperty("jarvisRole", "workbenchErrorCard")
        card.setAccessibleName(f"Error {err.code}: {err.user_message}")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(8, 7, 8, 7)
        layout.setSpacing(4)

        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.setSpacing(6)
        code_badge = JarvisBadge(err.code, tone="danger", parent=card)
        top.addWidget(code_badge)
        cat_badge = JarvisBadge(
            f"{err.category} · {'recoverable' if err.recoverable else 'non-recoverable'}",
            tone="warning" if err.recoverable else "danger",
            parent=card,
        )
        top.addWidget(cat_badge)
        top.addStretch(1)
        layout.addLayout(top)

        msg_lbl = JarvisLabel(err.user_message, role="body", word_wrap=True, parent=card)
        layout.addWidget(msg_lbl)

        if err.detail and err.detail != err.user_message:
            detail_lbl = JarvisLabel(err.detail, role="mono", word_wrap=True, parent=card)
            layout.addWidget(detail_lbl)

        repolish(card)
        return card

    def _render_artifacts_section(self, snap: WorkbenchRunSnapshot) -> None:
        self._clear_layout(self._artifacts_layout)
        if not snap.artifacts:
            self._artifacts_host.setVisible(False)
            return

        self._artifacts_host.setVisible(True)
        section_lbl = JarvisLabel("Linked Artifacts", role="caption", parent=self._artifacts_host)
        self._artifacts_layout.addWidget(section_lbl)

        for art in snap.artifacts:
            btn = JarvisButton(
                f"{art.title}" + (f" · {art.summary}" if art.summary else ""),
                variant="ghost",
                size="sm",
                icon_name="diffs" if art.tab_key == "diffs" else ("sources" if art.tab_key == "sources" else "artifacts"),
                theme_manager=self._theme_manager,
                accessible_name=f"Open artifact {art.title}",
                parent=self._artifacts_host,
            )
            btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            btn.clicked.connect(lambda _c=False, a=art: self._emit_artifact(a))
            self._artifacts_layout.addWidget(btn)

    # ------------------------------------------------------------------
    # Control actions wired strictly to Phase 2A / 2B runtime APIs
    # ------------------------------------------------------------------
    def approve_permission(self, request_id: str, reason: str = "") -> bool:
        """Approve a pending permission request through QtRuntimeAdapter."""
        ok = self._adapter.approve_permission(request_id, reason)
        if ok:
            self.approval_resolved.emit(request_id, True)
        return ok

    def deny_permission(self, request_id: str, reason: str = "Denied by user.") -> bool:
        """Deny a pending permission request through QtRuntimeAdapter."""
        ok = self._adapter.deny_permission(request_id, reason)
        if ok:
            self.approval_resolved.emit(request_id, False)
        return ok

    def cancel_run(self, run_id: str) -> bool:
        """Cancel an active run through QtRuntimeAdapter."""
        self.run_cancel_requested.emit(run_id)
        return self._adapter.cancel_run(run_id)

    def recover_run(self, run_id: str) -> Any:
        """Recover an interrupted run ONLY if the underlying record marks it resumable."""
        snap = self.snapshot_for(run_id)
        if snap is None or not snap.can_resume:
            reason = (
                snap.resume_blocked_reason
                if snap is not None and snap.resume_blocked_reason
                else "Run is not marked safely resumable."
            )
            self.action_banner.set_message("Recovery blocked", reason, tone="warning")
            self.action_banner.setVisible(True)
            return None

        self.run_recovery_requested.emit(run_id)
        try:
            result = self._adapter.resume_interrupted_run(run_id, self._execute_recovered_run)
        except Exception as exc:
            self.action_banner.set_message("Recovery failed", str(exc), tone="danger")
            self.action_banner.setVisible(True)
            return None

        self.action_banner.setVisible(False)
        self.run_recovered.emit(run_id, result)
        self.refresh()
        return result

    def _execute_recovered_run(self, recovered: RecoveredRun) -> Any:
        if self._recovery_executor is not None:
            return self._recovery_executor(recovered)

        cp = recovered.checkpoint or {}
        if recovered.kind == "tool":
            tool_name = str(cp.get("tool") or "")
            raw_args = str(cp.get("raw") or "{}")
            if tool_name not in TOOLS:
                raise JarvisError(f"Cannot resume unknown tool '{tool_name}'.")
            tool_flow = self._tool_flow_provider() if self._tool_flow_provider is not None else None
            if tool_flow is None:
                raise JarvisError("ToolFlow is unavailable for tool recovery.")
            if recovered.task_id is None:
                raise JarvisError("Interrupted tool run is missing task_id.")
            spec = TOOLS[tool_name]
            return self._adapter.submit_tool_action(
                tool_flow,
                recovered.task_id,
                tool_name,
                raw_args,
                intent_id=cp.get("intent_id"),
                idempotency_key=cp.get("idempotency_key"),
                require_permission=bool(spec.writes or spec.explicit or cp.get("require_permission")),
                summary=str(cp.get("summary") or f"Resume {tool_name}"),
                turn_id=recovered.turn_id,
            )

        if recovered.kind == "knowledge_sync":
            folder = cp.get("folder")
            state = self._state_provider() if self._state_provider is not None else None
            if not folder or state is None:
                raise JarvisError("Knowledge sync checkpoint is missing folder or state.")
            return self._adapter.submit_knowledge_sync(
                Knowledge(state),
                # A sync of every configured folder records its folder as "None".
                None if folder == "None" else Path(str(folder)),
                select=bool(cp.get("select")),
                add=bool(cp.get("add")),
                remove=bool(cp.get("remove")),
                turn_id=recovered.turn_id,
            )

        raise JarvisError(f"No automatic recovery executor registered for workflow kind '{recovered.kind}'.")

    @Slot()
    def _on_cancel_clicked(self) -> None:
        snap = self.selected_snapshot()
        if snap is not None and snap.can_cancel:
            self.cancel_run(snap.run_id)

    @Slot()
    def _on_recover_clicked(self) -> None:
        snap = self.selected_snapshot()
        if snap is not None and snap.can_resume:
            self.recover_run(snap.run_id)

    def _emit_artifact(self, art: WorkbenchArtifact) -> None:
        card = ArtifactCard(
            artifact_id=art.artifact_id,
            title=art.title,
            kind=art.kind,
            path=art.path,
            summary=art.summary,
            content=art.content,
            tab_key=art.tab_key,
        )
        self.artifact_opened.emit(card)
