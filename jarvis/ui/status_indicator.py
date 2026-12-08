"""Discreet runtime/connectivity status indicator driven strictly by Phase 2 adapter events."""

from __future__ import annotations

from typing import Literal

from PySide6.QtCore import Qt, Slot
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QSizePolicy, QWidget

from ..qt_adapter import QtRuntimeAdapter
from ..runtime_events import (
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
from .accessibility import announce_accessibility_change
from .theme import repolish

StatusTone = Literal["neutral", "accent", "success", "warning", "danger"]


class RuntimeStatusIndicator(QFrame):
    """Restrained status pill updated exclusively by QtRuntimeAdapter signals."""

    def __init__(
        self,
        adapter: QtRuntimeAdapter | None = None,
        *,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._adapter: QtRuntimeAdapter | None = None
        self._active_runs: set[str] = set()
        self._pending_permissions: set[str] = set()
        self._tone: StatusTone = "neutral"
        self._status_text: str = "Ready"
        self._detail: str = "Local runtime idle"

        self.setProperty("jarvisPrimitive", "statusPill")
        self.setProperty("tone", self._tone)
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 3, 10, 3)
        layout.setSpacing(6)

        self.dot_label = QLabel(self)
        self.dot_label.setProperty("jarvisRole", "statusDot")
        self.dot_label.setProperty("tone", self._tone)
        self.dot_label.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        layout.addWidget(self.dot_label, 0, Qt.AlignmentFlag.AlignVCenter)

        self.text_label = QLabel(self._status_text, self)
        self.text_label.setProperty("jarvisRole", "statusText")
        self.text_label.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        layout.addWidget(self.text_label, 0, Qt.AlignmentFlag.AlignVCenter)

        self._apply_state(self._status_text, self._tone, self._detail)

        if adapter is not None:
            self.attach_adapter(adapter)

    @property
    def tone(self) -> StatusTone:
        return self._tone

    @property
    def status_text(self) -> str:
        return self._status_text

    @property
    def active_run_count(self) -> int:
        return len(self._active_runs)

    def attach_adapter(self, adapter: QtRuntimeAdapter) -> None:
        """Connect strictly to Phase 2 QtRuntimeAdapter GUI-thread signals."""
        if self._adapter is adapter:
            return
        self._adapter = adapter
        adapter.run_started.connect(self._on_run_started)
        adapter.phase_changed.connect(self._on_phase_changed)
        adapter.token_delta.connect(self._on_token_delta)
        adapter.tool_progress.connect(self._on_tool_progress)
        adapter.permission_requested.connect(self._on_permission_requested)
        adapter.permission_resolved.connect(self._on_permission_resolved)
        adapter.run_canceled.connect(self._on_run_canceled)
        adapter.run_error.connect(self._on_run_error)
        adapter.run_completed.connect(self._on_run_completed)
        adapter.shutdown_completed.connect(self._on_shutdown_completed)

    def _apply_state(self, text: str, tone: StatusTone, detail: str = "") -> None:
        self._status_text = text
        self._tone = tone
        self._detail = detail or text
        self.text_label.setText(text)
        self.setProperty("tone", tone)
        self.dot_label.setProperty("tone", tone)
        self.setToolTip(self._detail)
        self.setAccessibleName(f"Runtime status: {text}")
        self.setAccessibleDescription(self._detail)
        announce_accessibility_change(self)
        repolish(self)
        repolish(self.dot_label)

    @Slot(object)
    def _on_run_started(self, event: RunStartedEvent) -> None:
        self._active_runs.add(event.run_id)
        if not self._pending_permissions:
            self._apply_state("Working", "accent", f"Running {event.kind}")

    @Slot(object)
    def _on_phase_changed(self, event: PhaseChangedEvent) -> None:
        self._active_runs.add(event.run_id)
        if self._pending_permissions:
            return
        label = (event.phase or "Working").strip()
        if len(label) > 24:
            label = label[:23].rstrip() + "…"
        detail = f"{event.phase}: {event.detail}" if event.detail else label
        self._apply_state(label, "accent", detail)

    @Slot(object)
    def _on_token_delta(self, event: TokenDeltaEvent) -> None:
        self._active_runs.add(event.run_id)
        if self._pending_permissions:
            return
        if self._status_text != "Responding":
            self._apply_state("Responding", "accent", "Streaming response")

    @Slot(object)
    def _on_tool_progress(self, event: ToolProgressEvent) -> None:
        self._active_runs.add(event.run_id)
        if self._pending_permissions:
            return
        stage = event.stage or event.status or "working"
        label = f"{event.tool} · {stage}" if event.tool else stage
        if len(label) > 28:
            label = label[:27].rstrip() + "…"
        self._apply_state(label, "accent", event.detail or label)

    @Slot(object)
    def _on_permission_requested(self, event: PermissionRequestedEvent) -> None:
        self._active_runs.add(event.run_id)
        self._pending_permissions.add(event.request_id)
        self._apply_state(
            "Approval needed",
            "warning",
            event.summary or f"Waiting for approval on {event.tool}",
        )

    @Slot(object)
    def _on_permission_resolved(self, event: PermissionResolvedEvent) -> None:
        self._pending_permissions.discard(event.request_id)
        if self._pending_permissions:
            return
        if self._active_runs:
            self._apply_state("Working", "accent", f"Permission {event.decision}")
        else:
            self._apply_state("Ready", "neutral", "Local runtime idle")

    @Slot(object)
    def _on_run_canceled(self, event: RunCanceledEvent) -> None:
        self._active_runs.discard(event.run_id)
        if self._pending_permissions:
            return
        if self._active_runs:
            self._apply_state("Working", "accent", f"{len(self._active_runs)} active run(s)")
        else:
            self._apply_state("Canceled", "neutral", event.reason or "Run canceled")

    @Slot(object)
    def _on_run_error(self, event: RunErrorEvent) -> None:
        self._active_runs.discard(event.run_id)
        if event.category in {"network", "connection", "offline"} or "connect" in event.code:
            self._apply_state("Offline", "danger", event.user_message or event.message)
        else:
            tone: StatusTone = "warning" if event.recoverable else "danger"
            self._apply_state("Attention", tone, event.user_message or event.message)

    @Slot(object)
    def _on_run_completed(self, event: RunCompletedEvent) -> None:
        self._active_runs.discard(event.run_id)
        if self._pending_permissions:
            return
        if self._active_runs:
            self._apply_state("Working", "accent", f"{len(self._active_runs)} active run(s)")
        else:
            self._apply_state("Ready", "success", "Last run completed")

    @Slot(object)
    def _on_shutdown_completed(self, _report: object) -> None:
        self._active_runs.clear()
        self._pending_permissions.clear()
        self._apply_state("Disconnected", "neutral", "Runtime shut down")
