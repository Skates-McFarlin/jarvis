"""Thin PySide6-Essentials adapter bridging plain-Python runtime events onto Qt signals.

This is the only module in the Step 2A boundary that imports PySide6.
All runtime work executes on background threads in RuntimeController; events cross
into the Qt GUI thread strictly via Qt.ConnectionType.QueuedConnection with zero
UI-side polling loops and no qasync.
"""

from __future__ import annotations

import threading
from typing import Any, Callable

from PySide6.QtCore import QCoreApplication, QObject, Qt, Signal, Slot

from .runtime_controller import RunHandle, RuntimeController, ShutdownReport
from .state import _UNSET
from .runtime_events import (
    ContextBudgetEvent,
    EvidenceReadyEvent,
    PermissionRequestedEvent,
    PermissionResolvedEvent,
    PhaseChangedEvent,
    RunCanceledEvent,
    RunCompletedEvent,
    RunErrorEvent,
    RunStartedEvent,
    RuntimeEvent,
    SteeringAppliedEvent,
    TokenDeltaEvent,
    ToolProgressEvent,
    VoiceDeviceEvent,
    VoiceLevelEvent,
    VoiceResponseDeltaEvent,
    VoiceStateEvent,
    VoiceTranscriptEvent,
    VoiceTurnCompletedEvent,
)


class QtRuntimeAdapter(QObject):
    """Bridges RuntimeController's plain-Python typed events onto Qt GUI-thread signals."""

    # Internal cross-thread transport signal (always connected QueuedConnection).
    _bridge_event = Signal(object)

    # Public GUI-thread signals carrying typed RuntimeEvent payloads.
    event_received = Signal(object)
    run_started = Signal(object)
    phase_changed = Signal(object)
    token_delta = Signal(object)
    evidence_ready = Signal(object)
    tool_progress = Signal(object)
    permission_requested = Signal(object)
    permission_resolved = Signal(object)
    run_canceled = Signal(object)
    run_error = Signal(object)
    run_completed = Signal(object)
    recovery_completed = Signal(object)
    shutdown_completed = Signal(object)
    voice_state_changed = Signal(object)
    voice_level_updated = Signal(object)
    voice_transcript_updated = Signal(object)
    voice_response_delta = Signal(object)
    voice_turn_completed = Signal(object)
    voice_device_changed = Signal(object)
    context_budget_updated = Signal(object)
    steering_applied = Signal(object)
    # Events of runs in other Jarvis processes. They never reach the signals above, which describe this window's runs.
    remote_event = Signal(object)

    def __init__(
        self,
        parent: QObject | None = None,
        *,
        app: QCoreApplication | None = None,
        state: Any | None = None,
        governor: Any | None = None,
        auto_connect_quit: bool = True,
        flush_interval_ms: float = 25.0,
        max_queue_size: int = 256,
        max_coalesced_chars: int = 16384,
        shutdown_timeout: float = 5.0,
    ) -> None:
        super().__init__(parent)
        self._state_lock = threading.Lock()
        self._closed = False
        self._shutdown_timeout = shutdown_timeout
        self._shutdown_report: ShutdownReport | None = None
        self._app = app if app is not None else QCoreApplication.instance()

        # Force queued cross-thread delivery onto this QObject's thread (the Qt GUI thread).
        self._bridge_event.connect(self._deliver_on_gui_thread, Qt.ConnectionType.QueuedConnection)

        self.controller = RuntimeController(
            self._enqueue_from_worker,
            state=state,
            governor=governor,
            flush_interval_ms=flush_interval_ms,
            max_queue_size=max_queue_size,
            max_coalesced_chars=max_coalesced_chars,
        )

        if auto_connect_quit and self._app is not None:
            self._app.aboutToQuit.connect(self._on_about_to_quit)

    def _enqueue_from_worker(self, event: RuntimeEvent) -> None:
        with self._state_lock:
            if self._closed:
                return
        try:
            self._bridge_event.emit(event)
        except RuntimeError:
            # QObject was already torn down concurrently on the GUI thread.
            pass

    @Slot(object)
    def _deliver_on_gui_thread(self, event: RuntimeEvent) -> None:
        with self._state_lock:
            closed = self._closed
        if closed and not isinstance(event, (RunCanceledEvent, PermissionResolvedEvent, RunErrorEvent)):
            return
        if event.origin:
            self.remote_event.emit(event)
            return
        self.event_received.emit(event)
        if isinstance(event, TokenDeltaEvent):
            self.token_delta.emit(event)
        elif isinstance(event, RunStartedEvent):
            self.run_started.emit(event)
        elif isinstance(event, PhaseChangedEvent):
            self.phase_changed.emit(event)
        elif isinstance(event, EvidenceReadyEvent):
            self.evidence_ready.emit(event)
        elif isinstance(event, ToolProgressEvent):
            self.tool_progress.emit(event)
        elif isinstance(event, PermissionRequestedEvent):
            self.permission_requested.emit(event)
        elif isinstance(event, PermissionResolvedEvent):
            self.permission_resolved.emit(event)
        elif isinstance(event, RunCanceledEvent):
            self.run_canceled.emit(event)
        elif isinstance(event, RunErrorEvent):
            self.run_error.emit(event)
        elif isinstance(event, RunCompletedEvent):
            self.run_completed.emit(event)
        elif isinstance(event, VoiceStateEvent):
            self.voice_state_changed.emit(event)
        elif isinstance(event, VoiceLevelEvent):
            self.voice_level_updated.emit(event)
        elif isinstance(event, VoiceTranscriptEvent):
            self.voice_transcript_updated.emit(event)
        elif isinstance(event, VoiceResponseDeltaEvent):
            self.voice_response_delta.emit(event)
        elif isinstance(event, VoiceTurnCompletedEvent):
            self.voice_turn_completed.emit(event)
        elif isinstance(event, VoiceDeviceEvent):
            self.voice_device_changed.emit(event)
        elif isinstance(event, ContextBudgetEvent):
            self.context_budget_updated.emit(event)
        elif isinstance(event, SteeringAppliedEvent):
            self.steering_applied.emit(event)

    @Slot()
    def _on_about_to_quit(self) -> None:
        self.shutdown(timeout=self._shutdown_timeout)

    def attach_voice(self, voice: Any) -> None:
        self.controller.attach_voice(voice)

    @property
    def voice(self) -> Any | None:
        return self.controller.voice

    def start_voice_ptt(self, task_id: int, *, offline: bool = False, online: bool | None = None) -> Any:
        return self.controller.start_voice_ptt(task_id, offline=offline, online=online)

    def release_voice_ptt(self, turn: Any = None) -> None:
        self.controller.release_voice_ptt(turn)

    @Slot()
    def interrupt_voice(self, *, background: bool = True) -> None:
        self.controller.interrupt_voice(background=background)

    @Slot()
    @Slot(str)
    def barge_in_voice(self, reason: str = "barge_in", *, background: bool = True) -> None:
        self.controller.barge_in_voice(reason=reason, background=background)

    @Slot(bool)
    def set_voice_muted(self, muted: bool) -> bool:
        return self.controller.set_voice_muted(muted)

    @Slot()
    def replay_voice_last(self) -> bool:
        return self.controller.replay_voice_last()

    def set_voice_wake(self, task_id: int | None) -> None:
        self.controller.set_voice_wake(task_id)

    def set_voice_input_device(self, device: Any) -> tuple[bool, str]:
        return self.controller.set_voice_input_device(device)

    def set_voice_output_device(self, device: Any) -> tuple[bool, str]:
        return self.controller.set_voice_output_device(device)

    def check_voice_availability(self) -> tuple[bool, str]:
        return self.controller.check_voice_availability()

    def on_voice_system_suspend(self) -> None:
        self.controller.on_voice_system_suspend()

    def on_voice_system_resume(self) -> tuple[bool, str]:
        return self.controller.on_voice_system_resume()

    def active_runs(self) -> tuple[RunHandle, ...]:
        return self.controller.active_runs()

    def set_state(self, state: Any | None) -> None:
        self.controller.set_state(state)

    def emit_context_budget(
        self,
        *,
        context_limit_tokens: int | None = None,
        kv_cache_type: str | None = None,
        used_tokens: int = 0,
        available_input_tokens: int = 0,
        reserved_output_tokens: int = 0,
        buckets: dict[str, int] | None = None,
        used: dict[str, int] | None = None,
    ) -> ContextBudgetEvent:
        return self.controller.emit_context_budget(
            context_limit_tokens=context_limit_tokens,
            kv_cache_type=kv_cache_type,
            used_tokens=used_tokens,
            available_input_tokens=available_input_tokens,
            reserved_output_tokens=reserved_output_tokens,
            buckets=buckets,
            used=used,
        )

    @property
    def last_recovery_report(self) -> Any:
        return self.controller.last_recovery_report

    def recover_on_startup(self) -> Any:
        report = self.controller.recover_on_startup()
        if report is not None:
            try:
                self.recovery_completed.emit(report)
            except RuntimeError:
                pass
        return report

    def follow_events(self, interval: float = 1.0) -> None:
        self.controller.follow_events(interval)

    def decide_waiting(self, request_id: str, approved: bool, changes: Any = None) -> Any:
        return self.controller.decide_waiting(request_id, approved, changes=changes)

    def continue_run(self, run_id: str, *, config: Any, turns: Any, runtime: Any) -> RunHandle:
        return self.controller.continue_run(run_id, config=config, turns=turns, runtime=runtime)

    def resume_interrupted_run(self, run_id: str, executor: Callable[[Any], Any]) -> Any:
        return self.controller.resume_interrupted_run(run_id, executor)

    def submit_turn(
        self,
        turns: Any,
        task_id: int,
        prompt: str,
        *,
        mode: str = "fast",
        online: bool | None = None,
        evidence_query: str | None = None,
        tool_mode: str | None = None,
        turn_id: str | None = None,
        run_id: str | None = None,
        parent_turn_id: Any = _UNSET,
        attachments: Any = (),
    ) -> RunHandle:
        return self.controller.submit_turn(
            turns,
            task_id,
            prompt,
            mode=mode,
            online=online,
            evidence_query=evidence_query,
            tool_mode=tool_mode,
            turn_id=turn_id,
            run_id=run_id,
            parent_turn_id=parent_turn_id,
            attachments=attachments,
        )

    def submit_workspace_flow(
        self,
        config: Any,
        state: Any,
        runtime: Any,
        root: Any,
        goal: str,
        *,
        turn_id: str | None = None,
        run_id: str | None = None,
        idempotency_key: str | None = None,
    ) -> RunHandle:
        return self.controller.submit_workspace_flow(
            config,
            state,
            runtime,
            root,
            goal,
            turn_id=turn_id,
            run_id=run_id,
            idempotency_key=idempotency_key,
        )

    def submit_coding_agent(
        self,
        config: Any,
        state: Any,
        runtime: Any,
        root: Any,
        goal: str,
        *,
        permission_mode: str = "ask",
        mode: str = "fast",
        max_steps: int = 24,
        bridge_server: Any = None,
        enable_vision: bool = True,
        existing_agent: Any = None,
        keep_alive: bool = False,
        surface_kind: str = "workspace",
        task_id: int | None = None,
        auto_save_session: bool = True,
        resume_session: str = "",
        on_agent: Any = None,
        page_errors: Any = None,
        turn_id: str | None = None,
        run_id: str | None = None,
    ) -> RunHandle:
        return self.controller.submit_coding_agent(
            config,
            state,
            runtime,
            root,
            goal,
            permission_mode=permission_mode,
            mode=mode,
            max_steps=max_steps,
            bridge_server=bridge_server,
            enable_vision=enable_vision,
            existing_agent=existing_agent,
            keep_alive=keep_alive,
            surface_kind=surface_kind,
            task_id=task_id,
            auto_save_session=auto_save_session,
            resume_session=resume_session,
            on_agent=on_agent,
            page_errors=page_errors,
            turn_id=turn_id,
            run_id=run_id,
        )

    def submit_screen_review(
        self,
        turns: Any,
        task_id: int,
        text: str,
        capture: Any,
        *,
        audit: bool = False,
        ocr_only: bool = False,
        mode: str = "fast",
        turn_id: str | None = None,
        run_id: str | None = None,
    ) -> RunHandle:
        return self.controller.submit_screen_review(
            turns,
            task_id,
            text,
            capture,
            audit=audit,
            ocr_only=ocr_only,
            mode=mode,
            turn_id=turn_id,
            run_id=run_id,
        )

    def submit_knowledge_sync(
        self,
        knowledge: Any,
        folder: Any,
        *,
        select: bool = False,
        add: bool = False,
        remove: bool = False,
        journaled: bool = True,
        turn_id: str | None = None,
        run_id: str | None = None,
    ) -> RunHandle:
        return self.controller.submit_knowledge_sync(
            knowledge,
            folder,
            select=select,
            add=add,
            remove=remove,
            journaled=journaled,
            turn_id=turn_id,
            run_id=run_id,
        )

    def submit_tool_action(
        self,
        tool_flow: Any,
        task_id: int,
        name: str,
        raw: str,
        *,
        intent_id: str | None = None,
        idempotency_key: str | None = None,
        require_permission: bool = False,
        summary: str = "",
        turn_id: str | None = None,
        run_id: str | None = None,
    ) -> RunHandle:
        return self.controller.submit_tool_action(
            tool_flow,
            task_id,
            name,
            raw,
            intent_id=intent_id,
            idempotency_key=idempotency_key,
            require_permission=require_permission,
            summary=summary,
            turn_id=turn_id,
            run_id=run_id,
        )

    def submit_custom(
        self,
        fn: Callable[..., None],
        *,
        kind: str = "custom",
        turn_id: str | None = None,
        run_id: str | None = None,
    ) -> RunHandle:
        return self.controller.submit_custom(fn, kind=kind, turn_id=turn_id, run_id=run_id)

    @Slot(str)
    @Slot(str, str)
    def approve_permission(self, request_id: str, reason: str = "", changes: Any = None) -> bool:
        return self.controller.approve_permission(request_id, reason=reason, changes=changes)

    @Slot(str)
    @Slot(str, str)
    def deny_permission(self, request_id: str, reason: str = "") -> bool:
        return self.controller.deny_permission(request_id, reason=reason)

    def steer(self, run_id: str, message_id: str, text: str) -> bool:
        return self.controller.steer(run_id, message_id, text)

    def unsteer(self, run_id: str, message_id: str) -> bool:
        return self.controller.unsteer(run_id, message_id)

    @Slot(str)
    def cancel_run(self, run_id: str) -> bool:
        return self.controller.cancel_run(run_id)

    @Slot(str)
    def cancel_turn(self, turn_id: str) -> int:
        return self.controller.cancel_turn(turn_id)

    @Slot()
    def cancel_all(self) -> int:
        return self.controller.cancel_all()

    @Slot()
    def shutdown(self, timeout: float | None = None) -> ShutdownReport:
        """Idempotently cancel in-flight work, unblock permission waits, and join workers."""
        with self._state_lock:
            if self._shutdown_report is not None:
                return self._shutdown_report
            self._closed = True
        effective_timeout = self._shutdown_timeout if timeout is None else timeout
        report = self.controller.shutdown(timeout=effective_timeout)
        with self._state_lock:
            self._shutdown_report = report
        try:
            self.shutdown_completed.emit(report)
        except RuntimeError:
            pass
        return report
