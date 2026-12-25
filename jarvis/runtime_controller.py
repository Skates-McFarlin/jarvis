"""Background worker orchestration, cooperative cancellation, and bounded shutdown.

Strict import boundary: this module must never import PySide6 or any GUI toolkit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import threading
import time
from typing import Any, Callable
from uuid import uuid4

from .cancellation import check_turn
from .config import JarvisError
from .desktop_turn import DesktopTurn
from .errors import classify_error
from .mail_triage import MailTriage
from .memory_suggest import MemorySuggester
from .prompt_warmup import PromptWarmup
from .recovery import RecoveredRun, RecoveryReport, RunJournal
from .run_store import ApprovalPending, EventTail, LocalSteps, RunEvents, RunSteps, content_fingerprint
from .runtime_submissions import RunHandle, ShutdownReport, _RuntimeSubmissionsMixin, _TrackedRun
from .runtime_events import (
    ContextBudgetEvent,
    EventDispatcher,
    EventEmitter,
    PermissionDecision,
    PermissionGate,
    PermissionResolvedEvent,
    PhaseChangedEvent,
    RuntimeEvent,
    SequenceGenerator,
    VoiceDeviceEvent,
    VoiceLevelEvent,
    VoiceResponseDeltaEvent,
    VoiceStateEvent,
    VoiceTranscriptEvent,
    VoiceTurnCompletedEvent,
)
from .screen_review import INTENT as SCREENSHOT
from .state import _UNSET
from .steering import Steering, with_steering
from .taint import UNTRUSTED_NOTE, Approval, ConfirmRequest
from .tool_flow import Receipt
from .tool_schema import TOOLS, ToolError
from .workspace import MAX_PLANS, Workspace


# Runs that may be using the model server, so a model switch waits for them. The switch runs as a model_switch
# run, which must not be listed: it would wait for itself. Voice and memory suggestions hold the governor themselves.
MODEL_RUN_KINDS = frozenset({"turn", "screen_review", "workspace", "mail_triage", "tool"})
VOICE_APPROVAL_SECONDS = 60  # A request nobody answers must not hold the microphone for longer.


class RuntimeController(_RuntimeSubmissionsMixin):
    """Runs Jarvis runtime services on background worker threads and emits typed events.

    All inference, retrieval, tool execution, voice, and persistence stay off the GUI thread.
    """

    def __init__(
        self,
        sink: Callable[[RuntimeEvent], None],
        *,
        state: Any | None = None,
        governor: Any | None = None,
        flush_interval_ms: float = 25.0,
        max_queue_size: int = 256,
        max_coalesced_chars: int = 16384,
        park_approvals: bool = False,
    ) -> None:
        """park_approvals saves a run that needs approval and ends it, for a process with nobody to ask."""
        self._lock = threading.Lock()
        self._sequences = SequenceGenerator()
        self._state = state
        self.governor = governor
        self.model_switcher: Any | None = None
        self.journal: RunJournal | None = RunJournal(state) if state is not None else None
        self.park_approvals = park_approvals
        # Runs whose events are stored, by kind. Chat tokens and runs without a journal entry are not stored.
        self._stored: dict[str, str] = {}
        self._tail: EventTail | None = None
        self.permissions = PermissionGate()
        self.dispatcher = EventDispatcher(
            sink,
            flush_interval_ms=flush_interval_ms,
            max_queue_size=max_queue_size,
            max_coalesced_chars=max_coalesced_chars,
        )
        self._runs: dict[str, _TrackedRun] = {}
        self._voices: list[Any] = []
        self._shutting_down = False
        self._shutdown_report: ShutdownReport | None = None
        self._last_recovery_report: RecoveryReport | None = None
        self.memory_suggester = MemorySuggester(state=state)
        self.prompt_warmup = PromptWarmup()
        self.sleep_scheduler: Any | None = None
        # Called when shutdown has canceled the runs, before it waits for them, to end what they may be waiting for.
        self.on_closing: Callable[[], None] | None = None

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
        turn_id: str = "governor",
        run_id: str = "context-budget",
    ) -> ContextBudgetEvent:
        """Emit a typed ContextBudgetEvent with active context ceiling & KV cache precision."""
        profile = getattr(self.governor, "active_profile", None) if self.governor is not None else None
        ctx_limit = (
            int(context_limit_tokens)
            if context_limit_tokens is not None
            else int(getattr(profile, "context_size", 4096))
        )
        kv_k = str(getattr(profile, "kv_cache_k", "f16"))
        kv_v = str(getattr(profile, "kv_cache_v", "f16"))
        kv_type = (
            str(kv_cache_type)
            if kv_cache_type is not None
            else str(getattr(profile, "kv_cache_type", kv_k if kv_k == kv_v else f"{kv_k}/{kv_v}"))
        )
        fa = str(getattr(profile, "effective_flash_attn", getattr(profile, "flash_attn", "auto")))
        prof_id = str(getattr(profile, "id", ""))
        event = ContextBudgetEvent(
            turn_id=turn_id,
            run_id=run_id,
            sequence=self._sequences.next(),
            context_limit_tokens=ctx_limit,
            kv_cache_type=kv_type,
            kv_cache_k=kv_k,
            kv_cache_v=kv_v,
            flash_attn=fa,
            profile_id=prof_id,
            used_tokens=int(used_tokens),
            available_input_tokens=int(available_input_tokens),
            reserved_output_tokens=int(reserved_output_tokens),
            buckets=dict(buckets) if buckets else {},
            used=dict(used) if used else {},
        )
        self.dispatcher.emit(event)
        return event

    def set_state(self, state: Any | None) -> None:
        """Bind controller and RunJournal to the active project's State."""
        with self._lock:
            self._state = state
            self.journal = RunJournal(state) if state is not None else None
            self._last_recovery_report = None
            following = self._tail is not None
        if following:
            self.follow_events()

    @property
    def last_recovery_report(self) -> RecoveryReport | None:
        return self._last_recovery_report

    def recover_on_startup(self) -> RecoveryReport | None:
        """Reconcile any interrupted runs or pending permissions recorded in state."""
        if self.journal is None:
            return None
        report = self.journal.recover_on_startup()
        self._last_recovery_report = report
        return report

    def resume_interrupted_run(self, run_id: str, executor: Callable[[Any], Any]) -> Any:
        """Explicitly resume a single interrupted run via RunJournal if and only if safely resumable."""
        if self.journal is None:
            raise JarvisError("RunJournal is not configured; cannot resume interrupted runs.")
        return self.journal.resume_run(run_id, executor)

    def follow_events(self, interval: float = 1.0) -> None:
        """Also deliver the events that other Jarvis processes store, such as a scheduled jarvis exec."""
        if self._tail is not None:
            self._tail.stop()
        self._tail = EventTail(self._state, self._on_remote_event, interval) if self._state is not None else None

    def _on_remote_event(self, event: RuntimeEvent) -> None:
        if self.shutting_down:
            return
        if isinstance(event, PermissionResolvedEvent) and event.decision in {"approved", "denied"}:
            # Answered with jarvis runs while a run here waits for it.
            self.permissions.resolve(event.request_id, approved=event.decision == "approved", reason=event.reason)
        self.dispatcher.emit(event)

    def _send(self, event: RuntimeEvent, cancel: threading.Event | None = None) -> None:
        """Store an event of a journaled run, then show it."""
        kind = self._stored.get(event.run_id)
        # A knowledge sync reports every file, and only its start and end matter later.
        if kind is not None and not (kind == "knowledge_sync" and isinstance(event, PhaseChangedEvent)):
            try:
                RunEvents(self._state).append(event)
            except Exception:
                pass
        self.dispatcher.emit(event, cancel=cancel)

    def _begin(self, run_id: str, *, kind: str, **values: Any) -> None:
        if self.journal is None:
            return
        try:
            self.journal.begin_run(run_id=run_id, kind=kind, **values)
            self._stored[run_id] = kind
        except Exception:
            # The window still works without a journal entry. A headless run exists to be kept.
            if self.park_approvals:
                raise

    def _steps(self, handle: RunHandle, emitter: EventEmitter, resumed: bool) -> LocalSteps:
        stored = self.journal is not None and handle.run_id in self._stored
        steps = RunSteps(self._state, handle.run_id, resumed=resumed) if stored else LocalSteps()
        steps.steering = handle.steering
        handle.steering.on_taken = emitter.steering_applied
        return steps

    def _finish(self, run_id: str, status: str, **values: Any) -> None:
        if self.journal is None:
            return
        try:
            if status == "canceled" and self.shutting_down and self.journal.interrupt_run(run_id):
                return
            self.journal.finish_run(run_id, status, **values)
        except Exception:
            if values.get("db") is not None:
                raise  # What the caller saved in the same transaction must be undone too.

    def _ask_approval(
        self, emitter: EventEmitter, *, tool: str, summary: str, details: str, content: str = "",
        task_id: int | None, durable: bool, cancel: threading.Event | None, tool_call_id: str | None = None,
        idempotency_key: str | None = None, artifact: dict[str, Any] | None = None,
        withdraw: Callable[[], bool] | None = None, **shown: Any,
    ) -> PermissionDecision:
        """Ask the user to approve one action, keeping the request in SQLite from before it is shown.

        A resumed durable run gets the answer already given for exactly this content. Anything else is asked again.
        """
        journal, run_id = self.journal, emitter.run_id
        durable = durable and journal is not None and run_id in self._stored
        fingerprint = content_fingerprint(tool, summary, content or details) if durable else None
        prior = journal.find_permission(run_id, fingerprint) if durable else None
        if prior is not None and prior["decision"] != "pending":
            journal.checkpoint_run(run_id, status="running")
            return PermissionDecision(prior["request_id"], prior["decision"], prior["reason"],
                                      json.loads(prior["changes"]) if prior["changes"] else None)
        if self.park_approvals and not durable:
            raise ToolError("confirmation_required", "This action needs approval in the Jarvis window.")
        request_id = prior["request_id"] if prior is not None else uuid4().hex
        emitter.phase_changed("Awaiting approval", tool_call_id=tool_call_id)
        if journal is not None:
            try:
                journal.record_permission_requested(
                    request_id=request_id, run_id=run_id, tool=tool, summary=summary, task_id=task_id,
                    idempotency_key=idempotency_key, details=details if durable else "", fingerprint=fingerprint,
                    parked=self.park_approvals, artifact=artifact if durable else None,
                )
            except Exception:
                if self.park_approvals:
                    raise
        if self.park_approvals:
            emitter.permission_requested(request_id, tool, summary, details, tool_call_id=tool_call_id, **shown)
            raise ApprovalPending(request_id, summary)
        decision = self.permissions.request(
            emitter, tool=tool, summary=summary, details=details, tool_call_id=tool_call_id,
            idempotency_key=idempotency_key, cancel=cancel, request_id=request_id, artifact=artifact,
            withdraw=withdraw, **shown,
        )
        # A request left open because Jarvis is closing can still be answered after a restart.
        if journal is not None and not (durable and self.shutting_down and decision.decision == "canceled"):
            try:
                journal.record_permission_resolved(request_id, decision.decision, decision.reason, decision.changes)
                if decision.approved:
                    journal.checkpoint_run(run_id, status="running")
            except Exception:
                pass
        return decision

    def decide_waiting(self, request_id: str, approved: bool, reason: str = "",
                       changes: dict[str, Any] | None = None) -> dict[str, Any] | None:
        """Answer a stored request that no run here is waiting on. Return it, or None if it was answered before."""
        if self.journal is None:
            return None
        decision = "approved" if approved else "denied"
        record = self.journal.record_permission_resolved(request_id, decision, reason, changes if approved else None)
        if record is not None:
            run = self.journal.run(record["run_id"]) or {}
            RunEvents(self._state).append(PermissionResolvedEvent(
                turn_id=run.get("turn_id", ""), run_id=record["run_id"], request_id=request_id, decision=decision,
                reason=reason))
        return record

    def continue_run(self, run_id: str, *, config: Any, turns: Any, runtime: Any) -> RunHandle:
        """Take over a stopped durable run and continue after its last finished step."""
        if self.journal is None:
            raise JarvisError("Run storage is not available, so nothing can be resumed.")
        if turns is None or runtime is None:
            raise JarvisError("The model runtime is not available, so this run cannot be resumed.")
        run = self.journal.claim_run(run_id)
        self._stored[run_id] = run.kind
        try:
            request = run.checkpoint["request"]
            if run.kind == "turn":
                return self.submit_turn(
                    turns, run.task_id, request["prompt"], mode=request["mode"], online=request["online"],
                    evidence_query=request["evidence_query"], tool_mode=request["tool_mode"],
                    parent_turn_id=request["parent"] if "parent" in request else _UNSET, resumed=run)
            if run.kind == "workspace":
                return self.submit_workspace_flow(config, self._state, runtime, request["root"], request["goal"],
                                                  max_fix_rounds=request["max_fix_rounds"],
                                                  max_plans=request.get("max_plans", MAX_PLANS), resumed=run)
            if run.kind == "mail_triage":
                return self.submit_mail_triage(config, runtime, query=request["query"], limit=request["limit"],
                                               resumed=run)
            raise JarvisError(f"Jarvis cannot resume a {run.kind} run.")
        except BaseException:
            self._stored.pop(run_id, None)
            self.journal.interrupt_run(run_id, force=True)
            raise

    def _emit_structured_error(
        self,
        emitter: EventEmitter,
        exc: BaseException,
        *,
        task_id: int | None = None,
        tool_call_id: str | None = None,
    ) -> None:
        structured = classify_error(exc)
        emitter.run_error(
            code=structured.code,
            message=structured.user_message,
            recoverable=structured.recoverable,
            user_message=structured.user_message,
            detail=structured.detail,
            category=structured.category,
            tool_call_id=tool_call_id,
        )
        if self._state is not None:
            try:
                self._state.log_error(
                    structured.code,
                    structured.user_message,
                    detail=structured.detail,
                    recoverable=structured.recoverable,
                    category=structured.category,
                    task_id=task_id,
                    run_id=emitter.run_id,
                    turn_id=emitter.turn_id,
                )
            except Exception:
                pass
        # A refused action is finished. Other failures keep their steps, so the run can be resumed.
        self._finish(emitter.run_id, "canceled" if structured.code == "confirmation_denied" else "failed",
                     error_code=structured.code, error_message=structured.user_message)

    @property
    def shutting_down(self) -> bool:
        with self._lock:
            return self._shutting_down

    def attach_voice(self, voice: Any) -> None:
        attached = False
        with self._lock:
            if voice is not None and voice not in self._voices:
                self._voices.append(voice)
                attached = True
        if attached and hasattr(voice, "approve"):
            voice.approve = self._approve_voice_command
        if attached and hasattr(voice, "add_listener"):
            voice.add_listener(self._on_voice_event)
            if hasattr(voice, "_emit_state"):
                try:
                    voice._emit_state(reason="attach")
                except Exception:
                    pass

    def _approve_voice_command(self, turn: Any, action: str) -> bool:
        """Show an approval card for an action that the open microphone asked for."""
        emitter = self._new_emitter(turn_id=turn.id, run_id=f"voice:{turn.id}", cancel=turn.cancel)
        return self._ask_approval(
            emitter, tool="voice_command", summary=action, details=f"Jarvis heard: “{turn.transcript}”",
            task_id=turn.task_id, durable=False, cancel=turn.cancel, timeout=VOICE_APPROVAL_SECONDS,
        ).approved

    @property
    def voice(self) -> Any | None:
        with self._lock:
            return self._voices[-1] if self._voices else None

    def _on_voice_event(self, payload: dict[str, Any]) -> None:
        if self.shutting_down:
            return
        kind = payload.get("kind")
        turn_id = str(payload.get("turn_id") or "voice")
        run_id = f"voice:{turn_id}"
        seq = self._sequences.next()
        event: RuntimeEvent | None = None
        if kind == "state":
            event = VoiceStateEvent(
                turn_id=turn_id,
                run_id=run_id,
                sequence=seq,
                state=str(payload.get("state") or "Ready"),
                phase=str(payload.get("phase") or "Ready"),
                detail=str(payload.get("detail") or ""),
                transcript=str(payload.get("transcript") or ""),
                text=str(payload.get("text") or ""),
                task_id=payload.get("task_id"),
                mic_open=bool(payload.get("mic_open", False)),
                muted=bool(payload.get("muted", False)),
                wake_enabled=bool(payload.get("wake_enabled", False)),
                wake_status=str(payload.get("wake_status") or "Wake word off"),
                available=bool(payload.get("available", True)),
                input_device=payload.get("input_device"),
                output_device=payload.get("output_device"),
                interrupt_latency_ms=payload.get("interrupt_latency_ms"),
                reason=str(payload.get("reason") or ""),
            )
        elif kind == "level":
            event = VoiceLevelEvent(
                turn_id=turn_id,
                run_id=run_id,
                sequence=seq,
                level=float(payload.get("level", 0.0)),
                peak=float(payload.get("peak", 0.0)),
                mic_open=bool(payload.get("mic_open", False)),
            )
        elif kind == "transcript":
            event = VoiceTranscriptEvent(
                turn_id=turn_id,
                run_id=run_id,
                sequence=seq,
                text=str(payload.get("text") or ""),
                is_final=bool(payload.get("is_final", False)),
                task_id=payload.get("task_id"),
            )
        elif kind == "response_delta":
            event = VoiceResponseDeltaEvent(
                turn_id=turn_id,
                run_id=run_id,
                sequence=seq,
                text=str(payload.get("text") or ""),
                task_id=payload.get("task_id"),
            )
        elif kind == "turn_completed":
            event = VoiceTurnCompletedEvent(
                turn_id=turn_id,
                run_id=run_id,
                sequence=seq,
                task_id=payload.get("task_id"),
                transcript=str(payload.get("transcript") or ""),
                text=str(payload.get("text") or ""),
                canceled=bool(payload.get("canceled", False)),
            )
        elif kind == "device":
            event = VoiceDeviceEvent(
                turn_id=turn_id,
                run_id=run_id,
                sequence=seq,
                device_kind=str(payload.get("device_kind") or "input"),
                input_device=payload.get("input_device"),
                output_device=payload.get("output_device"),
                available=bool(payload.get("available", True)),
                detail=str(payload.get("detail") or ""),
            )
        if event is not None:
            self.dispatcher.emit(event)

    def start_voice_ptt(self, task_id: int, *, offline: bool = False, online: bool | None = None) -> Any:
        voice = self.voice
        if voice is None:
            raise JarvisError("Voice service is unavailable.")
        return voice.start(task_id, offline=offline, online=online)

    def release_voice_ptt(self, turn: Any = None) -> None:
        voice = self.voice
        if voice is None:
            return
        target = turn if turn is not None else getattr(voice, "active", None)
        if target is not None:
            voice.release(target)

    def interrupt_voice(self, *, background: bool = True) -> None:
        voice = self.voice
        if voice is not None:
            voice.stop(background=background)

    def barge_in_voice(self, *, reason: str = "barge_in", background: bool = True) -> None:
        voice = self.voice
        if voice is None:
            return
        if hasattr(voice, "barge_in"):
            voice.barge_in(reason=reason, background=background)
        else:
            voice.stop(background=background)

    def set_voice_muted(self, muted: bool) -> bool:
        voice = self.voice
        if voice is None or not hasattr(voice, "set_muted"):
            return bool(muted)
        return bool(voice.set_muted(muted))

    def replay_voice_last(self) -> bool:
        voice = self.voice
        if voice is None or not hasattr(voice, "replay_last"):
            return False
        return bool(voice.replay_last())

    def set_voice_wake(self, task_id: int | None) -> None:
        voice = self.voice
        if voice is not None and hasattr(voice, "set_wake"):
            voice.set_wake(task_id)

    def set_voice_input_device(self, device: Any) -> tuple[bool, str]:
        voice = self.voice
        if voice is None or not hasattr(voice, "set_input_device"):
            return False, "Voice service is unavailable."
        return voice.set_input_device(device)

    def set_voice_output_device(self, device: Any) -> tuple[bool, str]:
        voice = self.voice
        if voice is None or not hasattr(voice, "set_output_device"):
            return False, "Voice service is unavailable."
        return voice.set_output_device(device)

    def check_voice_availability(self) -> tuple[bool, str]:
        voice = self.voice
        if voice is None or not hasattr(voice, "check_availability"):
            return False, "Voice service is unavailable."
        return voice.check_availability()

    def on_voice_system_suspend(self) -> None:
        voice = self.voice
        if voice is not None and hasattr(voice, "on_system_suspend"):
            voice.on_system_suspend()

    def on_voice_system_resume(self) -> tuple[bool, str]:
        voice = self.voice
        if voice is None or not hasattr(voice, "on_system_resume"):
            return False, "Voice service is unavailable."
        return voice.on_system_resume()

    def active_runs(self) -> tuple[RunHandle, ...]:
        with self._lock:
            return tuple(tracked.handle for tracked in self._runs.values())

    def _new_emitter(self, *, turn_id: str | None = None, run_id: str | None = None,
                     cancel: threading.Event | None = None) -> EventEmitter:
        def send(event: RuntimeEvent) -> None:
            self._send(event, cancel)

        return EventEmitter(
            send,
            turn_id=turn_id,
            run_id=run_id,
            sequences=self._sequences,
        )

    def _register_run(self, handle: RunHandle, thread: threading.Thread) -> None:
        with self._lock:
            if self._shutting_down:
                raise JarvisError("RuntimeController is shutting down; new work cannot be submitted.")
            self._runs[handle.run_id] = _TrackedRun(handle, thread)
        if handle.kind in MODEL_RUN_KINDS:
            self.prompt_warmup.cancel()  # The model is needed now.
        if self.governor is not None and handle.kind in MODEL_RUN_KINDS:
            self.governor.begin_turn(handle.run_id)

    def _unregister_run(self, run_id: str) -> None:
        with self._lock:
            tracked = self._runs.pop(run_id, None)
        self._stored.pop(run_id, None)
        if self.governor is not None and tracked is not None and tracked.handle.kind in MODEL_RUN_KINDS:
            self.governor.end_turn(run_id)

    def _launch(
        self,
        kind: str,
        target: Callable[[RunHandle, EventEmitter], None],
        *,
        turn_id: str | None = None,
        run_id: str | None = None,
        thread_name: str | None = None,
    ) -> RunHandle:
        cancel = threading.Event()
        emitter = self._new_emitter(turn_id=turn_id, run_id=run_id, cancel=cancel)
        handle = RunHandle(emitter.turn_id, emitter.run_id, kind, cancel)

        def runner() -> None:
            try:
                target(handle, emitter)
            finally:
                self._unregister_run(handle.run_id)

        thread = threading.Thread(
            target=runner,
            name=thread_name or f"jarvis-worker-{kind}",
            daemon=True,
        )
        self._register_run(handle, thread)
        thread.start()
        return handle

    def _untrusted_write_approval(
        self, emitter: EventEmitter, task_id: int, tool_call_id: str | None = None, *, durable: bool = False,
    ) -> Callable[[ConfirmRequest], bool | Approval]:
        """Build the callback that shows an approval card when a turn that read web or email content wants to write."""

        def confirm(request: ConfirmRequest) -> bool | Approval:
            # No idempotency key: an earlier answer must never approve new content.
            decision = self._ask_approval(
                emitter, tool=request.tool, summary=request.summary, details=request.details,
                content=request.content, task_id=task_id, durable=durable, cancel=request.cancel,
                # The note opens the card's list. A yes to file changes must never be given to a folded one.
                tool_call_id=tool_call_id, gate_notes=(UNTRUSTED_NOTE,) if request.sources or request.tool in {
                    "change_files", "undo_file_changes", "control_app"} else (),
                artifact=request.artifact, withdraw=request.withdraw, always_rule=request.rule,
            )
            if decision.approved:
                emitter.phase_changed("Working", tool_call_id=tool_call_id)
                if decision.changes:
                    return Approval(decision.changes)
            return decision.approved

        return confirm


    def steer(self, run_id: str, message_id: str, text: str) -> bool:
        """Give a working run a message to follow after its current step. False when it cannot take one.

        The run may still end first. Only a SteeringAppliedEvent says that it took the message.
        """
        with self._lock:
            tracked = self._runs.get(run_id)
        # Only runs that work in steps set on_taken.
        if tracked is None or tracked.handle.steering.on_taken is None:
            return False
        return tracked.handle.steering.add(message_id, text)

    def unsteer(self, run_id: str, message_id: str) -> bool:
        """Take a message back. False when the run already took it."""
        with self._lock:
            tracked = self._runs.get(run_id)
        return tracked is None or tracked.handle.steering.remove(message_id)

    def cancel_run(self, run_id: str, reason: str = "Run canceled.") -> bool:
        with self._lock:
            tracked = self._runs.get(run_id)
        if tracked is None:
            return False
        tracked.handle.cancel.set()
        self.permissions.cancel_run(run_id, reason=reason)
        return True

    def cancel_turn(self, turn_id: str, reason: str = "Turn canceled.") -> int:
        with self._lock:
            matches = [tracked for tracked in self._runs.values() if tracked.handle.turn_id == turn_id]
        for tracked in matches:
            tracked.handle.cancel.set()
            self.permissions.cancel_run(tracked.handle.run_id, reason=reason)
        return len(matches)

    def cancel_all(self, reason: str = "Canceled.") -> int:
        with self._lock:
            tracked_runs = list(self._runs.values())
        for tracked in tracked_runs:
            tracked.handle.cancel.set()
        self.permissions.cancel_all(reason=reason, close=False)
        return len(tracked_runs)

    def shutdown(self, timeout: float = 5.0) -> ShutdownReport:
        """Cooperatively cancel all work, unblock permission waits, and join workers within timeout."""
        started = time.monotonic()
        with self._lock:
            if self._shutdown_report is not None:
                return self._shutdown_report
            self._shutting_down = True
            tracked_runs = list(self._runs.values())
            voices = list(self._voices)
        if self._tail is not None:
            self._tail.stop()
            self._tail = None

        for tracked in tracked_runs:
            tracked.handle.cancel.set()
        if self.on_closing is not None:
            self.on_closing()

        unblocked = self.permissions.cancel_all(reason="Application shutting down.", close=True)

        for voice in voices:
            try:
                if hasattr(voice, "remove_listener"):
                    voice.remove_listener(self._on_voice_event)
                if hasattr(voice, "close"):
                    voice.close()
                elif hasattr(voice, "stop"):
                    voice.stop()
            except Exception:
                pass

        deadline = started + max(0.0, timeout)
        joined = 0
        alive: list[str] = []
        current = threading.current_thread()
        for tracked in tracked_runs:
            thread = tracked.thread
            if thread is current:
                continue
            remaining = max(0.0, deadline - time.monotonic())
            thread.join(timeout=remaining)
            if thread.is_alive():
                alive.append(thread.name)
            else:
                joined += 1

        self.prompt_warmup.cancel()
        try:
            self.memory_suggester.shutdown(timeout=max(0.0, deadline - time.monotonic()))
        except Exception:
            pass
        if self.sleep_scheduler is not None:
            try:
                self.sleep_scheduler.stop(timeout=max(0.0, deadline - time.monotonic()))
            except Exception:
                pass

        dispatcher_remaining = max(0.1, deadline - time.monotonic())
        dispatcher_closed = self.dispatcher.close(drain=True, timeout=dispatcher_remaining)

        report = ShutdownReport(
            joined_count=joined,
            alive_threads=tuple(alive),
            unblocked_permissions=unblocked,
            dispatcher_closed=dispatcher_closed,
            elapsed_ms=round((time.monotonic() - started) * 1000.0, 2),
        )
        with self._lock:
            self._shutdown_report = report
        return report
