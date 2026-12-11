"""Background worker orchestration, cooperative cancellation, and bounded shutdown.

Strict import boundary: this module must never import PySide6 or any GUI toolkit.
"""

from __future__ import annotations

from dataclasses import dataclass
import threading
import time
from typing import Any, Callable
from uuid import uuid4

from .cancellation import check_turn
from .config import JarvisError
from .desktop_turn import DesktopTurn
from .errors import classify_error
from .memory_suggest import MemorySuggester
from .recovery import RecoveryReport, RunJournal
from .runtime_events import (
    ContextBudgetEvent,
    EventDispatcher,
    EventEmitter,
    PermissionGate,
    RuntimeEvent,
    SequenceGenerator,
    VoiceDeviceEvent,
    VoiceLevelEvent,
    VoiceResponseDeltaEvent,
    VoiceStateEvent,
    VoiceTranscriptEvent,
    VoiceTurnCompletedEvent,
)
from .state import _UNSET
from .system_one import score_action_risk
from .tool_flow import Receipt
from .tool_schema import TOOLS, ToolError
from .workspace import Workspace


@dataclass(frozen=True)
class RunHandle:
    turn_id: str
    run_id: str
    kind: str
    cancel: threading.Event


@dataclass(frozen=True)
class ShutdownReport:
    joined_count: int
    alive_threads: tuple[str, ...]
    unblocked_permissions: int
    dispatcher_closed: bool
    elapsed_ms: float

    @property
    def clean(self) -> bool:
        return not self.alive_threads and self.dispatcher_closed


class _TrackedRun:
    def __init__(self, handle: RunHandle, thread: threading.Thread) -> None:
        self.handle = handle
        self.thread = thread


class RuntimeController:
    """Runs Jarvis runtime services on background worker threads and emits typed events.

    All inference, retrieval, tool execution, voice, and persistence stay off the GUI thread.
    """

    def __init__(
        self,
        sink: Callable[[RuntimeEvent], None],
        *,
        state: Any | None = None,
        governor: Any | None = None,
        system_one: Any | None = None,
        flush_interval_ms: float = 25.0,
        max_queue_size: int = 256,
        max_coalesced_chars: int = 16384,
    ) -> None:
        self._lock = threading.Lock()
        self._sequences = SequenceGenerator()
        self._state = state
        self.governor = governor
        self.system_one = system_one
        self.journal: RunJournal | None = RunJournal(state) if state is not None else None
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
        self.memory_suggester = MemorySuggester()

    def _active_system_one(self) -> Any | None:
        if self.system_one is not None:
            return self.system_one
        if self.governor is not None:
            return getattr(self.governor, "system_one", None)
        return None

    def set_system_one(self, classifier: Any | None) -> None:
        """Bind or clear the optional CPU-only System One classifier."""
        with self._lock:
            self.system_one = classifier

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
        if self.journal is not None:
            try:
                self.journal.finish_run(
                    emitter.run_id,
                    "failed",
                    error_code=structured.code,
                    error_message=structured.user_message,
                )
            except Exception:
                pass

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
        if attached and hasattr(voice, "add_listener"):
            voice.add_listener(self._on_voice_event)
            if hasattr(voice, "_emit_state"):
                try:
                    voice._emit_state(reason="attach")
                except Exception:
                    pass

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
            self.dispatcher.emit(event, cancel=cancel)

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
        if self.governor is not None and handle.kind in {"turn", "screen_review"}:
            self.governor.begin_turn(handle.run_id)

    def _unregister_run(self, run_id: str) -> None:
        with self._lock:
            tracked = self._runs.pop(run_id, None)
        if self.governor is not None and tracked is not None and tracked.handle.kind in {"turn", "screen_review"}:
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
    ) -> RunHandle:
        """Run a conversational/search/knowledge/tool turn via DesktopTurn off the GUI thread."""
        with self._lock:
            if self._shutting_down:
                raise JarvisError("RuntimeController is shutting down; new work cannot be submitted.")

        # A memory suggestion pass from the last turn must not hold the model while this turn waits.
        self.memory_suggester.cancel()
        resolved_turn_id = turn_id or uuid4().hex
        resolved_run_id = run_id or uuid4().hex
        cancel_holder: list[threading.Event] = []

        def send(event: RuntimeEvent) -> None:
            cancel_event = cancel_holder[0] if cancel_holder else None
            self.dispatcher.emit(event, cancel=cancel_event)

        emitter = EventEmitter(
            send,
            turn_id=resolved_turn_id,
            run_id=resolved_run_id,
            sequences=self._sequences,
        )

        # Wrap DesktopTurn in a lightweight supervisor so we can track and join its thread cleanly.
        started = threading.Event()
        turn_holder: list[DesktopTurn] = []

        def work() -> None:
            if self.journal is not None:
                try:
                    self.journal.begin_run(
                        run_id=resolved_run_id,
                        turn_id=resolved_turn_id,
                        kind="turn",
                        task_id=task_id,
                        resumable=False,
                        idempotent=False,
                        checkpoint={"mode": mode, "tool_mode": tool_mode},
                    )
                except Exception:
                    pass
            try:
                turn = DesktopTurn(
                    turns,
                    task_id,
                    prompt,
                    online=online,
                    evidence_query=evidence_query,
                    mode=mode,
                    tool_mode=tool_mode,
                    emitter=emitter,
                    parent_turn_id=parent_turn_id,
                )
                turn_holder.append(turn)
                cancel_holder.append(turn.cancel)
                started.set()
                turn.thread.join()
                if not turn.error and not turn.cancel.is_set() and not isinstance(turn.result, Receipt):
                    try:
                        self.memory_suggester.schedule(turns, task_id, prompt, turn.result)
                    except Exception:
                        pass
                if self.journal is not None:
                    try:
                        if turn.cancel.is_set() or getattr(turn.result, "canceled", False):
                            self.journal.finish_run(resolved_run_id, "canceled")
                        elif turn.error:
                            self.journal.finish_run(resolved_run_id, "failed", error_message=turn.error)
                        else:
                            self.journal.finish_run(resolved_run_id, "completed")
                    except Exception:
                        pass
            finally:
                started.set()
                self._unregister_run(resolved_run_id)

        supervisor = threading.Thread(target=work, name="jarvis-worker-turn", daemon=True)
        # Pre-create a placeholder cancel event; once DesktopTurn starts we bind both.
        outer_cancel = threading.Event()
        handle = RunHandle(resolved_turn_id, resolved_run_id, "turn", outer_cancel)
        self._register_run(handle, supervisor)
        supervisor.start()
        started.wait(timeout=1.0)
        if turn_holder:
            turn_obj = turn_holder[0]
            if outer_cancel.is_set():
                turn_obj.cancel.set()
            # Swap tracked handle to share DesktopTurn's exact cancel Event.
            handle = RunHandle(resolved_turn_id, resolved_run_id, "turn", turn_obj.cancel)
            with self._lock:
                if resolved_run_id in self._runs:
                    self._runs[resolved_run_id].handle = handle
        return handle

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
        max_fix_rounds: int = 2,
    ) -> RunHandle:
        """Run Workspace.propose(), gate apply() on PermissionGate, apply() or reject(), and optionally loop on failed checks."""

        def work(handle: RunHandle, emitter: EventEmitter) -> None:
            tool_call_id = uuid4().hex
            emitter.run_started(kind="workspace", prompt=goal, tool_call_id=tool_call_id)
            if self.journal is not None:
                try:
                    self.journal.begin_run(
                        run_id=handle.run_id,
                        turn_id=handle.turn_id,
                        kind="workspace",
                        resumable=False,
                        idempotent=True,
                        checkpoint={"stage": "inspect"},
                    )
                except Exception:
                    pass
            try:
                emitter.phase_changed("Inspecting workspace", tool_call_id=tool_call_id)
                agent = Workspace(config, state, runtime, root, goal, cancel=handle.cancel)
                preview = agent.propose(
                    on_progress=lambda detail: emitter.tool_progress(
                        "workspace_plan", "progress", "running", detail, tool_call_id=tool_call_id
                    )
                )
                while True:
                    check_turn(handle.cancel)
                    emitter.phase_changed("Awaiting approval", tool_call_id=tool_call_id)
                    if self.journal is not None:
                        try:
                            self.journal.checkpoint_run(
                                handle.run_id,
                                status="awaiting_approval",
                                checkpoint={"stage": "awaiting_approval", "task_id": agent.task, "fix_round": agent.fix_round},
                            )
                        except Exception:
                            pass
                    risk = score_action_risk(
                        "workspace_apply",
                        preview.display(),
                        goal,
                        self._active_system_one(),
                        is_write=True,
                        on_event=emitter,
                        task_id=agent.task,
                        run_id=handle.run_id,
                    )
                    round_key = (
                        f"{idempotency_key}:fix{agent.fix_round}"
                        if idempotency_key and agent.fix_round
                        else (idempotency_key or f"workspace:{agent.task}:{agent.attempt}")
                    )
                    decision = self.permissions.request(
                        emitter,
                        tool="workspace_apply",
                        summary=preview.summary,
                        details=preview.display(),
                        tool_call_id=tool_call_id,
                        idempotency_key=round_key,
                        payload=preview,
                        risk_level=risk.risk_level,
                        risk_confidence=risk.confidence,
                        gate_notes=risk.gate_notes,
                        requires_confirmation=risk.requires_confirmation,
                        cancel=handle.cancel,
                    )
                    if self.journal is not None:
                        try:
                            self.journal.record_permission_requested(
                                request_id=decision.request_id,
                                run_id=handle.run_id,
                                tool="workspace_apply",
                                summary=preview.summary,
                                task_id=agent.task,
                                idempotency_key=round_key,
                            )
                            self.journal.record_permission_resolved(
                                decision.request_id,
                                decision.decision,
                                decision.reason,
                            )
                        except Exception:
                            pass
                    if decision.decision == "canceled" or handle.cancel.is_set():
                        if agent.outcome is None and agent.preview is not None:
                            try:
                                agent.reject()
                            except Exception:
                                pass
                        if self.journal is not None:
                            try:
                                self.journal.finish_run(handle.run_id, "canceled")
                            except Exception:
                                pass
                        emitter.run_canceled(reason=decision.reason or "Workspace run canceled.", tool_call_id=tool_call_id)
                        return
                    if not decision.approved:
                        outcome = agent.reject()
                        if self.journal is not None:
                            try:
                                self.journal.finish_run(handle.run_id, "completed", checkpoint={"outcome": outcome.status})
                            except Exception:
                                pass
                        emitter.run_completed(status=outcome.status, text=outcome.display(), result=outcome,
                                              tool_call_id=tool_call_id)
                        return
                    emitter.phase_changed("Applying workspace edits", tool_call_id=tool_call_id)
                    if self.journal is not None:
                        try:
                            self.journal.mark_side_effect_started(handle.run_id, checkpoint={"stage": "apply", "fix_round": agent.fix_round})
                        except Exception:
                            pass
                    outcome = agent.apply(
                        on_progress=lambda detail: emitter.tool_progress(
                            "workspace_apply", "progress", "running", detail, tool_call_id=tool_call_id
                        )
                    )
                    if handle.cancel.is_set() or outcome.status in {"stopped", "canceled"}:
                        if self.journal is not None:
                            try:
                                self.journal.finish_run(handle.run_id, "canceled")
                            except Exception:
                                pass
                        emitter.run_canceled(reason=outcome.detail, tool_call_id=tool_call_id)
                        return
                    if outcome.status == "check_failed" and agent.fix_round < max_fix_rounds:
                        emitter.phase_changed(
                            f"Proposing fix (round {agent.fix_round + 1})",
                            tool_call_id=tool_call_id,
                        )
                        try:
                            preview = agent.propose_fix(
                                on_progress=lambda detail: emitter.tool_progress(
                                    "workspace_plan", "progress", "running", detail, tool_call_id=tool_call_id
                                )
                            )
                            continue
                        except ToolError as fix_exc:
                            if fix_exc.code == "canceled" or handle.cancel.is_set():
                                raise
                    if self.journal is not None:
                        try:
                            self.journal.finish_run(handle.run_id, "completed", checkpoint={"outcome": outcome.status})
                        except Exception:
                            pass
                    emitter.run_completed(status=outcome.status, text=outcome.display(), result=outcome,
                                          tool_call_id=tool_call_id)
                    return
            except Exception as exc:
                if handle.cancel.is_set() or (isinstance(exc, ToolError) and exc.code == "canceled"):
                    if self.journal is not None:
                        try:
                            self.journal.finish_run(handle.run_id, "canceled")
                        except Exception:
                            pass
                    emitter.run_canceled(reason=str(exc) or "Workspace run canceled.", tool_call_id=tool_call_id)
                else:
                    self._emit_structured_error(emitter, exc, tool_call_id=tool_call_id)

        return self._launch("workspace", work, turn_id=turn_id, run_id=run_id)

    def submit_app_interaction_flow(
        self,
        interaction: Any,
        text: str,
        *,
        turn_id: str | None = None,
        run_id: str | None = None,
        idempotency_key: str | None = None,
    ) -> RunHandle:
        """Run AppInteraction.inspect(), gate apply() on PermissionGate, then execute."""

        def work(handle: RunHandle, emitter: EventEmitter) -> None:
            tool_call_id = uuid4().hex
            emitter.run_started(kind="app_interaction", prompt=text, tool_call_id=tool_call_id)
            if self.journal is not None:
                try:
                    self.journal.begin_run(
                        run_id=handle.run_id,
                        turn_id=handle.turn_id,
                        kind="app_interaction",
                        resumable=False,
                        idempotent=True,
                        checkpoint={"stage": "inspect"},
                    )
                except Exception:
                    pass
            try:
                emitter.phase_changed("Inspecting app window", tool_call_id=tool_call_id)
                preview = interaction.inspect(text, handle.cancel)
                check_turn(handle.cancel)
                emitter.phase_changed("Awaiting approval", tool_call_id=tool_call_id)
                if self.journal is not None:
                    try:
                        self.journal.checkpoint_run(handle.run_id, status="awaiting_approval")
                    except Exception:
                        pass
                risk = score_action_risk(
                    "app_interaction",
                    preview.display(),
                    text,
                    self._active_system_one(),
                    is_write=True,
                    on_event=emitter,
                    run_id=handle.run_id,
                )
                decision = self.permissions.request(
                    emitter,
                    tool="app_interaction",
                    summary=f"Apply Display name {text!r}",
                    details=preview.display(),
                    tool_call_id=tool_call_id,
                    idempotency_key=idempotency_key or f"app:{handle.run_id}",
                    payload=preview,
                    risk_level=risk.risk_level,
                    risk_confidence=risk.confidence,
                    gate_notes=risk.gate_notes,
                    requires_confirmation=risk.requires_confirmation,
                    cancel=handle.cancel,
                )
                if decision.decision == "canceled" or handle.cancel.is_set():
                    interaction.preview = None
                    if self.journal is not None:
                        try:
                            self.journal.finish_run(handle.run_id, "canceled")
                        except Exception:
                            pass
                    emitter.run_canceled(reason=decision.reason or "App interaction canceled.",
                                         tool_call_id=tool_call_id)
                    return
                if not decision.approved:
                    interaction.preview = None
                    if self.journal is not None:
                        try:
                            self.journal.finish_run(handle.run_id, "completed", checkpoint={"outcome": "rejected"})
                        except Exception:
                            pass
                    emitter.run_completed(status="rejected", text="Preview declined.", tool_call_id=tool_call_id)
                    return
                emitter.phase_changed("Applying app actions", tool_call_id=tool_call_id)
                if self.journal is not None:
                    try:
                        self.journal.mark_side_effect_started(handle.run_id, checkpoint={"stage": "apply"})
                    except Exception:
                        pass
                outcome = interaction.apply(
                    preview,
                    cancel=handle.cancel,
                    on_progress=lambda step: emitter.tool_progress(
                        "app_interaction", "progress", "running", step, tool_call_id=tool_call_id
                    ),
                )
                if handle.cancel.is_set() or outcome.status == "stopped":
                    if self.journal is not None:
                        try:
                            self.journal.finish_run(handle.run_id, "canceled")
                        except Exception:
                            pass
                    emitter.run_canceled(reason=outcome.detail, tool_call_id=tool_call_id)
                    return
                if self.journal is not None:
                    try:
                        self.journal.finish_run(handle.run_id, "completed", checkpoint={"outcome": outcome.status})
                    except Exception:
                        pass
                emitter.run_completed(status=outcome.status, text=outcome.display(), result=outcome,
                                      tool_call_id=tool_call_id)
            except Exception as exc:
                if handle.cancel.is_set() or (isinstance(exc, ToolError) and exc.code == "canceled"):
                    if self.journal is not None:
                        try:
                            self.journal.finish_run(handle.run_id, "canceled")
                        except Exception:
                            pass
                    emitter.run_canceled(reason=str(exc) or "App interaction canceled.", tool_call_id=tool_call_id)
                else:
                    self._emit_structured_error(emitter, exc, tool_call_id=tool_call_id)

        return self._launch("app_interaction", work, turn_id=turn_id, run_id=run_id)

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
        """Run ScreenReview off the GUI thread via Turns.review_screen()."""

        def work(handle: RunHandle, emitter: EventEmitter) -> None:
            emitter.run_started(kind="screen_review", task_id=task_id, prompt=text)
            emitter.phase_changed("Reviewing capture")
            try:
                reply = turns.review_screen(
                    task_id,
                    text,
                    capture,
                    on_text=emitter.token_delta,
                    audit=audit,
                    cancel=handle.cancel,
                    ocr_only=ocr_only,
                    mode=mode,
                )
                if handle.cancel.is_set() or getattr(reply, "canceled", False):
                    emitter.run_canceled(reason="Screenshot review canceled.", partial_text=getattr(reply, "text", ""))
                    return
                emitter.run_completed(status="completed", text=getattr(reply, "text", ""), result=reply)
            except Exception as exc:
                if handle.cancel.is_set() or (isinstance(exc, ToolError) and exc.code == "canceled"):
                    emitter.run_canceled(reason=str(exc) or "Screenshot review canceled.")
                else:
                    self._emit_structured_error(emitter, exc, task_id=task_id)

        return self._launch("screen_review", work, turn_id=turn_id, run_id=run_id)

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
        """Run Knowledge.sync() / remove_root() off the GUI thread with typed progress/completion events.

        Automatic syncs pass ``journaled=False``. They repeat by themselves, so an interrupted
        one should not be offered for recovery.
        """
        from .knowledge import SyncStopped

        journal = self.journal if journaled else None

        def work(handle: RunHandle, emitter: EventEmitter) -> None:
            emitter.run_started(kind="knowledge_sync", prompt=str(folder))
            emitter.phase_changed("Removing knowledge folder" if remove else "Syncing knowledge")
            if journal is not None:
                try:
                    journal.begin_run(
                        run_id=handle.run_id,
                        turn_id=handle.turn_id,
                        kind="knowledge_sync",
                        resumable=True,
                        idempotent=True,
                        checkpoint={"folder": str(folder), "select": bool(select), "add": bool(add), "remove": bool(remove)},
                    )
                except Exception:
                    pass
            try:
                import json as _json

                def _report_progress(info: dict[str, Any]) -> None:
                    detail_text = str(info.get("detail") or "Syncing knowledge")
                    emitter.phase_changed(detail_text, detail=_json.dumps(info))

                check_turn(handle.cancel)
                if remove:
                    summary = knowledge.remove_root(folder, stop=handle.cancel, on_progress=_report_progress)
                elif add:
                    summary = knowledge.sync(folder, add=True, stop=handle.cancel, on_progress=_report_progress)
                else:
                    summary = knowledge.sync(folder, select=select, stop=handle.cancel, on_progress=_report_progress)
                if handle.cancel.is_set():
                    if journal is not None:
                        try:
                            journal.finish_run(handle.run_id, "canceled")
                        except Exception:
                            pass
                    emitter.run_canceled(reason="Knowledge sync canceled.")
                    return
                if journal is not None:
                    try:
                        journal.finish_run(handle.run_id, "completed")
                    except Exception:
                        pass
                emitter.run_completed(status="completed", text=str(summary), result=summary)
            except Exception as exc:
                if handle.cancel.is_set() or isinstance(exc, SyncStopped) or (isinstance(exc, ToolError) and exc.code == "canceled"):
                    if journal is not None:
                        try:
                            journal.finish_run(handle.run_id, "canceled")
                        except Exception:
                            pass
                    emitter.run_canceled(reason=str(exc) or "Knowledge sync canceled.")
                else:
                    if journal is not None:
                        try:
                            journal.finish_run(handle.run_id, "failed", error_message=str(exc))
                        except Exception:
                            pass
                    self._emit_structured_error(emitter, exc)

        return self._launch("knowledge_sync", work, turn_id=turn_id, run_id=run_id)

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
        """Execute ToolFlow.direct() off the GUI thread, preserving permission checks and idempotency."""

        def work(handle: RunHandle, emitter: EventEmitter) -> None:
            tool_call_id = uuid4().hex
            is_write = bool(TOOLS.get(name) and TOOLS[name].writes)
            resolved_idem = idempotency_key or (f"tool:{task_id}:{name}:{intent_id}" if intent_id else None)
            emitter.run_started(kind="tool", task_id=task_id, prompt=name, tool_call_id=tool_call_id)
            if self.journal is not None:
                try:
                    self.journal.begin_run(
                        run_id=handle.run_id,
                        turn_id=handle.turn_id,
                        kind="tool",
                        task_id=task_id,
                        resumable=not is_write,
                        idempotent=not is_write,
                        checkpoint={
                            "tool": name,
                            "raw": raw,
                            "intent_id": intent_id,
                            "idempotency_key": resolved_idem,
                            "require_permission": require_permission,
                            "summary": summary or f"Run {name}",
                        },
                    )
                except Exception:
                    pass
            try:
                check_turn(handle.cancel)
                risk = score_action_risk(
                    name,
                    raw,
                    summary or f"Run {name}",
                    self._active_system_one(),
                    is_write=is_write,
                    on_event=emitter,
                    task_id=task_id,
                    run_id=handle.run_id,
                )
                effective_require_permission = bool(
                    require_permission or (risk.system_one_used and risk.requires_confirmation)
                )
                if effective_require_permission:
                    emitter.phase_changed("Awaiting approval", tool_call_id=tool_call_id)
                    if self.journal is not None:
                        try:
                            self.journal.checkpoint_run(handle.run_id, status="awaiting_approval")
                        except Exception:
                            pass
                    decision = self.permissions.request(
                        emitter,
                        tool=name,
                        summary=summary or f"Run {name}",
                        details=raw,
                        tool_call_id=tool_call_id,
                        idempotency_key=resolved_idem,
                        payload={"tool": name, "arguments": raw, "risk": risk.as_dict()},
                        risk_level=risk.risk_level,
                        risk_confidence=risk.confidence,
                        gate_notes=risk.gate_notes,
                        requires_confirmation=risk.requires_confirmation,
                        cancel=handle.cancel,
                    )
                    if self.journal is not None:
                        try:
                            self.journal.record_permission_requested(
                                request_id=decision.request_id,
                                run_id=handle.run_id,
                                tool=name,
                                summary=summary or f"Run {name}",
                                task_id=task_id,
                                idempotency_key=resolved_idem,
                            )
                            self.journal.record_permission_resolved(
                                decision.request_id,
                                decision.decision,
                                decision.reason,
                            )
                        except Exception:
                            pass
                    if decision.decision == "canceled" or handle.cancel.is_set():
                        if self.journal is not None:
                            try:
                                self.journal.finish_run(handle.run_id, "canceled")
                            except Exception:
                                pass
                        emitter.run_canceled(reason=decision.reason or "Tool canceled.", tool_call_id=tool_call_id)
                        return
                    if not decision.approved:
                        if self.journal is not None:
                            try:
                                self.journal.finish_run(handle.run_id, "completed", checkpoint={"outcome": "denied"})
                            except Exception:
                                pass
                        emitter.run_completed(status="denied", text="Tool permission denied.",
                                              tool_call_id=tool_call_id)
                        return
                if is_write and self.journal is not None:
                    try:
                        self.journal.mark_side_effect_started(handle.run_id, checkpoint={"stage": "execute"})
                    except Exception:
                        pass
                emitter.tool_progress(name, "execute", "running", detail=raw, tool_call_id=tool_call_id)
                receipt = tool_flow.direct(task_id, name, raw, intent_id)
                if isinstance(receipt, Receipt):
                    text = f"{receipt.tool.replace('_', ' ').capitalize()} {receipt.status}. {receipt.target or ''}".strip()
                    emitter.tool_progress(
                        receipt.tool,
                        "outcome",
                        receipt.status,
                        detail=receipt.source if receipt.source is not None else text,
                        target=receipt.target,
                        tool_call_id=tool_call_id,
                    )
                    if self.journal is not None:
                        try:
                            self.journal.finish_run(
                                handle.run_id,
                                "completed",
                                checkpoint={"status": receipt.status, "target": receipt.target},
                            )
                        except Exception:
                            pass
                    emitter.run_completed(status=receipt.status, text=text, result=receipt, tool_call_id=tool_call_id)
                else:
                    if self.journal is not None:
                        try:
                            self.journal.finish_run(handle.run_id, "completed")
                        except Exception:
                            pass
                    emitter.run_completed(status="completed", result=receipt, tool_call_id=tool_call_id)
            except Exception as exc:
                if handle.cancel.is_set() or (isinstance(exc, ToolError) and exc.code == "canceled"):
                    if self.journal is not None:
                        try:
                            self.journal.finish_run(handle.run_id, "canceled")
                        except Exception:
                            pass
                    emitter.run_canceled(reason=str(exc) or "Tool canceled.", tool_call_id=tool_call_id)
                else:
                    self._emit_structured_error(emitter, exc, task_id=task_id, tool_call_id=tool_call_id)

        return self._launch("tool", work, turn_id=turn_id, run_id=run_id)

    def submit_custom(
        self,
        fn: Callable[[RunHandle, EventEmitter, PermissionGate], None],
        *,
        kind: str = "custom",
        turn_id: str | None = None,
        run_id: str | None = None,
    ) -> RunHandle:
        """Submit a custom background runtime task with full tracking, cancellation, and permission gating."""

        def work(handle: RunHandle, emitter: EventEmitter) -> None:
            fn(handle, emitter, self.permissions)

        return self._launch(kind, work, turn_id=turn_id, run_id=run_id)

    def approve_permission(self, request_id: str, reason: str = "") -> bool:
        return self.permissions.resolve(request_id, approved=True, reason=reason)

    def deny_permission(self, request_id: str, reason: str = "") -> bool:
        return self.permissions.resolve(request_id, approved=False, reason=reason)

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

        for tracked in tracked_runs:
            tracked.handle.cancel.set()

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
