"""Plain-Python typed runtime events, permission gate, and coalescing dispatcher.

Strict import boundary: this module must never import PySide6 or any GUI toolkit.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import itertools
import threading
import time
from typing import Any, Callable, Literal
from uuid import uuid4

from .errors import StructuredError, classify_error


PermissionChoice = Literal["approved", "denied", "canceled"]


@dataclass(frozen=True)
class RuntimeEvent:
    """Base typed event emitted by Jarvis runtime modules."""

    turn_id: str
    run_id: str
    tool_call_id: str | None = None
    sequence: int = 0
    timestamp_ms: float = field(default_factory=lambda: round(time.monotonic() * 1000.0, 3))
    # Empty for this process. An event read back from the stored stream names the process that wrote it.
    origin: str = field(default="", kw_only=True)


@dataclass(frozen=True)
class RunStartedEvent(RuntimeEvent):
    kind: str = "turn"
    task_id: int | None = None
    prompt: str = ""


@dataclass(frozen=True)
class PhaseChangedEvent(RuntimeEvent):
    phase: str = ""
    detail: str = ""


@dataclass(frozen=True)
class TokenDeltaEvent(RuntimeEvent):
    text: str = ""
    coalesced_count: int = 1


@dataclass(frozen=True)
class EvidenceReadyEvent(RuntimeEvent):
    links: tuple[Any, ...] = ()


@dataclass(frozen=True)
class ToolProgressEvent(RuntimeEvent):
    tool: str = ""
    stage: str = ""
    status: str = ""
    detail: str = ""
    target: str | None = None


@dataclass(frozen=True)
class PermissionRequestedEvent(RuntimeEvent):
    request_id: str = ""
    tool: str = ""
    summary: str = ""
    details: str = ""
    idempotency_key: str | None = None
    payload: Any = None
    risk_level: str | None = None
    risk_confidence: float | None = None
    gate_notes: tuple[str, ...] = ()
    requires_confirmation: bool = True
    # The content as an object the user can edit before approving. See artifacts.py.
    artifact: dict[str, Any] | None = None


@dataclass(frozen=True)
class SteeringAppliedEvent(RuntimeEvent):
    """The run took messages the user sent while it worked."""

    message_ids: tuple[str, ...] = ()
    texts: tuple[str, ...] = ()


@dataclass(frozen=True)
class GateAuditEvent(RuntimeEvent):
    gate: str = ""
    decision: str = ""
    verdict: str = ""
    risk_level: str | None = None
    confidence: float = 0.0
    latency_ms: float = 0.0
    fallback: bool = False
    blocked: bool = False
    notes: tuple[str, ...] = ()
    detail: str = ""


@dataclass(frozen=True)
class PermissionResolvedEvent(RuntimeEvent):
    request_id: str = ""
    decision: PermissionChoice = "denied"
    reason: str = ""


@dataclass(frozen=True)
class RunCanceledEvent(RuntimeEvent):
    reason: str = "Canceled."
    partial_text: str = ""


@dataclass(frozen=True)
class RunErrorEvent(RuntimeEvent):
    code: str = "runtime_error"
    message: str = ""
    recoverable: bool = True
    user_message: str = ""
    detail: str = ""
    category: str = "runtime"

    def __post_init__(self) -> None:
        if not self.user_message and self.message:
            object.__setattr__(self, "user_message", self.message)
        elif not self.message and self.user_message:
            object.__setattr__(self, "message", self.user_message)
        if not self.detail:
            object.__setattr__(self, "detail", self.message or self.user_message)


@dataclass(frozen=True)
class RunCompletedEvent(RuntimeEvent):
    status: str = "completed"
    text: str = ""
    result: Any = None
    links: tuple[Any, ...] = ()


@dataclass(frozen=True)
class VoiceStateEvent(RuntimeEvent):
    state: str = "Ready"  # Ready | Listening | Processing | Speaking | Interrupted | Unavailable
    phase: str = "Ready"
    detail: str = ""
    transcript: str = ""
    text: str = ""
    task_id: int | None = None
    mic_open: bool = False
    muted: bool = False
    wake_enabled: bool = False
    wake_status: str = "Wake word off"
    available: bool = True
    input_device: Any = None
    output_device: Any = None
    interrupt_latency_ms: float | None = None
    reason: str = ""


@dataclass(frozen=True)
class VoiceLevelEvent(RuntimeEvent):
    level: float = 0.0
    peak: float = 0.0
    mic_open: bool = False


@dataclass(frozen=True)
class VoiceTranscriptEvent(RuntimeEvent):
    text: str = ""
    is_final: bool = False
    task_id: int | None = None


@dataclass(frozen=True)
class VoiceResponseDeltaEvent(RuntimeEvent):
    text: str = ""
    task_id: int | None = None


@dataclass(frozen=True)
class VoiceTurnCompletedEvent(RuntimeEvent):
    task_id: int | None = None
    transcript: str = ""
    text: str = ""
    canceled: bool = False


@dataclass(frozen=True)
class VoiceDeviceEvent(RuntimeEvent):
    device_kind: str = "input"
    input_device: Any = None
    output_device: Any = None
    available: bool = True
    detail: str = ""


@dataclass(frozen=True)
class ContextBudgetEvent(RuntimeEvent):
    """Typed context ceiling & KV cache telemetry event for UI context meters."""

    context_limit_tokens: int = 4096
    kv_cache_type: str = "f16"
    kv_cache_k: str = "f16"
    kv_cache_v: str = "f16"
    flash_attn: str = "auto"
    profile_id: str = ""
    used_tokens: int = 0
    available_input_tokens: int = 0
    reserved_output_tokens: int = 0
    buckets: dict[str, int] = field(default_factory=dict)
    used: dict[str, int] = field(default_factory=dict)


class SequenceGenerator:
    """Thread-safe monotonic sequence number generator for runtime events."""

    def __init__(self, start: int = 1) -> None:
        self._lock = threading.Lock()
        self._counter = itertools.count(start)

    def next(self) -> int:
        with self._lock:
            return next(self._counter)


class EventEmitter:
    """Binds stable turn/run IDs and monotonic sequence numbers to emitted events."""

    def __init__(
        self,
        sink: Callable[[RuntimeEvent], None],
        *,
        turn_id: str | None = None,
        run_id: str | None = None,
        sequences: SequenceGenerator | None = None,
    ) -> None:
        self._sink = sink
        self.turn_id = turn_id or uuid4().hex
        self.run_id = run_id or uuid4().hex
        self._sequences = sequences or SequenceGenerator()

    def next_sequence(self) -> int:
        return self._sequences.next()

    def emit(self, event: RuntimeEvent) -> RuntimeEvent:
        self._sink(event)
        return event

    def run_started(self, *, kind: str = "turn", task_id: int | None = None, prompt: str = "",
                    tool_call_id: str | None = None) -> RunStartedEvent:
        return self.emit(RunStartedEvent(
            turn_id=self.turn_id,
            run_id=self.run_id,
            tool_call_id=tool_call_id,
            sequence=self.next_sequence(),
            kind=kind,
            task_id=task_id,
            prompt=prompt,
        ))

    def phase_changed(self, phase: str, detail: str = "", *, tool_call_id: str | None = None) -> PhaseChangedEvent:
        return self.emit(PhaseChangedEvent(
            turn_id=self.turn_id,
            run_id=self.run_id,
            tool_call_id=tool_call_id,
            sequence=self.next_sequence(),
            phase=phase,
            detail=detail,
        ))

    def token_delta(self, text: str, *, tool_call_id: str | None = None) -> TokenDeltaEvent | None:
        if not text:
            return None
        return self.emit(TokenDeltaEvent(
            turn_id=self.turn_id,
            run_id=self.run_id,
            tool_call_id=tool_call_id,
            sequence=self.next_sequence(),
            text=text,
            coalesced_count=1,
        ))

    def evidence_ready(self, links: tuple[Any, ...], *, tool_call_id: str | None = None) -> EvidenceReadyEvent:
        return self.emit(EvidenceReadyEvent(
            turn_id=self.turn_id,
            run_id=self.run_id,
            tool_call_id=tool_call_id,
            sequence=self.next_sequence(),
            links=tuple(links),
        ))

    def tool_progress(self, tool: str, stage: str, status: str, detail: str = "", *,
                      target: str | None = None, tool_call_id: str | None = None) -> ToolProgressEvent:
        return self.emit(ToolProgressEvent(
            turn_id=self.turn_id,
            run_id=self.run_id,
            tool_call_id=tool_call_id,
            sequence=self.next_sequence(),
            tool=tool,
            stage=stage,
            status=status,
            detail=detail,
            target=target,
        ))

    def permission_requested(self, request_id: str, tool: str, summary: str, details: str = "", *,
                             idempotency_key: str | None = None, payload: Any = None,
                             tool_call_id: str | None = None,
                             risk_level: str | None = None,
                             risk_confidence: float | None = None,
                             gate_notes: tuple[str, ...] = (),
                             requires_confirmation: bool = True,
                             artifact: dict[str, Any] | None = None) -> PermissionRequestedEvent:
        return self.emit(PermissionRequestedEvent(
            turn_id=self.turn_id,
            run_id=self.run_id,
            tool_call_id=tool_call_id,
            sequence=self.next_sequence(),
            request_id=request_id,
            tool=tool,
            summary=summary,
            details=details,
            idempotency_key=idempotency_key,
            payload=payload,
            risk_level=risk_level,
            risk_confidence=risk_confidence,
            gate_notes=tuple(gate_notes),
            requires_confirmation=bool(requires_confirmation),
            artifact=artifact,
        ))

    def steering_applied(self, taken: list[tuple[str, str]]) -> SteeringAppliedEvent:
        return self.emit(SteeringAppliedEvent(
            turn_id=self.turn_id,
            run_id=self.run_id,
            sequence=self.next_sequence(),
            message_ids=tuple(message_id for message_id, _ in taken),
            texts=tuple(text for _, text in taken),
        ))

    def gate_audit(
        self,
        *,
        gate: str,
        decision: str,
        verdict: str = "",
        risk_level: str | None = None,
        confidence: float = 0.0,
        latency_ms: float = 0.0,
        fallback: bool = False,
        blocked: bool = False,
        notes: tuple[str, ...] = (),
        detail: str = "",
        tool_call_id: str | None = None,
    ) -> GateAuditEvent:
        return self.emit(GateAuditEvent(
            turn_id=self.turn_id,
            run_id=self.run_id,
            tool_call_id=tool_call_id,
            sequence=self.next_sequence(),
            gate=gate,
            decision=decision,
            verdict=verdict,
            risk_level=risk_level,
            confidence=float(confidence),
            latency_ms=float(latency_ms),
            fallback=bool(fallback),
            blocked=bool(blocked),
            notes=tuple(notes),
            detail=detail,
        ))

    def permission_resolved(self, request_id: str, decision: PermissionChoice, reason: str = "", *,
                            tool_call_id: str | None = None) -> PermissionResolvedEvent:
        return self.emit(PermissionResolvedEvent(
            turn_id=self.turn_id,
            run_id=self.run_id,
            tool_call_id=tool_call_id,
            sequence=self.next_sequence(),
            request_id=request_id,
            decision=decision,
            reason=reason,
        ))

    def run_canceled(self, reason: str = "Canceled.", partial_text: str = "", *,
                     tool_call_id: str | None = None) -> RunCanceledEvent:
        return self.emit(RunCanceledEvent(
            turn_id=self.turn_id,
            run_id=self.run_id,
            tool_call_id=tool_call_id,
            sequence=self.next_sequence(),
            reason=reason,
            partial_text=partial_text,
        ))

    def run_error(
        self,
        code: str,
        message: str,
        *,
        recoverable: bool = True,
        user_message: str | None = None,
        detail: str = "",
        category: str = "runtime",
        tool_call_id: str | None = None,
    ) -> RunErrorEvent:
        resolved_user = user_message if user_message is not None else message
        return self.emit(RunErrorEvent(
            turn_id=self.turn_id,
            run_id=self.run_id,
            tool_call_id=tool_call_id,
            sequence=self.next_sequence(),
            code=code,
            message=resolved_user,
            recoverable=recoverable,
            user_message=resolved_user,
            detail=detail or message,
            category=category,
        ))

    def run_error_from_exception(
        self,
        exc: BaseException,
        *,
        tool_call_id: str | None = None,
    ) -> RunErrorEvent:
        structured: StructuredError = classify_error(exc)
        return self.run_error(
            code=structured.code,
            message=structured.user_message,
            recoverable=structured.recoverable,
            user_message=structured.user_message,
            detail=structured.detail,
            category=structured.category,
            tool_call_id=tool_call_id,
        )

    def run_completed(self, status: str = "completed", text: str = "", *, result: Any = None,
                      links: tuple[Any, ...] = (), tool_call_id: str | None = None) -> RunCompletedEvent:
        return self.emit(RunCompletedEvent(
            turn_id=self.turn_id,
            run_id=self.run_id,
            tool_call_id=tool_call_id,
            sequence=self.next_sequence(),
            status=status,
            text=text,
            result=result,
            links=tuple(links),
        ))

    def context_budget(
        self,
        *,
        context_limit_tokens: int,
        kv_cache_type: str = "f16",
        kv_cache_k: str = "f16",
        kv_cache_v: str = "f16",
        flash_attn: str = "auto",
        profile_id: str = "",
        used_tokens: int = 0,
        available_input_tokens: int = 0,
        reserved_output_tokens: int = 0,
        buckets: dict[str, int] | None = None,
        used: dict[str, int] | None = None,
        tool_call_id: str | None = None,
    ) -> ContextBudgetEvent:
        return self.emit(ContextBudgetEvent(
            turn_id=self.turn_id,
            run_id=self.run_id,
            tool_call_id=tool_call_id,
            sequence=self.next_sequence(),
            context_limit_tokens=int(context_limit_tokens),
            kv_cache_type=str(kv_cache_type),
            kv_cache_k=str(kv_cache_k),
            kv_cache_v=str(kv_cache_v),
            flash_attn=str(flash_attn),
            profile_id=str(profile_id),
            used_tokens=int(used_tokens),
            available_input_tokens=int(available_input_tokens),
            reserved_output_tokens=int(reserved_output_tokens),
            buckets=dict(buckets) if buckets else {},
            used=dict(used) if used else {},
        ))


@dataclass(frozen=True)
class PermissionDecision:
    request_id: str
    decision: PermissionChoice
    reason: str = ""
    # What the user changed in the artifact before approving it.
    changes: dict[str, Any] | None = None

    @property
    def approved(self) -> bool:
        return self.decision == "approved"


class _PendingPermission:
    def __init__(self, request_id: str, run_id: str, cancel: threading.Event | None) -> None:
        self.request_id = request_id
        self.run_id = run_id
        self.cancel = cancel
        self.decision: PermissionDecision | None = None


class PermissionGate:
    """Thread-safe, idempotent permission wait/resolve gate for worker threads.

    Workers block on wait() off the GUI thread. Calling resolve(), cancel_run(),
    cancel_all(), or setting the run's cancel Event immediately unblocks the worker.
    """

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._pending: dict[str, _PendingPermission] = {}
        self._resolved: dict[str, PermissionDecision] = {}
        self._idempotency: dict[str, PermissionDecision] = {}
        self._closed = False
        self._close_reason = "Application shutting down."

    def request(
        self,
        emitter: EventEmitter,
        *,
        tool: str,
        summary: str,
        details: str = "",
        tool_call_id: str | None = None,
        idempotency_key: str | None = None,
        payload: Any = None,
        risk_level: str | None = None,
        risk_confidence: float | None = None,
        gate_notes: tuple[str, ...] = (),
        requires_confirmation: bool = True,
        cancel: threading.Event | None = None,
        timeout: float | None = None,
        request_id: str | None = None,
        artifact: dict[str, Any] | None = None,
        withdraw: Callable[[], bool] | None = None,
    ) -> PermissionDecision:
        """withdraw ends the wait without an answer once it returns True, as when the user redirects the run."""
        request_id = request_id or uuid4().hex
        with self._cond:
            if idempotency_key is not None and idempotency_key in self._idempotency:
                return self._idempotency[idempotency_key]
            if self._closed or (cancel is not None and cancel.is_set()):
                reason = self._close_reason if self._closed else "Run canceled before permission decision."
                decision = PermissionDecision(request_id, "canceled", reason)
                self._resolved[request_id] = decision
                emitter.permission_resolved(request_id, "canceled", reason, tool_call_id=tool_call_id)
                return decision
            pending = _PendingPermission(request_id, emitter.run_id, cancel)
            self._pending[request_id] = pending

        emitter.permission_requested(
            request_id=request_id,
            tool=tool,
            summary=summary,
            details=details,
            idempotency_key=idempotency_key,
            payload=payload,
            tool_call_id=tool_call_id,
            risk_level=risk_level,
            risk_confidence=risk_confidence,
            gate_notes=tuple(gate_notes),
            requires_confirmation=bool(requires_confirmation),
            artifact=artifact,
        )

        deadline = None if timeout is None else (time.monotonic() + timeout)
        with self._cond:
            while pending.decision is None:
                if self._closed:
                    pending.decision = PermissionDecision(request_id, "canceled", self._close_reason)
                    break
                if cancel is not None and cancel.is_set():
                    pending.decision = PermissionDecision(request_id, "canceled", "Run canceled.")
                    break
                if withdraw is not None and withdraw():
                    pending.decision = PermissionDecision(request_id, "canceled", "Replaced after your message.")
                    break
                wait_for = 0.05
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        pending.decision = PermissionDecision(request_id, "canceled", "Permission request timed out.")
                        break
                    wait_for = min(wait_for, remaining)
                self._cond.wait(timeout=wait_for)
            self._pending.pop(request_id, None)
            decision = pending.decision
            self._resolved[request_id] = decision
            if idempotency_key is not None and decision.decision in {"approved", "denied"}:
                self._idempotency[idempotency_key] = decision

        emitter.permission_resolved(request_id, decision.decision, decision.reason, tool_call_id=tool_call_id)
        return decision

    def resolve(self, request_id: str, *, approved: bool, reason: str = "",
                changes: dict[str, Any] | None = None) -> bool:
        """Resolve a pending permission request once. Duplicate calls are safe no-ops."""
        with self._cond:
            pending = self._pending.get(request_id)
            if pending is None or pending.decision is not None:
                return False
            choice: PermissionChoice = "approved" if approved else "denied"
            pending.decision = PermissionDecision(request_id, choice, reason, changes if approved else None)
            self._cond.notify_all()
            return True

    def cancel_run(self, run_id: str, reason: str = "Run canceled.") -> int:
        """Unblock all pending permission requests belonging to run_id."""
        count = 0
        with self._cond:
            for pending in self._pending.values():
                if pending.run_id == run_id and pending.decision is None:
                    pending.decision = PermissionDecision(pending.request_id, "canceled", reason)
                    count += 1
            if count:
                self._cond.notify_all()
        return count

    def cancel_all(self, reason: str = "Application shutting down.", *, close: bool = False) -> int:
        """Unblock every waiting permission request (used during cancel-all or shutdown)."""
        count = 0
        with self._cond:
            if close:
                self._closed = True
                self._close_reason = reason
            for pending in self._pending.values():
                if pending.decision is None:
                    pending.decision = PermissionDecision(pending.request_id, "canceled", reason)
                    count += 1
            self._cond.notify_all()
        return count


@dataclass
class _TokenBatch:
    turn_id: str
    run_id: str
    tool_call_id: str | None
    sequence: int
    first_monotonic: float
    timestamp_ms: float
    chunks: list[str]
    coalesced_count: int = 1
    char_count: int = 0

    def to_event(self) -> TokenDeltaEvent:
        return TokenDeltaEvent(
            turn_id=self.turn_id,
            run_id=self.run_id,
            tool_call_id=self.tool_call_id,
            sequence=self.sequence,
            timestamp_ms=self.timestamp_ms,
            text="".join(self.chunks),
            coalesced_count=self.coalesced_count,
        )


@dataclass(frozen=True)
class DispatcherStats:
    received_events: int
    delivered_events: int
    received_tokens: int
    delivered_token_batches: int
    backpressure_waits: int


class EventDispatcher:
    """Bounded, coalescing background event dispatcher with explicit backpressure.

    - High-frequency TokenDeltaEvent items are coalesced over flush_interval_ms (~20-30 ms)
      so fast local inference cannot flood the UI event loop.
    - All non-token events (lifecycle, tool progress, permission requests, cancellation,
      errors) are lossless and flush any buffered tokens for their run first to preserve
      strict causal ordering.
    - Bounded queue size and token buffer high-water mark apply explicit backpressure to
      producers while remaining immediately interruptible on shutdown.
    """

    def __init__(
        self,
        sink: Callable[[RuntimeEvent], None],
        *,
        flush_interval_ms: float = 25.0,
        max_queue_size: int = 256,
        max_coalesced_chars: int = 16384,
        name: str = "jarvis-event-dispatcher",
    ) -> None:
        if flush_interval_ms <= 0:
            raise ValueError("flush_interval_ms must be positive.")
        if max_queue_size < 1:
            raise ValueError("max_queue_size must be at least 1.")
        if max_coalesced_chars < 64:
            raise ValueError("max_coalesced_chars must be at least 64.")
        self._sink = sink
        self._flush_interval_s = flush_interval_ms / 1000.0
        self._max_queue_size = max_queue_size
        self._max_coalesced_chars = max_coalesced_chars
        self._cond = threading.Condition()
        self._queue: deque[RuntimeEvent] = deque()
        self._pending_tokens: dict[tuple[str, str, str | None], _TokenBatch] = {}
        self._pending_chars = 0
        self._closed = False
        self._drain_on_close = True
        self._in_flight = 0
        self._received_events = 0
        self._delivered_events = 0
        self._received_tokens = 0
        self._delivered_token_batches = 0
        self._backpressure_waits = 0
        self._thread = threading.Thread(target=self._loop, name=name, daemon=True)
        self._thread.start()

    def _flush_pending_locked(self, run_key: tuple[str, str] | None = None) -> None:
        if not self._pending_tokens:
            return
        keys = [
            key for key in self._pending_tokens
            if run_key is None or (key[0], key[1]) == run_key
        ]
        # Preserve original emission order by sequence number.
        keys.sort(key=lambda key: self._pending_tokens[key].sequence)
        for key in keys:
            batch = self._pending_tokens.pop(key)
            self._pending_chars -= batch.char_count
            self._queue.append(batch.to_event())

    def emit(self, event: RuntimeEvent, *, cancel: threading.Event | None = None) -> None:
        with self._cond:
            if self._closed:
                return
            self._received_events += 1
            if isinstance(event, TokenDeltaEvent):
                self._received_tokens += 1
                # Apply backpressure if the coalesced token buffer is saturated.
                while (
                    not self._closed
                    and self._pending_chars >= self._max_coalesced_chars * 2
                    and (cancel is None or not cancel.is_set())
                ):
                    self._backpressure_waits += 1
                    self._cond.notify_all()
                    self._cond.wait(timeout=self._flush_interval_s)
                if self._closed:
                    return
                key = (event.turn_id, event.run_id, event.tool_call_id)
                batch = self._pending_tokens.get(key)
                if batch is None:
                    self._pending_tokens[key] = _TokenBatch(
                        turn_id=event.turn_id,
                        run_id=event.run_id,
                        tool_call_id=event.tool_call_id,
                        sequence=event.sequence,
                        first_monotonic=time.monotonic(),
                        timestamp_ms=event.timestamp_ms,
                        chunks=[event.text],
                        coalesced_count=event.coalesced_count,
                        char_count=len(event.text),
                    )
                else:
                    batch.chunks.append(event.text)
                    batch.coalesced_count += event.coalesced_count
                    batch.char_count += len(event.text)
                self._pending_chars += len(event.text)
                if self._pending_chars >= self._max_coalesced_chars:
                    self._flush_pending_locked((event.turn_id, event.run_id))
                    self._cond.notify_all()
                else:
                    # Wake the dispatcher so it schedules the flush window timer.
                    self._cond.notify()
                return

            # Lossless control/lifecycle/permission/error/cancel event:
            # Apply bounded backpressure when queue is full, unless shutting down or canceled.
            is_terminal = isinstance(event, (RunCanceledEvent, RunErrorEvent, PermissionResolvedEvent))
            while (
                not self._closed
                and not is_terminal
                and len(self._queue) >= self._max_queue_size
                and (cancel is None or not cancel.is_set())
            ):
                self._backpressure_waits += 1
                self._cond.notify_all()
                self._cond.wait(timeout=0.05)
            if self._closed:
                return
            # Flush any buffered tokens for this run first so ordering is strictly preserved.
            self._flush_pending_locked((event.turn_id, event.run_id))
            self._queue.append(event)
            self._cond.notify_all()

    def flush(self, timeout: float = 2.0) -> bool:
        """Force-flush buffered tokens and wait until all queued events are delivered."""
        deadline = time.monotonic() + timeout
        with self._cond:
            self._flush_pending_locked()
            self._cond.notify_all()
            while (self._queue or self._pending_tokens or self._in_flight > 0) and not self._closed:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._cond.wait(timeout=min(0.05, remaining))
            return not self._queue and not self._pending_tokens and self._in_flight == 0

    def stats(self) -> DispatcherStats:
        with self._cond:
            return DispatcherStats(
                received_events=self._received_events,
                delivered_events=self._delivered_events,
                received_tokens=self._received_tokens,
                delivered_token_batches=self._delivered_token_batches,
                backpressure_waits=self._backpressure_waits,
            )

    def close(self, *, drain: bool = True, timeout: float = 2.0) -> bool:
        with self._cond:
            self._drain_on_close = drain
            if drain:
                self._flush_pending_locked()
            else:
                self._pending_tokens.clear()
                self._pending_chars = 0
                self._queue.clear()
            self._closed = True
            self._cond.notify_all()
        self._thread.join(timeout=timeout)
        return not self._thread.is_alive()

    def _next_flush_delay_locked(self, now: float) -> float | None:
        if not self._pending_tokens:
            return None
        earliest = min(batch.first_monotonic for batch in self._pending_tokens.values())
        return max(0.0, (earliest + self._flush_interval_s) - now)

    def _flush_due_locked(self, now: float) -> None:
        due = [
            key for key, batch in self._pending_tokens.items()
            if (now - batch.first_monotonic) >= self._flush_interval_s
        ]
        due.sort(key=lambda key: self._pending_tokens[key].sequence)
        for key in due:
            batch = self._pending_tokens.pop(key)
            self._pending_chars -= batch.char_count
            self._queue.append(batch.to_event())

    def _loop(self) -> None:
        while True:
            batch_to_deliver: list[RuntimeEvent] = []
            with self._cond:
                while True:
                    now = time.monotonic()
                    self._flush_due_locked(now)
                    if self._queue:
                        while self._queue:
                            batch_to_deliver.append(self._queue.popleft())
                        self._in_flight += len(batch_to_deliver)
                        self._cond.notify_all()
                        break
                    if self._closed:
                        if self._drain_on_close and self._pending_tokens:
                            self._flush_pending_locked()
                            continue
                        self._cond.notify_all()
                        return
                    delay = self._next_flush_delay_locked(now)
                    self._cond.wait(timeout=delay)

            for event in batch_to_deliver:
                try:
                    self._sink(event)
                finally:
                    with self._cond:
                        self._in_flight -= 1
                        self._delivered_events += 1
                        if isinstance(event, TokenDeltaEvent):
                            self._delivered_token_batches += 1
                        self._cond.notify_all()
