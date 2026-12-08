"""Pure projection model for the Task & Agent Workbench.

Strict architecture rule: this module holds NO duplicate task state machine and
never imports PySide6. Every snapshot, status badge, operation stage, error,
artifact, permission gate, and recovery eligibility flag is projected strictly
from real `RuntimeEvent`s, `State` SQLite records, `RunJournal`/`RecoveryReport`,
and `RuntimeController.active_runs()`.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import time
from typing import Any, Literal, Sequence

from ..recovery import RecoveredRun, RecoveryReport
from ..runtime_events import (
    EvidenceReadyEvent,
    PermissionRequestedEvent,
    PermissionResolvedEvent,
    PhaseChangedEvent,
    RunCanceledEvent,
    RunCompletedEvent,
    RunErrorEvent,
    RunStartedEvent,
    RuntimeEvent,
    TokenDeltaEvent,
    ToolProgressEvent,
)
from ..tool_flow import Receipt

TaskRuntimeState = Literal[
    "Queued",
    "Running",
    "Awaiting Approval",
    "Completed",
    "Interrupted",
    "Failed",
]

OperationStage = Literal["Planned", "Proposed", "Executed", "Verified"]

RUNTIME_STATE_TONES: dict[TaskRuntimeState, str] = {
    "Queued": "neutral",
    "Running": "accent",
    "Awaiting Approval": "warning",
    "Completed": "success",
    "Interrupted": "warning",
    "Failed": "danger",
}

OPERATION_STAGE_TONES: dict[OperationStage, str] = {
    "Planned": "neutral",
    "Proposed": "warning",
    "Executed": "accent",
    "Verified": "success",
}

OPERATION_STAGE_ICONS: dict[OperationStage, str] = {
    "Planned": "tasks",
    "Proposed": "shield",
    "Executed": "tool",
    "Verified": "check",
}

_EXECUTED_RECEIPT_STATUSES = frozenset({
    "created",
    "updated",
    "written",
    "read",
    "replayed",
    "applied",
    "completed",
    "ok",
})

_VERIFIED_STATUSES = frozenset({
    "verified",
    "passed",
    "answered",
})


@dataclass(frozen=True)
class WorkbenchPermission:
    """Projected permission request/resolution from PermissionGate or State."""

    request_id: str
    run_id: str
    tool: str
    summary: str
    details: str
    decision: str
    reason: str = ""
    idempotency_key: str | None = None
    task_id: int | None = None
    is_live_pending: bool = False


@dataclass(frozen=True)
class WorkbenchOperation:
    """Projected operation step categorized strictly as Planned, Proposed, Executed, or Verified."""

    op_id: str
    stage: OperationStage
    tool: str
    title: str
    status: str
    input_text: str = ""
    output_text: str = ""
    target: str | None = None
    idempotency_key: str | None = None
    timestamp: str = ""
    source: str = "event"


@dataclass(frozen=True)
class WorkbenchError:
    """Projected structured error from RunErrorEvent, workflow_runs, or State.error_events."""

    code: str
    category: str
    user_message: str
    detail: str
    recoverable: bool
    run_id: str | None = None
    task_id: int | None = None
    timestamp: str = ""


@dataclass(frozen=True)
class WorkbenchArtifact:
    """Projected linked artifact from State, ToolFlow Receipt, Workspace Outcome, or EvidenceReadyEvent."""

    artifact_id: str
    title: str
    kind: str
    path: str
    summary: str = ""
    content: str = ""
    tab_key: str = "artifacts"


@dataclass(frozen=True)
class WorkbenchRunSnapshot:
    """Immutable projected view of a single runtime run or task."""

    run_id: str
    turn_id: str
    task_id: int | None
    kind: str
    title: str
    state: TaskRuntimeState
    state_tone: str
    phase_detail: str
    elapsed_ms: float | None
    elapsed_label: str
    is_active: bool
    can_cancel: bool
    can_resume: bool
    resume_blocked_reason: str
    resumable: bool
    idempotent: bool
    side_effect_committed: bool
    idempotency_key: str | None
    checkpoint: dict[str, Any]
    pending_permissions: tuple[WorkbenchPermission, ...]
    permissions: tuple[WorkbenchPermission, ...]
    operations: tuple[WorkbenchOperation, ...]
    errors: tuple[WorkbenchError, ...]
    artifacts: tuple[WorkbenchArtifact, ...]
    started_at: str = ""
    finished_at: str = ""
    outcome_status: str = ""
    outcome_text: str = ""

    def operations_by_stage(self, stage: OperationStage) -> tuple[WorkbenchOperation, ...]:
        return tuple(op for op in self.operations if op.stage == stage)


def format_elapsed_ms(elapsed_ms: float | None) -> str:
    """Format a real elapsed duration in milliseconds into a concise label."""
    if elapsed_ms is None or elapsed_ms < 0:
        return "—"
    if elapsed_ms < 1000.0:
        return f"{int(round(elapsed_ms))} ms"
    seconds = elapsed_ms / 1000.0
    if seconds < 60.0:
        return f"{seconds:.1f} s"
    mins = int(seconds // 60)
    rem = int(round(seconds - mins * 60))
    if rem == 60:
        mins += 1
        rem = 0
    return f"{mins}m {rem:02d}s"


def _parse_sqlite_utc(stamp: str | None) -> datetime | None:
    if not stamp:
        return None
    text = str(stamp).strip()
    if not text:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S.%f"):
        try:
            return datetime.strptime(text, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


def _humanize_tool(name: str) -> str:
    cleaned = (name or "").strip()
    if not cleaned:
        return "Operation"
    return cleaned.replace("_", " ").capitalize()


def _format_json_pretty(raw: str) -> str:
    text = (raw or "").strip()
    if not text:
        return ""
    try:
        parsed = json.loads(text)
        return json.dumps(parsed, indent=2, ensure_ascii=False)
    except Exception:
        return text


def _classify_tool_event_stage(stage: str, code: str) -> OperationStage:
    s = (stage or "").strip().lower()
    c = (code or "").strip().lower()
    if s in {"verify", "verified"} or c in _VERIFIED_STATUSES:
        return "Verified"
    if s == "answer" and c == "answered":
        return "Verified"
    if s in {"route", "plan", "inspect"}:
        return "Planned"
    if s in {"proposal", "propose", "permission"}:
        return "Proposed"
    if s in {"execute", "outcome", "apply"}:
        return "Executed"
    if s == "progress":
        return "Planned"
    return "Executed"


def _evaluate_resumability(
    wf_row: dict[str, Any] | None,
    recovered: RecoveredRun | None,
    uncertain_task_ids: set[int],
) -> tuple[bool, str]:
    """Derive recovery eligibility strictly from persisted workflow_runs / RecoveryReport."""
    if wf_row is None and recovered is None:
        return False, ""
    status = str(wf_row.get("status") or "") if wf_row is not None else "interrupted"
    if status != "interrupted":
        return False, ""
    if recovered is not None:
        return bool(recovered.can_resume), recovered.reason
    assert wf_row is not None
    task_id = wf_row.get("task_id")
    has_side_effect = bool(wf_row.get("side_effect_committed"))
    is_idempotent = bool(wf_row.get("idempotent"))
    is_resumable = bool(wf_row.get("resumable"))
    if has_side_effect:
        return False, (
            "Non-idempotent side effect may have already started or committed; "
            "manual inspection required before retrying."
        )
    if not is_idempotent:
        return False, "Workflow is non-idempotent and cannot be automatically resumed."
    if task_id is not None and int(task_id) in uncertain_task_ids:
        return False, "Task has an uncertain write intent (outcome unknown); inspect target before retrying."
    if not is_resumable:
        return False, str(wf_row.get("error_message") or "Interrupted run was not marked as resumable.")
    return True, "Interrupted in an explicitly resumable, idempotent state."


class TaskWorkbenchProjector:
    """Projects real RuntimeEvents + State + RecoveryReport into WorkbenchRunSnapshots.

    This class does NOT own or mutate task state. It simply records observed
    RuntimeEvents by run_id and computes fresh read-only projections on demand
    from those events + State database rows + active RunHandles.
    """

    def __init__(self, *, max_event_runs: int = 200) -> None:
        self._max_event_runs = max(16, int(max_event_runs))
        self._events_by_run: dict[str, list[RuntimeEvent]] = {}
        self._run_order: list[str] = []
        self._recovery_report: RecoveryReport | None = None

    def clear(self) -> None:
        self._events_by_run.clear()
        self._run_order.clear()
        self._recovery_report = None

    def set_recovery_report(self, report: RecoveryReport | None) -> None:
        self._recovery_report = report

    @property
    def recovery_report(self) -> RecoveryReport | None:
        return self._recovery_report

    def record_event(self, event: RuntimeEvent) -> str:
        """Append a real RuntimeEvent to the projection log and return its run_id."""
        run_id = event.run_id
        bucket = self._events_by_run.get(run_id)
        if bucket is None:
            bucket = []
            self._events_by_run[run_id] = bucket
            self._run_order.append(run_id)
            if len(self._run_order) > self._max_event_runs:
                oldest = self._run_order.pop(0)
                self._events_by_run.pop(oldest, None)
        bucket.append(event)
        return run_id

    def project(
        self,
        *,
        state: Any | None = None,
        active_runs: Sequence[Any] = (),
        task_filter: int | None = None,
        now_monotonic_ms: float | None = None,
    ) -> tuple[WorkbenchRunSnapshot, ...]:
        """Compute current read-only WorkbenchRunSnapshots from live events + State."""
        now_ms = round(time.monotonic() * 1000.0, 3) if now_monotonic_ms is None else now_monotonic_ms

        active_by_run: dict[str, Any] = {str(h.run_id): h for h in active_runs}
        recovered_by_run: dict[str, RecoveredRun] = {}
        if self._recovery_report is not None:
            for rec in self._recovery_report.interrupted_runs:
                recovered_by_run[rec.run_id] = rec

        # Load real persisted records from State (if available).
        wf_by_run: dict[str, dict[str, Any]] = {}
        wf_order: list[str] = []
        perms_by_run: dict[str, list[dict[str, Any]]] = {}
        errors_by_run: dict[str, list[dict[str, Any]]] = {}
        errors_by_task: dict[int, list[dict[str, Any]]] = {}
        tasks_by_id: dict[int, dict[str, Any]] = {}
        tool_events_by_task: dict[int, list[dict[str, Any]]] = {}
        uncertain_task_ids: set[int] = set()

        if state is not None:
            try:
                for row in state.workflow_runs(limit=100):
                    rid = str(row["run_id"])
                    wf_by_run[rid] = row
                    wf_order.append(rid)
            except Exception:
                pass
            try:
                for row in state.permission_records(limit=200):
                    perms_by_run.setdefault(str(row["run_id"]), []).append(row)
            except Exception:
                pass
            try:
                for row in state.error_events(limit=100):
                    if row.get("run_id"):
                        errors_by_run.setdefault(str(row["run_id"]), []).append(row)
                    elif row.get("task_id") is not None:
                        errors_by_task.setdefault(int(row["task_id"]), []).append(row)
            except Exception:
                pass
            try:
                for row in state.uncertain_tool_writes():
                    if row.get("task_id") is not None:
                        uncertain_task_ids.add(int(row["task_id"]))
            except Exception:
                pass
            try:
                for row in state.list_tasks():
                    tid = int(row["id"])
                    try:
                        tasks_by_id[tid] = state.status(tid)
                    except Exception:
                        tasks_by_id[tid] = dict(row) | {"state": {}}
            except Exception:
                pass

        # Collect all known run_ids: live events (newest first), active handles, then persisted workflow_runs.
        ordered_run_ids: list[str] = []
        seen: set[str] = set()
        for rid in reversed(self._run_order):
            if rid not in seen:
                seen.add(rid)
                ordered_run_ids.append(rid)
        for rid in active_by_run:
            if rid not in seen:
                seen.add(rid)
                ordered_run_ids.append(rid)
        for rid in wf_order:
            if rid not in seen:
                seen.add(rid)
                ordered_run_ids.append(rid)

        snapshots: list[WorkbenchRunSnapshot] = []
        tasks_with_runs: set[int] = set()

        for rid in ordered_run_ids:
            events = self._events_by_run.get(rid, ())
            wf_row = wf_by_run.get(rid)
            active_handle = active_by_run.get(rid)
            recovered = recovered_by_run.get(rid)
            snap = self._project_single_run(
                run_id=rid,
                events=events,
                wf_row=wf_row,
                active_handle=active_handle,
                recovered=recovered,
                db_perms=perms_by_run.get(rid, ()),
                db_errors=errors_by_run.get(rid, ()),
                tasks_by_id=tasks_by_id,
                tool_events_by_task=tool_events_by_task,
                state=state,
                uncertain_task_ids=uncertain_task_ids,
                now_ms=now_ms,
            )
            if snap.task_id is not None:
                tasks_with_runs.add(snap.task_id)
            if task_filter is not None and snap.task_id != task_filter:
                continue
            snapshots.append(snap)

        # Also project any State tasks that have recorded task state/tool_events/waiting status
        # without a workflow_runs row (e.g. CLI or direct ToolFlow tasks).
        for tid in sorted(tasks_by_id.keys(), reverse=True):
            if tid in tasks_with_runs:
                continue
            if task_filter is not None and tid != task_filter:
                continue
            task = tasks_by_id[tid]
            task_state = task.get("state") or {}
            t_events = self._load_tool_events(state, tid, tool_events_by_task)
            t_errors = errors_by_task.get(tid, ())
            has_content = bool(
                t_events
                or t_errors
                or task_state.get("pending_action")
                or task_state.get("artifacts")
                or task_state.get("facts")
                or task.get("status") in {"waiting", "completed", "canceled"}
            )
            if not has_content:
                continue
            snapshots.append(
                self._project_state_task(
                    task=task,
                    tool_events=t_events,
                    db_errors=t_errors,
                )
            )

        return tuple(snapshots)

    @staticmethod
    def _load_tool_events(
        state: Any | None,
        task_id: int | None,
        cache: dict[int, list[dict[str, Any]]],
    ) -> list[dict[str, Any]]:
        if state is None or task_id is None:
            return []
        if task_id not in cache:
            try:
                cache[task_id] = state.tool_events(task_id)
            except Exception:
                cache[task_id] = []
        return cache[task_id]

    def _project_single_run(
        self,
        *,
        run_id: str,
        events: Sequence[RuntimeEvent],
        wf_row: dict[str, Any] | None,
        active_handle: Any | None,
        recovered: RecoveredRun | None,
        db_perms: Sequence[dict[str, Any]],
        db_errors: Sequence[dict[str, Any]],
        tasks_by_id: dict[int, dict[str, Any]],
        tool_events_by_task: dict[int, list[dict[str, Any]]],
        state: Any | None,
        uncertain_task_ids: set[int],
        now_ms: float,
    ) -> WorkbenchRunSnapshot:
        turn_id = ""
        task_id: int | None = None
        kind = ""
        prompt = ""
        checkpoint: dict[str, Any] = {}

        if wf_row is not None:
            turn_id = str(wf_row.get("turn_id") or "")
            task_id = int(wf_row["task_id"]) if wf_row.get("task_id") is not None else None
            kind = str(wf_row.get("kind") or "")
            checkpoint = dict(wf_row.get("checkpoint") or {})
        if active_handle is not None:
            turn_id = turn_id or str(getattr(active_handle, "turn_id", "") or "")
            kind = kind or str(getattr(active_handle, "kind", "") or "")

        started_event: RunStartedEvent | None = None
        terminal_event: RunCompletedEvent | RunCanceledEvent | RunErrorEvent | None = None
        latest_phase = ""
        latest_phase_detail = ""
        live_perm_requests: dict[str, PermissionRequestedEvent] = {}
        live_perm_resolutions: dict[str, PermissionResolvedEvent] = {}
        operations: list[WorkbenchOperation] = []
        errors: list[WorkbenchError] = []
        artifacts: list[WorkbenchArtifact] = []
        seen_artifact_ids: set[str] = set()
        idempotency_key: str | None = checkpoint.get("idempotency_key")
        if not idempotency_key and checkpoint.get("intent_id"):
            idempotency_key = f"intent:{checkpoint['intent_id']}"

        def _add_artifact(art: WorkbenchArtifact) -> None:
            if art.artifact_id not in seen_artifact_ids:
                seen_artifact_ids.add(art.artifact_id)
                artifacts.append(art)

        # Process live RuntimeEvents in causal sequence order.
        for idx, ev in enumerate(events):
            turn_id = turn_id or ev.turn_id
            if isinstance(ev, RunStartedEvent):
                started_event = ev
                kind = ev.kind or kind
                if ev.task_id is not None:
                    task_id = ev.task_id
                if ev.prompt:
                    prompt = ev.prompt
                if ev.kind in {"workspace", "app_interaction", "tool"}:
                    operations.append(
                        WorkbenchOperation(
                            op_id=f"{run_id}:start:{ev.sequence or idx}",
                            stage="Planned",
                            tool=ev.kind if ev.kind != "tool" else ev.prompt,
                            title=f"Start {_humanize_tool(ev.prompt or ev.kind)}",
                            status="started",
                            input_text=ev.prompt,
                            source="event",
                        )
                    )
            elif isinstance(ev, PhaseChangedEvent):
                latest_phase = ev.phase or latest_phase
                latest_phase_detail = ev.detail or ""
                phase_l = (ev.phase or "").strip().lower()
                if phase_l in {"inspecting workspace", "inspecting app window", "preparing", "searching", "retrieving"}:
                    operations.append(
                        WorkbenchOperation(
                            op_id=f"{run_id}:phase:{ev.sequence or idx}",
                            stage="Planned",
                            tool=kind or "runtime",
                            title=ev.phase,
                            status="active",
                            output_text=ev.detail,
                            source="event",
                        )
                    )
            elif isinstance(ev, ToolProgressEvent):
                op_stage = _classify_tool_event_stage(ev.stage, ev.status)
                in_text = _format_json_pretty(ev.detail) if ev.stage == "execute" else ""
                out_text = ev.detail if ev.stage != "execute" else ""
                operations.append(
                    WorkbenchOperation(
                        op_id=f"{run_id}:tool:{ev.sequence or idx}",
                        stage=op_stage,
                        tool=ev.tool or kind or "tool",
                        title=f"{_humanize_tool(ev.tool or kind)} ({ev.stage or ev.status or 'step'})",
                        status=ev.status or ev.stage or "running",
                        input_text=in_text,
                        output_text=out_text,
                        target=ev.target,
                        source="event",
                    )
                )
                if ev.target:
                    _add_artifact(
                        WorkbenchArtifact(
                            artifact_id=f"target:{ev.target}",
                            title=ev.target,
                            kind="artifact",
                            path=ev.target,
                            summary=f"{_humanize_tool(ev.tool)} ({ev.status or ev.stage})",
                            tab_key="artifacts",
                        )
                    )
            elif isinstance(ev, EvidenceReadyEvent):
                for link_idx, link in enumerate(ev.links):
                    label = str(getattr(link, "label", "") or getattr(link, "title", "") or link)
                    target = str(getattr(link, "target", "") or getattr(link, "path", "") or label)
                    _add_artifact(
                        WorkbenchArtifact(
                            artifact_id=f"evidence:{run_id}:{link_idx}:{target}",
                            title=label,
                            kind="source",
                            path=target,
                            summary="Grounded evidence",
                            tab_key="sources",
                        )
                    )
            elif isinstance(ev, PermissionRequestedEvent):
                live_perm_requests[ev.request_id] = ev
                if ev.idempotency_key:
                    idempotency_key = ev.idempotency_key
                operations.append(
                    WorkbenchOperation(
                        op_id=f"{run_id}:perm:{ev.request_id}",
                        stage="Proposed",
                        tool=ev.tool,
                        title=ev.summary or f"Propose {_humanize_tool(ev.tool)}",
                        status="awaiting_approval",
                        input_text=_format_json_pretty(ev.details),
                        idempotency_key=ev.idempotency_key,
                        source="permission",
                    )
                )
                # Extract planned/proposed details from Workspace.Preview payload if present.
                payload = ev.payload
                if payload is not None:
                    diff_text = getattr(payload, "diff", "")
                    if diff_text:
                        _add_artifact(
                            WorkbenchArtifact(
                                artifact_id=f"diff:{ev.request_id}",
                                title=f"Proposed diff ({ev.tool})",
                                kind="diff",
                                path="",
                                summary=ev.summary,
                                content=str(diff_text),
                                tab_key="diffs",
                            )
                        )
                    manual_checks = getattr(payload, "manual", ()) or ()
                    for m_idx, cmd in enumerate(manual_checks):
                        cmd_text = " ".join(str(p) for p in cmd) if isinstance(cmd, (list, tuple)) else str(cmd)
                        operations.append(
                            WorkbenchOperation(
                                op_id=f"{run_id}:manual_check:{ev.request_id}:{m_idx}",
                                stage="Planned",
                                tool="manual_check",
                                title=f"Planned manual check: {cmd_text}",
                                status="not_run",
                                source="permission",
                            )
                        )
            elif isinstance(ev, PermissionResolvedEvent):
                live_perm_resolutions[ev.request_id] = ev
            elif isinstance(ev, RunErrorEvent):
                terminal_event = ev
                errors.append(
                    WorkbenchError(
                        code=ev.code,
                        category=ev.category,
                        user_message=ev.user_message or ev.message,
                        detail=ev.detail or ev.message,
                        recoverable=ev.recoverable,
                        run_id=run_id,
                        task_id=task_id,
                    )
                )
            elif isinstance(ev, RunCanceledEvent):
                terminal_event = ev
            elif isinstance(ev, RunCompletedEvent):
                terminal_event = ev
                res = ev.result
                if isinstance(res, Receipt):
                    op_stage: OperationStage = "Verified" if res.status in _VERIFIED_STATUSES else "Executed"
                    operations.append(
                        WorkbenchOperation(
                            op_id=f"{run_id}:receipt:{ev.sequence or idx}",
                            stage=op_stage,
                            tool=res.tool,
                            title=f"{_humanize_tool(res.tool)} — {res.status}",
                            status=res.status,
                            output_text=res.source or ev.text,
                            target=res.target,
                            idempotency_key=idempotency_key,
                            source="outcome",
                        )
                    )
                    if res.target:
                        _add_artifact(
                            WorkbenchArtifact(
                                artifact_id=f"receipt:{res.tool}:{res.target}",
                                title=res.target,
                                kind="draft" if res.tool == "draft_create" else "artifact",
                                path=res.target,
                                summary=f"{_humanize_tool(res.tool)} ({res.status})",
                                content=res.source or "",
                                tab_key="artifacts",
                            )
                        )
                elif res is not None:
                    # Workspace.Outcome or AppInteraction.Outcome
                    landed = getattr(res, "landed", None) or ()
                    for fpath in landed:
                        operations.append(
                            WorkbenchOperation(
                                op_id=f"{run_id}:landed:{fpath}",
                                stage="Executed",
                                tool="workspace_apply",
                                title=f"Applied edit to {fpath}",
                                status="applied",
                                target=str(fpath),
                                source="outcome",
                            )
                        )
                        _add_artifact(
                            WorkbenchArtifact(
                                artifact_id=f"landed:{fpath}",
                                title=str(fpath),
                                kind="artifact",
                                path=str(fpath),
                                summary="Applied workspace edit",
                                tab_key="artifacts",
                            )
                        )
                    checks = getattr(res, "checks", None) or ()
                    for c_idx, check in enumerate(checks):
                        if not isinstance(check, dict):
                            continue
                        c_status = str(check.get("status") or "").lower()
                        c_name = str(check.get("name") or f"Check #{c_idx + 1}")
                        c_out = str(check.get("output") or "")
                        is_passed = c_status in _VERIFIED_STATUSES or c_status == "ok"
                        operations.append(
                            WorkbenchOperation(
                                op_id=f"{run_id}:check:{c_idx}",
                                stage="Verified" if is_passed else "Executed",
                                tool="workspace_check",
                                title=f"{c_name} ({c_status or 'ran'})",
                                status=c_status or "ran",
                                output_text=c_out,
                                source="outcome",
                            )
                        )
                    applied_diff = getattr(res, "diff", "")
                    if applied_diff:
                        _add_artifact(
                            WorkbenchArtifact(
                                artifact_id=f"applied_diff:{run_id}",
                                title="Applied workspace diff",
                                kind="diff",
                                path="",
                                summary=f"{len(landed)} file(s) edited" if landed else "Applied diff",
                                content=str(applied_diff),
                                tab_key="diffs",
                            )
                        )
                    if str(getattr(res, "status", "")).lower() == "verified" or ev.status == "verified":
                        operations.append(
                            WorkbenchOperation(
                                op_id=f"{run_id}:verified:{ev.sequence or idx}",
                                stage="Verified",
                                tool=kind or "agent",
                                title=f"Verified {_humanize_tool(kind)}",
                                status="verified",
                                output_text=ev.text,
                                source="outcome",
                            )
                        )
                elif ev.status == "verified":
                    operations.append(
                        WorkbenchOperation(
                            op_id=f"{run_id}:verified:{ev.sequence or idx}",
                            stage="Verified",
                            tool=kind or "agent",
                            title=f"Verified {_humanize_tool(kind)}",
                            status="verified",
                            output_text=ev.text,
                            source="outcome",
                        )
                    )

        # Merge persisted permissions and live permissions.
        permissions: list[WorkbenchPermission] = []
        pending_permissions: list[WorkbenchPermission] = []
        seen_perm_ids: set[str] = set()

        for req_id, req_ev in live_perm_requests.items():
            seen_perm_ids.add(req_id)
            res_ev = live_perm_resolutions.get(req_id)
            decision = res_ev.decision if res_ev is not None else "pending"
            reason = res_ev.reason if res_ev is not None else ""
            is_live_pending = res_ev is None and terminal_event is None
            wp = WorkbenchPermission(
                request_id=req_id,
                run_id=run_id,
                tool=req_ev.tool,
                summary=req_ev.summary,
                details=req_ev.details,
                decision=decision,
                reason=reason,
                idempotency_key=req_ev.idempotency_key,
                task_id=task_id,
                is_live_pending=is_live_pending,
            )
            permissions.append(wp)
            if is_live_pending:
                pending_permissions.append(wp)

        for row in db_perms:
            req_id = str(row["request_id"])
            if req_id in seen_perm_ids:
                continue
            seen_perm_ids.add(req_id)
            wp = WorkbenchPermission(
                request_id=req_id,
                run_id=run_id,
                tool=str(row.get("tool") or ""),
                summary=str(row.get("summary") or ""),
                details="",
                decision=str(row.get("decision") or "pending"),
                reason=str(row.get("reason") or ""),
                idempotency_key=row.get("idempotency_key"),
                task_id=int(row["task_id"]) if row.get("task_id") is not None else task_id,
                is_live_pending=False,
            )
            permissions.append(wp)
            if not events:
                operations.append(
                    WorkbenchOperation(
                        op_id=f"{run_id}:dbperm:{req_id}",
                        stage="Proposed",
                        tool=wp.tool,
                        title=wp.summary or f"Proposed {_humanize_tool(wp.tool)}",
                        status=wp.decision,
                        output_text=wp.reason,
                        idempotency_key=wp.idempotency_key,
                        timestamp=str(row.get("created_at") or ""),
                        source="permission",
                    )
                )

        # Merge persisted errors (without duplicating live RunErrorEvent).
        existing_error_keys = {(e.code, e.user_message) for e in errors}
        for row in db_errors:
            key = (str(row.get("code") or ""), str(row.get("user_message") or ""))
            if key not in existing_error_keys:
                existing_error_keys.add(key)
                errors.append(
                    WorkbenchError(
                        code=key[0] or "runtime_error",
                        category=str(row.get("category") or "runtime"),
                        user_message=key[1],
                        detail=str(row.get("detail") or key[1]),
                        recoverable=bool(row.get("recoverable", True)),
                        run_id=run_id,
                        task_id=int(row["task_id"]) if row.get("task_id") is not None else task_id,
                        timestamp=str(row.get("created_at") or ""),
                    )
                )
        if wf_row is not None and wf_row.get("error_code") and wf_row.get("status") in {"failed", "interrupted"}:
            key = (str(wf_row["error_code"]), str(wf_row.get("error_message") or ""))
            if key not in existing_error_keys:
                existing_error_keys.add(key)
                errors.append(
                    WorkbenchError(
                        code=key[0],
                        category="recovery" if wf_row["status"] == "interrupted" else "runtime",
                        user_message=key[1] or key[0],
                        detail=key[1] or key[0],
                        recoverable=bool(wf_row.get("resumable")),
                        run_id=run_id,
                        task_id=task_id,
                        timestamp=str(wf_row.get("updated_at") or ""),
                    )
                )

        # Enrich with persisted State task artifacts & planned actions when linked to a task_id.
        task_record = tasks_by_id.get(task_id) if task_id is not None else None
        if task_record is not None:
            t_state = task_record.get("state") or {}
            pending_action = t_state.get("pending_action")
            if pending_action:
                operations.append(
                    WorkbenchOperation(
                        op_id=f"{run_id}:task_plan",
                        stage="Planned",
                        tool="task_state",
                        title=f"Planned: {pending_action}",
                        status="pending",
                        source="state",
                    )
                )
            for art_idx, art_path in enumerate(t_state.get("artifacts") or ()):
                _add_artifact(
                    WorkbenchArtifact(
                        artifact_id=f"task_artifact:{task_id}:{art_idx}:{art_path}",
                        title=str(art_path),
                        kind="artifact",
                        path=str(art_path),
                        summary=f"Linked to task #{task_id}",
                        tab_key="artifacts",
                    )
                )
            for fact_idx, fact in enumerate(t_state.get("facts") or ()):
                fact_str = str(fact)
                if ": passed" in fact_str.lower() or "verified" in fact_str.lower():
                    operations.append(
                        WorkbenchOperation(
                            op_id=f"{run_id}:task_fact_verified:{fact_idx}",
                            stage="Verified",
                            tool="verification",
                            title=fact_str,
                            status="passed",
                            source="state",
                        )
                    )

        # If this run has no live events (persisted historical/interrupted run), project checkpoint info.
        if not events and wf_row is not None:
            cp_tool = str(checkpoint.get("tool") or kind or "workflow")
            cp_raw = str(checkpoint.get("raw") or "")
            cp_stage = str(checkpoint.get("stage") or checkpoint.get("status") or wf_row.get("status") or "")
            cp_target = checkpoint.get("target")
            if cp_raw or cp_tool:
                op_stage: OperationStage = "Planned"
                if wf_row.get("status") == "awaiting_approval":
                    op_stage = "Proposed"
                elif wf_row.get("status") == "completed":
                    op_stage = "Verified" if cp_stage in _VERIFIED_STATUSES else "Executed"
                elif wf_row.get("side_effect_committed"):
                    op_stage = "Executed"
                operations.append(
                    WorkbenchOperation(
                        op_id=f"{run_id}:checkpoint",
                        stage=op_stage,
                        tool=cp_tool,
                        title=str(checkpoint.get("summary") or f"{_humanize_tool(cp_tool)} ({cp_stage or 'checkpoint'})"),
                        status=cp_stage or str(wf_row.get("status") or ""),
                        input_text=_format_json_pretty(cp_raw),
                        target=str(cp_target) if cp_target else None,
                        idempotency_key=idempotency_key,
                        timestamp=str(wf_row.get("updated_at") or ""),
                        source="state",
                    )
                )
            if cp_target:
                _add_artifact(
                    WorkbenchArtifact(
                        artifact_id=f"checkpoint_target:{cp_target}",
                        title=str(cp_target),
                        kind="artifact",
                        path=str(cp_target),
                        summary=f"From {_humanize_tool(cp_tool)}",
                        tab_key="artifacts",
                    )
                )

        # Determine truthful runtime state strictly from real events / active handle / workflow_runs.
        runtime_state = self._resolve_runtime_state(
            events=events,
            terminal_event=terminal_event,
            pending_permissions=pending_permissions,
            latest_phase=latest_phase,
            active_handle=active_handle,
            wf_row=wf_row,
        )

        # Determine real elapsed time.
        elapsed_ms = self._resolve_elapsed_ms(
            started_event=started_event,
            terminal_event=terminal_event,
            wf_row=wf_row,
            is_active=(active_handle is not None or (bool(events) and terminal_event is None)),
            now_ms=now_ms,
        )

        # Determine cancellation & recovery eligibility.
        is_active = active_handle is not None or (bool(events) and terminal_event is None)
        can_cancel = is_active and runtime_state in {"Queued", "Running", "Awaiting Approval"}
        can_resume, resume_blocked_reason = _evaluate_resumability(wf_row, recovered, uncertain_task_ids)
        if is_active:
            can_resume = False

        # Derive display title.
        title = prompt
        if not title and checkpoint.get("summary"):
            title = str(checkpoint["summary"])
        if not title and checkpoint.get("tool"):
            title = _humanize_tool(str(checkpoint["tool"]))
        if not title and checkpoint.get("folder"):
            title = f"Knowledge sync: {checkpoint['folder']}"
        if not title and task_record is not None:
            title = str(task_record.get("goal") or "")
        if not title:
            title = f"{_humanize_tool(kind or 'run')} ({run_id[:8]})"

        outcome_status = ""
        outcome_text = ""
        if isinstance(terminal_event, RunCompletedEvent):
            outcome_status = terminal_event.status
            outcome_text = terminal_event.text
        elif isinstance(terminal_event, RunCanceledEvent):
            outcome_status = "canceled"
            outcome_text = terminal_event.reason
        elif isinstance(terminal_event, RunErrorEvent):
            outcome_status = terminal_event.code
            outcome_text = terminal_event.user_message
        elif wf_row is not None:
            outcome_status = str(wf_row.get("status") or "")
            outcome_text = str(wf_row.get("error_message") or "")

        phase_detail = latest_phase
        if latest_phase_detail:
            phase_detail = f"{latest_phase}: {latest_phase_detail}" if latest_phase else latest_phase_detail
        if not phase_detail and outcome_text:
            phase_detail = outcome_text

        return WorkbenchRunSnapshot(
            run_id=run_id,
            turn_id=turn_id,
            task_id=task_id,
            kind=kind or "run",
            title=title,
            state=runtime_state,
            state_tone=RUNTIME_STATE_TONES[runtime_state],
            phase_detail=phase_detail,
            elapsed_ms=elapsed_ms,
            elapsed_label=format_elapsed_ms(elapsed_ms),
            is_active=is_active,
            can_cancel=can_cancel,
            can_resume=can_resume,
            resume_blocked_reason=resume_blocked_reason,
            resumable=bool(wf_row.get("resumable")) if wf_row is not None else False,
            idempotent=bool(wf_row.get("idempotent", True)) if wf_row is not None else True,
            side_effect_committed=bool(wf_row.get("side_effect_committed")) if wf_row is not None else False,
            idempotency_key=idempotency_key,
            checkpoint=checkpoint,
            pending_permissions=tuple(pending_permissions),
            permissions=tuple(permissions),
            operations=tuple(operations),
            errors=tuple(errors),
            artifacts=tuple(artifacts),
            started_at=str(wf_row.get("started_at") or "") if wf_row is not None else "",
            finished_at=str(wf_row.get("finished_at") or "") if wf_row is not None else "",
            outcome_status=outcome_status,
            outcome_text=outcome_text,
        )

    def _project_state_task(
        self,
        *,
        task: dict[str, Any],
        tool_events: Sequence[dict[str, Any]],
        db_errors: Sequence[dict[str, Any]],
    ) -> WorkbenchRunSnapshot:
        tid = int(task["id"])
        goal = str(task.get("goal") or f"Task #{tid}")
        raw_status = str(task.get("status") or "active")
        t_state = task.get("state") or {}

        if raw_status == "completed":
            runtime_state: TaskRuntimeState = "Completed"
        elif raw_status == "canceled":
            runtime_state = "Interrupted"
        elif raw_status == "waiting":
            runtime_state = "Queued"
        elif db_errors:
            runtime_state = "Failed"
        elif t_state.get("pending_action"):
            runtime_state = "Queued"
        else:
            runtime_state = "Running" if tool_events else "Queued"

        operations: list[WorkbenchOperation] = []
        if t_state.get("pending_action"):
            operations.append(
                WorkbenchOperation(
                    op_id=f"task:{tid}:pending_action",
                    stage="Planned",
                    tool="task_state",
                    title=str(t_state["pending_action"]),
                    status="pending",
                    source="state",
                )
            )
        for idx, te in enumerate(tool_events):
            names = te.get("names") or ()
            t_name = str(names[0]) if names else "tool"
            stage = str(te.get("stage") or "")
            code = str(te.get("code") or "")
            operations.append(
                WorkbenchOperation(
                    op_id=f"task:{tid}:te:{idx}",
                    stage=_classify_tool_event_stage(stage, code),
                    tool=t_name,
                    title=f"{_humanize_tool(t_name)} ({stage}: {code})",
                    status=code,
                    timestamp=str(te.get("time") or ""),
                    source="state",
                )
            )
        for idx, fact in enumerate(t_state.get("facts") or ()):
            fact_str = str(fact)
            if ": passed" in fact_str.lower() or "verified" in fact_str.lower():
                operations.append(
                    WorkbenchOperation(
                        op_id=f"task:{tid}:fact:{idx}",
                        stage="Verified",
                        tool="verification",
                        title=fact_str,
                        status="passed",
                        source="state",
                    )
                )

        artifacts = tuple(
            WorkbenchArtifact(
                artifact_id=f"task:{tid}:art:{idx}:{path}",
                title=str(path),
                kind="artifact",
                path=str(path),
                summary=f"Task #{tid} artifact",
                tab_key="artifacts",
            )
            for idx, path in enumerate(t_state.get("artifacts") or ())
        )
        errors = tuple(
            WorkbenchError(
                code=str(err.get("code") or "runtime_error"),
                category=str(err.get("category") or "runtime"),
                user_message=str(err.get("user_message") or ""),
                detail=str(err.get("detail") or err.get("user_message") or ""),
                recoverable=bool(err.get("recoverable", True)),
                task_id=tid,
                timestamp=str(err.get("created_at") or ""),
            )
            for err in db_errors
        )

        return WorkbenchRunSnapshot(
            run_id=f"task:{tid}",
            turn_id="",
            task_id=tid,
            kind="task",
            title=goal,
            state=runtime_state,
            state_tone=RUNTIME_STATE_TONES[runtime_state],
            phase_detail=str(t_state.get("pending_action") or f"Objective status: {raw_status}"),
            elapsed_ms=None,
            elapsed_label="—",
            is_active=False,
            can_cancel=False,
            can_resume=False,
            resume_blocked_reason="",
            resumable=False,
            idempotent=True,
            side_effect_committed=False,
            idempotency_key=None,
            checkpoint={},
            pending_permissions=(),
            permissions=(),
            operations=tuple(operations),
            errors=errors,
            artifacts=artifacts,
            outcome_status=raw_status,
            outcome_text="",
        )

    @staticmethod
    def _resolve_runtime_state(
        *,
        events: Sequence[RuntimeEvent],
        terminal_event: RunCompletedEvent | RunCanceledEvent | RunErrorEvent | None,
        pending_permissions: Sequence[WorkbenchPermission],
        latest_phase: str,
        active_handle: Any | None,
        wf_row: dict[str, Any] | None,
    ) -> TaskRuntimeState:
        if terminal_event is not None:
            if isinstance(terminal_event, RunErrorEvent):
                return "Failed"
            if isinstance(terminal_event, RunCanceledEvent):
                return "Interrupted"
            return "Completed"
        if pending_permissions:
            return "Awaiting Approval"
        if events:
            phase_l = latest_phase.strip().lower()
            if phase_l == "awaiting approval":
                return "Awaiting Approval"
            if phase_l == "queued":
                return "Queued"
            return "Running"
        if active_handle is not None:
            return "Queued"
        if wf_row is not None:
            status = str(wf_row.get("status") or "").lower()
            if status == "awaiting_approval":
                return "Awaiting Approval"
            if status == "running":
                if str((wf_row.get("checkpoint") or {}).get("stage") or "").lower() == "queued":
                    return "Queued"
                return "Running"
            if status == "resumed":
                return "Queued"
            if status == "completed":
                return "Completed"
            if status in {"interrupted", "canceled"}:
                return "Interrupted"
            if status == "failed":
                return "Failed"
        return "Queued"

    @staticmethod
    def _resolve_elapsed_ms(
        *,
        started_event: RunStartedEvent | None,
        terminal_event: RunCompletedEvent | RunCanceledEvent | RunErrorEvent | None,
        wf_row: dict[str, Any] | None,
        is_active: bool,
        now_ms: float,
    ) -> float | None:
        if started_event is not None:
            if terminal_event is not None:
                return max(0.0, terminal_event.timestamp_ms - started_event.timestamp_ms)
            if is_active:
                return max(0.0, now_ms - started_event.timestamp_ms)
        if wf_row is not None:
            started_dt = _parse_sqlite_utc(wf_row.get("started_at"))
            end_dt = _parse_sqlite_utc(wf_row.get("finished_at") or wf_row.get("updated_at"))
            if started_dt is not None and end_dt is not None:
                return max(0.0, (end_dt - started_dt).total_seconds() * 1000.0)
        return None
