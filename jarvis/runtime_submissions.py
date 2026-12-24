"""Worker submission methods (turn, workspace, mail triage, screen review, sync, tool) for RuntimeController.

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
from .recovery import RecoveredRun, RecoveryReport, RunJournal
from .run_store import ApprovalPending, EventTail, LocalSteps, RunEvents, RunSteps, content_fingerprint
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
import sys as _sys

VOICE_APPROVAL_SECONDS = 60


@dataclass(frozen=True)
class RunHandle:
    turn_id: str
    run_id: str
    kind: str
    cancel: threading.Event
    # What the user writes to this run while it works.
    steering: Steering = field(default_factory=Steering)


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


def _rc_attr(name, default):
    mod = _sys.modules.get("jarvis.runtime_controller")
    return getattr(mod, name, default) if mod is not None else default


class _RuntimeSubmissionsMixin:
    """Submission methods mixed into RuntimeController."""

    def _ensure_ondemand_vision(self, emitter: EventEmitter, *, reason: str) -> None:
        switcher = getattr(self, "model_switcher", None)
        if switcher is None or not hasattr(switcher, "ensure_vision_loaded"):
            return
        try:
            active = getattr(switcher, "active_profile", None)
            needs_reload = (
                active is not None
                and active.capabilities.vision
                and bool(active.mmproj_path)
                and active.tuning.mmproj_placement == "ondemand"
                and not getattr(switcher, "vision_loaded", False)
            )
            if needs_reload:
                emitter.phase_changed("Loading vision projector…")
                switcher.ensure_vision_loaded(reason=reason)
        except Exception:
            pass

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
        resumed: RecoveredRun | None = None,
    ) -> RunHandle:
        """Run a conversational/search/knowledge/tool turn via DesktopTurn off the GUI thread.

        resumed is a claimed run, which keeps its IDs and skips the steps it finished.
        """
        with self._lock:
            if self._shutting_down:
                raise JarvisError("RuntimeController is shutting down; new work cannot be submitted.")

        resolved_turn_id = resumed.turn_id if resumed is not None else turn_id or uuid4().hex
        resolved_run_id = resumed.run_id if resumed is not None else run_id or uuid4().hex
        # The handle and the turn share this event, so Stop also works while the run is still being stored.
        cancel = threading.Event()
        emitter = self._new_emitter(turn_id=resolved_turn_id, run_id=resolved_run_id, cancel=cancel)
        handle = RunHandle(resolved_turn_id, resolved_run_id, "turn", cancel)

        def begin_turn() -> None:
            if self.journal is None:
                return
            request = {"prompt": prompt, "mode": mode, "online": online, "evidence_query": evidence_query,
                       "tool_mode": tool_mode, "after": self._state.last_turn_id(task_id)}
            if parent_turn_id is not _UNSET:
                request["parent"] = parent_turn_id
            self._begin(
                resolved_run_id, kind="turn", turn_id=resolved_turn_id, task_id=task_id, durable=True,
                # Attached text and screenshots are not stored, so those turns cannot be repeated.
                resumable=not attachments and not SCREENSHOT.match(prompt),
                checkpoint={"mode": mode, "tool_mode": tool_mode, "request": request},
            )

        def work() -> None:
            try:
                if resumed is None:
                    begin_turn()
                elif (saved := self._state.saved_since(
                        task_id, resumed.checkpoint["request"]["after"],
                        with_steering(prompt, RunSteps(self._state, resolved_run_id).steered))) is not None:
                    # The reply was saved just before Jarvis stopped.
                    emitter.run_started(kind="turn", task_id=task_id, prompt=prompt)
                    self._finish(resolved_run_id, "completed")
                    emitter.run_completed(status="completed", text=saved)
                    return
                if SCREENSHOT.match(prompt):
                    self._ensure_ondemand_vision(emitter, reason="screenshot_turn")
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
                    confirm=self._untrusted_write_approval(emitter, task_id, durable=True),
                    attachments=attachments,
                    run=(self._steps(handle, emitter, resumed is not None)
                         if resolved_run_id in self._stored else None),
                    cancel=cancel,
                )
                turn.thread.join()
                if turn.pending is not None:
                    return
                if (not turn.error and not turn.cancel.is_set() and turn.result is not None
                        and not isinstance(turn.result, Receipt) and not self.park_approvals):
                    try:
                        self.memory_suggester.schedule(turns, task_id, turn.full_prompt, turn.result)
                    except Exception:
                        pass
                if turn.cancel.is_set() or getattr(turn.result, "canceled", False):
                    self._finish(resolved_run_id, "canceled")
                elif turn.error:
                    self._finish(resolved_run_id, "canceled" if turn.denied else "failed", error_message=turn.error)
                else:
                    self._finish(resolved_run_id, "completed")
            finally:
                self._unregister_run(resolved_run_id)

        # Wrap DesktopTurn in a lightweight supervisor so we can track and join its thread cleanly.
        supervisor = threading.Thread(target=work, name="jarvis-worker-turn", daemon=True)
        self._register_run(handle, supervisor)
        # A memory suggestion or sleep pass must not hold the model while this turn waits. This turn
        # is registered first, so a model switch that waited for the pass does not start in front of it.
        self.memory_suggester.cancel()
        if self.sleep_scheduler is not None:
            try:
                self.sleep_scheduler.preempt()
            except Exception:
                pass
        # Storing the run can wait for the database, so do not wait for it on the caller's thread.
        supervisor.start()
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
        max_plans: int = MAX_PLANS,
        resumed: RecoveredRun | None = None,
    ) -> RunHandle:
        """Run Workspace.propose(), gate apply() on PermissionGate, apply() or reject(), and optionally loop on failed checks."""

        def work(handle: RunHandle, emitter: EventEmitter) -> None:
            tool_call_id = uuid4().hex
            if resumed is None:
                self._begin(
                    handle.run_id, kind="workspace", turn_id=handle.turn_id, durable=True, resumable=True,
                    checkpoint={"request": {"root": str(root), "goal": goal, "max_fix_rounds": max_fix_rounds,
                                            "max_plans": max_plans}},
                )

            def finish_checked(outcome: Any, db: Any = None) -> None:
                if outcome.verified:
                    self._finish(handle.run_id, "completed", checkpoint={"outcome": outcome.status}, db=db)
                else:
                    # Not complete: the run keeps its steps, so resuming it runs the checks again.
                    self._finish(handle.run_id, "failed", checkpoint={"outcome": outcome.status},
                                 error_code="stop_hook_failed", error_message=outcome.detail, db=db)

            emitter.run_started(kind="workspace", prompt=goal, tool_call_id=tool_call_id)
            try:
                emitter.phase_changed("Inspecting workspace", tool_call_id=tool_call_id)
                agent = _rc_attr("Workspace", Workspace)(config, state, runtime, root, goal, cancel=handle.cancel,
                                  run=self._steps(handle, emitter, resumed is not None),
                                  closing=lambda: self.shutting_down, max_plans=max_plans)
                if handle.run_id in self._stored:
                    self.journal.set_task(handle.run_id, agent.task)
                outcome = agent.recheck() if resumed is not None else None
                if outcome is not None:
                    if agent.continuing and agent.part < max_plans:
                        agent.record_part(state, with_steering(goal, agent.run.steered), outcome)
                        agent.advance_part()
                    else:
                        self._finish(handle.run_id, "completed", checkpoint={"outcome": outcome.status})
                        emitter.run_completed(status=outcome.status, text=outcome.display(), result=outcome,
                                              tool_call_id=tool_call_id)
                        return
                preview = agent.preview or agent.propose(
                    on_progress=lambda detail: emitter.tool_progress(
                        "workspace_plan", "progress", "running", detail, tool_call_id=tool_call_id
                    ),
                    failure_context=agent._last_failure if agent.fix_round else None,
                )
                proposals = 0
                while True:
                    check_turn(handle.cancel)
                    round_key = idempotency_key or f"workspace:{agent.task}:part{agent.part}:{agent.attempt}"
                    if idempotency_key and agent.part > 1:
                        round_key += f":part{agent.part}"
                    if idempotency_key and agent.fix_round:
                        round_key += f":fix{agent.fix_round}"
                    if idempotency_key and proposals:
                        round_key += f":proposal{proposals}"
                    decision = self._ask_approval(
                        emitter,
                        tool="workspace_apply",
                        summary=preview.summary,
                        details=preview.display(),
                        content=json.dumps([str(agent.folder.root), preview.pack()]),
                        task_id=agent.task,
                        durable=True,
                        tool_call_id=tool_call_id,
                        idempotency_key=round_key,
                        payload=preview,
                        cancel=handle.cancel,
                        artifact=preview.artifact(agent.folder.root),
                        withdraw=handle.steering.pending,
                    )
                    if (decision.decision == "canceled" and not handle.cancel.is_set()
                            and handle.steering.pending()):
                        proposals += 1
                        emitter.phase_changed("Changing the proposal", tool_call_id=tool_call_id)
                        preview = agent.propose_again(
                            on_progress=lambda detail: emitter.tool_progress(
                                "workspace_plan", "progress", "running", detail, tool_call_id=tool_call_id
                            )
                        )
                        continue
                    if decision.decision == "canceled" or handle.cancel.is_set():
                        if agent.outcome is None and agent.preview is not None and not self.shutting_down:
                            try:
                                agent.reject()
                            except Exception:
                                pass
                        self._finish(handle.run_id, "canceled")
                        emitter.run_canceled(reason=decision.reason or "Workspace run canceled.", tool_call_id=tool_call_id)
                        return
                    if not decision.approved:
                        outcome = agent.reject()
                        finish_checked(outcome)
                        emitter.run_completed(status=outcome.status, text=outcome.display(), result=outcome,
                                              tool_call_id=tool_call_id)
                        return
                    emitter.phase_changed("Applying workspace edits", tool_call_id=tool_call_id)
                    outcome = agent.apply(
                        on_progress=lambda detail: emitter.tool_progress(
                            "workspace_apply", "progress", "running", detail, tool_call_id=tool_call_id
                        ),
                        changes=decision.changes,
                    )
                    if handle.cancel.is_set() or outcome.status in {"stopped", "canceled"}:
                        self._finish(handle.run_id, "canceled")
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
                    if outcome.status == "applied" and preview.continues and agent.part < max_plans:
                        agent.record_part(state, with_steering(goal, agent.run.steered), outcome)
                        agent.advance_part()
                        proposals = 0
                        emitter.phase_changed(f"Inspecting workspace (part {agent.part})", tool_call_id=tool_call_id)
                        preview = agent.propose(
                            on_progress=lambda detail: emitter.tool_progress(
                                "workspace_plan", "progress", "running", detail, tool_call_id=tool_call_id
                            )
                        )
                        continue
                    # Opening the task later shows what was done, without feeding it to the model. The run ends in the
                    # same transaction, so resuming it cannot add this a second time.
                    with state.writing() as db:
                        state.save_reference_turn(
                            agent.task, with_steering(goal, agent.run.steered), outcome.display(diff=False),
                            [{"label": "Applied changes", "target": "", "location": "", "local": False,
                              "diff": outcome.diff}] if outcome.diff else [], taint=("file",), db=db)
                        finish_checked(outcome, db)
                    emitter.run_completed(status=outcome.status, text=outcome.display(), result=outcome,
                                          tool_call_id=tool_call_id)
                    return
            except ApprovalPending:
                return
            except Exception as exc:
                if handle.cancel.is_set() or (isinstance(exc, ToolError) and exc.code == "canceled"):
                    self._finish(handle.run_id, "canceled")
                    emitter.run_canceled(reason=str(exc) or "Workspace run canceled.", tool_call_id=tool_call_id)
                else:
                    self._emit_structured_error(emitter, exc, tool_call_id=tool_call_id)

        return self._launch("workspace", work, turn_id=resumed.turn_id if resumed else turn_id,
                            run_id=resumed.run_id if resumed else run_id)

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
        on_agent: Callable[[Any], None] | None = None,
        page_errors: dict[str, Any] | None = None,
        turn_id: str | None = None,
        run_id: str | None = None,
    ) -> RunHandle:
        """Run the unified CodingAgent in a background worker with live streaming, steering, Qt approval gates, Chrome Dev Bridge, and Vision.

        on_agent receives a new agent on the worker thread before it starts, and its owner then closes it. So a
        stopped or failed first turn still leaves its edits to undo and its background processes to stop.
        page_errors is what a web page logged. It reaches the model as untrusted data beside the goal.
        """
        from .agent_loop import CodingAgent
        from .agent_steps import checks_verdict, step_label, step_outcome
        from .agent_vision import BrowserTabInspector, inspect_screen_for_agent
        from .bridge_api import bridge_port
        from .chrome_dev_bridge import ChromeDevClient

        resolved_kind = "chat" if surface_kind == "chat" else "workspace"

        def work(handle: RunHandle, emitter: EventEmitter) -> None:
            tool_call_id = uuid4().hex
            resolved_task_id = task_id if task_id is not None else (
                state.create("admin", goal[:120]) if state is not None else None
            )
            emitter.run_started(kind=resolved_kind, prompt=goal, task_id=resolved_task_id, tool_call_id=tool_call_id)
            agent: CodingAgent | None = existing_agent
            created_here = existing_agent is None
            ready = False
            steps = 0
            try:
                emitter.phase_changed("Running coding agent", tool_call_id=tool_call_id)

                def take_steering() -> list[str]:
                    taken = handle.steering.take()
                    if not taken:
                        return []
                    emitter.steering_applied(taken)
                    return [text for _, text in taken]

                def on_agent_event(ev: dict[str, Any]) -> None:
                    nonlocal steps
                    kind, tool = ev.get("type"), str(ev.get("tool") or "")
                    if kind == "step":
                        emitter.phase_changed(f"Step {ev.get('step')}/{ev.get('max_steps')}",
                                              tool_call_id=tool_call_id)
                    elif kind == "tool_start":
                        # Tools run one at a time, so the next tool_end belongs to this step.
                        steps += 1
                        emitter.tool_progress(tool, "step", "running", step_label(tool, ev.get("arguments")),
                                              tool_call_id=f"{tool_call_id}:{steps}")
                    elif kind == "tool_end":
                        outcome, note = step_outcome(tool, str(ev.get("status") or ""), ev.get("payload"))
                        label = step_label(tool, ev.get("arguments"), outcome)
                        emitter.tool_progress(tool, "step", outcome, f"{label} · {note}" if note else label,
                                              tool_call_id=f"{tool_call_id}:{steps}")
                    elif kind == "checks" and ev.get("checks"):
                        steps += 1
                        names = ", ".join(str(check.get("name") or "check") + (" (skipped)" if check.get("status") == "skipped" else "")
                                          for check in ev["checks"])
                        verdict = checks_verdict(ev)
                        emitter.tool_progress("stop_hooks", "step", "done" if ev.get("verified") else "failed",
                                              f"Project checks {verdict}: {names}"[:200],
                                              tool_call_id=f"{tool_call_id}:{steps}")
                    elif kind == "compacted":
                        emitter.phase_changed("Summarised the earlier session", tool_call_id=tool_call_id)
                    elif kind == "steered":
                        emitter.phase_changed("Applied user redirect", tool_call_id=tool_call_id)

                confirm_cb = self._untrusted_write_approval(emitter, resolved_task_id, tool_call_id)
                if agent is None:
                    browser_inspector = None
                    if bridge_server is not None and getattr(bridge_server, "dev_bridge", None) is not None:
                        browser_inspector = BrowserTabInspector(bridge_server.dev_bridge, config, runtime)
                    else:
                        client = ChromeDevClient.from_state_dir(config.state_dir, port=bridge_port(config))
                        if client is not None:
                            browser_inspector = BrowserTabInspector(client, config, runtime)

                    inspect_cb = (
                        (lambda q: inspect_screen_for_agent(config, state, runtime, q, cancel=handle.cancel))
                        if enable_vision
                        else None
                    )
                    agent = CodingAgent(
                        config,
                        state,
                        runtime,
                        root,
                        permission_mode=permission_mode,  # type: ignore[arg-type]
                        confirm=confirm_cb,
                        inspect_screen=inspect_cb,
                        browser_inspector=browser_inspector,
                        max_steps=max_steps,
                        mode=mode,
                        cancel=handle.cancel,
                        on_event=on_agent_event,
                        steering_source=take_steering,
                        auto_save_session=auto_save_session,
                    )
                    if resume_session:
                        agent.resume_session(resume_session)
                    ready = True
                    if on_agent is not None:
                        on_agent(agent)
                        created_here = False
                else:
                    agent.config = config
                    agent.runtime = runtime
                    agent.cancel = handle.cancel
                    agent.workspace.cancel = handle.cancel
                    agent.confirm = confirm_cb
                    agent.on_event = on_agent_event
                    agent.steering_source = take_steering
                    agent.auto_save_session = auto_save_session
                    agent.max_steps = max(1, int(max_steps))
                    agent.mode = mode if mode in config.modes else "fast"
                    if agent.permission_mode != permission_mode:
                        agent.set_permission_mode(permission_mode)  # type: ignore[arg-type]

                agent.task_id = resolved_task_id
                result = agent.run(
                    goal,
                    on_text=lambda chunk: emitter.token_delta(chunk, tool_call_id=tool_call_id),
                    page_errors=page_errors,
                )
                diff_text = agent.workspace.session_diff()
                if state is not None and resolved_task_id is not None:
                    with state.writing() as db:
                        state.save_reference_turn(
                            resolved_task_id,
                            goal,
                            result.text or "Coding agent finished.",
                            [{"label": "Applied changes", "target": "", "location": "", "local": False, "diff": diff_text}]
                            if diff_text else [],
                            taint=result.taint_sources or ("file",),
                            db=db,
                        )
                display = result.text or ""
                if diff_text:
                    fenced = f"```diff\n{diff_text}\n```" if resolved_kind == "chat" else diff_text
                    display = f"{display}\n\n{fenced}" if display else fenced
                payload = {"result": result, "workspace": agent.workspace, "agent": agent, "diff": diff_text}
                if result.canceled or handle.cancel.is_set():
                    emitter.run_canceled(reason="Coding agent canceled.", tool_call_id=tool_call_id)
                    return
                emitter.run_completed(
                    status="applied" if result.verified else "unverified",
                    text=display or "Coding agent finished.",
                    result=payload,
                    tool_call_id=tool_call_id,
                )
            except ApprovalPending:
                return
            except Exception as exc:
                if handle.cancel.is_set() or (isinstance(exc, ToolError) and exc.code == "canceled"):
                    emitter.run_canceled(reason=str(exc) or "Coding agent canceled.", tool_call_id=tool_call_id)
                else:
                    self._emit_structured_error(emitter, exc, tool_call_id=tool_call_id)
            finally:
                if agent is not None and created_here and not (keep_alive and ready):
                    agent.close()

        return self._launch(resolved_kind, work, turn_id=turn_id, run_id=run_id)

    def submit_mail_triage(
        self,
        config: Any,
        runtime: Any,
        *,
        query: str = "",
        limit: int = 20,
        resumed: RecoveredRun | None = None,
    ) -> RunHandle:
        """Sort unread mail, save a report and stage reply drafts for approval."""

        def work(handle: RunHandle, emitter: EventEmitter) -> None:
            try:
                if resumed is None:
                    self._begin(handle.run_id, kind="mail_triage", turn_id=handle.turn_id, durable=True,
                                resumable=True, checkpoint={"request": {"query": query, "limit": limit}})
                emitter.run_started(kind="mail_triage", prompt="Mail triage")
                job = _rc_attr("MailTriage", MailTriage)(config, self._state, runtime, run=self._steps(handle, emitter, resumed is not None),
                                 on_event=emitter, cancel=handle.cancel)
                if handle.run_id in self._stored:
                    self.journal.set_task(handle.run_id, job.task)
                text = job.start(query, limit, self._untrusted_write_approval(emitter, job.task, durable=True))
                self._finish(handle.run_id, "completed")
                emitter.run_completed(status="completed", text=text)
            except ApprovalPending:
                return
            except Exception as exc:
                if handle.cancel.is_set() or (isinstance(exc, ToolError) and exc.code == "canceled"):
                    self._finish(handle.run_id, "canceled")
                    emitter.run_canceled(reason=str(exc) or "Mail triage canceled.")
                else:
                    self._emit_structured_error(emitter, exc)

        return self._launch("mail_triage", work, turn_id=resumed.turn_id if resumed else None,
                            run_id=resumed.run_id if resumed else None)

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
                if not ocr_only:
                    self._ensure_ondemand_vision(emitter, reason="screen_review")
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
            if journal is not None:
                self._begin(
                    handle.run_id, kind="knowledge_sync", turn_id=handle.turn_id, resumable=True, idempotent=True,
                    checkpoint={"folder": str(folder), "select": bool(select), "add": bool(add), "remove": bool(remove)},
                )
            emitter.run_started(kind="knowledge_sync", prompt=str(folder))
            emitter.phase_changed("Removing knowledge folder" if remove else "Syncing knowledge")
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
                        self._finish(handle.run_id, "canceled")
                    emitter.run_canceled(reason="Knowledge sync canceled.")
                    return
                if journal is not None:
                    self._finish(handle.run_id, "completed")
                emitter.run_completed(status="completed", text=str(summary), result=summary)
            except Exception as exc:
                if handle.cancel.is_set() or isinstance(exc, SyncStopped) or (isinstance(exc, ToolError) and exc.code == "canceled"):
                    if journal is not None:
                        self._finish(handle.run_id, "canceled")
                    emitter.run_canceled(reason=str(exc) or "Knowledge sync canceled.")
                else:
                    if journal is not None:
                        self._finish(handle.run_id, "failed", error_message=str(exc))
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
            self._begin(
                handle.run_id, kind="tool", turn_id=handle.turn_id, task_id=task_id, resumable=not is_write,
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
            emitter.run_started(kind="tool", task_id=task_id, prompt=name, tool_call_id=tool_call_id)
            try:
                check_turn(handle.cancel)
                if require_permission:
                    decision = self._ask_approval(
                        emitter,
                        task_id=task_id,
                        durable=False,
                        tool=name,
                        summary=summary or f"Run {name}",
                        details=raw,
                        tool_call_id=tool_call_id,
                        idempotency_key=resolved_idem,
                        payload={"tool": name, "arguments": raw},
                        cancel=handle.cancel,
                    )
                    if decision.decision == "canceled" or handle.cancel.is_set():
                        self._finish(handle.run_id, "canceled")
                        emitter.run_canceled(reason=decision.reason or "Tool canceled.", tool_call_id=tool_call_id)
                        return
                    if not decision.approved:
                        self._finish(handle.run_id, "completed", checkpoint={"outcome": "denied"})
                        emitter.run_completed(status="denied", text="Tool permission denied.",
                                              tool_call_id=tool_call_id)
                        return
                if is_write and self.journal is not None:
                    try:
                        self.journal.mark_side_effect_started(handle.run_id, checkpoint={"stage": "execute"})
                    except Exception:
                        pass
                emitter.tool_progress(name, "execute", "running", detail=raw, tool_call_id=tool_call_id)
                receipt = tool_flow.direct(
                    task_id, name, raw, intent_id, cancel=handle.cancel,
                    confirm=self._untrusted_write_approval(emitter, task_id, tool_call_id),
                )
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
                    self._finish(
                                handle.run_id,
                                "completed",
                                checkpoint={"status": receipt.status, "target": receipt.target},
                            )
                    emitter.run_completed(status=receipt.status, text=text, result=receipt, tool_call_id=tool_call_id)
                else:
                    self._finish(handle.run_id, "completed")
                    emitter.run_completed(status="completed", result=receipt, tool_call_id=tool_call_id)
            except Exception as exc:
                if handle.cancel.is_set() or (isinstance(exc, ToolError) and exc.code == "canceled"):
                    self._finish(handle.run_id, "canceled")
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

    def approve_permission(self, request_id: str, reason: str = "", changes: dict[str, Any] | None = None) -> bool:
        """changes is what the user edited or left out of the request's artifact."""
        return self.permissions.resolve(request_id, approved=True, reason=reason, changes=changes)

    def deny_permission(self, request_id: str, reason: str = "") -> bool:
        return self.permissions.resolve(request_id, approved=False, reason=reason)

