"""`jarvis exec` runs one job without a window, and `jarvis runs` lists, answers and resumes stored runs.

A job that reaches a write needing approval is saved and ends with exit code 3. Approving it, in the window or with
`jarvis runs approve`, continues it from there.

Strict import boundary: this module must never import PySide6 or any GUI toolkit.
"""

import argparse
import ctypes
import json
import os
import re
import sys
import time
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

from .app_context import ShellContext
from .config import JarvisError
from .model_server import build_llama_lifecycle, ensure_model
from .run_store import encode_event, owner_alive
from .runtime_controller import RuntimeController
from .runtime_events import (PermissionRequestedEvent, PhaseChangedEvent, RunCompletedEvent, RunErrorEvent,
                             RunStartedEvent, TokenDeltaEvent, ToolProgressEvent)

COMMANDS = {"exec", "runs"}
DONE, FAILED, WAITING, STOPPED = 0, 1, 3, 130
EXIT_CODES = {"completed": DONE, "awaiting_approval": WAITING, "canceled": STOPPED, "interrupted": STOPPED}
CONTROLS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")
# Continuing one of these after it was approved uses no model.
SAVE_ONLY = {"draft_create", "email_draft_create", "email_exclusions", "list_gather", "list_compare",
             "list_email_drafts", "batch_run"}


def email_count(value):
    number = int(value)
    if not 1 <= number <= 50:
        raise argparse.ArgumentTypeError("Choose a number from 1 to 50.")
    return number


def register(commands):
    run = commands.add_parser("exec", help="Run one request or job without a window, for example on a schedule",
                              description="Exit codes: 0 done, 1 failed, 3 waiting for approval, 130 stopped.")
    run.add_argument("prompt", nargs="?", help="The request, or the goal with --workspace")
    run.add_argument("--file", type=Path, help="Read the request from a UTF-8 file")
    run.add_argument("--job", choices=("mail-triage",), help="Run a built-in job instead of a request")
    run.add_argument("--query", default="", help="Mail filters for --job mail-triage (default: unread inbox mail)")
    run.add_argument("--limit", type=email_count, default=20, help="Most emails to sort, 1 to 50 (default: 20)")
    run.add_argument("--workspace", type=Path, metavar="FOLDER", help="Propose a code edit in this folder")
    run.add_argument("--task", type=int, help="Add the request to this chat instead of a new one")
    run.add_argument("--mode", choices=("fast", "thinking"), default="fast")
    online = run.add_mutually_exclusive_group()
    online.add_argument("--online", dest="online", action="store_const", const=True, help="Force a public lookup")
    online.add_argument("--offline", dest="online", action="store_const", const=False, help="Disable web search")
    run.add_argument("--plan", action="store_true", help="Only read, and wait for approval of a plan before any change")
    run.add_argument("--json", action="store_true", help="Print one JSON event per line")

    runs = commands.add_parser("runs", help="List, approve and resume stored runs")
    runs = runs.add_subparsers(dest="action", required=True)
    runs.add_parser("list", help="Show runs that can continue").add_argument(
        "--all", action="store_true", help="Include finished runs")
    for name, text in (("show", "Show a run, its events and what it wants to save"),
                       ("approve", "Approve what a run is waiting to do and continue it"),
                       ("deny", "Refuse what a run is waiting to do"),
                       ("resume", "Continue an interrupted or failed run"),
                       ("cancel", "Give up on a stopped run")):
        action = runs.add_parser(name, help=text)
        action.add_argument("run", help="Run ID, or its first characters")
        if name in {"approve", "deny", "resume"}:
            action.add_argument("--json", action="store_true", help="Print one JSON event per line")


@contextmanager
def keep_awake():
    """Stop Windows from sleeping during the run. The screen may still turn off."""
    if os.name != "nt":
        yield
        return
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        yield
    finally:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


class Printer:
    """Writes a run's events for a person, or as JSON lines for a script."""

    def __init__(self, as_json):
        self.as_json = as_json
        self.kind = ""

    def __call__(self, event):
        if isinstance(event, RunStartedEvent):
            self.kind = event.kind
        if self.as_json:
            encoded = encode_event(event)
            if encoded is not None:
                name, payload = encoded
                if isinstance(event, RunCompletedEvent):
                    payload["text"] = event.text
                print(json.dumps({"event": name, "run_id": event.run_id, **payload}, ensure_ascii=False), flush=True)
        elif isinstance(event, TokenDeltaEvent):
            self.write(event.text, end="")
        elif isinstance(event, RunCompletedEvent):
            self.write("" if self.kind == "turn" else event.text)
        elif isinstance(event, PhaseChangedEvent):
            self.write(event.phase, sys.stderr)
        elif isinstance(event, ToolProgressEvent) and event.stage == "progress":
            self.write(event.detail, sys.stderr)
        elif isinstance(event, PermissionRequestedEvent):
            self.write(f"\nWaiting for your approval: {event.summary}\nApprove it in the Jarvis window, or run "
                       f"jarvis runs show {event.run_id[:8]}", sys.stderr)
        elif isinstance(event, RunErrorEvent):
            self.write(f"Jarvis: {event.user_message}", sys.stderr)

    @staticmethod
    def write(text, stream=None, end="\n"):
        # Text built from mail or web pages may contain terminal controls.
        print(CONTROLS.sub("", text), file=stream or sys.stdout, end=end, flush=True)


class HeadlessAdapter:
    """Gives ShellContext a controller without Qt."""

    def __init__(self, controller):
        self.controller = controller



def run_headless(config, state, start, *, as_json=False, model=True):
    """Call start(controller, context) to launch a run, wait for it and return its exit code."""
    controller = RuntimeController(Printer(as_json), state=state, park_approvals=True)
    lifecycle = build_llama_lifecycle(config)
    handle = context = None
    try:
        with keep_awake():
            context = ShellContext.create(config, state=state, adapter=HeadlessAdapter(controller),
                                          lifecycle=lifecycle)
            if model:
                ensure_model(lifecycle, context.model_registry, context.model_switcher,
                             allow_unidentified=config.endpoints["llama"].allow_unidentified_server)
            handle = start(controller, context)
            while any(run.run_id == handle.run_id for run in controller.active_runs()):
                time.sleep(0.05)
    except KeyboardInterrupt:
        if handle is None:
            return STOPPED
        # Shutting down below keeps the finished steps.
    finally:
        controller.shutdown(timeout=15.0)
        if context is not None:
            context.model_switcher.shutdown()
    run = controller.journal.run(handle.run_id)
    if run is None:
        raise JarvisError("The run could not be saved, so it did not start.")
    status = run["status"]
    if status == "interrupted" and not as_json:
        print(f"Stopped. Continue with: jarvis runs resume {handle.run_id[:8]}", file=sys.stderr)
    return EXIT_CODES.get(status, FAILED)


def run_exec(args, config, state):
    text = args.file.read_text(encoding="utf-8-sig") if args.file else args.prompt
    if args.plan and (args.job or args.workspace):
        raise JarvisError("Use --plan with a request. A code edit always waits for approval of its changes.")
    if args.job:
        if text or args.workspace or args.task:
            raise JarvisError("Use --job without a request, --workspace or --task.")
        return run_headless(config, state, as_json=args.json, start=lambda controller, context:
                            controller.submit_mail_triage(context.config, context.runtime, query=args.query,
                                                          limit=args.limit))
    if args.file and args.prompt or not (text or "").strip():
        raise JarvisError("Give one request as text or with --file.")
    if args.workspace:
        if args.task:
            raise JarvisError("A code edit makes its own task. Leave out --task.")
        return run_headless(config, state, as_json=args.json, start=lambda controller, context:
                            controller.submit_workspace_flow(context.config, state, context.runtime,
                                                             args.workspace.resolve(), text))
    if args.task:
        state.snapshot(args.task, 0)  # Fails before the model loads when the chat is missing or closed.
        task = args.task
    else:
        task = state.create("admin", " ".join(text.split())[:60])
    if args.plan:
        state.set_plan_mode(task, True)
    return run_headless(config, state, as_json=args.json, start=lambda controller, context:
                        controller.submit_turn(context.turns, task, text, mode=args.mode, online=args.online))


def describe(row):
    """A run as `jarvis runs list` shows it."""
    status = row["status"]
    if status in {"running", "awaiting_approval"} and not owner_alive(row["owner"]) and (
            status == "running" or not row["pending"]):
        status = "interrupted"
    return {"run": row["run_id"], "kind": row["kind"], "status": status, "task": row["task_id"],
            "can_resume": bool(row["durable"] and row["resumable"] and status in {"interrupted", "failed"}),
            "waiting_for": row["pending"], "started": row["started_at"], "error": row["error_message"]}


def list_runs(state, everything):
    with state.transaction("BEGIN") as db:
        rows = db.execute("""SELECT r.*, (SELECT summary FROM permission_records p WHERE p.run_id=r.run_id
                             AND p.decision='pending' ORDER BY p.rowid DESC LIMIT 1) AS pending
                             FROM workflow_runs r WHERE r.project=? AND (? OR (r.dismissed=0 AND r.durable=1
                             AND r.status IN ('running', 'awaiting_approval', 'interrupted', 'failed')))
                             ORDER BY r.rowid DESC LIMIT 100""", (state.project, int(everything))).fetchall()
    return [describe(row) for row in rows]


def pending_request(state, run_id):
    with state.transaction("BEGIN") as db:
        row = db.execute("""SELECT request_id, tool, summary, details FROM permission_records WHERE run_id=?
                            AND decision='pending' ORDER BY rowid DESC LIMIT 1""", (run_id,)).fetchone()
        return dict(row) if row is not None else None


def needs_model(state, run):
    """False when the rest of the run only saves what the model already wrote."""
    with state.transaction("BEGIN") as db:
        steps = {row["key"]: row["value"] for row in db.execute(
            "SELECT key, value FROM run_steps WHERE run_id=? AND key IN ('call', 'report')", (run["run_id"],))}
    if run["kind"] == "mail_triage":
        return "report" not in steps
    return not ("call" in steps and json.loads(steps["call"])["name"] in SAVE_ONLY)


def run_runs(args, config, state, output):
    from .recovery import RunJournal
    from .run_store import RunEvents
    if args.action == "list":
        output(list_runs(state, args.all))
        return DONE
    journal = RunJournal(state)
    run = journal.run(args.run)
    if run is None:
        raise JarvisError(f"No single run starts with '{args.run}'. Use jarvis runs list --all.")
    run_id, request = run["run_id"], pending_request(state, run["run_id"])
    if args.action == "show":
        output(next((row for row in list_runs(state, True) if row["run"] == run_id), {"run": run_id}) | {
            "events": [{"time": row["created_at"], "event": row["type"], **json.loads(row["payload"])}
                       for row in RunEvents(state).since(run_id=run_id)]})
        if request is not None:
            Printer.write(f"\n{request['summary']}\n\n{request['details']}\n\nTo save this: jarvis runs approve "
                          f"{run_id[:8]}\nTo refuse it: jarvis runs deny {run_id[:8]}")
        return DONE
    if args.action == "cancel":
        journal.dismiss_run(run_id)
        print(f"Canceled {run_id[:8]}. Anything it already saved is still there.")
        return DONE
    live = owner_alive(run["owner"]) and run["status"] in {"running", "awaiting_approval"}
    if args.action == "resume":
        if request is not None and not live:
            raise JarvisError(f"This run waits for an answer: {request['summary']}. Use runs approve or runs deny.")
        return run_headless(config, state, as_json=args.json, model=needs_model(state, run),
                            start=lambda controller, context: controller.continue_run(
                                run_id, config=context.config, turns=context.turns, runtime=context.runtime))
    if request is None:
        raise JarvisError("This run is not waiting for approval.")
    approved = args.action == "approve"
    deciding = RuntimeController(lambda _event: None, state=state, park_approvals=True)
    try:
        if deciding.decide_waiting(request["request_id"], approved) is None:
            raise JarvisError("This request was already answered.")
    finally:
        deciding.shutdown()
    if live:
        print("Saved your answer. The Jarvis process that asked continues with it.")
        return DONE
    code = run_headless(config, state, as_json=args.json, model=approved and needs_model(state, run),
                        start=lambda controller, context: controller.continue_run(
                            run_id, config=context.config, turns=context.turns, runtime=context.runtime))
    return DONE if not approved and code == STOPPED else code


def run(args, config, state, backend, output):
    # A scheduled task often writes to a file in the old Windows code page, which cannot hold every character.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    config = replace(config, backend=backend)
    if args.command == "exec":
        return run_exec(args, config, state)
    return run_runs(args, config, state, output)
