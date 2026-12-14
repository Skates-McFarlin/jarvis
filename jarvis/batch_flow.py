"""Runs one script the model wrote, which loops over Jarvis's tools, instead of one model call per row.

The script runs in batch_worker.py, a separate process that can only ask this one to run a tool. Reads go through
ToolFlow.execute with the same checks as any other call. What the script wants to save is only collected. Once it has
finished, the user approves everything, and then it is written. A script that fails has therefore changed nothing and
can be corrected and run again.
"""

import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

from pydantic import ValidationError

from . import artifacts, batch_worker
from .cancellation import check_turn
from .ledger import ContactBlocked, Ledger, OutreachDraft
from .list_flow import left_out_note, plural
from .lists import MAX_ROWS, list_name, read_table, write_table_once
from .runtime import pause_turn_limit
from .taint import preview
from .tool_io import utf8_bytes
from .tool_repair import heal_arguments
from .tool_schema import TOOLS, DraftCreate, EmailDraftCreate, ToolError
from .win_job import KillOnCloseJob

WORKER = Path(batch_worker.__file__)
READS = ("file_read", "draft_read", "email_search", "email_read")
WRITES = ("draft_create", "email_draft_create")
# Every function a script can call, with its arguments in order.
PARAMETERS = {"read_csv": ("name",), "save_csv": ("name", "rows"),
              **{name: tuple(TOOLS[name].schema.model_fields) for name in (*READS, *WRITES)}}
# The model gets another try after these. Nothing has been saved when they are raised.
SCRIPT_ERRORS = {"invalid_script", "script_failed"}
MAX_CALLS = 1000
MAX_EMAILS = 100
MAX_TEXTS = 100
MAX_TABLES = 10
MAX_SECONDS = 300
CPU_SECONDS = 20
MEMORY_BYTES = 256 * 1024 * 1024
MESSAGE_BYTES = 16 * 1024 * 1024


def intent(draft):
    """Identifies the content of one draft, so it is saved once per chat."""
    from .tool_flow import digest
    return "batch-" + digest(json.dumps([type(draft).__name__, draft.model_dump()], sort_keys=True))[:40]


def ledger_key(task_id, draft):
    """Identifies one draft of one chat in the outreach ledger."""
    return f"{task_id}-{intent(draft)}"


def check_script(script):
    """Refuse a script that uses anything outside the allowed part of Python."""
    try:
        batch_worker.check(script)
    except batch_worker.ScriptError as exc:
        raise ToolError("invalid_script", f"The batch script was not run. {exc}") from None


def run_worker(script, names, handle, cancel):
    """Run script in the worker and answer its calls with handle(name, args, kwargs). Returns what it printed."""
    job = KillOnCloseJob(processes=1, memory_bytes=MEMORY_BYTES, cpu_seconds=CPU_SECONDS)
    python = getattr(sys, "_base_executable", sys.executable)
    child = subprocess.Popen(
        [python, "-I", "-S", str(WORKER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        cwd=WORKER.parent, env={key: os.environ[key] for key in ("SYSTEMROOT",) if key in os.environ},
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    lines = queue.Queue()

    def collect():
        while line := child.stdout.readline(MESSAGE_BYTES):
            lines.put(line)
        lines.put(b"")

    reader = threading.Thread(target=collect, daemon=True)

    def send(value):
        child.stdin.write(json.dumps(value).encode("ascii") + b"\n")
        child.stdin.flush()

    try:
        # The worker waits for the script, so nothing runs before the limits are in place.
        if not job.assign(child):
            raise ToolError("sandbox_unavailable", "Windows could not limit the script's process, so it was not run.")
        reader.start()
        deadline = time.monotonic() + MAX_SECONDS
        send({"script": script, "tools": names})
        while True:
            check_turn(cancel)
            if time.monotonic() >= deadline:
                raise ToolError("script_failed", f"The script took longer than {MAX_SECONDS} seconds.")
            try:
                line = lines.get(timeout=0.05)
            except queue.Empty:
                continue
            try:
                reply = json.loads(line)
            except ValueError:
                raise ToolError("script_failed", "The script stopped. It may have used too much time or "
                                "memory.") from None
            if "done" in reply:
                return reply["done"]
            if "failed" in reply:
                raise ToolError("script_failed", reply["failed"])
            try:
                answer = {"result": handle(reply["call"], reply["args"], reply["kwargs"])}
            except ToolError as exc:
                if exc.code in {"canceled", "plan_mode", "task_changed"}:
                    raise
                answer = {"error": f"{reply['call']}: {exc}"}
            send(answer)
    except OSError:
        raise ToolError("script_failed", "The script's process stopped.") from None
    finally:
        job.close()
        child.kill()
        child.wait()
        if reader.ident is not None:
            reader.join()
        child.stdout.close()
        try:
            child.stdin.close()
        except OSError:
            pass


class BatchSteps:
    def __init__(self, flow):
        self.flow = flow

    def run(self, attempt, args, cancel):
        from .tool_flow import Receipt
        check_script(args.script)
        with pause_turn_limit():  # A script makes no model requests and has its own limit, MAX_SECONDS.
            result = attempt.run.memo("script", lambda: self.execute(attempt, args.script, cancel))
        attempt.taint.mark(*result["taint"])
        done, table, left_out = (self.save(attempt, args, result["staged"], cancel) if result["staged"]
                                 else ([], None, []))
        calls, left_out = result["calls"], [*result.get("left_out", ()), *left_out]
        parts = [f"The batch script finished after {plural(calls, 'tool call')}.", *(done or ["It saved nothing."])]
        if left_out:
            parts.append(left_out_note(left_out))
        message = " ".join(parts)
        return Receipt("created" if done else "ok", "batch_run", table, summary=message, message=message,
                       output=result["output"].strip() or None)

    # -- Running the script ------------------------------------------------

    def execute(self, attempt, script, cancel):
        staged, calls = [], 0
        flow = self.flow
        permitted = flow.permitted(attempt.task["role"])

        def handle(name, args, kwargs):
            nonlocal calls
            calls += 1
            if calls > MAX_CALLS:
                raise ToolError("limit", f"A script can make {MAX_CALLS} tool calls.")
            if name not in PARAMETERS or name in TOOLS and name not in permitted:
                raise ToolError("permission_denied", "not available in this chat.")
            fields = PARAMETERS[name]
            values = dict(zip(fields, args))
            if len(args) > len(fields) or set(values) & set(kwargs) or set(kwargs) - set(fields):
                raise ToolError("invalid_arguments", f"use {name}({', '.join(fields)}).")
            flow.progress(attempt, "batch_run", f"Tool call {calls}")
            return self.call(attempt, name, {**values, **kwargs}, staged, cancel)

        only = flow.only
        if only is not None:
            # batch_run itself was allowed, so the reads it is made of are too.
            flow.only = only | set(READS)
        try:
            output = run_worker(script, list(PARAMETERS), handle, cancel)
        finally:
            flow.only = only
        emails = [EmailDraftCreate.model_validate(item["args"]) for item in staged if item["kind"] == "email"]
        reasons = self.blocked(attempt, emails, emails)
        verdicts = iter(reasons)
        kept = [item for item in staged if item["kind"] != "email" or next(verdicts) is None]
        return {"staged": kept, "left_out": [*filter(None, reasons)], "output": output, "calls": calls,
                "taint": sorted(attempt.taint.sources)}

    def call(self, attempt, name, values, staged, cancel):
        flow = self.flow

        def count(kind):
            return sum(item["kind"] == kind for item in staged)

        if name == "read_csv":
            if not isinstance(values.get("name"), str):
                raise ToolError("invalid_arguments", "give the CSV file name.")
            attempt.taint.mark("list")
            return read_table(flow.draft_root, values["name"]).rows
        if name == "save_csv":
            if count("csv") >= MAX_TABLES:
                raise ToolError("limit", f"a script can save {MAX_TABLES} CSV files.")
            staged.append(self.table(values.get("name"), values.get("rows"), staged))
            return staged[-1]["name"]
        try:
            args, _ = heal_arguments(name, json.dumps(values, ensure_ascii=False))
        except ToolError:
            raise ToolError("invalid_arguments", self.problem(name, values)) from None
        if name in READS:
            return flow.execute(attempt, (name,), name, args.model_dump_json(), cancel=cancel).source
        utf8_bytes(args.content if name == "draft_create" else args.body)
        if name == "draft_create":
            flow.scope(name, args.name)
            if count("text") >= MAX_TEXTS:
                raise ToolError("limit", f"a script can create {MAX_TEXTS} text drafts.")
            if any(item["kind"] == "text" and item["args"]["name"].casefold() == args.name.casefold()
                   for item in staged):
                raise ToolError("draft_conflict", f"the script already creates {args.name}.")
            staged.append({"kind": "text", "args": args.model_dump()})
            return args.name
        if count("email") >= MAX_EMAILS:
            raise ToolError("limit", f"a script can create {MAX_EMAILS} email drafts.")
        staged.append({"kind": "email", "args": args.model_dump()})
        return args.subject

    @staticmethod
    def problem(name, values):
        """Say which argument is wrong, so the model can fix the script."""
        try:
            TOOLS[name].schema.model_validate(values)
        except ValidationError as exc:
            error = exc.errors()[0]
            field = str(error["loc"][0]) if error["loc"] else "arguments"
            if error["type"] == "missing":
                return f"{field} is missing."
            if field in {"to", "cc", "bcc"}:
                return f"{field} has a missing or invalid email address. Skip rows without one."
            return f"{field}: {error['msg']}."
        return "the arguments do not fit."

    @staticmethod
    def table(name, rows, staged):
        """Check rows for a CSV. Columns are in the order they first appear."""
        name = list_name(name if isinstance(name, str) else "")
        if any(item["kind"] == "csv" and item["name"].casefold() == name.casefold() for item in staged):
            raise ToolError("draft_conflict", f"the script already saves {name}.")
        if not isinstance(rows, list) or not rows or not all(isinstance(row, dict) and row for row in rows):
            raise ToolError("invalid_arguments", "rows must be a list of dicts with at least one row.")
        if len(rows) > MAX_ROWS:
            raise ToolError("size_limit", f"a CSV can have {MAX_ROWS} rows.")
        header = list(dict.fromkeys(str(key) for row in rows for key in row))
        rows = [{str(key): "" if value is None else str(value) for key, value in row.items()} for row in rows]
        return {"kind": "csv", "name": name, "header": header, "rows": rows}

    @staticmethod
    def own(attempt, run):
        return frozenset(ledger_key(attempt.task["id"], draft) for draft in run)

    def blocked(self, attempt, drafts, run):
        """For each email, why the outreach ledger does not allow it, or None.

        run holds every email of this run as the script wrote it. Those drafts do not count as earlier contact, so one
        run can write to several people at an organization, and a resumed run can finish.
        """
        ledger = Ledger(self.flow.state)
        own = self.own(attempt, run)
        with self.flow.state.transaction("BEGIN") as db:
            return [ledger.refusal(db, (*draft.to, *draft.cc, *draft.bcc), own) for draft in drafts]

    # -- Saving ------------------------------------------------------------

    def save(self, attempt, args, staged, cancel):
        """Ask about everything first, then write it.

        Returns what was saved, the CSV when there is just one, and why emails were left out after approval.
        """
        from .tool_flow import provided_intent
        flow, task_id = self.flow, attempt.task["id"]
        tables = [item for item in staged if item["kind"] == "csv"]
        texts = [DraftCreate.model_validate(item["args"]) for item in staged if item["kind"] == "text"]
        emails = [EmailDraftCreate.model_validate(item["args"]) for item in staged if item["kind"] == "email"]

        # The same content is saved once per chat. A resumed run keeps its list, so its approval still matches.
        fresh = set(attempt.run.memo("fresh", lambda: [
            key for key in map(intent, (*texts, *emails)) if not flow.recorded_write(task_id, provided_intent(key))]))
        new_texts = [draft for draft in texts if intent(draft) in fresh]
        new_emails = list({intent(draft): draft for draft in emails if intent(draft) in fresh}.values())
        uncertain = sum(flow.uncertain_write(task_id, provided_intent(key))
                        for key in {intent(draft) for draft in emails} - fresh)
        script = f"\n\nScript:\n{args.script}"

        def approve(summary, details, content, artifact=None):
            # A script the model wrote always needs a yes, and each question covers only what it shows.
            attempt.taint.mark("script")
            return flow.confirm_write(attempt, "batch_run", summary, details + script, cancel,
                                      content=json.dumps(content, ensure_ascii=False), artifact=artifact)

        rows, notes = [], []
        for item in tables:
            shown = "\n".join(" | ".join(row.get(field, "") for field in item["header"]) for row in item["rows"][:20])
            artifact = artifacts.table(item["name"], item["header"], item["rows"])
            changes = approve(f"Save {plural(len(item['rows']), 'row')} to {item['name']}",
                              " | ".join(item["header"]) + "\n" + preview(shown, 4000)
                              + (f"\n[{len(item['rows']) - 20} more rows not shown]" if len(item["rows"]) > 20 else ""),
                              [item["header"], item["rows"]], artifact)
            rows.append(artifacts.revise_rows(artifact, item["rows"], changes) if changes else item["rows"])
            notes.append(artifacts.change_note(artifact, changes))
        if new_texts:
            approve(f"Create {plural(len(new_texts), 'local draft')}",
                    "\n\n---\n\n".join(f"{draft.name}\n\n{preview(draft.content, 1500)}" for draft in new_texts),
                    [[draft.name, draft.content] for draft in new_texts])
        approved = {intent(draft): draft for draft in new_emails}
        if new_emails:
            artifact = artifacts.emails(new_emails)
            changes = approve(
                f"Save {plural(len(new_emails), 'email')} to Fastmail Drafts",
                "\n\n---\n\n".join(f"To: {', '.join((*draft.to, *draft.cc, *draft.bcc)) or 'nobody yet'}\n"
                                    f"Subject: {draft.subject}\n\n{preview(draft.body, 1500)}" for draft in new_emails),
                [draft.model_dump() for draft in new_emails], artifact)
            if changes:
                approved = {intent(new_emails[index]): draft
                            for index, draft in artifacts.revise_drafts(new_emails, changes).items()}
                notes.append(artifacts.change_note(artifact, changes))

        with flow.state.transaction("BEGIN IMMEDIATE") as db:
            flow.guard(db, attempt, writes=True)
        done, names, left_out = [], [], []
        try:
            for number, (item, kept) in enumerate(zip(tables, rows)):
                names.append(write_table_once(attempt.run, f"saved:{number}", flow.draft_root, item["name"],
                                              item["header"], kept))
                done.append(f"Saved {plural(len(kept), 'row')} to {names[-1]}.")
            done.append(self.write(attempt, "draft_create", [(intent(draft), draft, draft) for draft in new_texts],
                                   len(texts) - len(new_texts), cancel))
            done.append(self.write(attempt, "email_draft_create",
                                   [(intent(draft), draft, approved[intent(draft)]) for draft in new_emails
                                    if intent(draft) in approved], len(emails) - len(new_emails) - uncertain, cancel,
                                   own=self.own(attempt, emails), left_out=left_out, uncertain=uncertain))
        except ToolError as exc:
            raise ToolError(exc.code, " ".join([str(exc), *filter(None, done)])) from None
        return [*filter(None, done), *filter(None, notes)], names[0] if len(names) == 1 else None, left_out

    def write(self, attempt, tool, drafts, repeated, cancel, *, own=frozenset(), left_out=None, uncertain=0):
        """Write approved drafts. Each is (intent, the draft that identifies it, the draft to save).

        own holds the ledger keys of this run's emails. left_out collects why the ledger blocked any of them.
        uncertain counts emails that an earlier run may or may not have saved.
        """
        created = 0
        email = tool == "email_draft_create"
        word, place = ("draft", "Fastmail Drafts") if email else ("local draft", "the drafts folder")
        for number, (intent, draft, final) in enumerate(drafts, 1):
            check_turn(cancel)
            self.flow.progress(attempt, "batch_run", f"Saving draft {number} of {len(drafts)}")
            try:
                self.flow.write(attempt, tool, draft, utf8_bytes(final.body if email else final.content), None, intent,
                                cancel=cancel, content=final, outreach=OutreachDraft(
                                    ledger_key(attempt.task["id"], draft), "batch_run draft", own) if email else None)
            except ContactBlocked as exc:
                left_out.append(exc.reason)
                continue
            except ToolError as exc:
                if exc.code == "outcome_unknown" and attempt.run.resumed:
                    uncertain += 1
                    continue
                raise ToolError(exc.code, f"{exc} {plural(created, word)} created before stopping.") from None
            created += 1
        parts = [f"Created {plural(created, word)} in {place}." + (" Nothing was sent." if email else "")
                 ] if drafts else []
        if repeated:
            parts.append(f"{plural(repeated, word)} {'was' if repeated == 1 else 'were'} already saved in this chat.")
        if uncertain:
            parts.append(f"Jarvis stopped while saving {plural(uncertain, word)}, so check {place}.")
        return " ".join(parts)
