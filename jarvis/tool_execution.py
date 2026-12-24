"""Tool dispatch, scoped path/draft reading, and write-guard execution mixin for ToolFlow."""

from __future__ import annotations

import csv
import io
import json
import os
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from pydantic import ValidationError

from . import artifacts
from .batch_flow import BatchSteps
from .cancellation import check_turn
from .fastmail_mcp import save_exclusions
from .guidance import RULES_FILES
from .ledger import Ledger
from .list_flow import ListSteps
from .lists import CSV_EXTENSIONS, read_table
from .memory import content_hash
from .session_state import CSV_COUNT_BYTES, draft_files, draft_root
from .sleep_queue import enqueue_episode
from .browser_approval import is_local, named_by_user, site_of
from .taint import Approval, ConfirmRequest, describe, preview
from .tool_io import (
    MAX_BYTES as MAX_DRAFT_TEXT,
    clipboard_read,
    clipboard_write,
    publish_draft,
    read_file,
    relative_parts,
    scoped_parts,
    utf8_bytes,
)
from .tool_models import (
    CSV_PREVIEW_ROWS,
    DRAFT_READ_EXTENSIONS,
    EXCLUSION_FILE,
    Receipt,
    digest,
    plan_mode_error,
    provided_intent,
)
from .tool_schema import READ_ONLY_TOOLS, TOOLS, ToolError, intent_schema, validate_arguments


class _ToolExecutionMixin:
    """Execution, draft-read, and write-confirmation methods mixed into ToolFlow."""

    def execute(self, attempt, shortlist, name, raw, *, text=None, target=None, intent_id=None, cancel=None,
                outreach=None):
        check_turn(cancel)
        args = None
        mcp_write = False
        if name == "mcp_call":
            if name not in shortlist or name not in self.permitted(attempt.task["role"]):
                raise ToolError("permission_denied", "The proposed operation is outside this request's tool scope.")
            args = validate_arguments(name, raw)
            if self.mcp is None or not self.mcp.is_allowed_tool(args.server, args.tool):
                raise ToolError("permission_denied", "That MCP tool is outside the configured allowlist.")
            mcp_write = not self.mcp.is_read_only_tool(args.server, args.tool)
            if mcp_write:
                if self.only is not None and not attempt.approved_plan:
                    raise plan_mode_error()
            elif self.only is not None and name not in self.only and self.only != READ_ONLY_TOOLS:
                raise ToolError("permission_denied", "The proposed operation is outside this request's tool scope.")
        else:
            if self.only is not None and name in self.permitted(attempt.task["role"]) - self.only:
                raise plan_mode_error()
            if name not in shortlist or name not in self.allowed(attempt.task["role"]):
                raise ToolError("permission_denied", "The proposed operation is outside this request's tool scope.")
        spec = TOOLS[name]
        if spec.explicit and attempt.channel != "explicit":
            raise ToolError("explicit_required", "This operation requires an explicit --tool command.")
        if args is None:
            args = validate_arguments(name, raw)
        location = getattr(args, "name", getattr(args, "path", None))
        if location is not None:
            parts = self.scope(name, location)
            if target is not None and [part.casefold() for part in parts] != [
                    part.casefold() for part in self.scope(name, target)]:
                raise ToolError("target_mismatch", "The proposal picked a different file than the current request.")
        if intent_id is not None:
            if not (spec.writes or mcp_write):
                raise ToolError("invalid_intent", "An intent ID applies only to a write operation.")
            try:
                intent_schema.validate_python(intent_id)
            except ValidationError:
                raise ToolError("invalid_intent", "Use 1–64 letters, digits, underscores or hyphens for the intent ID.") from None
        try:
            if name == "mcp_call" and hasattr(self.mcp, "validate_call"):
                self.mcp.validate_call(args.server, args.tool, args.arguments)
            if mcp_write:
                return self.write_mcp(attempt, args, text, intent_id, cancel=cancel)
            if spec.writes:
                body = (
                    args.content if name == "draft_create"
                    else args.body if name == "email_draft_create"
                    else args.text
                )
                data = utf8_bytes(body)
                status, write_target = self.write(attempt, name, args, data, text, intent_id, cancel=cancel,
                                                  outreach=outreach)
                return Receipt(status, name, write_target if write_target is not None else location)
            with self.state.transaction("BEGIN") as db:
                self.guard(db, attempt, writes=False)
            if name == "file_read":
                attempt.taint.mark("file")
                relative, text = read_file(self.source_root, args.path)
                return Receipt("read", name, relative, text)
            if name == "draft_read":
                attempt.taint.mark("list" if args.path.lower().endswith(".csv") else "file")
                return self.read_draft(args.path)
            if name == "clipboard_read":
                attempt.taint.mark("clipboard")
                return Receipt("read", name, source=clipboard_read(self.timeout, self.clipboard_fixture))
            if name == "mcp_read":
                attempt.taint.mark("mcp")
                if self.mcp is None:
                    raise ToolError("permission_denied", "MCP is not configured.")
                if hasattr(self.mcp, "read_from"):
                    result_text = self.mcp.read_from(args.source, server=args.server, cancel=cancel)
                else:
                    result_text = self.mcp.read(args.source)
                return Receipt("read", name, args.source, result_text)
            if name == "mcp_list_tools":
                attempt.taint.mark("mcp")
                if self.mcp is None:
                    raise ToolError("permission_denied", "MCP is not configured.")
                tools = self.mcp.list_tools(args.server, cancel=cancel)
                return Receipt("read", name, args.server or "all", json.dumps({"tools": tools}, ensure_ascii=False, indent=2))
            if name == "mcp_call":
                taint_sources = (
                    self.mcp.taint_sources(args.server)
                    if hasattr(self.mcp, "taint_sources")
                    else ("mcp",)
                )
                url = args.arguments.get("url")
                if (url and taint_sources == ("web", "mcp") and attempt.taint.private
                        and not is_local(url) and not named_by_user(url, text or "")):
                    # An address can carry what this chat read.
                    self.confirm_write(attempt, name, f"Open a page on {site_of(url) or 'an unknown site'}",
                                       f"url: {url}", cancel, always=True)
                attempt.taint.mark(*taint_sources)
                result_text = self.mcp.call_tool(args.server, args.tool, args.arguments, cancel=cancel)
                return Receipt("read", name, f"{args.server}.{args.tool}", result_text)
            if name in {"email_search", "email_read"}:
                attempt.taint.mark("email")
            if name == "email_search":
                return Receipt("read", name, "Fastmail search", self.fastmail.search(args.query, args.limit))
            if name == "email_read":
                if hasattr(self.fastmail, "read_with_id"):
                    email_id, text = self.fastmail.read_with_id(args.query)
                    if self.state is not None:
                        enqueue_episode(
                            self.state, "email", email_id, content_hash(text),
                            task_id=attempt.task["id"], extra={"source": "email_read"},
                        )
                else:
                    text = self.fastmail.read(args.query)
                return Receipt("read", name, "Fastmail email", text)
            if name == "email_exclusions":
                return self.build_exclusions(attempt, args, cancel)
            if name.startswith("list_"):
                return self.lists.run(attempt, name, args, cancel)
            if name == "batch_run":
                return self.batch.run(attempt, args, cancel)
            raise ToolError("permission_denied", "This read operation is disabled.")
        except FileNotFoundError:
            raise ToolError("not_found", "The scoped source or clipboard fixture does not exist.") from None
        except UnicodeError:
            raise ToolError("invalid_text", "The source contains invalid Unicode.") from None
        except OSError:
            raise ToolError("io_error", "Windows could not access the scoped resource.") from None

    def scope(self, name, value):
        """Check a requested path against the tool's directory and return its relative parts."""
        if name == "draft_read":
            try:
                return scoped_parts(self.draft_root, value, draft=True, extensions=DRAFT_READ_EXTENSIONS,
                                    strip_root_name=True)
            except ToolError as exc:
                raise ToolError(exc.code, f"{exc} {self.draft_listing()}") from None
        if name == "file_read":
            return scoped_parts(self.source_root, value)
        parts = relative_parts(value, draft=TOOLS[name].writes)
        if parts[-1].casefold() in {name.casefold() for name in RULES_FILES}:
            # Jarvis follows these files, so nothing it read may end up there.
            raise ToolError("path_denied", f"{parts[-1]} holds your own rules for Jarvis. Create or edit it yourself.")
        return parts

    def draft_listing(self):
        names = [item["name"] for item in draft_files(self.draft_root)]
        return ("Files in the drafts folder: " + ", ".join(names) + "." if names
                else "The drafts folder has no files.")

    def read_draft(self, path):
        """Read one drafts-folder file. A CSV is summarized; the full file stays on disk for the user."""
        csv_file = path.lower().endswith(".csv")
        try:
            name, text = read_file(self.draft_root, path, limit=CSV_COUNT_BYTES if csv_file else MAX_DRAFT_TEXT,
                                   draft=True, extensions=DRAFT_READ_EXTENSIONS, strip_root_name=True)
        except FileNotFoundError:
            raise ToolError("not_found", f"No such file in the drafts folder. {self.draft_listing()}") from None
        if not csv_file:
            return Receipt("read", "draft_read", name, text)
        try:
            records = [row for row in csv.reader(io.StringIO(text, newline="")) if row]
        except csv.Error:
            raise ToolError("invalid_text", "The CSV file could not be parsed.") from None
        header, rows = (records[0], records[1:]) if records else ([], [])
        shown = rows[:CSV_PREVIEW_ROWS]
        out = io.StringIO()
        csv.writer(out, lineterminator="\n").writerows(shown)
        source = "\n".join([
            f"File: {name} (in the drafts folder)",
            "Columns: " + (", ".join(header) if header else "none"),
            f"Data rows: {len(rows)}",
            (f"First {len(shown)} rows:\n" + out.getvalue().rstrip("\n")) if shown else "No data rows.",
            *(["The remaining rows are in the file. The user can open it to see them."]
              if len(rows) > len(shown) else []),
        ])
        summary = f"read {name}: {len(rows)} data rows. Its content is not kept in history"
        return Receipt("read", "draft_read", name, source, summary)

    def build_exclusions(self, attempt, args, cancel):
        """Scan Sent mail and merge every recipient into the local marketing exclusion CSV."""
        recipients, scanned, more = attempt.run.memo("scan", lambda: self.fastmail.sent_recipients(
            args.query, args.max_emails, should_stop=lambda: check_turn(cancel),
        ))
        attempt.taint.mark("email")
        found = sorted(recipients)
        artifact = artifacts.table(EXCLUSION_FILE, ("email", "name"), [
            {"email": address, "name": recipients[address].get("name")} for address in found], editable=False)
        changes = self.confirm_write(attempt, "email_exclusions",
                                     f"Add addresses from {scanned} sent emails to {EXCLUSION_FILE}",
                                     f"{len(found)} addresses found:\n" + preview("\n".join(found), 4000),
                                     cancel, content="\n".join(found), artifact=artifact)
        if changes:
            recipients = {found[index]: recipients[found[index]] for index in artifacts.revise(artifact, changes)}
        with self.state.transaction("BEGIN") as db:
            self.guard(db, attempt, writes=True)
        path = self.draft_root / EXCLUSION_FILE
        total, added = save_exclusions(path, recipients)
        summary = (f"scanned {scanned} sent emails, {len(recipients)} addresses, {added} new, {total} in the list, "
                   f"saved to {path.parent.name}/{path.name}. "
                   + ("Older sent mail was not scanned" if more else "All matching sent mail was scanned"))
        recent = sorted(recipients.items(), key=lambda item: item[1]["last"], reverse=True)[:10]
        lines = [
            f"Sent emails scanned: {scanned}" + (f" (filters: {args.query})" if args.query else ""),
            f"Addresses found in this scan: {len(recipients)}",
            f"Exclusion list total: {total} ({added} new)",
            f"Saved to: {path}",
            ("Older sent mail was not scanned. Ask again with a higher max_emails (up to 5000) to include it."
             if more else "All matching sent mail was scanned."),
        ]
        if note := artifacts.change_note(artifact, changes):
            lines.append(note)
        if recent:
            lines.append("Most recently emailed: " + ", ".join(address for address, _ in recent))
        return Receipt("read", "email_exclusions", str(path), "\n".join(lines), summary)

    @staticmethod
    def refuse_in_plan_mode(db, attempt):
        # Read again at the write itself, so turning plan mode on also stops work that had already started.
        if attempt.approved_plan:
            return
        if db.execute("SELECT 1 FROM plan_mode WHERE task_id=?", (attempt.task["id"],)).fetchone() is not None:
            raise plan_mode_error()

    def guard(self, db, attempt, *, writes):
        if writes:
            self.refuse_in_plan_mode(db, attempt)
        if not self.state.tool_guard(db, attempt.task, attempt.generation, writes=writes):
            raise ToolError("task_changed", "The objective changed or is waiting. Retry from an active objective.")

    def recorded_write(self, task_id, intent):
        """True when this write intent already ran or is uncertain, so write() will not run it again."""
        with self.state.transaction("BEGIN") as db:
            return db.execute("SELECT 1 FROM tool_writes WHERE task_id=? AND intent=?",
                              (task_id, intent)).fetchone() is not None

    def uncertain_write(self, task_id, intent):
        """True when this write intent started, but Jarvis never learned whether it finished."""
        with self.state.transaction("BEGIN") as db:
            return db.execute("SELECT 1 FROM tool_writes WHERE task_id=? AND intent=? AND receipt IS NULL",
                              (task_id, intent)).fetchone() is not None

    @staticmethod
    def describe_write(name, args):
        """The summary and full content shown when a write needs approval."""
        if name == "mcp_call":
            formatted = json.dumps(args.arguments, ensure_ascii=False, indent=2, sort_keys=True)
            return f"Call MCP tool {args.server}.{args.tool}", formatted
        if name == "email_draft_create":
            people = [f"{label}: {', '.join(values)}" for label, values in
                      (("To", args.to), ("Cc", args.cc), ("Bcc", args.bcc)) if values]
            return (f"Save a Fastmail draft: {args.subject}",
                    "\n".join([*(people or ["To: nobody yet"]), f"Subject: {args.subject}", "", args.body]))
        if name == "draft_create":
            return f"Create the local draft {args.name}", args.content
        return "Replace the clipboard text", args.text

    def write_mcp(self, attempt, args, text, intent_id, *, cancel=None):
        """Run one non-read-only MCP tool call with confirmation, plan-mode check, and write idempotency."""
        target = f"{args.server}.{args.tool}"
        fingerprint = digest(json.dumps(["mcp_call", args.server, args.tool, args.arguments], sort_keys=True))
        intent = (provided_intent(intent_id) if intent_id is not None else
                  digest(f"prompt:{fingerprint}:{text}" if text is not None else "direct:" + fingerprint))
        key = (attempt.task["id"], intent)
        confirmed = False
        if not self.recorded_write(*key):
            self.confirm_write(attempt, "mcp_call", *self.describe_write("mcp_call", args), cancel, always=True)
            confirmed = True
        with self.state.transaction("BEGIN IMMEDIATE") as db:
            check_turn(cancel)
            self.guard(db, attempt, writes=True)
            prior = db.execute("SELECT fingerprint, receipt FROM tool_writes WHERE task_id=? AND intent=?", key).fetchone()
            if prior is not None:
                if prior["fingerprint"] != fingerprint:
                    raise ToolError("intent_conflict", "That write intent already has different arguments.")
                if attempt.run.resumed and prior["receipt"] is not None:
                    return Receipt(prior["receipt"], "mcp_call", target)
                if prior["receipt"] is None:
                    raise ToolError("outcome_unknown", "A prior write is in progress or its outcome is uncertain. "
                                    "Check the resource before retrying under a new intent ID.")
                return Receipt("replayed", "mcp_call", target)
            if not confirmed:
                raise ToolError("confirmation_required", "This action needs your approval. Retry the request.")
            db.execute("INSERT INTO tool_writes(task_id, intent, fingerprint) VALUES (?, ?, ?)", (*key, fingerprint))
        try:
            check_turn(cancel)
            result_text = self.mcp.call_tool(args.server, args.tool, args.arguments, cancel=cancel)
        except (ToolError, OSError) as exc:
            if not isinstance(exc, ToolError) or exc.code not in {"timeout", "outcome_unknown"}:
                with self.state.transaction("BEGIN IMMEDIATE") as db:
                    db.execute("DELETE FROM tool_writes WHERE task_id=? AND intent=? AND receipt IS NULL", key)
            raise
        with self.state.transaction("BEGIN IMMEDIATE") as db:
            db.execute("UPDATE tool_writes SET receipt=? WHERE task_id=? AND intent=?", ("called", *key))
        taint_sources = (
            self.mcp.taint_sources(args.server)
            if hasattr(self.mcp, "taint_sources")
            else ("mcp",)
        )
        attempt.taint.mark(*taint_sources)
        return Receipt(
            "called",
            "mcp_call",
            target,
            source=result_text if result_text else None,
            summary=f"called {target}. Its content is not kept in history",
        )

    def write(self, attempt, name, args, data, text, intent_id, *, cancel=None, content=None, outreach=None):
        """Run one write once. content is an approved replacement for args, which still identify the write.

        Every email draft is checked against the outreach ledger here. outreach is an OutreachDraft when the email is
        outreach rather than everyday mail.
        """
        root = (
            self.draft_root if name == "draft_create"
            else self.fastmail.url if name == "email_draft_create" and self.fastmail is not None
            else self.clipboard_fixture
        )
        fingerprint = digest(json.dumps([name, str(root), args.model_dump()], sort_keys=True))
        # The same words can ask for different content later in a chat, so the prompt alone does not identify a write.
        intent = (provided_intent(intent_id) if intent_id is not None else
                  digest(f"prompt:{fingerprint}:{text}" if text is not None else "direct:" + fingerprint))
        key = (attempt.task["id"], intent)
        ledger = Ledger(self.state) if name == "email_draft_create" else None
        if not self.recorded_write(*key):
            if ledger is not None:
                with self.state.transaction("BEGIN") as db:
                    ledger.check_draft(db, args, content or args, outreach)
            changes = self.confirm_write(
                attempt, name, *self.describe_write(name, args), cancel,
                artifact=artifacts.emails([args]) if name == "email_draft_create" else None)
            if changes:
                content = artifacts.revise_drafts([args], changes)[0]
        final = content or args
        with self.state.transaction("BEGIN IMMEDIATE") as db:
            check_turn(cancel)
            self.guard(db, attempt, writes=True)
            prior = db.execute("SELECT fingerprint, receipt FROM tool_writes WHERE task_id=? AND intent=?", key).fetchone()
            if prior is not None:
                if prior["fingerprint"] != fingerprint:
                    raise ToolError("intent_conflict", "That write intent already has different arguments.")
                if attempt.run.resumed and prior["receipt"] is not None:
                    return prior["receipt"], None
                # Creating a local draft again is safe: an identical file is left as it is.
                if prior["receipt"] is None and not (attempt.run.resumed and name == "draft_create"):
                    raise ToolError("outcome_unknown", "A prior write is in progress or its outcome is uncertain. "
                                    "Check the resource before retrying under a new intent ID.")
                if prior["receipt"] is not None:
                    return "replayed", None
            elif attempt.taint.blocked:
                # The recorded write that let this one skip approval was withdrawn in the meantime.
                raise ToolError("confirmation_required", "This action needs your approval. Retry the request.")
            else:
                if ledger is not None:
                    # Approval can change a recipient, and the ledger can change while it waits.
                    ledger.check_draft(db, args, final, outreach)
                db.execute("INSERT INTO tool_writes(task_id, intent, fingerprint) VALUES (?, ?, ?)", (*key, fingerprint))
        write_target = None
        try:
            if name == "email_draft_create":
                if self.fastmail is None:
                    raise ToolError("permission_denied", "Fastmail MCP draft tool is not configured.")
                check_turn(cancel)
                created = self.fastmail.create_draft(
                    subject=final.subject,
                    body=final.body,
                    to=final.to,
                    cc=final.cc,
                    bcc=final.bcc,
                    fmt=final.format,
                )
                draft_id = created.get("draft_id")
                write_target = f"Fastmail draft {draft_id} ({final.subject})" if draft_id else f"Fastmail draft ({final.subject})"
                status = "created"
                with self.state.transaction("BEGIN IMMEDIATE") as db:
                    db.execute("UPDATE tool_writes SET receipt=? WHERE task_id=? AND intent=?", (status, *key))
                    if outreach is not None:
                        # Copies are often the user's own address, so only the recipients count as contacted.
                        ledger.record_draft(db, outreach.key, final.to, outreach.source)
            else:
                with self.state.transaction("BEGIN IMMEDIATE") as db:
                    self.guard(db, attempt, writes=True)
                    check_turn(cancel)
                    if name == "draft_create":
                        status = publish_draft(self.draft_root, args.name, data)
                    else:
                        clipboard_write(self.timeout, args.text, self.clipboard_fixture)
                        status = "written"
                    db.execute("UPDATE tool_writes SET receipt=? WHERE task_id=? AND intent=?", (status, *key))
        except (ToolError, OSError) as exc:
            if not isinstance(exc, ToolError) or exc.code != "outcome_unknown":
                with self.state.transaction("BEGIN IMMEDIATE") as db:
                    db.execute("DELETE FROM tool_writes WHERE task_id=? AND intent=? AND receipt IS NULL", key)
            raise
        return status, write_target
