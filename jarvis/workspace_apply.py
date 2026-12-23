"""Workspace proposal rejection, recheck, and approved file-edit application mixin."""

"""The workspace objective's inspect, review, apply, and verification workflow."""

import base64
import codecs
import importlib.util
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from itertools import dropwhile
from pathlib import Path, PureWindowsPath
from uuid import uuid4

from pydantic import ValidationError

from . import artifacts, stop_hooks
from .cancellation import check_turn
from .config import JarvisError
from .context_budget import PROMPT_BYTES_PER_TOKEN, estimate_messages_tokens, estimate_tokens, output_room
from .runtime import fit_config, merge_consecutive_user, needs_shorter_prompt
from .core import message
from .guidance import folder_rules
from .knowledge import workspace_candidates
from .prompt_boundary import assert_messages_isolated, ensure_untrusted_policy, sanitize_untrusted_payload
from .run_store import LocalSteps
from .stop_hooks import CodeChecks
from .memory import content_hash
from .sleep_queue import enqueue_episode
from .tool_io import pinned_directory, win_open
from .tool_repair import heal_arguments, load
from .tool_schema import PLAN_TOKENS_PER_CHAR, TOOLS, ToolError, WorkspaceRead, plan_limits
from .workspace_files import ENTRY_LIMIT, Create, Delete, Edit, Folder, decode, rel
from .workspace_git import GitView
from .workspace_process import capture_process, readable_output
from .workspace_preview import (
    ALLOWED_CHECK_COMMANDS,
    CANDIDATE_LIMIT,
    CANDIDATE_MAX_HISTORY,
    CHECKER,
    CHECK_CAPTURE,
    CHECK_DESCRIPTION,
    CHECK_SECONDS,
    CHECK_SUMMARY,
    CHECK_TAIL,
    FAILURE_BUDGET,
    FAILURE_DIFF_RESERVE,
    FAILURE_READ_LIMIT,
    INSPECT_REPLY_TOKENS,
    INSTRUCTIONS,
    InspectionDeadline,
    LIST_LIMIT,
    MAX_PLANS,
    MIN_TOKEN_SCALE,
    NOTES_LIMIT,
    NOTES_TOKENS,
    Outcome,
    PLAN_ACTION,
    PRIOR_HISTORY_LIMIT,
    PYTEST_CAPTURED,
    PYTEST_CASE,
    PYTEST_FAILURES,
    PYTEST_SECTION,
    PYTEST_SUMMARY,
    PYTHON_CHECK_MODULES,
    PYTHON_FLAGS,
    Preview,
    READ_COUNT,
    RESPONSE,
    WORKSPACE_TOOLS,
    _first_pytest_failure,
    _installed_program,
    _line_ranges,
    _observed_ranges,
    _project_script,
    _required_argv,
    _resolve_run_check,
    _trim_diff,
    _trim_summary,
    _trim_traceback,
    _utf8_head,
    _utf8_tail,
    _validate_command,
    check_tail,
    cut_off_plan,
    failure_budget_for,
    failure_output,
    instructions,
    interrupted_write,
    omission_notice,
    recheck_code,
    run_required,
    source_check,
)


class _WorkspaceApplyMixin:
    """Reject, recheck, and apply methods mixed into Workspace."""

    def reject(self):
        if self.preview is None or self.outcome is not None:
            raise ToolError("no_preview", "There is no pending proposal to reject.")
        if self.fix_round and self.required:
            # The earlier edits are still there and their checks still fail, so the work is not complete.
            self.outcome = Outcome("unverified", "Fix declined. The earlier edits stay applied, and the task stays open "
                                   "until the required checks pass.", landed=self._all_landed(), verified=False)
            self._record(self.outcome.detail, self._all_landed(), status="active")
            self.preview = None
            self._save()
            return self.outcome
        if self.parts:
            # Earlier parts are already applied and recorded; declining this part leaves the task open.
            self.outcome = Outcome(
                "rejected",
                f"Part {self.part} declined. Earlier applied changes stay recorded, and the task stays open.",
                landed=self._all_landed(),
                verified=False,
            )
            self._gate(False, f"{self.folder.root}: {self.outcome.detail}")
            self._record(self.outcome.detail, self._all_landed(), status="active")
            self.preview = None
            self._save()
            return self.outcome
        self.outcome = Outcome("rejected", "Workspace proposal declined.")
        self._record(self.outcome.detail, status="canceled")
        return self.outcome

    def recheck(self):
        """Between two fixes, look whether the user has fixed it by hand. Returns the outcome if the checks pass."""
        if not self.fix_round or not self.required or self.preview is not None:
            return None
        passed, detail = recheck_code(self.config, self.folder.root, self.required, self.cancel)
        if passed and self.continuing:
            self._gate(False, f"{self.folder.root}: Part {self.part} verified; remaining parts have not finished.")
        else:
            self._gate(passed, f"{self.folder.root}: {detail}")
        if not passed:
            return None
        self.outcome = Outcome("applied", detail)
        self._record(detail, status="active")
        return self.outcome

    def _apply_edits(self, edits, landed, *, creates=(), deletes=(), resumed=False):
        """Apply the approved files, or finish a batch that a crash cut short.

        A resumed batch accepts a file only when it is untouched, already done or cut off by this batch's own
        write. Anything else was changed by someone and stops it.
        """
        with self.folder.pinned(), ExitStack() as stack:
            targets = []
            for edit in sorted(edits, key=lambda item: item.path.casefold()):
                check_turn(self.cancel)
                target = self.folder.target(edit.path)
                try:
                    stack.enter_context(pinned_directory(target.parent))
                    handle = stack.enter_context(win_open(target, writable=True))
                except (FileNotFoundError, NotADirectoryError) as exc:
                    raise ToolError("stale_file", f"{edit.path} was replaced or removed after review.") from exc
                current = self.folder.read(edit.path, handle)
                if current != edit.base and not (resumed and interrupted_write(current, edit.base, edit.patched)):
                    raise ToolError("stale_file", f"{edit.path} changed after review. Start a fresh inspection.")
                targets.append((edit, handle))
            delete_targets = []
            for item in sorted(deletes, key=lambda entry: entry.path.casefold()):
                check_turn(self.cancel)
                target = self.folder.target(item.path)
                try:
                    stack.enter_context(pinned_directory(target.parent))
                    with win_open(target) as handle:
                        if self.folder.read(item.path, handle) != item.base:
                            raise ToolError("stale_file", f"{item.path} changed after review. Start a fresh inspection.")
                except (FileNotFoundError, NotADirectoryError) as exc:
                    if resumed:
                        landed.append(item)
                        continue
                    raise ToolError("stale_file", f"{item.path} was replaced or removed after review.") from exc
                delete_targets.append((item, target))
            create_targets = []
            for item in sorted(creates, key=lambda entry: entry.path.casefold()):
                check_turn(self.cancel)
                target = self.folder.target(item.path)
                if target.exists() or target.is_symlink():
                    current = self.folder.read(item.path) if resumed else None
                    if current is None or not item.content.startswith(current):
                        raise ToolError("file_exists", f"{item.path} already exists after review.")
                    if current == item.content:
                        landed.append(item)
                        continue
                    target.unlink()
                create_targets.append((item, target))
            for edit, handle in targets:
                check_turn(self.cancel)
                self._record(f"Writing {edit.path}. If interrupted, inspect this file.", (item.path for item in landed))
                try:
                    self._write(handle, edit.patched)
                except BaseException:
                    # The same exclusive handle keeps the approved base stable during recovery.
                    self._write(handle, edit.base)
                    raise
                landed.append(edit)
                enqueue_episode(
                    self.state, "file", str(self.folder.target(edit.path)), content_hash(edit.patched),
                    task_id=self.task, extra={"source": "workspace", "relative_path": edit.path},
                )
                self._record(f"Applied {edit.path}.", (item.path for item in landed))
            for item, target in create_targets:
                check_turn(self.cancel)
                self._record(f"Creating {item.path}.", (entry.path for entry in landed))
                target.parent.mkdir(parents=True, exist_ok=True)
                with pinned_directory(target.parent):
                    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
                    fd = os.open(os.fspath(target), flags, 0o644)
                    try:
                        with os.fdopen(fd, "wb") as handle:
                            handle.write(item.content)
                            handle.flush()
                            os.fsync(handle.fileno())
                    except BaseException:
                        try:
                            target.unlink(missing_ok=True)
                        except OSError:
                            pass
                        raise
                landed.append(item)
                enqueue_episode(
                    self.state, "file", str(target), content_hash(item.content),
                    task_id=self.task, extra={"source": "workspace", "relative_path": item.path},
                )
                self._record(f"Created {item.path}.", (entry.path for entry in landed))
            for item, target in delete_targets:
                check_turn(self.cancel)
                self._record(f"Deleting {item.path}.", (entry.path for entry in landed))
                with pinned_directory(target.parent):
                    target.unlink()
                landed.append(item)
                self._record(f"Deleted {item.path}.", (entry.path for entry in landed))

    @staticmethod
    def _write(handle, data):
        handle.seek(0)
        handle.write(data)
        handle.truncate()
        handle.flush()
        os.fsync(handle.fileno())

    def source_check(self):
        return source_check(self.folder, self.cancel)

    def _gate(self, passed, detail):
        """Keep whether this edit is verified. State.complete refuses the task until it is."""
        self.state.save_stop_check(self.task, "code", str(self.folder.root), self.required.pack(), passed, detail)

    def _run_project_check(self, command):
        argv = _resolve_run_check(command)
        if argv is None:
            raise ToolError("invalid_check", "Check command is outside the approved runner allowlist.")
        return capture_process(
            argv,
            self.cancel,
            cwd=self.folder.root,
            timeout=60,
            limit=32768,
            allowed_exit=None,
            clip=True,
        )

    def apply(self, on_progress=lambda _: None, *, changes=None):
        """Apply the approved proposal with the user's changes to it. An interrupted apply needs the same changes."""
        resumed = self.applying
        if (self.preview is None or self.outcome is not None
                or self.state.status(self.task)["status"] not in ({"waiting", "active"} if resumed else {"waiting"})):
            raise ToolError("no_preview", "There is no pending workspace proposal to apply.")
        preview = self.preview.revised(changes)
        self._record("Workspace proposal approved.", status="active")
        self.applying, self.required, self.continuing = True, preview.required, preview.continues
        self._save()
        landed = []
        if self.required:
            self._gate(False, "The edit has not been checked yet.")
        commands = (*preview.required.commands, *preview.run_checks)
        unavailable = [preview.required.problem] if preview.required.problem else []
        checks = [{"name": subprocess.list2cmdline(command), "status": "manual",
                   "output": "Execution scope could not be enforced."} for command in preview.manual]
        status, detail = "applied", "Workspace review finished."
        try:
            if self.applied:
                # Only the checks are left. Files changed by hand since then are what they should look at.
                landed.extend((*preview.edits, *preview.creates, *preview.deletes))
            else:
                on_progress("Applying approved edits")
                self._apply_edits(preview.edits, landed, creates=preview.creates, deletes=preview.deletes,
                                  resumed=resumed)
                self.applied = True
                self._save()
            check_turn(self.cancel)
            if preview.source_check:
                on_progress("Running the Python source check")
                try:
                    result = self.source_check()
                except (ToolError, OSError) as exc:
                    record = {"name": CHECK_DESCRIPTION, "status": "not run", "output": str(exc)}
                    process = getattr(exc, "process_result", None)
                    if process is not None:
                        record.update(status="interrupted", exit_code=process.exit_code,
                                      output=f"{exc}\n" + readable_output(process.output))
                    checks.append(record)
                    raise
                checks.append({"name": CHECK_DESCRIPTION, "status": "passed" if result.exit_code == 0 else "failed",
                               "exit_code": result.exit_code, "output": readable_output(result.output)})
                if result.exit_code:
                    status, detail = "check_failed", "The project check failed. Applied edits are listed below."
            for command in commands:
                check_turn(self.cancel)
                label = subprocess.list2cmdline(command)
                on_progress(f"Running {label}")
                try:
                    result = (run_required(self.config, self.folder.root, command, self.cancel)
                              if command in preview.required.commands else self._run_project_check(command))
                except (ToolError, OSError) as exc:
                    record = {"name": label, "status": "not run", "output": str(exc)}
                    if getattr(exc, "code", None) == "check_unavailable":
                        checks.append(record)
                        unavailable.append(str(exc))
                        continue
                    process = getattr(exc, "process_result", None)
                    if process is not None:
                        record.update(status="interrupted", exit_code=process.exit_code,
                                      output=f"{exc}\n" + readable_output(process.output))
                    checks.append(record)
                    raise
                checks.append({"name": label, "status": "passed" if result.exit_code == 0 else "failed",
                               "exit_code": result.exit_code, "output": readable_output(result.output)})
                if result.exit_code:
                    status, detail = "check_failed", "The project check failed. Applied edits are listed below."
        except (ToolError, JarvisError, OSError, KeyboardInterrupt) as exc:
            status = ("canceled" if self.cancel.is_set() or isinstance(exc, KeyboardInterrupt)
                      or getattr(exc, "code", None) == "canceled"
                      else exc.code if isinstance(exc, ToolError) else "write_failed")
            detail = "Workspace stopped." if status == "canceled" else str(exc)
            if preview.source_check and not any(item["name"] == CHECK_DESCRIPTION for item in checks):
                checks.append({"name": CHECK_DESCRIPTION, "status": "not run", "output": detail})
            for command in commands:
                label = subprocess.list2cmdline(command)
                if not any(item["name"] == label for item in checks):
                    checks.append({"name": label, "status": "not run", "output": detail})
        if status == "applied" and unavailable:
            status, detail = "unverified", "The edits are applied, but not verified. " + " ".join(unavailable)
        diff_text = "".join(item.diff() for item in landed)
        if status == "check_failed":
            total_budget, diff_reserve_cap, read_limit = failure_budget_for(getattr(self.config, "context", 4096))
            reads = _observed_ranges(self.folder.observed, self.history, read_limit)
            read_bytes = sum(len(k.encode("utf-8")) + len(v.encode("utf-8")) for k, v in reads.items())
            diff_reserve = min(len(diff_text.encode("utf-8")), diff_reserve_cap)
            failed_items = [item for item in checks if item.get("status") == "failed"]
            check_budget = max(0, total_budget - read_bytes - diff_reserve)
            failed, remaining_checks = [], check_budget
            for index, item in enumerate(failed_items):
                share = remaining_checks // (len(failed_items) - index)
                out = failure_output(item.get("output") or "", share)
                remaining_checks -= len(out.encode("utf-8"))
                failed.append({"name": item["name"], "exit_code": item.get("exit_code"), "output": out})
            diff_budget = max(0, total_budget - read_bytes - (check_budget - remaining_checks))
            applied_diff = _trim_diff(diff_text, diff_budget)
            self._last_failure = {
                "round": self.fix_round,
                "landed_files": [item.path for item in landed],
                **({"previously_read": reads} if reads else {}),
                **({"applied_diff": applied_diff} if applied_diff else {}),
                "failed_checks": failed,
            }
        else:
            self._last_failure = None
        verified = not self.required or status == "applied"
        if preview.continues:
            verified = False
            if status == "applied" and self.part >= self.max_plans:
                detail = f"Part {self.part} applied, but reached the limit of {self.max_plans} plans per run."
                self._gate(False, f"{self.folder.root}: {detail}")
            elif status == "applied":
                self._gate(False, f"{self.folder.root}: Part {self.part} applied; remaining parts have not finished.")
            elif self.required:
                self._gate(False, f"{self.folder.root}: {detail}")
        elif self.required and not landed and not self.fix_round and not self.parts:
            # Nothing was changed, so there is nothing to verify.
            verified = True
            self.state.drop_stop_check(self.task, "code", str(self.folder.root))
        elif self.required:
            self._gate(verified, f"{self.folder.root}: {detail}")
        elif self.parts and status == "applied":
            self.state.drop_stop_check(self.task, "code", str(self.folder.root))
        if not verified and not (preview.continues and status == "applied" and self.part < self.max_plans):
            detail += " The task stays open until the required checks pass."
        self.outcome = Outcome(status, detail, [item.path for item in landed], checks, diff_text, verified)
        self._save()
        if self.state.status(self.task)["status"] == "active" and not (status == "canceled" and self.closing()):
            self._record(detail, self.outcome.landed, checks,
                         status="canceled" if (status == "canceled" and not self.parts) else None)
        return self.outcome
