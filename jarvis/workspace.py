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
from .workspace_apply import _WorkspaceApplyMixin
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
    OMITTED_FLOOR,
    OMITTED_SHARE,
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


class Workspace(_WorkspaceApplyMixin):
    def __init__(self, config, state, runtime, root, goal, cancel=None, *, run=None, closing=lambda: False,
                 max_plans=MAX_PLANS):
        """run keeps the progress. When it already holds some, this continues that work instead of starting over.

        closing tells a stop by the user, which cancels the task, from Jarvis closing, which leaves it resumable.
        """
        self.folder = Folder(root)
        self.goal = goal.strip()
        if not self.goal or len(self.goal.encode()) > 1200:
            raise ToolError("invalid_goal", "Enter a workspace goal of up to 1,200 UTF-8 bytes.")
        self.config, self.state, self.runtime = config, state, runtime
        self.cancel = cancel if cancel is not None else threading.Event()
        self.run, self.closing = run if run is not None else LocalSteps(), closing
        self.max_plans = max(1, int(max_plans))
        self.inference = []
        self.outcome = None
        # The running inspection's time budget, which workspace_check counts against.
        self._deadline = None
        saved = self.run.get("workspace")
        self.applying = saved is not None and saved["applying"]
        self.history = saved["history"] if saved else []
        self.prior_history = list(saved.get("prior_history", ())) if saved else []
        self.fix_round = saved["fix_round"] if saved else 0
        self._last_failure = saved["failure"] if saved else None
        self.attempt = saved["attempt"] if saved else uuid4().hex
        # The inspection step where the current step budget began. A message from the user starts a new one.
        self.budget_from = saved.get("budget_from", 0) if saved else 0
        self.preview = Preview.unpack(saved["preview"]) if saved and saved["preview"] else None
        # Every check an applied proposal of this run needed, and whether the approved files are all written.
        self.required = CodeChecks.unpack(saved.get("required") if saved else None)
        self.applied = bool(saved and saved.get("applied"))
        self.part = saved.get("part", 1) if saved else 1
        self.parts = list(saved.get("parts", ())) if saved else []
        self.continuing = bool(saved and saved.get("continuing"))
        # The planner's latest notes, which it writes for itself. They are data, never instructions.
        self.notes = saved.get("notes", "") if saved else ""
        # Cached pre-seeded candidate locations from the project knowledge index.
        self._candidates_cache = None
        # Prompt tokens the server counted for each estimated one, measured from the last prompt it read.
        self.token_scale = saved.get("token_scale", 1.0) if saved else 1.0
        if saved:
            self.task = saved["task"]
            self.folder.observed = {name: (digest, set(lines)) for name, (digest, lines) in saved["observed"].items()}
            return
        self.task = self.run.memo_write(state, "task", lambda db: state.create("admin", self.goal, db=db))
        self._record("Inspecting selected workspace.")
        self._save()

    def _save(self):
        self.run.put("workspace", {
            "task": self.task, "attempt": self.attempt, "fix_round": self.fix_round, "history": self.history,
            "prior_history": self.prior_history,
            "failure": self._last_failure, "applying": self.applying, "budget_from": self.budget_from,
            "observed": {name: [digest, sorted(lines)] for name, (digest, lines) in self.folder.observed.items()},
            "preview": self.preview.pack() if self.preview is not None else None,
            "required": self.required.pack(), "applied": self.applied,
            "part": self.part, "parts": self.parts, "continuing": self.continuing,
            "notes": self.notes, "token_scale": self.token_scale,
        })

    def _mode_name(self):
        workspace = getattr(self.config, "workspace", None) or {}
        mode_name = workspace.get("mode", "fast")
        return mode_name if mode_name in {"fast", "thinking"} else "fast"

    def _excerpt_max_chars(self):
        ctx = getattr(self.config, "context", 4096) or 4096
        if ctx >= 24576:
            return 16000
        if ctx >= 16384:
            return 8000
        if ctx >= 8192:
            return 4800
        return 2400

    def _read_default(self):
        harness = getattr(self.config, "harness", None)
        if harness is not None and getattr(harness, "workspace_read_default", None):
            return max(1, min(200, int(harness.workspace_read_default)))
        return READ_COUNT

    def _budgets(self):
        """Steps, inspection reply tokens and seconds. _prompt sizes the history to the context."""
        ctx = getattr(self.config, "context", 4096) or 4096
        if ctx >= 32768:
            steps, seconds = 24, 420
        elif ctx >= 16384:
            steps, seconds = 18, 240
        elif ctx >= 8192:
            steps, seconds = 15, 200
        else:
            steps, seconds = 10, 150
        harness = getattr(self.config, "harness", None)
        if harness is not None:
            if getattr(harness, "workspace_min_steps", 0) > 0:
                steps = max(steps, int(harness.workspace_min_steps))
            if getattr(harness, "workspace_min_seconds", 0) > 0:
                seconds = max(seconds, int(harness.workspace_min_seconds))
        workspace = getattr(self.config, "workspace", None) or {}
        if workspace.get("steps") is not None:
            steps = workspace["steps"]
        if workspace.get("seconds") is not None:
            seconds = workspace["seconds"]
        if self._mode_name() == "thinking":
            inspect_tokens = self.config.modes["thinking"].max_tokens
        else:
            inspect_tokens = INSPECT_REPLY_TOKENS
        return steps, inspect_tokens, seconds

    def _prompt_tokens(self, messages):
        """The tokens the server will count for *messages*: the estimate, scaled as it counted the last prompt."""
        return math.ceil(estimate_messages_tokens(merge_consecutive_user(messages)) * self.token_scale)

    def _prompt(self, history, failure_context, limits):
        """The messages for one step, with as much history as leaves room for a plan at *limits* and its notes.

        The history gets what the context holds after that room, the margin for estimate error and the rest of the
        prompt, counted as the server counted the last prompt. Returns the messages, the reply tokens they leave
        and the bytes of history they allowed.
        """
        ctx = getattr(self.config, "context", 4096) or 4096
        reply = limits.reply_tokens + NOTES_TOKENS
        read_hint = self._read_default() if getattr(self.config, "harness", None) is not None else None
        system = message("system", ensure_untrusted_policy(instructions(limits, read_count=read_hint)))

        def build(max_bytes, *, include_omitted=True):
            messages = [system, message("user", self.context(history, failure_context=failure_context,
                                                             max_bytes=max_bytes, include_omitted=include_omitted))]
            return messages, output_room(ctx, self._prompt_tokens(messages))

        messages, room = build(0)
        if room < reply:
            messages, room = build(0, include_omitted=False)
            return messages, room, 0
        # No estimated token stands for more than PROMPT_BYTES_PER_TOKEN bytes, so start there and trim.
        max_bytes = int((room - reply) / self.token_scale) * PROMPT_BYTES_PER_TOKEN
        while True:
            messages, room = build(max_bytes)
            if room >= reply or max_bytes <= 0:
                break
            # Trim the overflow at the bytes per token of this prompt, and a little more, then measure again.
            max_bytes = max(0, max_bytes - max(256, int((reply - room) * self._bytes_per_token(messages) * 1.1)))
        # The trim can overshoot, so try twice to fill the room that is left.
        for _ in range(2):
            more = int((room - reply) * self._bytes_per_token(messages) * 0.9)
            if more < 256:
                break
            grown, grown_room = build(max_bytes + more)
            if grown_room < reply:
                break
            messages, room, max_bytes = grown, grown_room, max_bytes + more
        return messages, room, max_bytes

    def _bytes_per_token(self, messages):
        return sum(len(item["content"].encode()) for item in messages) / max(1, self._prompt_tokens(messages))

    def _measure(self, messages, usage):
        """Keep the prompt tokens the server counted for each estimated one, from the prompt it just read."""
        counted = usage.get("prompt_tokens") or usage.get("prompt_eval_count")
        if not isinstance(counted, int) or isinstance(counted, bool) or counted <= 0:
            return
        scale = counted / estimate_messages_tokens(merge_consecutive_user(messages))
        if scale >= MIN_TOKEN_SCALE:
            self.token_scale = scale

    def _all_landed(self, extra=()):
        seen, result = set(), []
        for part in self.parts:
            for path in part.get("landed", ()):
                if path not in seen:
                    seen.add(path)
                    result.append(path)
        for path in extra:
            if path not in seen:
                seen.add(path)
                result.append(path)
        return result

    def _record(self, detail, landed=(), checks=(), *, status=None):
        prior_facts = [f"Part {part['part']} applied: {part['summary']}" for part in self.parts]
        self.state.update(self.task, {
            "constraints": [f"Selected workspace: {self.folder.root}"],
            "facts": [*prior_facts, detail, *(f"{item['name']}: {item['status']}" +
                                (f" (exit {item['exit_code']})" if "exit_code" in item else "")
                                for item in checks)],
            "artifacts": self._all_landed(landed),
        }, status)

    def propose(self, on_progress=lambda _: None, *, failure_context=None):
        history = self.history
        max_steps, _, timeout_s = self._budgets()
        deadline = self._deadline = InspectionDeadline(self.cancel, timeout_s)
        details = f"No reviewable proposal was produced within {max_steps} inspection steps."
        prefix = (f"Fixing workspace (round {self.fix_round})" if failure_context
                  else f"Inspecting workspace (part {self.part})" if self.part > 1 else "Inspecting workspace")
        try:
            while len(history) < self.budget_from + max_steps or self.run.steering.pending():
                check_turn(self.cancel)
                if deadline.expired():
                    raise ToolError("timeout", "Workspace inspection exceeded its time budget.")
                if self.run.take_steering():
                    self.budget_from = len(history)
                    deadline = self._deadline = InspectionDeadline(self.cancel, timeout_s)
                    self._save()
                self.config = fit_config(self.config, self.runtime)
                _, inspect_tokens, _ = self._budgets()
                limits = plan_limits(self.config.context)
                messages, room, _ = self._prompt(history, failure_context, limits)
                on_progress(f"{prefix} · step {len(history) + 1 - self.budget_from} of {max_steps}")
                assert_messages_isolated(messages)
                mode_name = self._mode_name()
                mode = replace(
                    self.config.modes[mode_name],
                    max_tokens=max(1, min(inspect_tokens, room)),
                    **({"temperature": 0.0} if mode_name == "fast" else {}),
                )
                try:
                    result = self._generate(messages, mode_name, mode, deadline)
                    # An inspection limit cut this plan off. Write it again with the room the prompt leaves.
                    if result.cut_off and room > mode.max_tokens and PLAN_ACTION.match(result.text):
                        mode = replace(mode, max_tokens=room)
                        result = self._generate(messages, mode_name, mode, deadline)
                except JarvisError as exc:
                    if needs_shorter_prompt(exc):
                        continue
                    raise
                name = None
                arguments = {}
                try:
                    if not result.usable:
                        if result.cut_off and PLAN_ACTION.match(result.text):
                            raise cut_off_plan(mode.max_tokens, limits)
                        raise ToolError("unfinished_proposal", "Return a complete, smaller JSON action.")
                    action = load(result.text)
                    if not isinstance(action, dict) or not {"action", "arguments"} <= set(action) <= set(
                            RESPONSE["properties"]):
                        raise ToolError("invalid_action", "Use an action, its arguments and, if you like, notes.")
                    if isinstance(action.get("notes"), str) and action["notes"].strip():
                        self.notes = action["notes"].strip()[:NOTES_LIMIT]
                    name, arguments = action["action"], action["arguments"]
                    if not isinstance(name, str) or name not in WORKSPACE_TOOLS:
                        raise ToolError("invalid_action", "Choose a workspace tool from the supplied list.")
                    if name == "workspace_read" and isinstance(arguments, dict) and "count" not in arguments:
                        if getattr(self.config, "harness", None) is not None:
                            arguments = {**arguments, "count": self._read_default()}
                    args, _ = heal_arguments(name, json.dumps(arguments))
                    if name == "workspace_plan":
                        args = self._within_limits(args, limits)
                    answer = self.dispatch(name, args)
                    self.state.log_tool(self.task, self.attempt, "outcome", "workspace", (name,), "ok",
                                        answer["command"] if name == "workspace_check" else None)
                    if isinstance(answer, Preview) and self.run.steering.pending():
                        answer = {"detail": "Not shown to the user, who sent new directions first. Propose again.",
                                  "summary": answer.summary}
                    if isinstance(answer, Preview):
                        self.preview = answer
                        self._record("Awaiting workspace approval.", status="waiting")
                        self._save()
                        return answer
                except (ToolError, OSError, ValueError) as exc:
                    if isinstance(exc, ToolError) and exc.code == "canceled":
                        raise
                    code = exc.code if isinstance(exc, ToolError) else "inspection_failed"
                    self.state.log_tool(self.task, self.attempt, "outcome", "workspace",
                                        (name,) if isinstance(name, str) and name in WORKSPACE_TOOLS else (), code)
                    details = str(exc)
                    answer = {"error": code, "detail": details[:400]}
                history.append({"action": name if isinstance(name, str) and name in WORKSPACE_TOOLS else "invalid",
                                "arguments": {key: value for key, value in arguments.items()
                                              if key in {"path", "start", "count", "query"} and
                                              isinstance(value, (str, int)) or key == "command" and
                                              isinstance(value, list) and all(isinstance(part, str)
                                                                              for part in value)}
                                if isinstance(arguments, dict) else {},
                                "result": answer})
                self._save()
            raise ToolError("no_plan", details)
        except (KeyboardInterrupt, JarvisError, ToolError, OSError) as exc:
            stopped = (isinstance(exc, KeyboardInterrupt) or self.cancel.is_set()
                       or getattr(exc, "code", None) == "canceled")
            label = "Workspace inspection stopped." if stopped else str(exc)
            if not self.closing():
                self._record(label, status="canceled" if (stopped and not self.parts) else None)
            if stopped:
                raise ToolError("canceled", label) from None
            raise

    def _generate(self, messages, mode_name, mode, deadline):
        result = self.runtime.generate(messages, mode_name, mode, envelope=RESPONSE, cancel=deadline)
        self._measure(messages, result.usage or {})
        self.inference.append({"elapsed_ms": result.elapsed_ms, "first_token_ms": result.first_token_ms,
                               "usage": result.usage})
        check_turn(self.cancel)
        if deadline.expired():
            raise ToolError("timeout", "Workspace inspection exceeded its time budget.")
        if result.canceled:
            raise ToolError("canceled", "Workspace inspection stopped.")
        return result

    @staticmethod
    def _within_limits(args, limits):
        try:
            return limits.schema.model_validate_json(args.model_dump_json())
        except ValidationError:
            raise ToolError("plan_too_large", "The plan is over this context's limits. Split the change and propose "
                            f"a smaller part first, or create smaller files. A plan here allows "
                            f"{limits.describe()}.") from None

    def propose_fix(self, on_progress=lambda _: None):
        if self.outcome is None or self.outcome.status != "check_failed" or not self._last_failure:
            raise ToolError("no_failure", "There is no failed workspace check to fix.")
        landed = {path.casefold() for path in (self._last_failure.get("landed_files") or ())}
        # Retain non-stale reads and searches from the prior round so the fix round does not start blind,
        # while dropping any read/diff of files modified by the applied patch.
        reusable = []
        for entry in (*self.prior_history, *self.history):
            action = entry.get("action")
            result = entry.get("result")
            if action in {"workspace_plan", "invalid"} or not isinstance(result, dict) or "error" in result:
                continue
            if action in {"workspace_read", "workspace_diff"}:
                entry_path = (result.get("path") or entry.get("arguments", {}).get("path") or "").casefold()
                if entry_path in landed:
                    continue
            reusable.append(entry)
        self.prior_history = reusable[-PRIOR_HISTORY_LIMIT:]
        self.fix_round += 1
        self.attempt = uuid4().hex
        self.preview = None
        self.outcome = None
        self.history = []
        self.budget_from = 0
        self.applying = self.applied = False
        # Evict only files changed on disk; untouched files remain observed (edits() still verifies digests).
        for key in landed:
            self.folder.observed.pop(key, None)
        self._record(f"Inspecting workspace for fix round {self.fix_round}.", status="active")
        self._save()
        return self.propose(on_progress, failure_context=self._last_failure)

    def propose_again(self, on_progress=lambda _: None):
        """Replace a proposal that waits for approval after the user sent new directions."""
        if self.preview is None or self.outcome is not None:
            raise ToolError("no_preview", "There is no pending proposal to replace.")
        self.history.append({"action": "workspace_plan", "arguments": {}, "result": {
            "detail": "The user saw this proposal and sent new directions instead of approving it.",
            "diff": self.preview.diff[:1600], "summary": self.preview.summary}})
        self.preview = None
        self.attempt = uuid4().hex
        self._record("Changing the proposal after a message from the user.", status="active")
        self._save()
        return self.propose(on_progress, failure_context=self._last_failure if self.fix_round else None)

    def record_part(self, state, user_text, outcome):
        """Record an applied intermediate part on the task once, so resuming cannot add it a second time."""
        summary = self.preview.summary if self.preview is not None else outcome.detail
        self.run.memo_write(
            state,
            f"part:{self.part}:recorded",
            lambda db: state.save_reference_turn(
                self.task,
                f"{user_text}\n\n[Part {self.part}: {summary}]",
                outcome.display(diff=False),
                [{"label": f"Applied changes (part {self.part})", "target": "", "location": "", "local": False,
                  "diff": outcome.diff}] if outcome.diff else [],
                taint=("file",),
                db=db,
            ),
        )

    def advance_part(self):
        """Archive the finished part and prepare a fresh inspection state for the next part."""
        if self.outcome is None or self.outcome.status != "applied":
            raise ToolError("no_part", "The current workspace part has not finished applying.")
        summary = self.preview.summary if self.preview is not None else self.outcome.detail
        self.parts.append({
            "part": self.part,
            "summary": summary,
            "landed": list(self.outcome.landed),
        })
        self.part += 1
        self.fix_round = 0
        self._last_failure = None
        self.attempt = uuid4().hex
        self.preview = None
        self.outcome = None
        self.history = []
        self.prior_history = []
        self.budget_from = 0
        self.applying = self.applied = self.continuing = False
        self.folder.observed.clear()
        self._record(f"Inspecting workspace for part {self.part}.", status="active")
        self._save()

    def rules(self, history, max_bytes):
        """The AGENTS.md and CLAUDE.md of the project folder and of each folder opened so far, as {folder: text}."""
        opened = {(): None}
        for entry in history:
            path = entry["arguments"].get("path", ".")
            if path == "." or "error" in entry["result"]:
                continue
            try:
                parts = tuple(rel(path).split("/"))
            except ToolError:
                continue
            folder = entry["action"] in {"workspace_list", "workspace_search", "workspace_find"}
            opened[parts if folder else parts[:-1]] = None
        found = {}
        for parts in opened:
            found.update(folder_rules(self.folder.root, parts))
        # The deepest folder is the most specific, so its rules are the last to be cut.
        for folder in sorted(found, key=lambda name: name != "." and name.count("/") + 1, reverse=True):
            data = found[folder].encode("utf-8")
            found[folder] = data[:max(0, max_bytes)].decode("utf-8", "ignore")
            max_bytes -= len(data)
        return {folder: sanitize_untrusted_payload(found[folder])
                for folder in sorted(found, key=lambda name: (name != ".", name)) if found[folder]}

    def _candidates(self):
        if self._candidates_cache is None:
            try:
                self._candidates_cache = workspace_candidates(
                    self.state, self.folder.root, self.goal, limit=CANDIDATE_LIMIT
                )
            except Exception:
                self._candidates_cache = []
        return self._candidates_cache

    def context(self, history, *, failure_context=None, max_bytes=4400, include_omitted=True):
        evidence, omitted = [], []
        rules = self.rules(history, max_bytes // 3)
        used = sum(len(text.encode("utf-8")) for text in rules.values())
        prior_evidence = []
        if failure_context and self.prior_history:
            prior_cap = max(0, min(max_bytes // 3, max_bytes - used))
            prior_used = 0
            for entry in reversed(self.prior_history):
                sanitized = sanitize_untrusted_payload(entry)
                encoded = json.dumps(sanitized, ensure_ascii=False, separators=(",", ":")).encode()
                if prior_used + len(encoded) > prior_cap:
                    continue
                prior_evidence.append(sanitized)
                prior_used += len(encoded)
            prior_evidence.reverse()
            used += prior_used
        for entry in reversed(history):
            sanitized = sanitize_untrusted_payload(entry)
            encoded = json.dumps(sanitized, ensure_ascii=False, separators=(",", ":")).encode()
            if len(encoded) + used > max_bytes:
                omitted.append(entry)
                continue
            evidence.append(sanitized)
            used += len(encoded)
        # Keep immutable round-level fields first, then the append-only recent_tool_results list, and all
        # step-mutable tail fields last so llama.cpp cache_prompt reuses the KV prefix across steps.
        payload = {
            "goal": self.goal,
            "untrusted_boundary": {"source": "tool_output", "trust": "untrusted"},
        }
        if self.parts:
            payload["completed_parts"] = sanitize_untrusted_payload(self.parts)
            payload["current_part"] = self.part
            payload["max_plans"] = self.max_plans
        if failure_context:
            payload["previous_check_failure"] = sanitize_untrusted_payload(failure_context)
        if prior_evidence:
            payload["prior_round_results"] = prior_evidence
        payload["recent_tool_results"] = evidence[::-1]
        if rules:
            payload["folder_rules"] = rules
        if not failure_context and self.part == 1 and len(history) < CANDIDATE_MAX_HISTORY:
            candidates = self._candidates()
            if candidates:
                payload["candidate_locations"] = sanitize_untrusted_payload(candidates)
        if omitted and include_omitted:
            payload["omitted_results"] = sanitize_untrusted_payload(
                omission_notice(omitted, max(OMITTED_FLOOR, max_bytes // OMITTED_SHARE)))
        if self.notes:
            payload["working_notes"] = {"written_by": "planner model", "trust": "untrusted",
                                        "text": sanitize_untrusted_payload(self.notes)}
        if self.run.steered:
            payload["user_updates"] = self.run.steered[::-1][:4]
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))

    def dispatch(self, name, args):
        check_turn(self.cancel)
        if name == "workspace_list":
            entries, clipped = self.folder.children(args.path, self.cancel)
            result = {"path": args.path, "entries": entries[:LIST_LIMIT],
                      "truncated": clipped or len(entries) > LIST_LIMIT}
            if len(entries) > LIST_LIMIT:
                result["entries_left_out"] = len(entries) - LIST_LIMIT
            if clipped:
                result["listing_stopped_at"] = ENTRY_LIMIT
            return result
        if name == "workspace_search":
            return self.folder.search(args.query, args.path, self.cancel, regex=args.regex, glob=args.glob,
                                      limit=args.limit)
        if name == "workspace_find":
            return self.folder.find(args.pattern, args.path, self.cancel, limit=args.limit)
        if name == "workspace_read":
            return self.folder.excerpt(args.path, args.start, args.count, max_chars=self._excerpt_max_chars())
        if name == "workspace_status":
            return GitView(self.folder, self.cancel).status()
        if name == "workspace_diff":
            return GitView(self.folder, self.cancel).diff(args.path)
        if name == "workspace_check":
            return self.check(tuple(args.command))
        for command in (*args.manual_checks, *args.run_checks):
            _validate_command(command)
        approved_runs = []
        manual = [tuple(command) for command in args.manual_checks]
        for command in args.run_checks:
            cmd_tuple = tuple(command)
            if _resolve_run_check(cmd_tuple) is not None:
                approved_runs.append(cmd_tuple)
            else:
                manual.append(cmd_tuple)
        edits = self.folder.edits(args.edits)
        reserved = [item.path for item in edits]
        creates = self.folder.creates(args.creates, reserved=reserved)
        reserved.extend(item.path for item in creates)
        deletes = self.folder.deletes(args.deletes, reserved=reserved)
        # Chosen from the files as they are now, so an edit cannot remove the checks that judge it.
        required = self.required.merge(stop_hooks.code_checks(
            self.config, self.folder.root, [item.path for item in (*edits, *creates, *deletes)],
            [item.path for item in creates]))
        return Preview(
            args.summary,
            edits,
            args.python_source_check or required.source_check,
            tuple(manual),
            creates=creates,
            deletes=deletes,
            run_checks=tuple(command for command in approved_runs if command not in required.commands),
            required=required,
            continues=bool(args.continues),
        )

    def _check_argv(self, command):
        """The program for a check the planner may run before approval. Refuses anything else before it starts."""
        _validate_command(command)
        required = self.required.merge(stop_hooks.folder_checks(self.config, self.folder.root))
        argv = (_required_argv(self.config, self.folder.root, command) if command in required.commands
                else _resolve_run_check(command))
        if argv is None:
            if command in required.commands:
                raise ToolError("check_unavailable", f"{command[0]} is not installed, so this check cannot run.")
            raise ToolError("invalid_check", "Only the test, lint and build commands that can run after approval, "
                            "or this project's required checks, can run here. Inline code and programs given by "
                            "path cannot.")
        return argv

    def check(self, command):
        """Run one allowed check on the files as they are, within the inspection's time budget."""
        if self.state.plan_mode(self.task):
            raise ToolError("plan_mode", "Plan mode is on, so Jarvis can only read. workspace_check runs project "
                            "code, so it is off until plan mode is turned off.")
        argv = self._check_argv(command)
        deadline = self._deadline
        seconds = CHECK_SECONDS
        if deadline is not None:
            seconds = min(seconds, deadline.end - time.monotonic())
            if seconds <= 0:
                raise ToolError("timeout", "Workspace inspection exceeded its time budget.")
        label = subprocess.list2cmdline(command)
        try:
            result = capture_process(argv, self.cancel, cwd=self.folder.root, timeout=seconds,
                                     limit=CHECK_CAPTURE, allowed_exit=None, clip=True)
        except ToolError as exc:
            process = getattr(exc, "process_result", None)
            if exc.code != "timeout" or process is None:
                raise
            if deadline is not None and deadline.expired():
                raise ToolError("timeout", "Workspace inspection exceeded its time budget.") from None
            return {"command": label, "exit_code": None, "timed_out": True,
                    "detail": f"Stopped after {CHECK_SECONDS} seconds.",
                    "output": check_tail(readable_output(process.output))}
        return {"command": label, "exit_code": result.exit_code,
                "output": check_tail(readable_output(result.output))}

