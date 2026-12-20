"""Plan mode: read, propose a plan, and change nothing until the user approves it.

The plan holds the exact arguments of every tool call, so what the user approves is what runs: the model is not asked
again about a step. ToolFlow enforces the read-only part, whatever the model says. A plan that writes outreach is
complete only when stop_hooks finds a validated draft for every row of its list.

Strict import boundary: this module must never import PySide6 or any GUI toolkit.
"""

import json
import re
from dataclasses import replace
from typing import Annotated

from pydantic import Field, StringConstraints, ValidationError

from . import artifacts, stop_hooks
from .batch_flow import check_script
from .cancellation import check_turn
from .config import JarvisError
from .context_budget import estimate_messages_tokens, output_room
from .core import message
from .lists import emails_file
from .prompt_boundary import assert_messages_isolated, ensure_untrusted_policy, sanitize_untrusted_payload
from .request_dump import request_scope
from .run_store import LocalSteps, ScopedSteps
from .runtime import batch_limit, fit_config, merge_consecutive_user, needs_shorter_prompt, pause_turn_limit
from .session_state import session_state
from .taint import Approval, ConfirmRequest, preview
from .tool_flow import Receipt, provided_intent
from .tool_repair import heal_arguments, load
from .tool_schema import READ_ONLY_TOOLS, TOOLS, Strict, ToolError, envelope_catalog
from .web_search import resolve_provider

MAX_STEPS = 8
MAX_READS = 8
PLAN_ACTION = re.compile(r'^\s*(?:(?is:<think>.*?</think>\s*))?\{\s*"action"\s*:\s*"plan"')
RESULT_CHARS = 4000
# The plan shows everything these save, so approving it approves them.
SHOWN_IN_FULL = {"draft_create", "email_draft_create"}
# Arguments that name a CSV an earlier step may have saved under another name.
FILE_ARGUMENTS = ("file", "other")
# These save under a new name when the one they would use is taken.
NAMES_A_FILE = ("list_gather", "list_compare")


class PlanStep(Strict):
    purpose: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=240)]
    tool: str
    arguments: dict


class Plan(Strict):
    summary: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=400)]
    steps: list[PlanStep] = Field(min_length=1, max_length=MAX_STEPS)


INSTRUCTIONS = """You are Jarvis's planner. Plan mode is on: you can only read until the user approves a plan.
Return one JSON object {"action":"...","arguments":{...}} per response.
Read first when the request depends on a file, an email or the web. Then finish with one of these:
- plan {"summary":"what this does","steps":[{"purpose":"why","tool":"name","arguments":{...}}]} when the request needs
  a change, such as saving a file or a draft. Use only the step tools listed below, with complete arguments. Jarvis runs
  them in order, exactly as written.
- answer {} when the user only asks a question. Jarvis then answers it separately.
A step can use a CSV that an earlier step saves: set save_as in the earlier step and use that name. Emails written for
name.csv are saved as name-emails.csv. Leave out limit to cover a whole list. Use only file names that the user gave,
the session state lists or a step saves. Never say that a step has run.
If user_instructions is present, follow them for how to do the work. The request decides what to do.
If user_updates is present, the user sent those directions while you worked. Follow them over the request, newest first."""


def research_schema(reads, steps):
    """Discriminated JSON schema for one planner action: read tool, plan, or answer."""
    branches = [
        {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": [name]},
                "arguments": TOOLS[name].schema.model_json_schema(),
            },
            "required": ["action", "arguments"],
            "additionalProperties": False,
        }
        for name in reads
    ]
    if steps:
        step_branches = [
            {
                "type": "object",
                "properties": {
                    "purpose": {"type": "string", "minLength": 1, "maxLength": 240},
                    "tool": {"type": "string", "enum": [name]},
                    "arguments": TOOLS[name].schema.model_json_schema(),
                },
                "required": ["purpose", "tool", "arguments"],
                "additionalProperties": False,
            }
            for name in steps
        ]
        step_schema = step_branches[0] if len(step_branches) == 1 else {"anyOf": step_branches}
        branches.append({
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["plan"]},
                "arguments": {
                    "type": "object",
                    "properties": {
                        "summary": {"type": "string", "minLength": 1, "maxLength": 400},
                        "steps": {
                            "type": "array",
                            "minItems": 1,
                            "maxItems": MAX_STEPS,
                            "items": step_schema,
                        },
                    },
                    "required": ["summary", "steps"],
                    "additionalProperties": False,
                },
            },
            "required": ["action", "arguments"],
            "additionalProperties": False,
        })
    branches.append({
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["answer"]},
            "arguments": {"type": "object", "properties": {}, "additionalProperties": False},
        },
        "required": ["action", "arguments"],
        "additionalProperties": False,
    })
    return {"anyOf": branches}


class PlanRun:
    """Plans one request and, once approved, carries it out. Every finished part is kept in run."""

    def __init__(self, flow, task_id, text, *, run=None, cancel=None, online=None, on_status=None, parent=None,
                 mode=None):
        self.flow, self.task_id, self.text = flow, task_id, text
        self.run = run if run is not None else LocalSteps()
        self.cancel, self.online, self.parent, self.mode = cancel, online, parent or {}, mode
        self.status = on_status or (lambda _: None)
        self.attempt = flow.guided(flow.attempt(task_id, "plan", **self.parent), ("draft_read",))
        self.attempt.taint.mark(*self.run.get("plan_taint", []))
        role = self.attempt.task["role"]
        self.reads = [name for name in TOOLS if name in flow.permitted(role) & READ_ONLY_TOOLS
                      and not TOOLS[name].explicit]
        if online is not False and (flow.web is not None
                                    or resolve_provider(flow.config.search.get("provider", "auto")) != "off"):
            self.reads.append("web_search")
        self.steps = [name for name in TOOLS if name in flow.permitted(role) - READ_ONLY_TOOLS
                      and not TOOLS[name].explicit]

    def _mode_name(self):
        setting = getattr(self.flow, "plan_proposal_mode", "auto")
        if setting == "auto" and self.mode is None and getattr(self.flow, "proposal_mode", "auto") == "thinking":
            setting = "thinking"
        return self.flow.resolve_proposal_mode(self.mode or "fast", setting=setting)

    def start(self):
        """Return the receipt of the finished plan, or None when the request only needs an answer."""
        while "approved" not in self.run:
            plan = self.run.get("plan") or self.research()
            if plan == "answer":
                return None
            self.approve(plan)
        self.status("Carrying out the plan")
        return self.carry_out(self.run.get("approved"))

    # -- Planning ----------------------------------------------------------

    def research(self):
        """Read what the request needs, then return the plan as JSON values, or "answer"."""
        self.status("Planning")
        history = self.run.get("research", [])
        budget = len(history) + MAX_READS
        system = ensure_untrusted_policy(
            INSTRUCTIONS + "\n\nRead tools:\n" + envelope_catalog(self.reads) + "\n\nStep tools, only for use in a plan:\n"
            + envelope_catalog(self.steps))
        while len(history) < budget:
            check_turn(self.cancel)
            self.run.take_steering()
            config = self.flow.config = fit_config(self.flow.config, self.flow.runtime)
            messages = [message("system", system),
                        message("user", self.context(history, budget - len(history), len(system.encode("utf-8"))))]
            self.run.put("plan_taint", sorted(self.attempt.taint.sources))
            assert_messages_isolated(messages)
            private_read = bool(
                self.attempt.taint.sources - {"web"}
                or any(item["action"] in READ_ONLY_TOOLS - {"web_search"} for item in history)
            )
            allowed_reads = [name for name in self.reads if not (private_read and name == "web_search")]
            schema = research_schema(allowed_reads, self.steps)
            room = output_room(config.context, estimate_messages_tokens(merge_consecutive_user(messages)))
            mode_name = self._mode_name()
            if mode_name == "thinking":
                mode = replace(config.modes["thinking"], max_tokens=max(1, min(config.modes["thinking"].max_tokens, room)))
            else:
                mode = replace(config.modes["fast"], temperature=0, max_tokens=min(3072, config.context // 3))
            try:
                with request_scope("plan"):
                    reply = self.flow.runtime.generate(messages, mode_name, mode, envelope=schema,
                                                       **({"cancel": self.cancel} if self.cancel is not None else {}))
                    # A plan needs more than a read. Write it again with the room the prompt leaves.
                    if reply.cut_off and room > mode.max_tokens and PLAN_ACTION.match(reply.text):
                        mode = replace(mode, max_tokens=room)
                        reply = self.flow.runtime.generate(
                            messages, mode_name, mode, envelope=schema,
                            **({"cancel": self.cancel} if self.cancel is not None else {}))
            except JarvisError as exc:
                if needs_shorter_prompt(exc):
                    continue
                raise
            if reply.canceled:
                raise ToolError("canceled", "Planning canceled. Nothing was changed.")
            name, arguments = "invalid", {}
            try:
                if not reply.usable:
                    if reply.cut_off and PLAN_ACTION.match(reply.text):
                        raise ToolError("unfinished_proposal", f"The plan was cut off at the {mode.max_tokens:,}-token "
                                        "reply limit. Plan fewer steps, with shorter arguments, and leave the rest "
                                        "for a later plan.")
                    raise ToolError("unfinished_proposal", "Return one complete, shorter JSON action.")
                action = load(reply.text)
                if not isinstance(action, dict) or set(action) != {"action", "arguments"}:
                    raise ToolError("invalid_action", "Use an action and its arguments.")
                if action["action"] not in (*self.reads, "plan", "answer"):
                    raise ToolError("invalid_action", "Plan mode allows only the listed read tools, plan and answer.")
                name, arguments = action["action"], action["arguments"]
                if name == "answer":
                    return self.run.put("plan", "answer")
                if name == "plan":
                    return self.run.put("plan", self.check(arguments))
                result = self.read(name, arguments, history)
            except (ToolError, OSError, ValueError) as exc:
                if getattr(exc, "code", None) == "canceled":
                    raise
                result = {"error": str(exc)[:400]}
                arguments = {} if name == "plan" else arguments
            history.append({"action": name, "arguments": arguments, "result": result})
            self.run.put("research", history)
        raise ToolError("no_plan", "Jarvis could not make a plan for this. Say which steps you want. Nothing was changed.")

    def context(self, history, left, system_bytes):
        """The request and the newest results that fit."""
        _, facts = session_state(self.flow.state, self.task_id, self.flow.draft_root)
        payload = {"request": self.text, "responses_left": left, "session_state": facts,
                   "untrusted_boundary": {"source": "tool_output", "trust": "untrusted"}, "results": []}
        if self.attempt.guidance:
            payload["user_instructions"] = sanitize_untrusted_payload(self.attempt.guidance)
        if self.run.steered:
            payload["user_updates"] = self.run.steered[::-1][:4]
        _, _, turns, _ = self.flow.state.snapshot(self.task_id, 1, **self.parent)
        for row in turns:
            payload["previous_turn"] = sanitize_untrusted_payload({
                "user": row["user_text"][:600], "jarvis": row["final_text"][:1500]})
            self.attempt.taint.mark(*self.flow.state.turn_taint(row["id"]))
        room = (self.flow.config.max_prompt_bytes - system_bytes
                - len(json.dumps(payload, ensure_ascii=False).encode("utf-8")) - 200)
        if room < 0:
            raise ToolError("size_limit", "The request is too long to plan. Shorten it. Nothing was changed.")
        for entry in reversed(history):
            entry = sanitize_untrusted_payload(entry)
            room -= len(json.dumps(entry, ensure_ascii=False).encode("utf-8")) + 2
            if room < 0:
                break
            payload["results"].insert(0, entry)
        return json.dumps(payload, ensure_ascii=False)

    def read(self, name, arguments, history):
        raw = json.dumps(arguments)
        if name == "web_search":
            # Search terms leave the computer, so none may be written once private content has been read.
            if self.attempt.taint.sources - {"web"} or any(
                    item["action"] in READ_ONLY_TOOLS - {"web_search"} for item in history):
                raise ToolError("permission_denied", "Web search is off after reading files or email in a plan.")
            found = self.flow.lookup_web(raw, task_id=self.task_id, reason="plan", cancel=self.cancel)
            self.attempt.taint.mark("web")
            return [{"title": source.title, "url": source.url, "text": preview(source.passage, RESULT_CHARS // 4)}
                    for source in found.sources[:4]] or "No results."
        args, _ = heal_arguments(name, raw)
        receipt = self.flow.execute(self.attempt, (name,), name, args.model_dump_json(), cancel=self.cancel)
        self.flow.log(self.attempt, "outcome", (name,), receipt.status, receipt.target)
        return preview(receipt.source or "", RESULT_CHARS)

    def check(self, arguments):
        """Check a proposed plan and return it with each step's arguments as its tool will get them."""
        try:
            plan = Plan.model_validate(arguments)
        except ValidationError as exc:
            where = ".".join(map(str, exc.errors()[0]["loc"])) or "plan"
            raise ToolError("invalid_plan", f"Check {where}. A plan needs a summary and 1 to {MAX_STEPS} steps, each "
                            "with purpose, tool and arguments.") from None
        steps = []
        for number, step in enumerate(plan.steps, 1):
            if step.tool not in self.steps:
                raise ToolError("invalid_plan", f"Step {number}: {step.tool[:40]} is not a step tool.")
            try:
                args, _ = heal_arguments(step.tool, json.dumps(step.arguments))
                if step.tool == "batch_run":
                    check_script(args.script)
            except ToolError as exc:
                raise ToolError("invalid_plan", f"Step {number}: {exc}") from None
            if step.tool in NAMES_A_FILE and args.save_as is None and number < len(plan.steps):
                raise ToolError("invalid_plan", f"Step {number}: set save_as, so later steps can name its file.")
            steps.append({"purpose": step.purpose, "tool": step.tool, "arguments": args.model_dump(exclude_unset=True)})
        return {"summary": plan.summary, "steps": steps}

    # -- Approval ----------------------------------------------------------

    def approve(self, plan):
        """Ask about the plan. Keeps the approved steps, or clears the plan when the user sent new directions."""
        artifact, steering = artifacts.plan(plan["summary"], plan["steps"]), self.run.steering
        details = plan["summary"] + "\n\n" + "\n\n".join(
            f"{number}. {item['purpose']}\n{item['tool']} {item['arguments']}"
            for number, item in enumerate(artifact["items"], 1))
        if self.attempt.confirm is None:
            raise ToolError("confirmation_required", "The plan needs your approval. Ask in the Jarvis window or an "
                            "interactive terminal. Nothing was changed.")
        request = ConfirmRequest("plan", f"Plan: {plan['summary']}", details, tuple(sorted(self.attempt.taint.sources)),
                                 self.cancel, json.dumps(plan, ensure_ascii=False), artifact, steering.pending)
        with pause_turn_limit():
            answer = self.attempt.confirm(request)
        check_turn(self.cancel)
        if answer is True or isinstance(answer, Approval):
            kept = artifacts.revise(artifact, answer.changes if isinstance(answer, Approval) else None)
            self.run.put("approved", [
                {**plan["steps"][index], **({"arguments": json.loads(fields["arguments"])} if fields else {})}
                for index, fields in kept.items()])
        elif steering.pending():
            self.run.put("research", [*self.run.get("research", []), {"action": "plan", "arguments": plan, "result":
                         "The user saw this plan and sent new directions instead of approving it."}])
            self.run.put("plan", None)
        else:
            raise ToolError("confirmation_denied", "You did not approve the plan. Nothing was changed, and plan mode "
                            "is still on.")

    # -- Carrying it out ---------------------------------------------------

    @batch_limit()  # One limit for every email the plan writes, over all its steps and rounds.
    def carry_out(self, steps):
        plan_id = self.run.memo("plan_id", lambda: self.attempt.id)
        done, lists = [], []
        for number, step in enumerate(steps, 1):
            check_turn(self.cancel)
            self.status(f"Step {number} of {len(steps)}")
            try:
                done.extend(self.step(number, step, plan_id))
            except ToolError as exc:
                if exc.code in {"canceled", "approval_pending"}:
                    raise
                raise ToolError(exc.code, f"Step {number} of {len(steps)} stopped: {exc}"
                                + (" Finished before that: " + " ".join(done) if done else "")) from None
            if step["tool"] in stop_hooks.OUTREACH_TOOLS:
                lists.append(self.renamed(step["arguments"])["file"])
        # A later step may have changed a list that an earlier one finished, so look once more at the end.
        failing = list(dict.fromkeys(verdict.detail for verdict in map(self.verdict, lists) if not verdict.passed))
        if failing:
            finished = [line for line in done if not any(detail in line for detail in failing)]
            raise ToolError("stop_hook_failed", "The plan is not complete. " + " ".join(failing) + " Fix this and "
                            "resume the run to check again."
                            + (" Finished: " + " ".join(finished) if finished else ""))
        text = "\n\n".join([f"The plan is complete ({len(steps)} {'step' if len(steps) == 1 else 'steps'}).", *done])
        self.save(steps, text)
        return Receipt("completed", "plan", message=text)

    def step(self, number, step, plan_id):
        """Run one step and return what it did. An outreach step repeats until every row is matched."""
        key, tool = f"step{number}", step["tool"]
        messages = self.run.get(f"{key}:messages", [])
        outreach = tool in stop_hooks.OUTREACH_TOOLS
        verdict = self.verdict(self.renamed(step["arguments"])["file"]) if outreach and messages else None
        # A step with its own limit does only what the user approved.
        repeats, before = outreach and "limit" not in step["arguments"], None
        while not messages or repeats and not verdict.passed and (before is None or verdict.open < before):
            before = verdict.open if verdict is not None else None
            # A round that stopped part-way keeps its number, so it continues where it was.
            receipt = self.call(tool, self.renamed(step["arguments"]), f"{key}.{len(messages)}",
                                f"{plan_id}:{number}")
            wanted = step["arguments"].get("save_as")
            if wanted and receipt.target and receipt.target != wanted:
                self.run.put("renamed", {**self.run.get("renamed", {}), wanted.casefold(): receipt.target,
                                         emails_file(wanted).casefold(): emails_file(receipt.target)})
            text = receipt.display_text() if receipt.source is None or not receipt.summary else (
                f"{tool.replace('_', ' ').capitalize()}: {receipt.summary}.")
            messages = self.run.put(f"{key}:messages", [*messages, text])
            if outreach:
                verdict = self.verdict(self.renamed(step["arguments"])["file"])
        if outreach:
            # One line for all rounds.
            done = "Wrote emails" if tool == "list_write_emails" else "Saved Fastmail drafts"
            return [f"{done} for {self.renamed(step['arguments'])['file']}. {verdict.detail} Nothing was sent."]
        return messages

    def call(self, tool, arguments, scope, intent):
        attempt = replace(self.flow.attempt(self.task_id, "plan", **self.parent), run=ScopedSteps(self.run, scope),
                          guidance=self.attempt.guidance, approved_plan=True)
        # The approved step is the only thing this call may do. Plan mode stays on for everything else in the chat.
        self.flow.only = frozenset({tool})
        attempt.taint.mark(*self.run.get("plan_taint", []))
        attempt.taint.approved = tool in SHOWN_IN_FULL
        self.flow.log(attempt, "route", (tool,), "planned")
        try:
            receipt = self.flow.execute(
                attempt, (tool,), tool, json.dumps(arguments),
                intent_id=provided_intent(intent) if TOOLS[tool].writes else None, cancel=self.cancel)
        except ToolError as exc:
            self.flow.log(attempt, "outcome", (tool,), exc.code)
            raise
        self.flow.log(attempt, "outcome", (tool,), receipt.status, receipt.target)
        self.run.put("step_taint", sorted(attempt.taint.sources - {"script"} | set(self.run.get("step_taint", []))))
        return receipt

    def renamed(self, arguments):
        """Use the real name of a file that an earlier step had to save under another one."""
        names = self.run.get("renamed", {})
        return {key: names.get(value.casefold(), value) if key in FILE_ARGUMENTS else value
                for key, value in arguments.items()}

    def verdict(self, name):
        return stop_hooks.check_outreach(self.flow.draft_root, self.flow.state, self.task_id, name)

    def save(self, steps, text):
        task, _, _, generation = self.flow.state.snapshot(self.task_id, 0)
        try:
            self.flow.state.save_turn(
                task, generation, "\n\n".join([self.text, *self.run.steered]), text, shown=text,
                note="[Jarvis ran an approved plan: " + ", ".join(step["tool"] for step in steps) + ".]",
                taint=self.attempt.taint.sources | set(self.run.get("step_taint", [])), **self.parent)
        except JarvisError:
            # The steps already ran. Report them rather than fail the turn.
            self.flow.log(self.attempt, "history", (), "task_changed")
