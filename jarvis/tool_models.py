"""Data models, history-note formatting, and native tool-call parsing for ToolFlow."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from dataclasses import dataclass, field

from .run_store import LocalSteps
from .session_state import ADDRESS
from .taint import Approval, ConfirmRequest, Taint
from .tool_schema import ToolError


# Room for a script in a tool proposal, and how often the model may correct one that failed.
SCRIPT_TOKENS = 2048
SCRIPT_RETRIES = 2
EXCLUSION_FILE = "marketing-exclusions.csv"
DRAFT_READ_EXTENSIONS = (".md", ".txt", ".csv")
CSV_PREVIEW_ROWS = 20
NOTE_LIMIT = 300
READ_LABELS = {"clipboard_read": "the clipboard", "email_search": "Fastmail search results",
               "email_read": "a Fastmail email"}


@dataclass(frozen=True)
class Receipt:
    status: str
    tool: str
    target: str | None = None
    source: str | None = None
    # Code-built facts for conversation history. Never shown to the model as evidence.
    summary: str | None = field(default=None, compare=False)
    # Code-built result shown to the user in place of the generic status line.
    message: str | None = field(default=None, compare=False)
    # Text a batch script printed. The user sees it, but it may quote files or email, so history leaves it out.
    output: str | None = field(default=None, compare=False)

    def as_dict(self):
        return {key: value for key, value in vars(self).items() if value is not None and key != "summary"}

    def display_text(self):
        if self.output:
            return f"{self.message}\n\n{self.output}"
        if self.message:
            return self.message
        return f"{self.tool.replace('_', ' ').capitalize()} {self.status}. {self.target or ''}".strip()


def fit_bytes(text, limit):
    data = text.encode("utf-8")
    return text if len(data) <= limit else data[:limit - 3].decode("utf-8", "ignore").rstrip() + "..."


def history_note(receipt):
    """Describe a completed tool turn for later prompts from receipt fields only, never source content."""
    if receipt.summary is not None:
        detail = receipt.summary
    elif receipt.source is not None:
        label = READ_LABELS.get(receipt.tool, receipt.target or receipt.tool)
        detail = f"read {label}. Its content is not kept in history"
    else:
        detail = f"{receipt.status} {receipt.target or ''}".strip()
    detail = ADDRESS.sub("[address]", " ".join(detail.split()))
    head = f"[Jarvis ran {receipt.tool}: "
    detail = fit_bytes(detail, NOTE_LIMIT - len(head.encode("utf-8")) - 2)
    return head + (detail if detail.endswith("...") else detail.removesuffix(".") + ".") + "]"


@dataclass(frozen=True)
class Attempt:
    task: dict
    generation: int
    channel: str
    id: str
    # Asks the user to approve one ConfirmRequest. Only True or an Approval is a yes.
    confirm: Callable[[ConfirmRequest], bool | Approval] | None = None
    taint: Taint = field(default_factory=Taint)
    # Finished steps. They outlive the process when the turn runs as a durable run.
    run: LocalSteps = field(default_factory=LocalSteps)
    # The user's skills and folder rules for this request. See guidance.py.
    guidance: str = ""
    # Set only for a step of a plan that the user approved. It may write while the chat is in plan mode.
    approved_plan: bool = False


MAX_CLARIFICATION = 600
NATIVE_FALLBACK_ERRORS = frozenset({"incomplete_proposal", "invalid_proposal", "invalid_json", "invalid_arguments"})


def plan_mode_error():
    return ToolError("plan_mode", "Plan mode is on, so Jarvis can only read in this chat. Approve a plan, or turn "
                     "plan mode off. Nothing was changed.")


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def provided_intent(intent_id):
    """The tool_writes key for a write whose caller supplied an intent ID."""
    return digest("provided:" + intent_id)


def completed_native_batch(reply, *, max_calls: int = 4) -> list[tuple[str, str, str]]:
    """Parse one or more streamed native function calls grouped by contiguous integer index."""
    if reply.finish_reason != "tool_calls":
        raise ToolError("incomplete_proposal", "The model did not finish a native tool proposal.")
    if not reply.tool_calls:
        raise ToolError("incomplete_proposal", "The native tool proposal is missing its ID or name.")
    grouped: dict[int, list] = {}
    for fragment in reply.tool_calls:
        if (not isinstance(fragment, dict) or type(fragment.get("index")) is not int
                or fragment["index"] < 0 or fragment["index"] >= max_calls
                or fragment.get("type", "function") != "function"):
            raise ToolError("invalid_proposal", "Malformed or oversized streamed function call batch.")
        idx = fragment["index"]
        function = fragment.get("function", {})
        if not isinstance(function, dict):
            raise ToolError("invalid_proposal", "Malformed native function call.")
        slot = grouped.setdefault(idx, [None, "", []])
        new_id = fragment.get("id")
        if new_id is not None:
            if (not isinstance(new_id, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,160}", new_id)
                    or (slot[0] is not None and slot[0] != new_id)):
                raise ToolError("invalid_proposal", "Malformed or conflicting native call ID.")
            slot[0] = new_id
        next_name, arguments = function.get("name", ""), function.get("arguments", "")
        if not isinstance(next_name, str) or not isinstance(arguments, str):
            raise ToolError("invalid_proposal", "Malformed native tool arguments.")
        slot[1] += next_name
        slot[2].append(arguments)
    expected_indices = list(range(len(grouped)))
    if sorted(grouped) != expected_indices:
        raise ToolError("invalid_proposal", "Streamed function call indices must be contiguous starting at 0.")
    calls: list[tuple[str, str, str]] = []
    for idx in expected_indices:
        call_id, name, parts = grouped[idx]
        if not call_id or not name:
            raise ToolError("incomplete_proposal", "The native tool proposal is missing its ID or name.")
        calls.append((call_id, name, "".join(parts)))
    return calls


def completed_native(reply):
    if reply.finish_reason != "tool_calls":
        raise ToolError("incomplete_proposal", "The model did not finish a native tool proposal.")
    call_id, name, parts = None, "", []
    for fragment in reply.tool_calls:
        if (not isinstance(fragment, dict) or type(fragment.get("index")) is not int
                or fragment["index"] != 0 or fragment.get("type", "function") != "function"):
            raise ToolError("invalid_proposal", "Expected exactly one streamed function call.")
        function = fragment.get("function", {})
        if not isinstance(function, dict):
            raise ToolError("invalid_proposal", "Malformed native function call.")
        new_id = fragment.get("id")
        if new_id is not None:
            if (not isinstance(new_id, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,160}", new_id)
                    or (call_id is not None and call_id != new_id)):
                raise ToolError("invalid_proposal", "Malformed or conflicting native call ID.")
            call_id = new_id
        next_name, arguments = function.get("name", ""), function.get("arguments", "")
        if not isinstance(next_name, str) or not isinstance(arguments, str):
            raise ToolError("invalid_proposal", "Malformed native tool arguments.")
        name += next_name
        parts.append(arguments)
    if not call_id or not name:
        raise ToolError("incomplete_proposal", "The native tool proposal is missing its ID or name.")
    return call_id, name, "".join(parts)


