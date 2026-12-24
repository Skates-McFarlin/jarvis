"""Short, readable names for tool steps and approval rules, shown in the chat timeline and approval cards.

Strict import boundary: this module must never import PySide6 or any GUI toolkit.
"""

from __future__ import annotations

from typing import Any

from .secret_redaction import scrub_sensitive_text

LABEL_CHARS = 160
EXACT = "="  # Marks a rule that covers one exact command.

# While it runs, once it is done, and when it did not work. {} is the argument named in the last column.
_LABELS: dict[str, tuple[str, str, str, str]] = {
    "list_dir": ("Listing {}", "Listed {}", "List {}", "path"),
    "find_files": ("Finding {}", "Found files matching {}", "Find {}", "pattern"),
    "grep_search": ("Searching for {}", "Searched for {}", "Search for {}", "query"),
    "list_symbols": ("Outlining {}", "Outlined {}", "Outline {}", "path"),
    "read_file": ("Reading {}", "Read {}", "Read {}", "path"),
    "git_status": ("Checking git status", "Checked git status", "Check git status", ""),
    "git_diff": ("Reading the git diff of {}", "Read the git diff of {}", "Read the git diff of {}", "path"),
    "git_log": ("Reading the git log", "Read the git log", "Read the git log", ""),
    "edit_file": ("Editing {}", "Edited {}", "Edit {}", "path"),
    "write_file": ("Writing {}", "Wrote {}", "Write {}", "path"),
    "append_file": ("Adding to {}", "Added to {}", "Add to {}", "path"),
    "delete_file": ("Deleting {}", "Deleted {}", "Delete {}", "path"),
    "run_command": ("Running {}", "Ran {}", "Run {}", "command"),
    "start_background_process": ("Starting {}", "Started {}", "Start {}", "command"),
    "check_background_process": ("Checking a background process", "Checked a background process",
                                 "Check a background process", ""),
    "stop_background_process": ("Stopping a background process", "Stopped a background process",
                                "Stop a background process", ""),
    "web_search": ("Searching the web", "Searched the web", "Search the web", ""),
    "read_webpage": ("Reading {}", "Read {}", "Read {}", "url"),
    "read_output": ("Reading earlier command output", "Read earlier command output", "Read earlier command output", ""),
    "update_tasks": ("Updating the task list", "Updated the task list", "Update the task list", ""),
    "knowledge_search": ("Searching knowledge for {}", "Searched knowledge for {}", "Search knowledge for {}", "query"),
    "inspect_screen": ("Looking at the screen", "Looked at the screen", "Look at the screen", ""),
    "list_browser_tabs": ("Listing Chrome tabs", "Listed Chrome tabs", "List Chrome tabs", ""),
    "inspect_browser_tab": ("Inspecting a Chrome tab", "Inspected a Chrome tab", "Inspect a Chrome tab", ""),
    "reload_browser_tab": ("Reloading a Chrome tab", "Reloaded a Chrome tab", "Reload a Chrome tab", ""),
    "browser_navigate": ("Opening {}", "Opened {}", "Open {}", "url"),
    "browser_click": ("Clicking {}", "Clicked {}", "Click {}", "selector"),
    "browser_type": ("Typing into {}", "Typed into {}", "Type into {}", "selector"),
}
_NOTES = {"confirmation_denied": "declined", "canceled": "stopped", "confirmation_required": "needs approval"}
_RULES = {
    "edit_file": "file edits",
    "write_file": "new and overwritten files",
    "delete_file": "file deletions",
    "browser_navigate": "opening pages in Chrome",
    "browser_click": "clicks in Chrome",
    "browser_type": "typing in Chrome",
    "inspect_browser_tab": "reading Chrome tabs",
    "web_search": "web searches",
    "read_webpage": "reading web pages",
}
# Codes a finished chat tool reports. Any other outcome is an error code.
_DONE_CODES = frozenset({"read", "created", "written", "saved", "ok", "completed", "called", "replayed",
                         "already_present", "passed"})


def _short(text: Any) -> str:
    line = " ".join(scrub_sensitive_text(str(text or "")).split())
    return line if len(line) <= LABEL_CHARS else line[: LABEL_CHARS - 1] + "…"


def plain_tool_name(tool: str) -> str:
    """The name of a tool as words. A projected MCP tool names its server first."""
    if tool.startswith("mcp__"):
        server, _, name = tool.removeprefix("mcp__").partition("__")
        return f"{server}: {name.replace('_', ' ')}"
    words = tool.replace("_", " ").strip()
    return words[:1].upper() + words[1:]


def step_label(tool: str, arguments: dict[str, Any] | None, state: str = "running") -> str:
    """What a coding agent step does, in the tense that fits its state: running, done or failed."""
    known = _LABELS.get(tool)
    if known is None:
        return _short(plain_tool_name(tool))
    template = known[{"running": 0, "done": 1}.get(state, 2)]
    value = _short((arguments or {}).get(known[3])) if known[3] else ""
    return template.replace("{}", value or "…")


def step_outcome(tool: str, status: str, payload: dict[str, Any] | None) -> tuple[str, str]:
    """Whether a coding agent step worked, and a short note such as "exit 1" or "+3 −1"."""
    payload = payload or {}
    if status != "ok":
        return "failed", _NOTES.get(status, status.replace("_", " "))
    if tool == "run_command":
        if payload.get("timed_out"):
            return "failed", "timed out"
        code = payload.get("exit_code")
        return ("done", "") if code == 0 else ("failed", f"exit {code}")
    if tool == "update_tasks":
        now = _short(payload.get("now"))
        return "done", f"{payload.get('done')} of {payload.get('total')} done" + (f" · now: {now}" if now else "")
    diff = payload.get("diff")
    # The agent's copy of a long diff is shortened, so its lines are not counted.
    if isinstance(diff, str) and diff and len(diff) < 6000:
        lines = [line for line in diff.splitlines() if not line.startswith(("+++", "---"))]
        return "done", f"+{sum(line[:1] == '+' for line in lines)} −{sum(line[:1] == '-' for line in lines)}"
    return "done", ""


def checks_verdict(event: dict[str, Any]) -> str:
    """How the project's checks ended: passed, failed or could not run."""
    if event.get("verified"):
        return "passed"
    return "failed" if any(check.get("status") == "failed" for check in event.get("checks") or ()) else "could not run"


def chat_tool_state(code: str) -> str:
    """The state of a chat tool from the outcome code it reported."""
    return "done" if code in _DONE_CODES else "failed"


def rule_label(rule: str) -> str:
    """What an always-allow rule covers, in words."""
    kind, _, scope = rule.partition(":")
    if scope.startswith(EXACT):
        return f"the exact command {_short(scope.removeprefix(EXACT))}"
    if kind == "run_command":
        return f"{scope} commands"
    if kind == "mcp_call":
        return f"the MCP tool {scope}"
    if kind == "mcp_open":
        server, _, site = scope.partition(":")
        return f"opening pages on {site} with {server}"
    label = _RULES.get(kind, plain_tool_name(kind).lower())
    return f"{label} on {scope}" if scope else label
