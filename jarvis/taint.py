"""Taint tracking for content from outside the chat.

Reading web pages, email, files, the clipboard, an MCP source or knowledge documents marks the turn, and every later
turn that continues it. A marked turn cannot write, save drafts or change the clipboard until the user approves that
action. ToolFlow.confirm_write enforces this in code, whatever the model says, and refuses when the caller has no way
to ask the user.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

# Lists in the drafts folder are built from web pages or mail, and a renamed copy looks the same, so all count.
LABELS = {"web": "web pages", "email": "email", "list": "a saved list", "file": "a file",
          "clipboard": "the clipboard", "mcp": "an MCP source", "document": "your knowledge documents",
          "attachment": "text captured from another app", "script": "a script Jarvis wrote"}
# Gate note on approval requests that carry untrusted content, so the card opens with its preview visible.
UNTRUSTED_NOTE = "untrusted_content"


@dataclass(frozen=True)
class ConfirmRequest:
    tool: str
    summary: str
    details: str
    sources: tuple[str, ...]
    cancel: Any = None
    # Everything the approval covers. details may be shortened for display.
    content: str = ""
    # The same content as an object the user can edit. See artifacts.py.
    artifact: dict | None = None
    # When this returns True the request is taken back, because the user sent new directions instead of an answer.
    withdraw: Callable[[], bool] | None = None
    # The rule that "always allow" would add for the rest of the session. Empty when the caller keeps no rules.
    rule: str = ""


@dataclass(frozen=True)
class Approval:
    """A yes that comes with the user's changes to the artifact."""

    changes: dict


@dataclass
class Taint:
    sources: set[str] = field(default_factory=set)
    approved: bool = False

    @property
    def blocked(self):
        return bool(self.sources) and not self.approved

    def mark(self, *sources):
        """Record untrusted content. Earlier approval does not cover content read after it."""
        if sources:
            self.sources.update(sources)
            self.approved = False


def describe(sources):
    return " and ".join(LABELS.get(source, source) for source in sorted(sources))


def preview(text, limit):
    """Shorten text for an approval card and say how much is hidden."""
    return text if len(text) <= limit else f"{text[:limit]}\n[{len(text) - limit} more characters not shown]"
