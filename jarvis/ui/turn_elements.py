"""Citations, tool activity and approval cards attached to a chat message."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from ..runtime_events import PermissionRequestedEvent
from ..taint import UNTRUSTED_NOTE

PermissionStatus = Literal["pending", "approved", "denied", "canceled"]


@dataclass(frozen=True, slots=True)
class CitationItem:
    """Source citation chip wired to DesktopTurn SourceLink / EvidenceReadyEvent."""

    label: str
    target: str
    location: str = ""
    is_local: bool = False
    # The applied diff of a finished code edit, which opens in the Artifacts pane.
    diff: str = ""

    @classmethod
    def from_any(cls, raw: Any) -> CitationItem | None:
        if isinstance(raw, cls):
            return raw
        if isinstance(raw, dict):
            label = str(raw.get("label") or raw.get("title") or raw.get("id") or "").strip()
            target = str(raw.get("target") or raw.get("url") or raw.get("path") or "").strip()
            if not label and not target:
                return None
            return cls(
                label=label or target,
                target=target,
                location=str(raw.get("location") or ""),
                is_local=bool(raw.get("local", False)),
                diff=str(raw.get("diff") or ""),
            )
        # DesktopTurn.SourceLink duck-typing
        label = str(getattr(raw, "label", "") or "").strip()
        target_obj = getattr(raw, "target", None)
        if target_obj is None and not label:
            return None
        is_local = isinstance(target_obj, Path)
        target = str(target_obj) if target_obj is not None else ""
        location = str(getattr(raw, "location", "") or "")
        return cls(label=label or target, target=target, location=location, is_local=is_local)


@dataclass(frozen=True, slots=True)
class ToolActivityItem:
    """One recorded tool execution step from ToolFlow / ToolProgressEvent."""

    tool: str
    stage: str = ""
    status: str = ""
    target: str = ""
    detail: str = ""


@dataclass(slots=True)
class ToolActivitySummary:
    """Collapsible tool-activity and execution-result summary attached to a turn."""

    items: list[ToolActivityItem] = field(default_factory=list)
    expanded: bool = False

    def add_item(self, item: ToolActivityItem) -> None:
        self.items.append(item)


@dataclass(frozen=True, slots=True)
class ProposedFileChange:
    """Structured proposed file edit / unified diff preview for inline or drawer inspection."""

    path: str
    diff_text: str
    summary: str = ""
    added_lines: int = 0
    removed_lines: int = 0

    @classmethod
    def from_diff(cls, path: str, diff_text: str, *, summary: str = "") -> ProposedFileChange:
        added = 0
        removed = 0
        for line in diff_text.splitlines():
            if line.startswith("+") and not line.startswith("+++"):
                added += 1
            elif line.startswith("-") and not line.startswith("---"):
                removed += 1
        return cls(
            path=path,
            diff_text=diff_text,
            summary=summary,
            added_lines=added,
            removed_lines=removed,
        )


def parse_file_changes_from_payload(payload: Any, details: str = "") -> list[ProposedFileChange]:
    """Extract ProposedFileChange records from a Workspace Preview/Outcome or unified diff text."""
    changes: list[ProposedFileChange] = []
    edits = getattr(payload, "edits", None)
    if edits:
        for edit in edits:
            path = str(getattr(edit, "path", "") or "file")
            diff_fn = getattr(edit, "diff", None)
            diff_text = str(diff_fn()) if callable(diff_fn) else str(getattr(edit, "diff", "") or "")
            changes.append(ProposedFileChange.from_diff(path, diff_text))
        return changes

    raw_diff = str(getattr(payload, "diff", "") or "")
    if not raw_diff and details and ("@@" in details or "--- " in details or "+++ " in details):
        raw_diff = details
    if raw_diff:
        current_path = ""
        current_lines: list[str] = []
        for line in raw_diff.splitlines():
            if line.startswith("--- "):
                if current_path and current_lines:
                    changes.append(ProposedFileChange.from_diff(current_path, "\n".join(current_lines)))
                current_lines = [line]
                current_path = line[4:].strip().removeprefix("a/")
            elif line.startswith("+++ "):
                current_lines.append(line)
                candidate = line[4:].strip().removeprefix("b/")
                if candidate and candidate != "/dev/null":
                    current_path = candidate
            else:
                if current_lines or line.startswith(("@@", "+", "-")):
                    current_lines.append(line)
        if current_lines:
            changes.append(
                ProposedFileChange.from_diff(current_path or "proposed.diff", "\n".join(current_lines))
            )
    return changes


@dataclass(slots=True)
class PermissionCard:
    """Inline permission/approval card wired directly to the Phase 2A permission channel."""

    request_id: str
    tool: str
    summary: str
    details: str = ""
    status: PermissionStatus = "pending"
    decision_reason: str = ""
    idempotency_key: str | None = None
    file_changes: list[ProposedFileChange] = field(default_factory=list)
    diff_expanded: bool = False
    risk_level: str | None = None
    confidence: float | None = None
    gate_notes: tuple[str, ...] = ()
    requires_confirmation: bool = True
    # The content is an artifact, so the card only links to the Artifacts pane.
    has_artifact: bool = False

    @classmethod
    def from_event(cls, event: PermissionRequestedEvent) -> PermissionCard:
        gate_notes = tuple(getattr(event, "gate_notes", ()) or ())
        has_artifact = getattr(event, "artifact", None) is not None
        file_changes = [] if has_artifact else parse_file_changes_from_payload(event.payload, event.details)
        return cls(
            request_id=event.request_id,
            tool=event.tool,
            summary=event.summary or f"Approve {event.tool}",
            details=event.details,
            status="pending",
            idempotency_key=event.idempotency_key,
            file_changes=file_changes,
            risk_level=getattr(event, "risk_level", None),
            confidence=getattr(event, "risk_confidence", None),
            gate_notes=gate_notes,
            diff_expanded=UNTRUSTED_NOTE in gate_notes,
            requires_confirmation=bool(getattr(event, "requires_confirmation", True)),
            has_artifact=has_artifact,
        )
