"""Rich turn element models, DPI-aware image thumbnail cache, and in-conversation search.

Supports Step 5B rich transcript elements while preserving Step 5A virtualization
invariants (zero setIndexWidget(), bounded LRU caches, no QWebEngineView).
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Sequence
from uuid import uuid4

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QImage, QPixmap

from ..runtime_events import PermissionRequestedEvent, ToolProgressEvent

PermissionStatus = Literal["pending", "approved", "denied", "canceled"]


@dataclass(frozen=True, slots=True)
class BranchMeta:
    """Persisted turn lineage metadata for sibling branch navigation."""

    turn_db_id: int | None = None
    parent_turn_id: int | None = None
    sibling_ids: tuple[int, ...] = ()
    sibling_index: int = 0
    sibling_count: int = 1

    @property
    def has_siblings(self) -> bool:
        return self.sibling_count > 1 and len(self.sibling_ids) > 1

    def prev_sibling_id(self) -> int | None:
        if not self.has_siblings or self.sibling_index <= 0:
            return None
        return self.sibling_ids[self.sibling_index - 1]

    def next_sibling_id(self) -> int | None:
        if not self.has_siblings or self.sibling_index + 1 >= len(self.sibling_ids):
            return None
        return self.sibling_ids[self.sibling_index + 1]


@dataclass(frozen=True, slots=True)
class CitationItem:
    """Source citation chip wired to DesktopTurn SourceLink / EvidenceReadyEvent."""

    label: str
    target: str
    location: str = ""
    is_local: bool = False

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


@dataclass(slots=True)
class ImageAttachment:
    """Image or screenshot attachment rendered with DPI-aware thumbnail scaling."""

    attachment_id: str
    title: str
    path: str = ""
    image_bytes: bytes = b""
    caption: str = ""
    width: int = 0
    height: int = 0
    is_screenshot: bool = False
    regions_summary: str = ""

    @classmethod
    def create(
        cls,
        title: str,
        *,
        path: str | Path = "",
        image_bytes: bytes = b"",
        caption: str = "",
        width: int = 0,
        height: int = 0,
        is_screenshot: bool = False,
        regions_summary: str = "",
        attachment_id: str | None = None,
    ) -> ImageAttachment:
        return cls(
            attachment_id=attachment_id or uuid4().hex,
            title=title,
            path=str(path) if path else "",
            image_bytes=image_bytes,
            caption=caption,
            width=width,
            height=height,
            is_screenshot=is_screenshot,
            regions_summary=regions_summary,
        )

    @classmethod
    def from_screen_result(
        cls,
        result: Any,
        *,
        image_bytes: bytes = b"",
        image_path: str | Path = "",
        title: str = "Screenshot capture",
    ) -> ImageAttachment:
        regions = getattr(result, "regions", None) or {}
        region_count = len(regions)
        source = str(getattr(result, "source", "none") or "none")
        caption = f"Source: {source}"
        if region_count:
            caption += f" · {region_count} regions"
        audit_path = getattr(result, "audit_path", None)
        return cls.create(
            title=title,
            path=str(image_path or ""),
            image_bytes=image_bytes,
            caption=caption,
            is_screenshot=True,
            regions_summary=f"{region_count} indexed regions" if region_count else "",
            attachment_id=f"screen-{audit_path.stem}" if isinstance(audit_path, Path) else None,
        )


@dataclass(frozen=True, slots=True)
class ArtifactCard:
    """Generated artifact card clickable to open in the secondary workspace drawer."""

    artifact_id: str
    title: str
    path: str = ""
    kind: str = "file"
    summary: str = ""
    content: str = ""
    tab_key: str = "artifacts"

    @classmethod
    def create(
        cls,
        title: str,
        *,
        path: str | Path = "",
        kind: str = "file",
        summary: str = "",
        content: str = "",
        tab_key: str = "artifacts",
        artifact_id: str | None = None,
    ) -> ArtifactCard:
        return cls(
            artifact_id=artifact_id or uuid4().hex,
            title=title,
            path=str(path) if path else "",
            kind=kind,
            summary=summary,
            content=content,
            tab_key=tab_key,
        )


@dataclass(frozen=True, slots=True)
class ToolActivityItem:
    """One recorded tool execution step from ToolFlow / ToolProgressEvent."""

    tool: str
    stage: str = ""
    status: str = ""
    target: str = ""
    detail: str = ""

    @classmethod
    def from_progress_event(cls, event: ToolProgressEvent) -> ToolActivityItem:
        return cls(
            tool=event.tool or "tool",
            stage=event.stage or "",
            status=event.status or "",
            target=event.target or "",
            detail=event.detail or "",
        )


@dataclass(slots=True)
class ToolActivitySummary:
    """Collapsible tool-activity and execution-result summary attached to a turn."""

    items: list[ToolActivityItem] = field(default_factory=list)
    expanded: bool = False

    def add_item(self, item: ToolActivityItem) -> None:
        self.items.append(item)

    def summary_label(self) -> str:
        if not self.items:
            return "Tool activity"
        last = self.items[-1]
        tool_name = last.tool.replace("_", " ")
        count = len(self.items)
        noun = "step" if count == 1 else "steps"
        status = f" ({last.status})" if last.status else ""
        return f"Tool activity · {count} {noun} · {tool_name}{status}"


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

    @classmethod
    def from_event(cls, event: PermissionRequestedEvent) -> PermissionCard:
        file_changes = parse_file_changes_from_payload(event.payload, event.details)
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
            gate_notes=tuple(getattr(event, "gate_notes", ()) or ()),
            requires_confirmation=bool(getattr(event, "requires_confirmation", True)),
        )

    @property
    def is_pending(self) -> bool:
        return self.status == "pending"

    def combined_diff(self) -> str:
        if self.file_changes:
            return "\n\n".join(ch.diff_text for ch in self.file_changes if ch.diff_text)
        return self.details


# ---------------------------------------------------------------------------
# Bounded DPI-Aware Image Thumbnail Cache
# ---------------------------------------------------------------------------
class BoundedImageCache:
    """LRU cache producing crisp DPI-scaled QPixmaps for image/screenshot attachments."""

    def __init__(self, maxsize: int = 32) -> None:
        self._maxsize = max(4, int(maxsize))
        self._cache: OrderedDict[tuple[str, int, int, float], QPixmap | None] = OrderedDict()

    def get_thumbnail(
        self,
        attachment: ImageAttachment,
        max_logical_w: int,
        max_logical_h: int,
        dpr: float = 1.0,
    ) -> QPixmap | None:
        safe_dpr = max(1.0, round(float(dpr), 2))
        key = (attachment.attachment_id, int(max_logical_w), int(max_logical_h), safe_dpr)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]

        image = QImage()
        if attachment.image_bytes:
            image.loadFromData(attachment.image_bytes)
        elif attachment.path:
            p = Path(attachment.path)
            if p.is_file():
                image.load(str(p))

        pixmap: QPixmap | None = None
        if not image.isNull():
            if attachment.width <= 0:
                attachment.width = image.width()
            if attachment.height <= 0:
                attachment.height = image.height()
            phys_w = max(1, int(round(max_logical_w * safe_dpr)))
            phys_h = max(1, int(round(max_logical_h * safe_dpr)))
            scaled = image.scaled(
                QSize(phys_w, phys_h),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            pixmap = QPixmap.fromImage(scaled)
            pixmap.setDevicePixelRatio(safe_dpr)

        self._cache[key] = pixmap
        while len(self._cache) > self._maxsize:
            self._cache.popitem(last=False)
        return pixmap

    def clear(self) -> None:
        self._cache.clear()

    def __len__(self) -> int:
        return len(self._cache)


# ---------------------------------------------------------------------------
# In-Conversation Search State
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class SearchMatch:
    """One case-insensitive match inside a transcript message."""

    row: int
    uid: str
    start: int
    length: int


class TranscriptSearchState:
    """Maintains in-conversation search query, matches, and active match navigation."""

    def __init__(self) -> None:
        self._query: str = ""
        self._matches: list[SearchMatch] = []
        self._active_index: int = -1
        self._rows_with_matches: set[int] = set()

    @property
    def query(self) -> str:
        return self._query

    @property
    def matches(self) -> tuple[SearchMatch, ...]:
        return tuple(self._matches)

    @property
    def match_count(self) -> int:
        return len(self._matches)

    @property
    def active_index(self) -> int:
        return self._active_index

    def active_match(self) -> SearchMatch | None:
        if 0 <= self._active_index < len(self._matches):
            return self._matches[self._active_index]
        return None

    def has_match_in_row(self, row: int) -> bool:
        return row in self._rows_with_matches

    def update(self, query: str, messages: Sequence[Any]) -> int:
        self._query = query
        self._matches.clear()
        self._rows_with_matches.clear()
        needle = query.strip().casefold()
        if not needle:
            self._active_index = -1
            return 0
        needle_len = len(needle)
        for row, msg in enumerate(messages):
            haystack = (getattr(msg, "text", "") or "").casefold()
            uid = str(getattr(msg, "uid", ""))
            pos = 0
            while True:
                found = haystack.find(needle, pos)
                if found < 0:
                    break
                self._matches.append(SearchMatch(row=row, uid=uid, start=found, length=needle_len))
                self._rows_with_matches.add(row)
                pos = found + needle_len
        self._active_index = 0 if self._matches else -1
        return len(self._matches)

    def next_match(self) -> SearchMatch | None:
        if not self._matches:
            self._active_index = -1
            return None
        self._active_index = (self._active_index + 1) % len(self._matches)
        return self._matches[self._active_index]

    def prev_match(self) -> SearchMatch | None:
        if not self._matches:
            self._active_index = -1
            return None
        self._active_index = (self._active_index - 1) % len(self._matches)
        return self._matches[self._active_index]

    def clear(self) -> None:
        self._query = ""
        self._matches.clear()
        self._rows_with_matches.clear()
        self._active_index = -1
