"""Artifact Workbench data models, revision store, diff computation, and atomic export.

Preserves Phase 1 artifact storage (drafts, docs/specs handoffs, task state artifacts)
and persists non-breaking provenance + revision history in State.project_metadata().
Never imports QWebEngineView.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
import difflib
import hashlib
import io
import json
from pathlib import Path
import re
from typing import Any, Callable, Literal, Sequence
from uuid import uuid4

from PySide6.QtCore import QAbstractListModel, QAbstractTableModel, QModelIndex, Qt

from ..persistence import atomic_write_bytes, atomic_write_text
from ..state import State
from .turn_elements import ArtifactCard, ImageAttachment, ProposedFileChange

ArtifactKind = Literal["markdown", "text", "code", "table", "image", "report", "diff"]
OverwriteDecision = Literal["cancel", "rename", "replace"]

_CODE_EXTENSIONS: dict[str, str] = {
    ".py": "python",
    ".pyw": "python",
    ".json": "json",
    ".toml": "toml",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".js": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".jsx": "javascript",
    ".sql": "sql",
    ".sh": "shell",
    ".ps1": "powershell",
    ".css": "css",
    ".qss": "css",
    ".html": "html",
    ".xml": "xml",
    ".c": "c",
    ".cpp": "cpp",
    ".h": "c",
    ".rs": "rust",
    ".go": "go",
}

_IMAGE_EXTENSIONS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp"})
_TABLE_EXTENSIONS: frozenset[str] = frozenset({".csv", ".tsv"})
_DIFF_EXTENSIONS: frozenset[str] = frozenset({".diff", ".patch"})
_MARKDOWN_EXTENSIONS: frozenset[str] = frozenset({".md", ".markdown"})

MAX_REVISIONS_PER_ARTIFACT = 25
MAX_STORED_REVISION_BYTES = 131072  # 128 KiB per stored revision snapshot


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def detect_artifact_kind(
    *,
    path: str = "",
    kind_hint: str = "",
    content: str = "",
    has_image_bytes: bool = False,
) -> tuple[ArtifactKind, str]:
    """Return (ArtifactKind, language_hint) for an artifact."""
    hint = (kind_hint or "").strip().lower()
    suffix = Path(path).suffix.lower() if path else ""

    if has_image_bytes or hint in ("image", "screenshot", "png", "jpg") or suffix in _IMAGE_EXTENSIONS:
        return "image", ""
    if hint in ("diff", "patch", "proposed_change") or suffix in _DIFF_EXTENSIONS:
        return "diff", "diff"
    if hint in ("table", "csv", "tsv", "spreadsheet") or suffix in _TABLE_EXTENSIONS:
        return "table", suffix.lstrip(".") or "csv"
    if hint in ("report", "spec", "specification", "handoff", "summary"):
        return "report", "markdown"
    if hint in ("markdown", "md") or suffix in _MARKDOWN_EXTENSIONS:
        return "markdown", "markdown"
    if suffix in _CODE_EXTENSIONS:
        return "code", _CODE_EXTENSIONS[suffix]
    if hint in ("code", "screen_audit", "json", "python", "script"):
        lang = _CODE_EXTENSIONS.get(suffix, "json" if hint in ("json", "screen_audit") else "python")
        return "code", lang

    # Content heuristics when extension/hint is generic ("file", "draft", etc.)
    stripped = content.lstrip()
    if stripped.startswith(("--- ", "diff --git ", "@@ ")):
        return "diff", "diff"
    if stripped.startswith("[") or stripped.startswith("{"):
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, list) and parsed and all(isinstance(row, dict) for row in parsed[:10]):
                return "table", "json"
            return "code", "json"
        except (ValueError, TypeError):
            pass
    if re.search(r"^#{1,6}\s+\S", content, re.MULTILINE):
        return "markdown", "markdown"
    return "text", ""


@dataclass(frozen=True)
class ArtifactProvenance:
    """Full provenance metadata for an artifact."""

    turn_id: str = ""
    tool_source: str = "workspace"
    timestamp: str = ""
    task_id: int | None = None
    run_id: str = ""
    project: str = ""
    origin_path: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_id": self.turn_id,
            "tool_source": self.tool_source,
            "timestamp": self.timestamp,
            "task_id": self.task_id,
            "run_id": self.run_id,
            "project": self.project,
            "origin_path": self.origin_path,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> ArtifactProvenance:
        data = raw if isinstance(raw, dict) else {}
        task_val = data.get("task_id")
        return cls(
            turn_id=str(data.get("turn_id") or ""),
            tool_source=str(data.get("tool_source") or "workspace"),
            timestamp=str(data.get("timestamp") or ""),
            task_id=int(task_val) if isinstance(task_val, int) else None,
            run_id=str(data.get("run_id") or ""),
            project=str(data.get("project") or ""),
            origin_path=str(data.get("origin_path") or ""),
        )


@dataclass(frozen=True)
class ArtifactRevision:
    """Immutable snapshot of a single artifact revision."""

    revision_id: str
    revision_number: int
    timestamp: str
    content: str
    sha256: str
    summary: str = ""
    turn_id: str = ""
    tool_source: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "revision_id": self.revision_id,
            "revision_number": self.revision_number,
            "timestamp": self.timestamp,
            "content": self.content[:MAX_STORED_REVISION_BYTES],
            "sha256": self.sha256,
            "summary": self.summary,
            "turn_id": self.turn_id,
            "tool_source": self.tool_source,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any], index: int = 1) -> ArtifactRevision:
        content = str(raw.get("content") or "")
        return cls(
            revision_id=str(raw.get("revision_id") or f"rev-{index}"),
            revision_number=int(raw.get("revision_number") or index),
            timestamp=str(raw.get("timestamp") or ""),
            content=content,
            sha256=str(raw.get("sha256") or sha256_text(content)),
            summary=str(raw.get("summary") or ""),
            turn_id=str(raw.get("turn_id") or ""),
            tool_source=str(raw.get("tool_source") or ""),
        )


@dataclass
class ArtifactRecord:
    """Complete inspectable artifact entry with provenance and revision history."""

    artifact_id: str
    title: str
    kind: ArtifactKind
    path: str = ""
    summary: str = ""
    content: str = ""
    image_bytes: bytes = b""
    language: str = ""
    provenance: ArtifactProvenance = field(default_factory=ArtifactProvenance)
    revisions: list[ArtifactRevision] = field(default_factory=list)
    diff_before: str = ""
    diff_after: str = ""
    diff_text: str = ""

    def resolved_content(self) -> str:
        """Return text content, lazily reading from disk if not yet loaded."""
        if self.kind == "diff" and self.diff_text:
            return self.diff_text
        if self.content:
            return self.content
        if self.path and self.kind != "image":
            p = Path(self.path)
            if p.is_file():
                try:
                    self.content = p.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    pass
        return self.content

    def resolved_image_bytes(self) -> bytes:
        if self.image_bytes:
            return self.image_bytes
        if self.path and self.kind == "image":
            p = Path(self.path)
            if p.is_file():
                try:
                    self.image_bytes = p.read_bytes()
                except OSError:
                    pass
        return self.image_bytes

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "artifact_id": self.artifact_id,
            "title": self.title,
            "kind": self.kind,
            "path": self.path,
            "summary": self.summary,
            "language": self.language,
            "provenance": self.provenance.to_dict(),
            "revisions": [rev.to_dict() for rev in self.revisions[-MAX_REVISIONS_PER_ARTIFACT:]],
        }

    @classmethod
    def from_metadata_dict(cls, raw: dict[str, Any]) -> ArtifactRecord:
        revs_raw = raw.get("revisions") or []
        revisions = [
            ArtifactRevision.from_dict(item, idx + 1)
            for idx, item in enumerate(revs_raw)
            if isinstance(item, dict)
        ]
        latest_content = revisions[-1].content if revisions else ""
        kind_raw = str(raw.get("kind") or "text")
        if kind_raw not in ("markdown", "text", "code", "table", "image", "report", "diff"):
            kind_raw, _ = detect_artifact_kind(
                path=str(raw.get("path") or ""),
                kind_hint=kind_raw,
                content=latest_content,
            )
        return cls(
            artifact_id=str(raw.get("artifact_id") or uuid4().hex),
            title=str(raw.get("title") or "Artifact"),
            kind=kind_raw,  # type: ignore[arg-type]
            path=str(raw.get("path") or ""),
            summary=str(raw.get("summary") or ""),
            content=latest_content,
            language=str(raw.get("language") or ""),
            provenance=ArtifactProvenance.from_dict(raw.get("provenance")),
            revisions=revisions,
            diff_text=latest_content if kind_raw == "diff" else "",
        )

    @classmethod
    def from_card(
        cls,
        card: ArtifactCard,
        *,
        turn_id: str = "",
        tool_source: str = "conversation",
        task_id: int | None = None,
        project: str = "",
        timestamp: str = "",
    ) -> ArtifactRecord:
        content = card.content
        if not content and card.path:
            p = Path(card.path)
            if p.is_file() and p.suffix.lower() not in _IMAGE_EXTENSIONS:
                try:
                    content = p.read_text(encoding="utf-8", errors="replace")[:MAX_STORED_REVISION_BYTES]
                except OSError:
                    content = ""
        kind, lang = detect_artifact_kind(path=card.path, kind_hint=card.kind, content=content)
        ts = timestamp or utc_now_iso()
        prov = ArtifactProvenance(
            turn_id=turn_id,
            tool_source=tool_source,
            timestamp=ts,
            task_id=task_id,
            project=project,
            origin_path=card.path,
        )
        revisions: list[ArtifactRevision] = []
        if content:
            revisions.append(
                ArtifactRevision(
                    revision_id=f"rev-1-{uuid4().hex[:6]}",
                    revision_number=1,
                    timestamp=ts,
                    content=content,
                    sha256=sha256_text(content),
                    summary=card.summary,
                    turn_id=turn_id,
                    tool_source=tool_source,
                )
            )
        return cls(
            artifact_id=card.artifact_id,
            title=card.title,
            kind=kind,
            path=card.path,
            summary=card.summary,
            content=content,
            language=lang,
            provenance=prov,
            revisions=revisions,
            diff_text=content if kind == "diff" else "",
        )

    @classmethod
    def from_image(
        cls,
        attachment: ImageAttachment,
        *,
        turn_id: str = "",
        tool_source: str = "screen_review",
        task_id: int | None = None,
        project: str = "",
    ) -> ArtifactRecord:
        ts = utc_now_iso()
        summary_parts = []
        if attachment.is_screenshot:
            summary_parts.append("Screenshot")
        if attachment.width > 0 and attachment.height > 0:
            summary_parts.append(f"{attachment.width}x{attachment.height}")
        if attachment.caption:
            summary_parts.append(attachment.caption)
        return cls(
            artifact_id=attachment.attachment_id,
            title=attachment.title or "Image attachment",
            kind="image",
            path=attachment.path,
            summary=" · ".join(summary_parts),
            content=attachment.regions_summary or attachment.caption,
            image_bytes=attachment.image_bytes,
            provenance=ArtifactProvenance(
                turn_id=turn_id,
                tool_source=tool_source,
                timestamp=ts,
                task_id=task_id,
                project=project,
                origin_path=attachment.path,
            ),
        )


# ---------------------------------------------------------------------------
# Diff computation using Python difflib (zero QWebEngineView)
# ---------------------------------------------------------------------------

DiffLineTag = Literal["equal", "delete", "insert", "replace", "empty", "hunk", "header"]


@dataclass(frozen=True, slots=True)
class SideBySideRow:
    left_line_no: int | None
    left_text: str
    left_tag: DiffLineTag
    right_line_no: int | None
    right_text: str
    right_tag: DiffLineTag


@dataclass(frozen=True)
class DiffComputation:
    rows: tuple[SideBySideRow, ...]
    unified_text: str
    added_lines: int
    removed_lines: int


def compute_diff(
    before: str,
    after: str,
    *,
    from_label: str = "Before",
    to_label: str = "After",
) -> DiffComputation:
    """Compute aligned side-by-side rows and unified diff text via difflib."""
    left_lines = before.splitlines()
    right_lines = after.splitlines()
    matcher = difflib.SequenceMatcher(None, left_lines, right_lines)
    rows: list[SideBySideRow] = []
    added = 0
    removed = 0

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for offset in range(i2 - i1):
                rows.append(
                    SideBySideRow(
                        left_line_no=i1 + offset + 1,
                        left_text=left_lines[i1 + offset],
                        left_tag="equal",
                        right_line_no=j1 + offset + 1,
                        right_text=right_lines[j1 + offset],
                        right_tag="equal",
                    )
                )
        elif tag == "replace":
            span = max(i2 - i1, j2 - j1)
            for offset in range(span):
                has_l = i1 + offset < i2
                has_r = j1 + offset < j2
                if has_l:
                    removed += 1
                if has_r:
                    added += 1
                rows.append(
                    SideBySideRow(
                        left_line_no=(i1 + offset + 1) if has_l else None,
                        left_text=left_lines[i1 + offset] if has_l else "",
                        left_tag="delete" if has_l else "empty",
                        right_line_no=(j1 + offset + 1) if has_r else None,
                        right_text=right_lines[j1 + offset] if has_r else "",
                        right_tag="insert" if has_r else "empty",
                    )
                )
        elif tag == "delete":
            for idx in range(i1, i2):
                removed += 1
                rows.append(
                    SideBySideRow(
                        left_line_no=idx + 1,
                        left_text=left_lines[idx],
                        left_tag="delete",
                        right_line_no=None,
                        right_text="",
                        right_tag="empty",
                    )
                )
        elif tag == "insert":
            for idx in range(j1, j2):
                added += 1
                rows.append(
                    SideBySideRow(
                        left_line_no=None,
                        left_text="",
                        left_tag="empty",
                        right_line_no=idx + 1,
                        right_text=right_lines[idx],
                        right_tag="insert",
                    )
                )

    unified = "\n".join(
        difflib.unified_diff(
            left_lines,
            right_lines,
            fromfile=from_label,
            tofile=to_label,
            lineterm="",
        )
    )
    if not unified and left_lines == right_lines:
        unified = f"--- {from_label}\n+++ {to_label}\n(No differences)"
    return DiffComputation(
        rows=tuple(rows),
        unified_text=unified,
        added_lines=added,
        removed_lines=removed,
    )


def parse_unified_diff_to_side_by_side(unified_text: str) -> DiffComputation:
    """Convert an existing unified diff string into aligned side-by-side rows."""
    rows: list[SideBySideRow] = []
    added = 0
    removed = 0
    left_no = 0
    right_no = 0
    hunk_re = re.compile(r"^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@")

    pending_del: list[tuple[int, str]] = []
    pending_add: list[tuple[int, str]] = []

    def flush_pending() -> None:
        nonlocal pending_del, pending_add
        if not pending_del and not pending_add:
            return
        span = max(len(pending_del), len(pending_add))
        for idx in range(span):
            l_item = pending_del[idx] if idx < len(pending_del) else None
            r_item = pending_add[idx] if idx < len(pending_add) else None
            rows.append(
                SideBySideRow(
                    left_line_no=l_item[0] if l_item else None,
                    left_text=l_item[1] if l_item else "",
                    left_tag="delete" if l_item else "empty",
                    right_line_no=r_item[0] if r_item else None,
                    right_text=r_item[1] if r_item else "",
                    right_tag="insert" if r_item else "empty",
                )
            )
        pending_del = []
        pending_add = []

    for line in unified_text.splitlines():
        m = hunk_re.match(line)
        if m:
            flush_pending()
            left_no = int(m.group(1))
            right_no = int(m.group(2))
            rows.append(SideBySideRow(None, line, "hunk", None, line, "hunk"))
        elif line.startswith(("--- ", "+++ ", "diff --git ", "index ")):
            flush_pending()
            rows.append(SideBySideRow(None, line, "header", None, line, "header"))
        elif line.startswith("-") and not line.startswith("---"):
            removed += 1
            pending_del.append((left_no, line[1:]))
            left_no += 1
        elif line.startswith("+") and not line.startswith("+++"):
            added += 1
            pending_add.append((right_no, line[1:]))
            right_no += 1
        else:
            flush_pending()
            body = line[1:] if line.startswith(" ") else line
            rows.append(
                SideBySideRow(
                    left_line_no=left_no if left_no > 0 else None,
                    left_text=body,
                    left_tag="equal",
                    right_line_no=right_no if right_no > 0 else None,
                    right_text=body,
                    right_tag="equal",
                )
            )
            if left_no > 0:
                left_no += 1
            if right_no > 0:
                right_no += 1

    flush_pending()
    return DiffComputation(
        rows=tuple(rows),
        unified_text=unified_text,
        added_lines=added,
        removed_lines=removed,
    )


# ---------------------------------------------------------------------------
# Export & Overwrite Protection
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class OverwriteResponse:
    decision: OverwriteDecision
    target_path: Path | None = None


@dataclass(frozen=True)
class ExportResult:
    status: Literal["exported", "renamed", "replaced", "canceled", "error"]
    path: Path | None = None
    message: str = ""
    bytes_written: int = 0


def suggest_non_colliding_path(target: Path) -> Path:
    """Return a non-colliding sibling path like 'report (1).md'."""
    stem = target.stem
    suffix = target.suffix
    parent = target.parent
    idx = 1
    while True:
        candidate = parent / f"{stem} ({idx}){suffix}"
        if not candidate.exists():
            return candidate
        idx += 1


def supported_export_formats(record: ArtifactRecord) -> list[tuple[str, str]]:
    """Return list of (format_key, label_and_ext) supported for this artifact."""
    if record.kind == "image":
        return [("png", "PNG Image (.png)")]
    if record.kind == "table":
        return [
            ("csv", "CSV Table (.csv)"),
            ("json", "JSON Data (.json)"),
            ("md", "Markdown Table (.md)"),
            ("txt", "Plain Text (.txt)"),
        ]
    if record.kind == "diff":
        return [
            ("diff", "Unified Diff (.diff)"),
            ("patch", "Patch File (.patch)"),
            ("txt", "Plain Text (.txt)"),
        ]
    if record.kind in ("markdown", "report"):
        return [
            ("md", "Markdown (.md)"),
            ("txt", "Plain Text (.txt)"),
            ("json", "JSON with Provenance (.json)"),
        ]
    if record.kind == "code":
        ext = Path(record.path).suffix.lstrip(".") if record.path else ""
        formats: list[tuple[str, str]] = []
        if ext and ext not in ("txt", "json"):
            formats.append((ext, f"Source (.{ext})"))
        formats.extend([("txt", "Plain Text (.txt)"), ("json", "JSON with Provenance (.json)")])
        return formats
    return [
        ("txt", "Plain Text (.txt)"),
        ("md", "Markdown (.md)"),
        ("json", "JSON with Provenance (.json)"),
    ]


def serialize_for_export(record: ArtifactRecord, fmt: str) -> bytes:
    """Serialize an ArtifactRecord into the requested export format."""
    fmt_clean = fmt.strip().lower().lstrip(".")
    if record.kind == "image":
        return record.resolved_image_bytes()
    content = record.resolved_content()
    if fmt_clean == "json":
        if record.kind == "table":
            headers, rows = parse_table_data(content, record.language)
            payload: Any = [dict(zip(headers, r)) for r in rows] if headers else rows
            return json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
        envelope = {
            "artifact_id": record.artifact_id,
            "title": record.title,
            "kind": record.kind,
            "summary": record.summary,
            "provenance": record.provenance.to_dict(),
            "revision_count": len(record.revisions),
            "content": content,
        }
        return json.dumps(envelope, ensure_ascii=False, indent=2).encode("utf-8")
    if fmt_clean == "csv" and record.kind == "table":
        headers, rows = parse_table_data(content, record.language)
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        if headers:
            writer.writerow(headers)
        writer.writerows(rows)
        return buf.getvalue().encode("utf-8")
    if fmt_clean == "md" and record.kind == "table":
        headers, rows = parse_table_data(content, record.language)
        if headers:
            lines = [
                "| " + " | ".join(headers) + " |",
                "| " + " | ".join("---" for _ in headers) + " |",
            ]
            for r in rows:
                padded = list(r) + [""] * max(0, len(headers) - len(r))
                lines.append("| " + " | ".join(str(c) for c in padded[: len(headers)]) + " |")
            return "\n".join(lines).encode("utf-8")
    return content.encode("utf-8")


# ---------------------------------------------------------------------------
# Artifact Store (Phase 1 compatible + non-breaking metadata revision history)
# ---------------------------------------------------------------------------

class ArtifactStore:
    """Discovers Phase 1 artifacts and manages revision history + atomic exports."""

    METADATA_KEY = "artifact_workbench"

    def __init__(
        self,
        state_provider: Callable[[], State | None],
        *,
        draft_root_provider: Callable[[], Path | None] | None = None,
        specs_root_provider: Callable[[], Path | None] | None = None,
    ) -> None:
        self._state_provider = state_provider
        self._draft_root_provider = draft_root_provider
        self._specs_root_provider = specs_root_provider
        self._memory_records: dict[str, ArtifactRecord] = {}

    def _state(self) -> State | None:
        return self._state_provider()

    def _load_persisted(self) -> dict[str, ArtifactRecord]:
        state = self._state()
        if state is None:
            return {}
        try:
            meta = state.project_metadata()
        except Exception:
            return {}
        payload = meta.get("metadata") if isinstance(meta, dict) else None
        section = payload.get(self.METADATA_KEY) if isinstance(payload, dict) else None
        if not isinstance(section, dict):
            return {}
        items = section.get("records")
        if not isinstance(items, list):
            return {}
        loaded: dict[str, ArtifactRecord] = {}
        for raw in items:
            if isinstance(raw, dict):
                rec = ArtifactRecord.from_metadata_dict(raw)
                loaded[rec.artifact_id] = rec
        return loaded

    def _save_persisted(self, records: dict[str, ArtifactRecord]) -> None:
        state = self._state()
        if state is None:
            return
        serialized = [
            rec.to_metadata_dict()
            for rec in list(records.values())[-100:]
        ]
        try:
            state.update_project_metadata({self.METADATA_KEY: {"version": 1, "records": serialized}})
        except Exception:
            pass

    def record_artifact(self, record: ArtifactRecord) -> ArtifactRecord:
        """Store or append a new revision to an artifact while preserving history."""
        persisted = self._load_persisted()
        existing = persisted.get(record.artifact_id) or self._memory_records.get(record.artifact_id)
        if existing is not None:
            merged_revs = list(existing.revisions)
            new_content = record.resolved_content()
            new_hash = sha256_text(new_content) if new_content else ""
            last_hash = merged_revs[-1].sha256 if merged_revs else ""
            if new_content and new_hash != last_hash:
                next_num = (merged_revs[-1].revision_number + 1) if merged_revs else 1
                merged_revs.append(
                    ArtifactRevision(
                        revision_id=f"rev-{next_num}-{uuid4().hex[:6]}",
                        revision_number=next_num,
                        timestamp=record.provenance.timestamp or utc_now_iso(),
                        content=new_content,
                        sha256=new_hash,
                        summary=record.summary,
                        turn_id=record.provenance.turn_id,
                        tool_source=record.provenance.tool_source,
                    )
                )
            record.revisions = merged_revs[-MAX_REVISIONS_PER_ARTIFACT:]
            # Preserve earlier provenance fields if missing on update
            if not record.provenance.turn_id and existing.provenance.turn_id:
                record.provenance = ArtifactProvenance(
                    turn_id=existing.provenance.turn_id,
                    tool_source=record.provenance.tool_source or existing.provenance.tool_source,
                    timestamp=record.provenance.timestamp or existing.provenance.timestamp,
                    task_id=record.provenance.task_id if record.provenance.task_id is not None else existing.provenance.task_id,
                    run_id=record.provenance.run_id or existing.provenance.run_id,
                    project=record.provenance.project or existing.provenance.project,
                    origin_path=record.provenance.origin_path or existing.provenance.origin_path,
                )
        else:
            content = record.resolved_content()
            if content and not record.revisions:
                record.revisions = [
                    ArtifactRevision(
                        revision_id=f"rev-1-{uuid4().hex[:6]}",
                        revision_number=1,
                        timestamp=record.provenance.timestamp or utc_now_iso(),
                        content=content,
                        sha256=sha256_text(content),
                        summary=record.summary,
                        turn_id=record.provenance.turn_id,
                        tool_source=record.provenance.tool_source,
                    )
                ]

        self._memory_records[record.artifact_id] = record
        persisted[record.artifact_id] = record
        self._save_persisted(persisted)
        return record

    def discover_phase1_artifacts(self) -> list[ArtifactRecord]:
        """Discover Phase 1 drafts, docs/specs handoffs, and task state artifacts without altering them."""
        found: list[ArtifactRecord] = []
        seen_paths: set[str] = set()
        state = self._state()
        project = state.project if state is not None else ""

        # 1. Task state["artifacts"]
        if state is not None:
            try:
                for task_summary in state.list_tasks():
                    task_id = task_summary.get("id")
                    if not isinstance(task_id, int):
                        continue
                    task = state.status(task_id)
                    t_state = task.get("state") or {}
                    for art in t_state.get("artifacts") or []:
                        art_str = str(art).strip()
                        if not art_str or art_str in seen_paths:
                            continue
                        seen_paths.add(art_str)
                        p = Path(art_str)
                        title = p.name if p.name else art_str
                        kind, lang = detect_artifact_kind(path=art_str)
                        ts = ""
                        if p.is_file():
                            try:
                                ts = datetime.fromtimestamp(p.stat().st_mtime, timezone.utc).isoformat(timespec="seconds")
                            except OSError:
                                pass
                        found.append(
                            ArtifactRecord(
                                artifact_id=f"task-artifact:{task_id}:{art_str}",
                                title=title,
                                kind=kind,
                                path=art_str,
                                summary=f"Task #{task_id} artifact",
                                language=lang,
                                provenance=ArtifactProvenance(
                                    turn_id="",
                                    tool_source="task_state",
                                    timestamp=ts,
                                    task_id=task_id if isinstance(task_id, int) else None,
                                    project=project,
                                    origin_path=art_str,
                                ),
                            )
                        )
            except Exception:
                pass

        # 2. Draft root files
        draft_root = self._draft_root_provider() if self._draft_root_provider else None
        if draft_root is not None and draft_root.is_dir():
            base = draft_root.resolve()
            for p in sorted(draft_root.iterdir()):
                if not p.is_file() or p.name.startswith("."):
                    continue
                resolved = str(p.resolve())
                if not p.resolve().is_relative_to(base) or resolved in seen_paths:
                    continue
                seen_paths.add(resolved)
                kind, lang = detect_artifact_kind(path=resolved)
                ts = datetime.fromtimestamp(p.stat().st_mtime, timezone.utc).isoformat(timespec="seconds")
                found.append(
                    ArtifactRecord(
                        artifact_id=f"draft:{p.name}",
                        title=p.name,
                        kind=kind,
                        path=resolved,
                        summary="Saved draft",
                        language=lang,
                        provenance=ArtifactProvenance(
                            tool_source="draft_store",
                            timestamp=ts,
                            project=project,
                            origin_path=resolved,
                        ),
                    )
                )

        # 3. docs/specs handoffs (Phase 1 manifest.json + spec.md)
        specs_root = self._specs_root_provider() if self._specs_root_provider else None
        if specs_root is not None and specs_root.is_dir():
            for manifest_path in sorted(specs_root.glob("*/manifest.json")):
                spec_path = manifest_path.with_name("spec.md")
                target = spec_path if spec_path.is_file() else manifest_path
                resolved = str(target.resolve())
                if resolved in seen_paths:
                    continue
                seen_paths.add(resolved)
                title = f"Spec · {manifest_path.parent.name[:8]}"
                summary = "Handoff specification"
                ts = datetime.fromtimestamp(target.stat().st_mtime, timezone.utc).isoformat(timespec="seconds")
                try:
                    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                    if manifest.get("project") and project and manifest.get("project") != project:
                        continue
                    title = f"Spec · {manifest.get('job_id', manifest_path.parent.name)[:8]}"
                    summary = f"Handoff ({manifest.get('state', 'prepared')})"
                except (OSError, ValueError):
                    pass
                found.append(
                    ArtifactRecord(
                        artifact_id=f"spec:{manifest_path.parent.name}",
                        title=title,
                        kind="report",
                        path=resolved,
                        summary=summary,
                        language="markdown",
                        provenance=ArtifactProvenance(
                            tool_source="handoff_spec",
                            timestamp=ts,
                            project=project,
                            origin_path=resolved,
                        ),
                    )
                )
        return found

    def list_artifacts(self) -> list[ArtifactRecord]:
        """Return all persisted, live-session, and Phase 1 discovered artifacts (most recent first)."""
        merged: dict[str, ArtifactRecord] = {}
        for rec in self.discover_phase1_artifacts():
            merged[rec.artifact_id] = rec
        for aid, rec in self._load_persisted().items():
            merged[aid] = rec
        for aid, rec in self._memory_records.items():
            merged[aid] = rec
        records = list(merged.values())
        records.sort(key=lambda r: r.provenance.timestamp or "", reverse=True)
        return records

    def get_artifact(self, artifact_id: str) -> ArtifactRecord | None:
        if artifact_id in self._memory_records:
            return self._memory_records[artifact_id]
        for rec in self.list_artifacts():
            if rec.artifact_id == artifact_id:
                return rec
        return None

    def clear_session_cache(self) -> None:
        self._memory_records.clear()

    def export_artifact(
        self,
        record: ArtifactRecord,
        target_path: Path,
        fmt: str,
        *,
        confirm_overwrite: Callable[[Path, Path], OverwriteResponse] | None = None,
    ) -> ExportResult:
        """Export an artifact atomically with explicit overwrite protection and revision preservation."""
        dest = Path(target_path)
        action_status: Literal["exported", "renamed", "replaced"] = "exported"

        if dest.exists():
            suggested = suggest_non_colliding_path(dest)
            if confirm_overwrite is None:
                return ExportResult(
                    status="canceled",
                    path=dest,
                    message="Export canceled: file already exists and no overwrite confirmation was provided.",
                )
            response = confirm_overwrite(dest, suggested)
            if response.decision == "cancel":
                return ExportResult(
                    status="canceled",
                    path=dest,
                    message="Export canceled by user.",
                )
            if response.decision == "rename":
                dest = response.target_path if response.target_path is not None else suggested
                if dest.exists():
                    dest = suggest_non_colliding_path(dest)
                action_status = "renamed"
            elif response.decision == "replace":
                # Preserve existing disk file content as a prior revision before replacing
                if dest.is_file() and record.kind != "image":
                    try:
                        prev_text = dest.read_text(encoding="utf-8", errors="replace")
                        if prev_text:
                            prev_rec = ArtifactRecord(
                                artifact_id=record.artifact_id,
                                title=record.title,
                                kind=record.kind,
                                path=str(dest),
                                summary="Pre-replace disk snapshot",
                                content=prev_text,
                                language=record.language,
                                provenance=ArtifactProvenance(
                                    turn_id=record.provenance.turn_id,
                                    tool_source="pre_overwrite_backup",
                                    timestamp=utc_now_iso(),
                                    task_id=record.provenance.task_id,
                                    project=record.provenance.project,
                                    origin_path=str(dest),
                                ),
                            )
                            self.record_artifact(prev_rec)
                    except OSError:
                        pass
                action_status = "replaced"
            else:
                return ExportResult(status="canceled", path=dest, message="Unknown overwrite decision.")

        try:
            payload = serialize_for_export(record, fmt)
            atomic_write_bytes(dest, payload)
        except OSError as exc:
            return ExportResult(status="error", path=dest, message=f"Export failed: {exc}")

        # Record exported revision in history
        if record.kind != "image":
            self.record_artifact(record)

        return ExportResult(
            status=action_status,
            path=dest,
            message=f"Exported to {dest.name} ({len(payload)} bytes).",
            bytes_written=len(payload),
        )


# ---------------------------------------------------------------------------
# Virtualized Qt Models (ArtifactListModel, StructuredTableModel)
# ---------------------------------------------------------------------------

def parse_table_data(content: str, lang_hint: str = "") -> tuple[list[str], list[list[str]]]:
    """Parse CSV, TSV, JSON array-of-objects, or Markdown pipe tables into (headers, rows)."""
    stripped = content.strip()
    if not stripped:
        return [], []

    # JSON array of objects or list of lists
    if lang_hint == "json" or stripped.startswith("["):
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, list) and parsed:
                if all(isinstance(row, dict) for row in parsed):
                    headers: list[str] = []
                    for row in parsed:
                        for k in row.keys():
                            if str(k) not in headers:
                                headers.append(str(k))
                    rows = [[str(row.get(h, "")) for h in headers] for row in parsed]
                    return headers, rows
                if all(isinstance(row, list) for row in parsed):
                    headers = [str(c) for c in parsed[0]]
                    rows = [[str(c) for c in r] for r in parsed[1:]]
                    return headers, rows
        except (ValueError, TypeError):
            pass

    # Markdown pipe table
    lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
    if len(lines) >= 2 and lines[0].startswith("|") and re.match(r"^\|[\s:\-|]+\|$", lines[1]):
        headers = [c.strip() for c in lines[0].strip("|").split("|")]
        rows = []
        for ln in lines[2:]:
            if ln.startswith("|"):
                cells = [c.strip() for c in ln.strip("|").split("|")]
                rows.append(cells)
        return headers, rows

    # CSV / TSV
    delimiter = "\t" if lang_hint == "tsv" or ("\t" in lines[0] and "," not in lines[0]) else ","
    reader = csv.reader(io.StringIO(stripped), delimiter=delimiter)
    all_rows = list(reader)
    if not all_rows:
        return [], []
    return [str(c) for c in all_rows[0]], [[str(c) for c in r] for r in all_rows[1:]]


class StructuredTableModel(QAbstractTableModel):
    """Virtualized QAbstractTableModel for CSV, TSV, JSON, and Markdown tables."""

    def __init__(self, parent: Any = None) -> None:
        super().__init__(parent)
        self._headers: list[str] = []
        self._rows: list[list[str]] = []

    def load_data(self, headers: Sequence[str], rows: Sequence[Sequence[str]]) -> None:
        self.beginResetModel()
        self._headers = [str(h) for h in headers]
        col_count = len(self._headers)
        self._rows = [
            [str(c) for c in r] + [""] * max(0, col_count - len(r))
            for r in rows
        ]
        self.endResetModel()

    def load_from_text(self, content: str, lang_hint: str = "") -> None:
        headers, rows = parse_table_data(content, lang_hint)
        self.load_data(headers, rows)

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:
        if parent.isValid():
            return 0
        return len(self._rows)

    def columnCount(self, parent: QModelIndex = QModelIndex()) -> int:
        if parent.isValid():
            return 0
        return len(self._headers)

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole) -> Any:
        if not index.isValid():
            return None
        row, col = index.row(), index.column()
        if row < 0 or row >= len(self._rows) or col < 0 or col >= len(self._headers):
            return None
        if role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.ToolTipRole):
            return self._rows[row][col]
        return None

    def headerData(
        self,
        section: int,
        orientation: Qt.Orientation,
        role: int = Qt.ItemDataRole.DisplayRole,
    ) -> Any:
        if role != Qt.ItemDataRole.DisplayRole:
            return None
        if orientation == Qt.Orientation.Horizontal and 0 <= section < len(self._headers):
            return self._headers[section]
        if orientation == Qt.Orientation.Vertical:
            return str(section + 1)
        return None

    def sort(self, column: int, order: Qt.SortOrder = Qt.SortOrder.AscendingOrder) -> None:
        if column < 0 or column >= len(self._headers):
            return
        self.layoutAboutToBeChanged.emit()
        reverse = order == Qt.SortOrder.DescendingOrder

        def sort_key(row: list[str]) -> tuple[int, Any]:
            val = row[column] if column < len(row) else ""
            try:
                return (0, float(val))
            except ValueError:
                return (1, val.lower())

        self._rows.sort(key=sort_key, reverse=reverse)
        self.layoutChanged.emit()


class ArtifactListModel(QAbstractListModel):
    """Virtualized QAbstractListModel for browsing and reopening previous artifacts."""

    RECORD_ROLE = Qt.ItemDataRole.UserRole + 1
    KIND_ROLE = Qt.ItemDataRole.UserRole + 2
    PROVENANCE_ROLE = Qt.ItemDataRole.UserRole + 3

    def __init__(self, parent: Any = None) -> None:
        super().__init__(parent)
        self._all_records: list[ArtifactRecord] = []
        self._visible: list[ArtifactRecord] = []
        self._query: str = ""
        self._kind_filter: str = "all"

    def set_records(self, records: Sequence[ArtifactRecord]) -> None:
        self._all_records = list(records)
        self._apply_filter()

    def set_filter(self, query: str = "", kind: str = "all") -> None:
        self._query = query.strip().lower()
        self._kind_filter = kind.strip().lower() or "all"
        self._apply_filter()

    def _apply_filter(self) -> None:
        self.beginResetModel()
        filtered: list[ArtifactRecord] = []
        for rec in self._all_records:
            if self._kind_filter != "all" and rec.kind != self._kind_filter:
                continue
            if self._query:
                haystack = f"{rec.title} {rec.kind} {rec.summary} {rec.path} {rec.provenance.tool_source}".lower()
                if self._query not in haystack:
                    continue
            filtered.append(rec)
        self._visible = filtered
        self.endResetModel()

    def record_at(self, row: int) -> ArtifactRecord | None:
        if 0 <= row < len(self._visible):
            return self._visible[row]
        return None

    def row_for_id(self, artifact_id: str) -> int:
        for idx, rec in enumerate(self._visible):
            if rec.artifact_id == artifact_id:
                return idx
        return -1

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:
        if parent.isValid():
            return 0
        return len(self._visible)

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole) -> Any:
        if not index.isValid() or not (0 <= index.row() < len(self._visible)):
            return None
        rec = self._visible[index.row()]
        if role == Qt.ItemDataRole.DisplayRole:
            rev_tag = f" · v{len(rec.revisions)}" if len(rec.revisions) > 1 else ""
            return f"[{rec.kind}] {rec.title}{rev_tag}"
        if role == Qt.ItemDataRole.ToolTipRole:
            parts = [rec.title, f"Kind: {rec.kind}"]
            if rec.provenance.tool_source:
                parts.append(f"Source: {rec.provenance.tool_source}")
            if rec.provenance.turn_id:
                parts.append(f"Turn: {rec.provenance.turn_id}")
            if rec.provenance.timestamp:
                parts.append(f"Time: {rec.provenance.timestamp}")
            if rec.path:
                parts.append(f"Path: {rec.path}")
            return "\n".join(parts)
        if role == self.RECORD_ROLE:
            return rec
        if role == self.KIND_ROLE:
            return rec.kind
        if role == self.PROVENANCE_ROLE:
            return rec.provenance
        return None
