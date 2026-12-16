"""Virtualized Qt models and metadata projectors for the Knowledge & Memory Workspace.

Backed strictly by existing `Knowledge`, `Memory`, and `State` services.
Conflicting and outdated records are computed purely from `Knowledge` / `State`
metadata—never triggers hidden LLM calls.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

from PySide6.QtCore import QAbstractListModel, QAbstractTableModel, QModelIndex, Qt

from ..knowledge import Knowledge, normalize_root_key, parser_version, query_words
from ..memory import Memory
from ..state import State

RecordFlag = Literal["ok", "conflict", "outdated", "warning", "forgotten"]


# ---------------------------------------------------------------------------
# 1. Project Knowledge Models (Indexed Docs + Retrieval Results)
# ---------------------------------------------------------------------------

ROOT_FOLDER_LABEL = "Root"


def top_level_folder_for_path(path: str) -> tuple[str, str]:
    """Split a relative POSIX document path into ``(top_level_folder, display_subpath)``.

    Files inside nested directories are grouped under their top-level folder
    (e.g. ``docs/guides/setup.md`` -> ``("docs", "guides/setup.md")``).
    Files directly under the knowledge root are grouped under ``"Root"``.
    """
    normalized = path.replace("\\", "/").lstrip("/")
    if "/" in normalized:
        folder, rest = normalized.split("/", 1)
        return (folder or ROOT_FOLDER_LABEL, rest or normalized)
    return (ROOT_FOLDER_LABEL, normalized)


@dataclass(frozen=True)
class IndexedDocumentRow:
    path: str
    section_count: int
    parser_version: int
    sha256_short: str
    flag: RecordFlag
    flag_detail: str = ""

    @property
    def top_level_folder(self) -> str:
        return top_level_folder_for_path(self.path)[0]

    @property
    def display_path(self) -> str:
        return top_level_folder_for_path(self.path)[1]


@dataclass(frozen=True)
class KnowledgeFolderGroup:
    name: str
    is_root: bool
    docs: tuple[IndexedDocumentRow, ...]
    issue_count: int = 0


def group_docs_by_top_level_folder(
    docs: Sequence[IndexedDocumentRow],
) -> list[KnowledgeFolderGroup]:
    """Organize indexed documents by their top-level folder.

    Named top-level folders appear first in case-insensitive alphabetical order,
    followed by root-level files (``"Root"``) if any exist.
    """
    buckets: dict[str, list[IndexedDocumentRow]] = {}
    for doc in docs:
        folder = doc.top_level_folder
        buckets.setdefault(folder, []).append(doc)

    groups: list[KnowledgeFolderGroup] = []
    ordered_keys = sorted(
        buckets.keys(),
        key=lambda name: (name == ROOT_FOLDER_LABEL, name.casefold()),
    )
    for folder_name in ordered_keys:
        folder_docs = sorted(
            buckets[folder_name],
            key=lambda d: (d.display_path.casefold(), d.path.casefold()),
        )
        issue_count = sum(1 for d in folder_docs if d.flag != "ok")
        groups.append(
            KnowledgeFolderGroup(
                name=folder_name,
                is_root=(folder_name == ROOT_FOLDER_LABEL),
                docs=tuple(folder_docs),
                issue_count=issue_count,
            )
        )
    return groups


@dataclass(frozen=True)
class KnowledgeStatusSnapshot:
    status: str = "idle"
    selected_root: str = ""
    indexed_root: str = ""
    last_success: str = ""
    detail: str = ""
    document_count: int = 0
    issue_count: int = 0
    issues: tuple[dict[str, Any], ...] = ()
    root_outdated: bool = False
    roots: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class RetrievalHitRow:
    section_id: int
    path: str
    heading: str
    location: str
    snippet: str
    body: str
    first_line: int
    last_line: int
    sha256_short: str = ""


def extract_match_snippet(body: str, query: str, *, max_chars: int = 220) -> str:
    """Build a concise explainable snippet centered around the first matching query term."""
    clean = " ".join(body.split())
    if len(clean) <= max_chars:
        return clean
    words = query_words(query)
    lower = clean.lower()
    pos = -1
    for w in words:
        idx = lower.find(w)
        if idx >= 0 and (pos < 0 or idx < pos):
            pos = idx
    if pos < 0:
        return clean[: max_chars - 1].rstrip() + "…"
    start = max(0, pos - max_chars // 3)
    end = min(len(clean), start + max_chars)
    prefix = "…" if start > 0 else ""
    suffix = "…" if end < len(clean) else ""
    return f"{prefix}{clean[start:end].strip()}{suffix}"


def load_knowledge_status_and_docs(
    state: State,
    knowledge: Knowledge | None = None,
    *,
    fallback_root: Path | None = None,
) -> tuple[KnowledgeStatusSnapshot, list[IndexedDocumentRow]]:
    """Read live Knowledge sync status and indexed documents directly from SQLite metadata."""
    kn = knowledge if knowledge is not None else Knowledge(state)
    info = kn.status(fallback=fallback_root)
    selected = str(info.get("selected_root") or "")
    indexed = str(info.get("indexed_root") or "")
    status = str(info.get("status") or "idle")
    roots = tuple(info.get("roots") or ())
    if status == "syncing":
        root_outdated = False
    elif len(roots) > 1:
        root_outdated = any(not bool(r.get("indexed", False)) for r in roots)
    else:
        root_outdated = bool(
            selected and indexed and normalize_root_key(selected) != normalize_root_key(indexed)
        )
    issues = tuple(info.get("issues") or ())
    issue_by_path = {str(item.get("path") or ""): item for item in issues}

    docs: list[IndexedDocumentRow] = []
    with state.transaction("BEGIN") as db:
        rows = db.execute(
            """SELECT f.path, f.sha256, f.parser,
                      (SELECT count(*) FROM knowledge_sections s
                       WHERE s.project=f.project AND s.path=f.path) AS section_count,
                      w.code AS warn_code, w.detail AS warn_detail
               FROM knowledge_files f
               LEFT JOIN knowledge_file_warnings w
                 ON w.project=f.project AND w.path=f.path
               WHERE f.project=?
               ORDER BY f.path COLLATE NOCASE""",
            (state.project,),
        ).fetchall()

        seen_paths: set[str] = set()
        for row in rows:
            path = str(row["path"])
            seen_paths.add(path)
            parser = int(row["parser"])
            suffix = Path(path).suffix.lower()
            expected_parser = parser_version(suffix)
            issue = issue_by_path.get(path)
            flag: RecordFlag = "ok"
            flag_detail = ""
            if issue is not None:
                flag = "warning"
                flag_detail = f"{issue.get('code', 'issue')}: {issue.get('detail', '')}"
            elif row["warn_code"]:
                flag = "warning"
                flag_detail = f"{row['warn_code']}: {row['warn_detail']}"
            elif parser < expected_parser:
                flag = "outdated"
                flag_detail = f"Parser v{parser} < v{expected_parser}"
            elif root_outdated:
                flag = "outdated"
                flag_detail = "Indexed from previous root folder"
            docs.append(
                IndexedDocumentRow(
                    path=path,
                    section_count=int(row["section_count"]),
                    parser_version=parser,
                    sha256_short=str(row["sha256"] or "")[:10],
                    flag=flag,
                    flag_detail=flag_detail,
                )
            )

        # Include unindexed files that have recorded Knowledge issues
        for path, issue in sorted(issue_by_path.items()):
            if path in seen_paths:
                continue
            docs.append(
                IndexedDocumentRow(
                    path=path,
                    section_count=0,
                    parser_version=0,
                    sha256_short="",
                    flag="warning",
                    flag_detail=f"{issue.get('code', 'issue')}: {issue.get('detail', '')}",
                )
            )

    docs.sort(
        key=lambda d: (
            d.top_level_folder == ROOT_FOLDER_LABEL,
            d.top_level_folder.casefold(),
            d.display_path.casefold(),
            d.path.casefold(),
        )
    )

    snap = KnowledgeStatusSnapshot(
        status=status,
        selected_root=selected,
        indexed_root=indexed,
        last_success=str(info.get("last_success") or ""),
        detail=str(info.get("detail") or ""),
        document_count=int(info.get("document_count") or 0),
        issue_count=len(issues),
        issues=issues,
        root_outdated=root_outdated,
        roots=roots,
    )
    return snap, docs


def run_knowledge_search(
    state: State,
    query: str,
    *,
    knowledge: Knowledge | None = None,
    limit: int = 20,
) -> list[RetrievalHitRow]:
    """Execute FTS5 search via Knowledge.search() and return provenance-rich hits."""
    q = query.strip()
    if not q:
        return []
    kn = knowledge if knowledge is not None else Knowledge(state)
    with state.transaction("BEGIN") as db:
        raw_hits = kn.search(db, q, limit=limit)
    results: list[RetrievalHitRow] = []
    for hit in raw_hits:
        first_line = int(hit.get("first_line") or 1)
        last_line = int(hit.get("last_line") or first_line)
        location = str(hit.get("location") or f"lines {first_line}–{last_line}")
        body = str(hit.get("body") or "")
        results.append(
            RetrievalHitRow(
                section_id=int(hit.get("id") or 0),
                path=str(hit.get("path") or ""),
                heading=str(hit.get("heading") or Path(str(hit.get("path") or "")).stem or "Section"),
                location=location,
                snippet=extract_match_snippet(body, q),
                body=body,
                first_line=first_line,
                last_line=last_line,
                sha256_short=str(hit.get("sha256") or "")[:10],
            )
        )
    return results


class RetrievalResultsModel(QAbstractListModel):
    """Virtualized list model for explainable Knowledge retrieval hits."""

    HIT_ROLE = int(Qt.ItemDataRole.UserRole) + 1
    SectionIdRole = int(Qt.ItemDataRole.UserRole) + 2
    PathRole = int(Qt.ItemDataRole.UserRole) + 3
    HeadingRole = int(Qt.ItemDataRole.UserRole) + 4
    LocationRole = int(Qt.ItemDataRole.UserRole) + 5
    SnippetRole = int(Qt.ItemDataRole.UserRole) + 6
    BodyRole = int(Qt.ItemDataRole.UserRole) + 7

    def __init__(self, parent: Any = None) -> None:
        super().__init__(parent)
        self._hits: list[RetrievalHitRow] = []

    def roleNames(self) -> dict[int, bytes]:  # type: ignore[override]
        return {
            int(Qt.ItemDataRole.DisplayRole): b"display",
            int(Qt.ItemDataRole.ToolTipRole): b"toolTip",
            self.SectionIdRole: b"sectionId",
            self.PathRole: b"docPath",
            self.HeadingRole: b"heading",
            self.LocationRole: b"location",
            self.SnippetRole: b"snippet",
            self.BodyRole: b"body",
        }

    def set_hits(self, hits: Sequence[RetrievalHitRow]) -> None:
        self.beginResetModel()
        self._hits = list(hits)
        self.endResetModel()

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self._hits)

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole) -> Any:
        if not index.isValid() or not (0 <= index.row() < len(self._hits)):
            return None
        hit = self._hits[index.row()]
        if role == Qt.ItemDataRole.DisplayRole:
            return f"{hit.path} · {hit.heading} ({hit.location})\n{hit.snippet}"
        if role == Qt.ItemDataRole.ToolTipRole:
            return f"File: {hit.path}\nSection: {hit.heading}\nLocation: {hit.location}\n\n{hit.body[:600]}"
        if role == self.HIT_ROLE:
            return hit
        if role == self.SectionIdRole:
            return hit.section_id
        if role == self.PathRole:
            return hit.path
        if role == self.HeadingRole:
            return hit.heading
        if role == self.LocationRole:
            return hit.location
        if role == self.SnippetRole:
            return hit.snippet
        if role == self.BodyRole:
            return hit.body
        return None


# ---------------------------------------------------------------------------
# 2. Persistent Memories & Preferences Model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MemoryRecordRow:
    key: str
    value: str
    status: Literal["active", "conflict", "forgotten"]
    flag: RecordFlag
    flag_detail: str
    authority: str
    source: str
    generation: int
    current_generation: int
    revision_count: int
    conflicting_values: tuple[str, ...] = ()
    history: tuple[dict[str, Any], ...] = ()


def load_memory_records(state: State, *, include_forgotten: bool = False) -> list[MemoryRecordRow]:
    """Load persistent memories & preferences via Memory(state).resolve(db, history=True).

    Flags conflicts directly from Memory.resolve() (`status == 'conflict'`) and
    outdated records strictly from sprint generation metadata (`generation < current_generation`).
    """
    mem = Memory(state)
    rows: list[MemoryRecordRow] = []
    with state.transaction("BEGIN") as db:
        sprint = state._sprint(db)
        current_gen = int(sprint["generation"])
        resolved = mem.resolve(db, history=True)

    for key, item in sorted(resolved.items()):
        status = str(item.get("status") or "active")
        if status == "forgotten" and not include_forgotten:
            continue
        history = tuple(item.get("history") or ())
        sources = item.get("sources") or []
        latest = sources[-1] if sources else (history[-1] if history else {})
        authority = str(latest.get("authority") or "")
        source = str(latest.get("source") or "")
        gen = int(latest.get("generation") or current_gen)

        if status == "conflict":
            # The competing values are the ones in force now, not those a later sprint already replaced.
            distinct_vals = tuple(
                dict.fromkeys(str(h.get("value") or "") for h in (sources or history) if h.get("value") is not None)
            )
            rows.append(
                MemoryRecordRow(
                    key=key,
                    value=" / ".join(distinct_vals[:3]) or "(conflicting values)",
                    status="conflict",
                    flag="conflict",
                    flag_detail=f"Conflict: {len(distinct_vals)} competing objective assertions",
                    authority="objective",
                    source=f"{len(sources or history)} assertions",
                    generation=gen,
                    current_generation=current_gen,
                    revision_count=len(history),
                    conflicting_values=distinct_vals,
                    history=history,
                )
            )
        elif status == "forgotten":
            rows.append(
                MemoryRecordRow(
                    key=key,
                    value="(deleted)",
                    status="forgotten",
                    flag="forgotten",
                    flag_detail="Explicitly forgotten",
                    authority=authority or "explicit",
                    source=source,
                    generation=gen,
                    current_generation=current_gen,
                    revision_count=len(history),
                    history=history,
                )
            )
        else:
            is_outdated = gen < current_gen
            flag: RecordFlag = "outdated" if is_outdated else "ok"
            flag_detail = (
                f"Outdated: recorded in sprint gen {gen} (current gen {current_gen})"
                if is_outdated
                else f"Active · {authority or 'recorded'}"
            )
            rows.append(
                MemoryRecordRow(
                    key=key,
                    value=str(latest.get("value") or ""),
                    status="active",
                    flag=flag,
                    flag_detail=flag_detail,
                    authority=authority,
                    source=source,
                    generation=gen,
                    current_generation=current_gen,
                    revision_count=len(history),
                    history=history,
                )
            )
    return rows


class MemoryRecordsModel(QAbstractTableModel):
    """Virtualized table model for persistent memories & preferences."""

    COLUMNS = ("Key", "Value", "Status", "Authority", "Source")
    RECORD_ROLE = int(Qt.ItemDataRole.UserRole) + 1
    KeyRole = int(Qt.ItemDataRole.UserRole) + 2
    ValueRole = int(Qt.ItemDataRole.UserRole) + 3
    StatusRole = int(Qt.ItemDataRole.UserRole) + 4
    FlagRole = int(Qt.ItemDataRole.UserRole) + 5
    FlagDetailRole = int(Qt.ItemDataRole.UserRole) + 6
    AuthorityRole = int(Qt.ItemDataRole.UserRole) + 7
    SourceRole = int(Qt.ItemDataRole.UserRole) + 8

    def __init__(self, parent: Any = None) -> None:
        super().__init__(parent)
        self._all: list[MemoryRecordRow] = []
        self._visible: list[MemoryRecordRow] = []
        self._query: str = ""
        self._only_flagged: bool = False

    def roleNames(self) -> dict[int, bytes]:  # type: ignore[override]
        return {
            int(Qt.ItemDataRole.DisplayRole): b"display",
            int(Qt.ItemDataRole.ToolTipRole): b"toolTip",
            self.KeyRole: b"memKey",
            self.ValueRole: b"memValue",
            self.StatusRole: b"status",
            self.FlagRole: b"flag",
            self.FlagDetailRole: b"flagDetail",
            self.AuthorityRole: b"authority",
            self.SourceRole: b"source",
        }

    def set_records(self, records: Sequence[MemoryRecordRow]) -> None:
        self._all = list(records)
        self._apply_filter()

    def set_filter(self, query: str = "", *, only_flagged: bool = False) -> None:
        self._query = query.strip().lower()
        self._only_flagged = only_flagged
        self._apply_filter()

    def _apply_filter(self) -> None:
        self.beginResetModel()
        out: list[MemoryRecordRow] = []
        for rec in self._all:
            if self._only_flagged and rec.flag not in ("conflict", "outdated"):
                continue
            if self._query:
                hay = f"{rec.key} {rec.value} {rec.source} {rec.flag_detail}".lower()
                if self._query not in hay:
                    continue
            out.append(rec)
        self._visible = out
        self.endResetModel()

    def all_records(self) -> list[MemoryRecordRow]:
        return list(self._all)

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self._visible)

    def columnCount(self, parent: QModelIndex = QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.COLUMNS)

    def headerData(
        self,
        section: int,
        orientation: Qt.Orientation,
        role: int = Qt.ItemDataRole.DisplayRole,
    ) -> Any:
        if role == Qt.ItemDataRole.DisplayRole and orientation == Qt.Orientation.Horizontal:
            if 0 <= section < len(self.COLUMNS):
                return self.COLUMNS[section]
        return None

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole) -> Any:
        if not index.isValid() or not (0 <= index.row() < len(self._visible)):
            return None
        rec = self._visible[index.row()]
        col = index.column()
        if role == Qt.ItemDataRole.DisplayRole:
            if col == 0:
                return rec.key
            if col == 1:
                return rec.value
            if col == 2:
                return {
                    "ok": "Active",
                    "conflict": "CONFLICT",
                    "outdated": "OUTDATED",
                    "forgotten": "Deleted",
                }.get(rec.flag, rec.flag)
            if col == 3:
                return rec.authority
            if col == 4:
                return rec.source
        if role == Qt.ItemDataRole.ToolTipRole:
            return f"{rec.key} = {rec.value}\n{rec.flag_detail}\nSource: {rec.source}\nRevisions: {rec.revision_count}"
        if role == self.RECORD_ROLE:
            return rec
        if role == self.KeyRole:
            return rec.key
        if role == self.ValueRole:
            return rec.value
        if role == self.StatusRole:
            return rec.status
        if role == self.FlagRole:
            return rec.flag
        if role == self.FlagDetailRole:
            return rec.flag_detail
        if role == self.AuthorityRole:
            return rec.authority
        if role == self.SourceRole:
            return rec.source
        return None


# ---------------------------------------------------------------------------
# 3. Active Turn Context Model
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 4. Conversation History Model (inside Knowledge & Memory Workspace)
# ---------------------------------------------------------------------------
