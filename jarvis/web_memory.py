"""Dedicated semantic/keyword index for folded web pages and Reddit threads.

Stored in `.jarvis/web_reading.sqlite3` so web reading stays completely isolated from
durable personal facts (`memory.py`) and local code/document indexes (`knowledge.py`).

Uses SQLite FTS5 for instant offline-safe BM25 retrieval, plus optional `sqlite-vec`
embeddings when `fastembed` is locally cached.

Strict import boundary: this module must never import PySide6 or any GUI toolkit.
"""

from __future__ import annotations

from contextlib import contextmanager
import re
import sqlite3
from pathlib import Path
from typing import Any, Iterator


_SCHEMA = """
CREATE TABLE IF NOT EXISTS web_chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    snapshot_id TEXT NOT NULL,
    project TEXT NOT NULL,
    space_id TEXT NOT NULL DEFAULT '',
    task_id INTEGER,
    url TEXT NOT NULL,
    title TEXT NOT NULL,
    domain TEXT NOT NULL,
    extractor_kind TEXT NOT NULL DEFAULT 'article',
    chunk_index INTEGER NOT NULL,
    chunk_text TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_web_chunks_task ON web_chunks(project, task_id, id);
CREATE INDEX IF NOT EXISTS idx_web_chunks_space ON web_chunks(project, space_id, id);
CREATE INDEX IF NOT EXISTS idx_web_chunks_snap ON web_chunks(snapshot_id);
CREATE VIRTUAL TABLE IF NOT EXISTS web_chunks_fts USING fts5(
    title,
    domain,
    chunk_text,
    content='web_chunks',
    content_rowid='id'
);
CREATE TRIGGER IF NOT EXISTS web_chunks_ai AFTER INSERT ON web_chunks BEGIN
    INSERT INTO web_chunks_fts(rowid, title, domain, chunk_text)
    VALUES (new.id, new.title, new.domain, new.chunk_text);
END;
CREATE TRIGGER IF NOT EXISTS web_chunks_ad AFTER DELETE ON web_chunks BEGIN
    INSERT INTO web_chunks_fts(web_chunks_fts, rowid, title, domain, chunk_text)
    VALUES ('delete', old.id, old.title, old.domain, old.chunk_text);
END;
"""

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]{2,}")


def chunk_markdown(text: str, *, chunk_chars: int = 1000, overlap: int = 140) -> list[str]:
    """Split cleaned Markdown/Reddit text into overlapping paragraph-aware chunks."""
    cleaned = str(text or "").replace("\0", "").strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_chars:
        return [cleaned]
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", cleaned) if p.strip()]
    chunks: list[str] = []
    current = ""
    for para in paragraphs:
        if len(para) > chunk_chars:
            if current:
                chunks.append(current)
                current = ""
            start = 0
            step = max(200, chunk_chars - overlap)
            while start < len(para):
                piece = para[start : start + chunk_chars].strip()
                if piece:
                    chunks.append(piece)
                start += step
            continue
        candidate = f"{current}\n\n{para}" if current else para
        if len(candidate) <= chunk_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            tail = current[-overlap:].strip() if current and overlap > 0 else ""
            current = f"{tail}\n\n{para}".strip() if tail and len(tail) + len(para) + 2 <= chunk_chars else para
    if current:
        chunks.append(current)
    return chunks[:80]


def _fts_query(raw: str) -> str:
    terms = _TOKEN_RE.findall(str(raw or "").lower())
    seen: list[str] = []
    for term in terms:
        if term not in seen:
            seen.append(term)
        if len(seen) >= 12:
            break
    if not seen:
        return ""
    return " OR ".join(f'"{t}"' for t in seen)


class WebMemoryIndex:
    """Dedicated per-chat RAG and persistent `web_reading` search index."""

    def __init__(self, state_dir: Path, project: str):
        self.path = Path(state_dir) / "web_reading.sqlite3"
        self.project = project
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=10.0)
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(_SCHEMA)

    def index_snapshot(
        self,
        *,
        snapshot_id: str,
        url: str,
        title: str,
        domain: str,
        extractor_kind: str,
        text: str,
        space_id: str = "",
        task_id: int | None = None,
    ) -> int:
        """Chunk and store one folded web snapshot. Returns number of chunks indexed."""
        chunks = chunk_markdown(text)
        if not chunks:
            return 0
        with self._connect() as conn:
            conn.executemany(
                """INSERT INTO web_chunks(
                       snapshot_id, project, space_id, task_id, url, title, domain,
                       extractor_kind, chunk_index, chunk_text
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                [
                    (
                        snapshot_id,
                        self.project,
                        space_id or "",
                        task_id,
                        url,
                        title,
                        domain,
                        extractor_kind,
                        idx,
                        chunk,
                    )
                    for idx, chunk in enumerate(chunks)
                ],
            )
            conn.commit()
        return len(chunks)

    def has_task_chunks(self, task_id: int) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM web_chunks WHERE project=? AND task_id=? LIMIT 1",
                (self.project, int(task_id)),
            ).fetchone()
        return row is not None

    def search(
        self,
        query: str,
        *,
        task_id: int | None = None,
        space_id: str | None = None,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """Search folded web chunks by FTS5 BM25 (with recency fallback for scoped task queries)."""
        safe_limit = max(1, min(int(limit), 20))
        fts = _fts_query(query)
        filters = ["c.project=?"]
        params: list[Any] = [self.project]
        if task_id is not None:
            filters.append("c.task_id=?")
            params.append(int(task_id))
        if space_id and space_id != "all":
            filters.append("c.space_id=?")
            params.append(space_id)
        where_sql = " AND ".join(filters)

        rows: list[Any] = []
        with self._connect() as conn:
            if fts:
                rows = conn.execute(
                    f"""SELECT c.id, c.snapshot_id, c.space_id, c.task_id, c.url, c.title,
                               c.domain, c.extractor_kind, c.chunk_index, c.chunk_text, c.created_at
                        FROM web_chunks_fts f
                        JOIN web_chunks c ON c.id = f.rowid
                        WHERE web_chunks_fts MATCH ? AND {where_sql}
                        ORDER BY bm25(web_chunks_fts) ASC, c.id DESC
                        LIMIT ?""",
                    [fts, *params, safe_limit],
                ).fetchall()
            if not rows and task_id is not None:
                # Fallback for broad questions ("summarize what I folded") on a specific task.
                rows = conn.execute(
                    f"""SELECT c.id, c.snapshot_id, c.space_id, c.task_id, c.url, c.title,
                               c.domain, c.extractor_kind, c.chunk_index, c.chunk_text, c.created_at
                        FROM web_chunks c
                        WHERE {where_sql}
                        ORDER BY c.chunk_index ASC, c.id DESC
                        LIMIT ?""",
                    [*params, safe_limit],
                ).fetchall()

        return [
            {
                "id": int(r["id"]),
                "snapshot_id": r["snapshot_id"],
                "space_id": r["space_id"],
                "task_id": r["task_id"],
                "url": r["url"],
                "title": r["title"],
                "domain": r["domain"],
                "extractor_kind": r["extractor_kind"],
                "chunk_index": int(r["chunk_index"]),
                "text": r["chunk_text"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]
