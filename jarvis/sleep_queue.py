"""Durable append-only SQLite queue for daytime memory capture and overnight sleep processing.

Daytime activity (eligible chat turns, inspected emails, changed files) appends lightweight rows here
with zero LLM calls. Consumers claim pending rows into 'processing', mark them 'done' or 'failed',
and roll unfinished rows back to 'pending' on cancellation or crash recovery.

Strict import boundary: this module must never import PySide6 or any GUI toolkit.
"""

from __future__ import annotations

import json
from collections.abc import Iterable

from .config import JarvisError


SLEEP_QUEUE_KINDS = ("turn", "email", "file", "thread")
SLEEP_QUEUE_STATUSES = ("pending", "processing", "done", "failed")

SLEEP_QUEUE_SCHEMA = """
CREATE TABLE IF NOT EXISTS sleep_queue (
    id INTEGER PRIMARY KEY,
    project TEXT NOT NULL REFERENCES projects(name),
    kind TEXT NOT NULL CHECK(kind IN ('turn','email','file','thread')),
    ref TEXT NOT NULL,
    task_id INTEGER,
    payload_json TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'pending' CHECK(status IN ('pending','processing','done','failed')),
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    processed_at TEXT,
    error TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS sleep_queue_pending_unique
    ON sleep_queue(project, kind, ref)
    WHERE status = 'pending';
CREATE INDEX IF NOT EXISTS sleep_queue_status
    ON sleep_queue(project, status, id);
"""


def _validate_kind(kind: str) -> str:
    if kind not in SLEEP_QUEUE_KINDS:
        raise JarvisError(f"Unknown sleep_queue kind {kind!r}.")
    return kind


def _validate_kinds(kinds: Iterable[str] | None) -> tuple[str, ...] | None:
    if kinds is None:
        return None
    normalized = tuple(_validate_kind(kind) for kind in kinds)
    if not normalized:
        raise JarvisError("sleep_queue kinds filter must not be empty.")
    return normalized


def _serialize_payload(payload: dict | None) -> str:
    if payload is None:
        return "{}"
    if not isinstance(payload, dict):
        raise JarvisError("sleep_queue payload must be a JSON object.")
    return json.dumps(payload, ensure_ascii=False, sort_keys=True)


def _decode_row(row) -> dict:
    item = dict(row)
    try:
        parsed = json.loads(item["payload_json"]) if item.get("payload_json") else {}
    except ValueError:
        parsed = {}
    item["payload"] = parsed if isinstance(parsed, dict) else {}
    return item


def enqueue_row(db, project: str, kind: str, ref: str, *, task_id: int | None = None,
                payload: dict | None = None) -> int:
    """Append a pending row inside an open write transaction, deduplicating by (project, kind, ref)."""
    _validate_kind(kind)
    ref_str = str(ref)
    if not ref_str:
        raise JarvisError("sleep_queue ref must be non-empty.")
    payload_json = _serialize_payload(payload)
    existing = db.execute(
        "SELECT id FROM sleep_queue WHERE project=? AND kind=? AND ref=? AND status='pending'",
        (project, kind, ref_str),
    ).fetchone()
    if existing is not None:
        db.execute(
            "UPDATE sleep_queue SET task_id=?, payload_json=? WHERE id=?",
            (task_id, payload_json, existing[0]),
        )
        return int(existing[0])
    cursor = db.execute(
        """INSERT INTO sleep_queue(project, kind, ref, task_id, payload_json, status)
           VALUES(?, ?, ?, ?, ?, 'pending')""",
        (project, kind, ref_str, task_id, payload_json),
    )
    return int(cursor.lastrowid)


def _release_ids_locked(db, project: str, row_ids: Iterable[int]) -> int:
    """Return 'processing' rows back to 'pending', dropping any superseded by a newer pending duplicate."""
    released = 0
    for row_id in row_ids:
        row = db.execute(
            "SELECT id, kind, ref FROM sleep_queue WHERE id=? AND project=? AND status='processing'",
            (row_id, project),
        ).fetchone()
        if row is None:
            continue
        duplicate = db.execute(
            "SELECT 1 FROM sleep_queue WHERE project=? AND kind=? AND ref=? AND status='pending' AND id<>?",
            (project, row["kind"], row["ref"], row["id"]),
        ).fetchone()
        if duplicate is not None:
            db.execute("DELETE FROM sleep_queue WHERE id=? AND project=?", (row["id"], project))
        else:
            db.execute(
                "UPDATE sleep_queue SET status='pending', processed_at=NULL, error=NULL "
                "WHERE id=? AND project=? AND status='processing'",
                (row["id"], project),
            )
            released += 1
    return released


class SleepQueue:
    """Project-scoped durable queue backed by the SQLite sleep_queue table."""

    def __init__(self, state):
        self.state = state

    def enqueue(self, kind: str, ref: str, *, task_id: int | None = None, payload: dict | None = None) -> int:
        """Append a pending item, deduplicating pending entries by (project, kind, ref)."""
        with self.state.transaction("BEGIN IMMEDIATE") as db:
            return enqueue_row(db, self.state.project, kind, ref, task_id=task_id, payload=payload)

    def pending_count(self, *, kinds: Iterable[str] | None = None) -> int:
        normalized = _validate_kinds(kinds)
        with self.state.transaction("BEGIN") as db:
            if normalized is None:
                row = db.execute(
                    "SELECT COUNT(*) FROM sleep_queue WHERE project=? AND status='pending'",
                    (self.state.project,),
                ).fetchone()
            else:
                placeholders = ",".join("?" for _ in normalized)
                row = db.execute(
                    f"SELECT COUNT(*) FROM sleep_queue WHERE project=? AND status='pending' "
                    f"AND kind IN ({placeholders})",
                    (self.state.project, *normalized),
                ).fetchone()
        return int(row[0]) if row is not None else 0

    def list_entries(self, *, status: str | None = None, kinds: Iterable[str] | None = None) -> list[dict]:
        if status is not None and status not in SLEEP_QUEUE_STATUSES:
            raise JarvisError(f"Unknown sleep_queue status {status!r}.")
        normalized = _validate_kinds(kinds)
        clauses = ["project=?"]
        params: list = [self.state.project]
        if status is not None:
            clauses.append("status=?")
            params.append(status)
        if normalized is not None:
            placeholders = ",".join("?" for _ in normalized)
            clauses.append(f"kind IN ({placeholders})")
            params.extend(normalized)
        query = f"SELECT * FROM sleep_queue WHERE {' AND '.join(clauses)} ORDER BY id ASC"
        with self.state.transaction("BEGIN") as db:
            return [_decode_row(row) for row in db.execute(query, params).fetchall()]

    def claim_pending(self, *, kinds: Iterable[str] | None = None, limit: int | None = None) -> list[dict]:
        """Atomically transition pending rows to 'processing' and return them in FIFO order."""
        normalized = _validate_kinds(kinds)
        clauses = ["project=?", "status='pending'"]
        params: list = [self.state.project]
        if normalized is not None:
            placeholders = ",".join("?" for _ in normalized)
            clauses.append(f"kind IN ({placeholders})")
            params.extend(normalized)
        sql = f"SELECT * FROM sleep_queue WHERE {' AND '.join(clauses)} ORDER BY id ASC"
        if limit is not None:
            if limit <= 0:
                return []
            sql += " LIMIT ?"
            params.append(int(limit))
        with self.state.transaction("BEGIN IMMEDIATE") as db:
            rows = db.execute(sql, params).fetchall()
            if not rows:
                return []
            ids = [int(row["id"]) for row in rows]
            placeholders = ",".join("?" for _ in ids)
            db.execute(
                f"UPDATE sleep_queue SET status='processing', error=NULL "
                f"WHERE project=? AND id IN ({placeholders})",
                (self.state.project, *ids),
            )
            claimed = []
            for row in rows:
                item = _decode_row(row)
                item["status"] = "processing"
                item["error"] = None
                claimed.append(item)
            return claimed

    def mark_done(self, row_id: int) -> None:
        with self.state.transaction("BEGIN IMMEDIATE") as db:
            db.execute(
                "UPDATE sleep_queue SET status='done', processed_at=CURRENT_TIMESTAMP, error=NULL "
                "WHERE id=? AND project=?",
                (int(row_id), self.state.project),
            )

    def mark_failed(self, row_id: int, error: str) -> None:
        with self.state.transaction("BEGIN IMMEDIATE") as db:
            db.execute(
                "UPDATE sleep_queue SET status='failed', processed_at=CURRENT_TIMESTAMP, error=? "
                "WHERE id=? AND project=?",
                (str(error), int(row_id), self.state.project),
            )

    def release_to_pending(self, row_ids: Iterable[int]) -> int:
        """Return unfinished 'processing' rows to 'pending' (e.g., when a flush is canceled)."""
        ids = [int(row_id) for row_id in row_ids]
        if not ids:
            return 0
        with self.state.transaction("BEGIN IMMEDIATE") as db:
            return _release_ids_locked(db, self.state.project, ids)

    def recover_processing(self, *, kinds: Iterable[str] | None = None) -> int:
        """Return orphaned 'processing' rows (e.g., after a crash) back to 'pending'."""
        normalized = _validate_kinds(kinds)
        with self.state.transaction("BEGIN IMMEDIATE") as db:
            if normalized is None:
                rows = db.execute(
                    "SELECT id FROM sleep_queue WHERE project=? AND status='processing' ORDER BY id ASC",
                    (self.state.project,),
                ).fetchall()
            else:
                placeholders = ",".join("?" for _ in normalized)
                rows = db.execute(
                    f"SELECT id FROM sleep_queue WHERE project=? AND status='processing' "
                    f"AND kind IN ({placeholders}) ORDER BY id ASC",
                    (self.state.project, *normalized),
                ).fetchall()
            return _release_ids_locked(db, self.state.project, (int(row["id"]) for row in rows))


def enqueue_episode(state, kind: str, ref: str, content_hash_hex: str, *,
                    task_id: int | None = None, extra: dict | None = None) -> int:
    """Append a lightweight episode pointer (ref + content_hash only, never raw untrusted bodies)."""
    payload = {"content_hash": str(content_hash_hex)}
    if extra:
        payload.update(extra)
    return SleepQueue(state).enqueue(kind, ref, task_id=task_id, payload=payload)
