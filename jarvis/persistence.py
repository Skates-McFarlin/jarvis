"""Atomic file writes and versioned schema migrations with a backup and rollback.

Strict import boundary: this module must never import PySide6 or any GUI toolkit.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
from tempfile import NamedTemporaryFile
from typing import Any, Callable, Sequence
import uuid

from .errors import PersistenceError
from .memory import SCHEMA as MEMORY_SCHEMA


CURRENT_SQLITE_SCHEMA_VERSION = 6


PHASE1_CORE_SCHEMA = """
CREATE TABLE IF NOT EXISTS projects (
    name TEXT PRIMARY KEY, generation INTEGER NOT NULL DEFAULT 1,
    completed INTEGER NOT NULL DEFAULT 0 CHECK(completed BETWEEN 0 AND 2)
);
CREATE TABLE IF NOT EXISTS tasks (
    id INTEGER PRIMARY KEY, project TEXT NOT NULL REFERENCES projects(name),
    role TEXT NOT NULL, goal TEXT NOT NULL, state TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'active' CHECK(status IN ('active','waiting','completed','canceled')),
    source_id INTEGER REFERENCES tasks(id), revision INTEGER NOT NULL DEFAULT 0,
    completed_generation INTEGER
);
CREATE TABLE IF NOT EXISTS turns (
    id INTEGER PRIMARY KEY, task_id INTEGER NOT NULL REFERENCES tasks(id),
    generation INTEGER NOT NULL, user_text TEXT NOT NULL, final_text TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS recent_turns ON turns(task_id, generation, id);
CREATE TABLE IF NOT EXISTS desktop_references (
    turn_id INTEGER PRIMARY KEY REFERENCES turns(id),
    links TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS tool_events (
    id INTEGER PRIMARY KEY, task_id INTEGER NOT NULL REFERENCES tasks(id),
    attempt TEXT NOT NULL, time TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    stage TEXT NOT NULL, channel TEXT NOT NULL, names TEXT NOT NULL, code TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS task_tool_events ON tool_events(task_id, id);
CREATE TABLE IF NOT EXISTS screen_events (
    id INTEGER PRIMARY KEY, project TEXT NOT NULL REFERENCES projects(name), task_id INTEGER REFERENCES tasks(id),
    time TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, target TEXT NOT NULL, capture_mode TEXT NOT NULL,
    status TEXT NOT NULL, source TEXT NOT NULL, ocr_status TEXT NOT NULL, vision_status TEXT NOT NULL,
    elapsed_ms INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS project_screen_events ON screen_events(project, id);
CREATE TABLE IF NOT EXISTS tool_writes (
    task_id INTEGER NOT NULL REFERENCES tasks(id), intent TEXT NOT NULL,
    fingerprint TEXT NOT NULL, receipt TEXT,
    PRIMARY KEY (task_id, intent)
);
"""


V2_HARDENING_SCHEMA = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    applied_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS project_metadata (
    project TEXT PRIMARY KEY REFERENCES projects(name),
    schema_version INTEGER NOT NULL DEFAULT 2,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    metadata TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS permission_records (
    request_id TEXT PRIMARY KEY,
    project TEXT NOT NULL REFERENCES projects(name),
    task_id INTEGER REFERENCES tasks(id),
    run_id TEXT NOT NULL,
    tool TEXT NOT NULL,
    summary TEXT NOT NULL,
    decision TEXT NOT NULL CHECK(decision IN ('pending','approved','denied','canceled')),
    reason TEXT NOT NULL DEFAULT '',
    idempotency_key TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    resolved_at TEXT
);
CREATE INDEX IF NOT EXISTS project_permissions_run ON permission_records(project, run_id);
CREATE INDEX IF NOT EXISTS project_permissions_idem ON permission_records(project, idempotency_key);
CREATE TABLE IF NOT EXISTS workflow_runs (
    run_id TEXT PRIMARY KEY,
    turn_id TEXT NOT NULL,
    project TEXT NOT NULL REFERENCES projects(name),
    task_id INTEGER REFERENCES tasks(id),
    kind TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN (
        'running','awaiting_approval','completed','canceled','failed','interrupted','resumed'
    )),
    resumable INTEGER NOT NULL DEFAULT 0 CHECK(resumable IN (0, 1)),
    idempotent INTEGER NOT NULL DEFAULT 1 CHECK(idempotent IN (0, 1)),
    side_effect_committed INTEGER NOT NULL DEFAULT 0 CHECK(side_effect_committed IN (0, 1)),
    checkpoint TEXT NOT NULL DEFAULT '{}',
    error_code TEXT,
    error_message TEXT,
    started_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    finished_at TEXT
);
CREATE INDEX IF NOT EXISTS project_workflow_runs_status ON workflow_runs(project, status, started_at);
CREATE TABLE IF NOT EXISTS error_events (
    id INTEGER PRIMARY KEY,
    project TEXT NOT NULL REFERENCES projects(name),
    task_id INTEGER REFERENCES tasks(id),
    run_id TEXT,
    turn_id TEXT,
    code TEXT NOT NULL,
    user_message TEXT NOT NULL,
    detail TEXT NOT NULL DEFAULT '',
    recoverable INTEGER NOT NULL DEFAULT 1 CHECK(recoverable IN (0, 1)),
    category TEXT NOT NULL DEFAULT 'runtime',
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS project_error_events ON error_events(project, id);
"""


V3_DURABLE_RUNS_SCHEMA = """
ALTER TABLE workflow_runs ADD COLUMN owner TEXT;
ALTER TABLE workflow_runs ADD COLUMN durable INTEGER NOT NULL DEFAULT 0 CHECK(durable IN (0, 1));
ALTER TABLE workflow_runs ADD COLUMN dismissed INTEGER NOT NULL DEFAULT 0 CHECK(dismissed IN (0, 1));
ALTER TABLE permission_records ADD COLUMN details TEXT NOT NULL DEFAULT '';
ALTER TABLE permission_records ADD COLUMN fingerprint TEXT;
CREATE TABLE run_events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    project TEXT NOT NULL REFERENCES projects(name),
    run_id TEXT NOT NULL,
    turn_id TEXT NOT NULL,
    type TEXT NOT NULL,
    payload TEXT NOT NULL DEFAULT '{}',
    origin TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX run_events_run ON run_events(run_id, seq);
CREATE TABLE run_steps (
    run_id TEXT NOT NULL REFERENCES workflow_runs(run_id),
    key TEXT NOT NULL,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (run_id, key)
);
UPDATE workflow_runs SET dismissed=1 WHERE status='interrupted';
UPDATE project_metadata SET schema_version=3, updated_at=CURRENT_TIMESTAMP;
"""


V4_EDITABLE_APPROVALS_SCHEMA = """
ALTER TABLE permission_records ADD COLUMN artifact TEXT;
ALTER TABLE permission_records ADD COLUMN changes TEXT;
UPDATE project_metadata SET schema_version=4, updated_at=CURRENT_TIMESTAMP;
"""


V6_SPATIAL_BOARD_SCHEMA = """
CREATE TABLE IF NOT EXISTS spaces (
    id TEXT PRIMARY KEY,
    project TEXT NOT NULL REFERENCES projects(name),
    name TEXT NOT NULL,
    icon TEXT NOT NULL DEFAULT 'folder',
    accent TEXT NOT NULL DEFAULT '#3B82F6',
    sort_order INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_spaces_project ON spaces(project, sort_order, created_at);
CREATE TABLE IF NOT EXISTS space_folders (
    space_id TEXT NOT NULL REFERENCES spaces(id) ON DELETE CASCADE,
    folder_path TEXT NOT NULL,
    added_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (space_id, folder_path)
);
CREATE TABLE IF NOT EXISTS web_snapshots (
    id TEXT PRIMARY KEY,
    project TEXT NOT NULL REFERENCES projects(name),
    url TEXT NOT NULL,
    title TEXT NOT NULL,
    domain TEXT NOT NULL,
    extractor_kind TEXT NOT NULL DEFAULT 'article',
    clean_markdown TEXT NOT NULL,
    selection_text TEXT NOT NULL DEFAULT '',
    token_estimate INTEGER NOT NULL DEFAULT 0,
    captured_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_web_snapshots_project ON web_snapshots(project, captured_at);
CREATE TABLE IF NOT EXISTS board_cards (
    id TEXT PRIMARY KEY,
    project TEXT NOT NULL REFERENCES projects(name),
    space_id TEXT NOT NULL REFERENCES spaces(id) ON DELETE CASCADE,
    kind TEXT NOT NULL CHECK(kind IN ('project','reddit','web','brief','note')),
    title TEXT NOT NULL,
    subtitle TEXT NOT NULL DEFAULT '',
    summary_md TEXT NOT NULL DEFAULT '',
    source_url TEXT NOT NULL DEFAULT '',
    source_domain TEXT NOT NULL DEFAULT '',
    thumbnail_url TEXT NOT NULL DEFAULT '',
    snapshot_id TEXT REFERENCES web_snapshots(id) ON DELETE SET NULL,
    task_id INTEGER REFERENCES tasks(id) ON DELETE SET NULL,
    payload_json TEXT NOT NULL DEFAULT '{}',
    pinned INTEGER NOT NULL DEFAULT 0 CHECK(pinned IN (0, 1)),
    archived INTEGER NOT NULL DEFAULT 0 CHECK(archived IN (0, 1)),
    sort_order INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_board_cards_space ON board_cards(project, space_id, archived, pinned, sort_order, updated_at);
UPDATE project_metadata SET schema_version=6, updated_at=CURRENT_TIMESTAMP;
"""


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def atomic_write_bytes(path: Path, data: bytes) -> Path:
    """Atomically write bytes to path using a same-directory temp file, fsync, and os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="wb",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
        tmp_path = None
        return target
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def atomic_write_text(path: Path, text: str, *, encoding: str = "utf-8") -> Path:
    return atomic_write_bytes(path, text.encode(encoding))


def atomic_write_json(path: Path, payload: Any, *, indent: int = 2) -> Path:
    serialized = json.dumps(payload, ensure_ascii=False, indent=indent)
    return atomic_write_text(path, serialized, encoding="utf-8")


@dataclass(frozen=True)
class MigrationStep:
    version: int
    name: str
    apply: Callable[[sqlite3.Connection], None]


@dataclass(frozen=True)
class MigrationReport:
    from_version: int
    to_version: int
    applied: tuple[str, ...]
    backup_path: Path | None = None


def _exec_sql_script(db: sqlite3.Connection, sql: str) -> None:
    """Execute multi-statement SQL inside an active transaction without executescript's implicit COMMIT."""
    buffer: list[str] = []
    for line in sql.splitlines(keepends=True):
        buffer.append(line)
        candidate = "".join(buffer)
        if sqlite3.complete_statement(candidate):
            statement = candidate.strip()
            if statement:
                db.execute(statement)
            buffer.clear()
    remainder = "".join(buffer).strip()
    if remainder:
        db.execute(remainder)


def _apply_v1_phase1_baseline(db: sqlite3.Connection) -> None:
    _exec_sql_script(db, PHASE1_CORE_SCHEMA + MEMORY_SCHEMA)


def _apply_v2_hardening(db: sqlite3.Connection) -> None:
    _exec_sql_script(db, V2_HARDENING_SCHEMA)
    # Backfill project_metadata for any existing Phase 1 projects.
    db.execute(
        """INSERT OR IGNORE INTO project_metadata(project, schema_version, metadata)
           SELECT name, 2, '{}' FROM projects"""
    )


def _apply_v3_durable_runs(db: sqlite3.Connection) -> None:
    _exec_sql_script(db, V3_DURABLE_RUNS_SCHEMA)


def _apply_v4_editable_approvals(db: sqlite3.Connection) -> None:
    _exec_sql_script(db, V4_EDITABLE_APPROVALS_SCHEMA)


# Saved turns that show outside content, with the name of their source. Files, mail and lists are known by the note
# that leads their text, and web and knowledge answers by their links.
_EARLIER_SOURCES = """
INSERT OR IGNORE INTO tainted_turns
SELECT later.id, group_concat(DISTINCT source.label) FROM turns AS later JOIN (
    SELECT turns.id, turns.task_id, CASE
        WHEN tool_turns.turn_id IS NULL THEN CASE
            WHEN links LIKE '%"local": true%' THEN 'document'
            WHEN links LIKE '%"local": false, "diff"%' THEN 'file'
            WHEN links LIKE '%"local": false%' THEN 'web' END
        WHEN final_text LIKE '[Jarvis ran email_search:%' OR final_text LIKE '[Jarvis ran email_read:%'
            OR final_text LIKE '[Jarvis ran email_exclusions:%' THEN 'email'
        WHEN final_text LIKE '[Jarvis ran draft_read: read %.csv:%' THEN 'list'
        WHEN final_text LIKE '[Jarvis ran draft_read:%' OR final_text LIKE '[Jarvis ran file_read:%' THEN 'file'
    END AS label
    FROM turns LEFT JOIN tool_turns ON tool_turns.turn_id=turns.id
    LEFT JOIN desktop_references ON desktop_references.turn_id=turns.id
) AS source ON source.task_id=later.task_id AND source.id<=later.id
WHERE source.label IS NOT NULL GROUP BY later.id
"""


def mark_earlier_turns(db: sqlite3.Connection) -> None:
    """Mark turns saved before their source was recorded, and every later turn in the same chat."""
    db.execute(_EARLIER_SOURCES)


def _apply_v5_mark_outside_content(db: sqlite3.Connection) -> None:
    # A database without the table is marked when State creates it.
    if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='tainted_turns'").fetchone() is not None:
        mark_earlier_turns(db)
    db.execute("UPDATE project_metadata SET schema_version = 5")


def _apply_v6_spatial_board(db: sqlite3.Connection) -> None:
    _exec_sql_script(db, V6_SPATIAL_BOARD_SCHEMA)


DEFAULT_SQLITE_MIGRATIONS: tuple[MigrationStep, ...] = (
    MigrationStep(1, "v1_phase1_baseline", _apply_v1_phase1_baseline),
    MigrationStep(2, "v2_hardening_metadata_permissions_recovery", _apply_v2_hardening),
    MigrationStep(3, "v3_durable_runs_events_steps", _apply_v3_durable_runs),
    MigrationStep(4, "v4_editable_approvals", _apply_v4_editable_approvals),
    MigrationStep(5, "v5_mark_outside_content", _apply_v5_mark_outside_content),
    MigrationStep(6, "v6_spatial_board", _apply_v6_spatial_board),
)


def backup_sqlite(db_path: Path, from_version: int) -> Path:
    """Create a consistent SQLite backup copy (including WAL frames) before migrating."""
    db_path = Path(db_path)
    backup_path = db_path.parent / f"{db_path.name}.bak.v{from_version}.{_utc_stamp()}"
    tmp_path = db_path.parent / f".{backup_path.name}.{uuid.uuid4().hex}.tmp"
    src = sqlite3.connect(db_path, timeout=5)
    dst = sqlite3.connect(tmp_path, timeout=5)
    try:
        src.backup(dst)
        dst.commit()
    except BaseException:
        dst.close()
        src.close()
        tmp_path.unlink(missing_ok=True)
        raise
    dst.close()
    src.close()
    try:
        # Two processes can migrate at the same instant. The first backup is the one from before the migration.
        os.rename(tmp_path, backup_path)
    except OSError:
        tmp_path.unlink(missing_ok=True)
        if not backup_path.exists():
            raise
    return backup_path


def _check_sqlite_integrity(db: sqlite3.Connection) -> None:
    try:
        row = db.execute("PRAGMA quick_check").fetchone()
    except sqlite3.DatabaseError as exc:
        raise PersistenceError(
            "database_corrupt",
            "The local Jarvis database is corrupted and cannot be opened safely.",
            detail=str(exc),
            recoverable=False,
        ) from exc
    if row is None or str(row[0]).lower() != "ok":
        raise PersistenceError(
            "database_corrupt",
            "The local Jarvis database failed integrity verification.",
            detail=str(row[0] if row else "empty quick_check result"),
            recoverable=False,
        )


def migrate_sqlite(
    db_path: Path,
    *,
    migrations: Sequence[MigrationStep] = DEFAULT_SQLITE_MIGRATIONS,
    target_version: int | None = None,
) -> MigrationReport:
    """Run versioned SQLite migrations in place, all of them or none.

    The backup is for the user. It is never copied back here, because another process may have saved to the database
    since it was made.
    """
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(migrations, key=lambda step: step.version)
    resolved_target = target_version if target_version is not None else (
        ordered[-1].version if ordered else CURRENT_SQLITE_SCHEMA_VERSION
    )

    existed_nonempty = db_path.exists() and db_path.stat().st_size > 0
    try:
        probe = sqlite3.connect(db_path, timeout=5, isolation_level=None)
    except sqlite3.DatabaseError as exc:
        raise PersistenceError(
            "database_corrupt",
            "The local Jarvis database could not be opened.",
            detail=str(exc),
            recoverable=False,
        ) from exc

    try:
        if existed_nonempty:
            _check_sqlite_integrity(probe)
        current_version = int(probe.execute("PRAGMA user_version").fetchone()[0])
    except PersistenceError:
        probe.close()
        raise
    except sqlite3.DatabaseError as exc:
        probe.close()
        raise PersistenceError(
            "database_corrupt",
            "The local Jarvis database header is unreadable or corrupted.",
            detail=str(exc),
            recoverable=False,
        ) from exc
    finally:
        try:
            probe.close()
        except Exception:
            pass

    if current_version > resolved_target:
        raise PersistenceError(
            "schema_version_unsupported",
            f"Database schema version {current_version} is newer than this version of Jarvis (v{resolved_target}).",
            detail=f"db_version={current_version}, supported={resolved_target}",
            recoverable=False,
        )

    pending = [step for step in ordered if current_version < step.version <= resolved_target]
    if not pending:
        db = sqlite3.connect(db_path, timeout=5, isolation_level=None)
        try:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA foreign_keys=ON")
        finally:
            db.close()
        return MigrationReport(current_version, current_version, (), None)

    backup_path: Path | None = None
    if existed_nonempty:
        backup_path = backup_sqlite(db_path, current_version)

    applied: list[str] = []
    db = sqlite3.connect(db_path, timeout=5, isolation_level=None)
    try:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("BEGIN IMMEDIATE")
        # The window and a scheduled job can open the database together. The other one may have migrated it by now.
        version = int(db.execute("PRAGMA user_version").fetchone()[0])
        for step in pending:
            if version >= step.version:
                continue
            step.apply(db)
            has_table = db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='schema_migrations'"
            ).fetchone()
            if has_table is not None:
                db.execute(
                    "INSERT OR REPLACE INTO schema_migrations(version, name) VALUES (?, ?)",
                    (step.version, step.name),
                )
            db.execute(f"PRAGMA user_version = {int(step.version)}")
            applied.append(step.name)
        db.execute("COMMIT")
    except BaseException as exc:
        # Closing the connection below rolls back the open transaction.
        if isinstance(exc, PersistenceError):
            raise
        raise PersistenceError(
            "migration_failed",
            "Database schema migration failed and was rolled back to the previous state.",
            detail=f"{type(exc).__name__}: {exc}",
            recoverable=False,
            backup_path=str(backup_path) if backup_path else None,
        ) from exc
    finally:
        try:
            db.close()
        except Exception:
            pass

    return MigrationReport(
        from_version=current_version,
        to_version=resolved_target,
        applied=tuple(applied),
        backup_path=backup_path,
    )
