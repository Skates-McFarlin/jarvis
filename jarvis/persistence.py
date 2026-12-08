"""Atomic file writes and versioned schema migrations with backup/rollback.

Strict import boundary: this module must never import PySide6 or any GUI toolkit.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sqlite3
from tempfile import NamedTemporaryFile
from typing import Any, Callable, Sequence

from .errors import PersistenceError
from .memory import SCHEMA as MEMORY_SCHEMA


CURRENT_SQLITE_SCHEMA_VERSION = 2
CURRENT_SETTINGS_SCHEMA_VERSION = 2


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


DEFAULT_SQLITE_MIGRATIONS: tuple[MigrationStep, ...] = (
    MigrationStep(1, "v1_phase1_baseline", _apply_v1_phase1_baseline),
    MigrationStep(2, "v2_hardening_metadata_permissions_recovery", _apply_v2_hardening),
)


def _remove_wal_sidecars(db_path: Path) -> None:
    for suffix in ("-wal", "-shm", "-journal"):
        sidecar = Path(f"{db_path}{suffix}")
        try:
            sidecar.unlink(missing_ok=True)
        except OSError:
            pass


def backup_sqlite(db_path: Path, from_version: int) -> Path:
    """Create a consistent SQLite backup copy (including WAL frames) before migrating."""
    db_path = Path(db_path)
    backup_path = db_path.parent / f"{db_path.name}.bak.v{from_version}.{_utc_stamp()}"
    tmp_path = db_path.parent / f".{backup_path.name}.tmp"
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
    os.replace(tmp_path, backup_path)
    return backup_path


def restore_sqlite_backup(db_path: Path, backup_path: Path) -> None:
    """Atomically restore db_path from backup_path and clean up stale WAL sidecars."""
    db_path = Path(db_path)
    backup_path = Path(backup_path)
    tmp_path = db_path.parent / f".{db_path.name}.restore.{_utc_stamp()}.tmp"
    try:
        shutil.copy2(backup_path, tmp_path)
        with tmp_path.open("r+b") as handle:
            os.fsync(handle.fileno())
        _remove_wal_sidecars(db_path)
        os.replace(tmp_path, db_path)
        _remove_wal_sidecars(db_path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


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
    """Run versioned SQLite migrations in place with backup and automatic rollback on failure."""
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
        for step in pending:
            db.execute("BEGIN IMMEDIATE")
            try:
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
                db.execute("COMMIT")
                applied.append(step.name)
            except BaseException:
                try:
                    if db.in_transaction:
                        db.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise
    except BaseException as exc:
        try:
            db.close()
        except Exception:
            pass
        if backup_path is not None and backup_path.exists():
            restore_sqlite_backup(db_path, backup_path)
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


def migrate_json_file(
    path: Path,
    *,
    target_version: int,
    migrations: dict[int, Callable[[dict[str, Any]], dict[str, Any]]],
    default_factory: Callable[[], dict[str, Any]] = dict,
) -> tuple[dict[str, Any], Path | None]:
    """Load and migrate a versioned JSON file atomically with backup/rollback on failure."""
    target = Path(path)
    if not target.exists():
        data = default_factory()
        data["schema_version"] = target_version
        return data, None

    try:
        raw_text = target.read_text(encoding="utf-8")
        parsed = json.loads(raw_text)
    except (OSError, ValueError) as exc:
        corrupt_backup = target.parent / f"{target.name}.corrupt.{_utc_stamp()}"
        try:
            shutil.copy2(target, corrupt_backup)
        except OSError:
            corrupt_backup = None
        raise PersistenceError(
            "corrupt_json",
            f"The settings file {target.name} is corrupted and could not be loaded.",
            detail=str(exc),
            recoverable=True,
            backup_path=str(corrupt_backup) if corrupt_backup else None,
        ) from exc

    if not isinstance(parsed, dict):
        corrupt_backup = target.parent / f"{target.name}.corrupt.{_utc_stamp()}"
        try:
            shutil.copy2(target, corrupt_backup)
        except OSError:
            corrupt_backup = None
        raise PersistenceError(
            "corrupt_json",
            f"The settings file {target.name} has an invalid top-level format.",
            detail=f"Expected JSON object, got {type(parsed).__name__}",
            recoverable=True,
            backup_path=str(corrupt_backup) if corrupt_backup else None,
        )

    current_version = parsed.get("schema_version", 1)
    if type(current_version) is not int or current_version < 1:
        raise PersistenceError(
            "corrupt_json",
            f"The settings file {target.name} has an invalid schema_version.",
            detail=f"schema_version={current_version!r}",
            recoverable=True,
        )
    if current_version > target_version:
        raise PersistenceError(
            "schema_version_unsupported",
            f"The settings file {target.name} uses newer schema version {current_version}.",
            detail=f"file_version={current_version}, supported={target_version}",
            recoverable=False,
        )
    if current_version == target_version and "schema_version" in parsed:
        return parsed, None

    backup_path = target.parent / f"{target.name}.bak.v{current_version}.{_utc_stamp()}"
    atomic_write_text(backup_path, raw_text, encoding="utf-8")

    working = json.loads(raw_text)
    try:
        version = current_version
        while version < target_version:
            next_version = version + 1
            step = migrations.get(next_version)
            if step is not None:
                working = step(working)
                if not isinstance(working, dict):
                    raise ValueError(f"JSON migration to v{next_version} must return a dict.")
            working["schema_version"] = next_version
            version = next_version
        working["schema_version"] = target_version
        atomic_write_json(target, working)
    except BaseException as exc:
        try:
            atomic_write_text(target, raw_text, encoding="utf-8")
        except OSError:
            pass
        raise PersistenceError(
            "migration_failed",
            f"Migration of {target.name} failed and was rolled back.",
            detail=f"{type(exc).__name__}: {exc}",
            recoverable=True,
            backup_path=str(backup_path),
        ) from exc

    return working, backup_path
