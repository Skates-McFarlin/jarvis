"""Verified Program Asset Bank for Layer 3 compiled skills.

Stores verified deterministic Python scripts (strictly within the jarvis/batch_worker.py subset)
paired with at most one optional narrow fuzzy prompt step, explicit input/output JSON schemas,
assertions, and verification counters in SQLite.

Newly compiled skills default to status='pending_approval' and must be explicitly promoted to
'active' by the user before execution.

Strict import boundary: this module must never import PySide6 or any GUI toolkit.
"""

from __future__ import annotations

from collections.abc import Sequence
import json
import re
from typing import Any

from .config import JarvisError
from .memory import utc_now


SKILL_STATUSES = ("candidate", "pending_approval", "active", "needs_repair", "disabled")
_SKILL_NAME_RE = re.compile(r"^[a-z][a-z0-9_-]{1,63}$")

SKILL_BANK_SCHEMA = """
CREATE TABLE IF NOT EXISTS compiled_skills (
    id INTEGER PRIMARY KEY,
    project TEXT NOT NULL REFERENCES projects(name),
    name TEXT NOT NULL,
    version INTEGER NOT NULL DEFAULT 1 CHECK(version >= 1),
    intent_pattern TEXT NOT NULL,
    trigger_examples_json TEXT NOT NULL DEFAULT '[]',
    deterministic_code TEXT NOT NULL,
    fuzzy_prompt_template TEXT,
    input_schema_json TEXT NOT NULL DEFAULT '{}',
    output_schema_json TEXT NOT NULL DEFAULT '{}',
    assertions_json TEXT NOT NULL DEFAULT '[]',
    status TEXT NOT NULL DEFAULT 'pending_approval'
        CHECK(status IN ('candidate', 'pending_approval', 'active', 'needs_repair', 'disabled')),
    pass_count INTEGER NOT NULL DEFAULT 0 CHECK(pass_count >= 0),
    fail_count INTEGER NOT NULL DEFAULT 0 CHECK(fail_count >= 0),
    source_trace_ids_json TEXT NOT NULL DEFAULT '[]',
    last_error TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(project, name, version)
);
CREATE INDEX IF NOT EXISTS idx_compiled_skills_project_status
    ON compiled_skills(project, status, updated_at);
CREATE INDEX IF NOT EXISTS idx_compiled_skills_intent
    ON compiled_skills(project, intent_pattern, version);
"""


def ensure_skill_bank_schema(db) -> None:
    """Create the compiled_skills table and its indexes if missing."""
    db.executescript(SKILL_BANK_SCHEMA)


def _loads_json(raw: Any, default: Any) -> Any:
    if not isinstance(raw, str) or not raw.strip():
        return default
    try:
        parsed = json.loads(raw)
    except ValueError:
        return default
    return parsed if isinstance(parsed, type(default)) else default


def _dumps_json(value: Any, *, label: str) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True)
    except (TypeError, ValueError) as exc:
        raise JarvisError(f"{label} must be finite JSON data.") from exc


def _decode_skill_row(row: Any) -> dict[str, Any]:
    item = dict(row)
    item["id"] = int(item["id"])
    item["version"] = int(item["version"])
    item["pass_count"] = int(item["pass_count"])
    item["fail_count"] = int(item["fail_count"])
    item["trigger_examples"] = _loads_json(item.get("trigger_examples_json"), [])
    item["input_schema"] = _loads_json(item.get("input_schema_json"), {})
    item["output_schema"] = _loads_json(item.get("output_schema_json"), {})
    item["assertions"] = _loads_json(item.get("assertions_json"), [])
    item["source_trace_ids"] = _loads_json(item.get("source_trace_ids_json"), [])
    return item


def _normalize_skill_name(name: str) -> str:
    cleaned = str(name or "").strip().lower()
    if not _SKILL_NAME_RE.fullmatch(cleaned):
        raise JarvisError(
            "Compiled skill name must start with a lowercase letter and use 2-64 lowercase letters, "
            "digits, underscores, or hyphens."
        )
    return cleaned


def _validate_status(status: str) -> str:
    cleaned = str(status or "").strip().lower()
    if cleaned not in SKILL_STATUSES:
        raise JarvisError(f"Unsupported compiled skill status: {status!r}.")
    return cleaned


class SkillBank:
    """CRUD and lifecycle manager for verified compiled skills in SQLite."""

    def __init__(self, state: Any) -> None:
        self.state = state

    def stage(
        self,
        *,
        name: str,
        intent_pattern: str,
        deterministic_code: str,
        trigger_examples: Sequence[str] = (),
        fuzzy_prompt_template: str | None = None,
        input_schema: dict[str, Any] | None = None,
        output_schema: dict[str, Any] | None = None,
        assertions: Sequence[dict[str, Any]] = (),
        source_trace_ids: Sequence[int] = (),
        status: str = "pending_approval",
        pass_count: int = 0,
        fail_count: int = 0,
        last_error: str | None = None,
        version: int | None = None,
    ) -> dict[str, Any]:
        """Stage a compiled skill version. Defaults to status='pending_approval'."""
        safe_name = _normalize_skill_name(name)
        safe_intent = str(intent_pattern or "").strip()
        if not safe_intent:
            raise JarvisError("Compiled skill intent_pattern must not be empty.")
        code = str(deterministic_code or "")
        if not code.strip():
            raise JarvisError("Compiled skill deterministic_code must not be empty.")
        safe_status = _validate_status(status)
        if safe_status == "active":
            raise JarvisError(
                "Compiled skills cannot be staged directly as 'active'; stage as 'pending_approval' "
                "and promote explicitly."
            )
        if fuzzy_prompt_template is not None:
            fuzzy_prompt_template = str(fuzzy_prompt_template).strip() or None

        examples_list = [str(item).strip() for item in trigger_examples if str(item).strip()]
        in_schema = dict(input_schema) if isinstance(input_schema, dict) else {}
        out_schema = dict(output_schema) if isinstance(output_schema, dict) else {}
        assertions_list = [dict(item) for item in assertions]
        trace_ids = sorted({int(tid) for tid in source_trace_ids})
        safe_pass = max(0, int(pass_count))
        safe_fail = max(0, int(fail_count))
        safe_error = str(last_error) if last_error is not None else None

        examples_json = _dumps_json(examples_list, label="trigger_examples")
        in_schema_json = _dumps_json(in_schema, label="input_schema")
        out_schema_json = _dumps_json(out_schema, label="output_schema")
        assertions_json = _dumps_json(assertions_list, label="assertions")
        trace_ids_json = _dumps_json(trace_ids, label="source_trace_ids")
        now = utc_now()

        with self.state.transaction("BEGIN IMMEDIATE") as db:
            if version is None:
                row = db.execute(
                    "SELECT COALESCE(MAX(version), 0) FROM compiled_skills WHERE project=? AND name=?",
                    (self.state.project, safe_name),
                ).fetchone()
                resolved_version = int(row[0]) + 1
            else:
                resolved_version = int(version)
                if resolved_version < 1:
                    raise JarvisError("Compiled skill version must be >= 1.")

            if safe_status == "pending_approval":
                # Supersede any prior needs_repair version for this intent so future passes do not recompile it.
                db.execute(
                    """UPDATE compiled_skills
                       SET status='disabled', updated_at=?
                       WHERE project=? AND intent_pattern=? AND status='needs_repair'""",
                    (now, self.state.project, safe_intent),
                )

            cursor = db.execute(
                """INSERT INTO compiled_skills (
                       project, name, version, intent_pattern, trigger_examples_json,
                       deterministic_code, fuzzy_prompt_template, input_schema_json,
                       output_schema_json, assertions_json, status, pass_count, fail_count,
                       source_trace_ids_json, last_error, created_at, updated_at
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    self.state.project,
                    safe_name,
                    resolved_version,
                    safe_intent,
                    examples_json,
                    code,
                    fuzzy_prompt_template,
                    in_schema_json,
                    out_schema_json,
                    assertions_json,
                    safe_status,
                    safe_pass,
                    safe_fail,
                    trace_ids_json,
                    safe_error,
                    now,
                    now,
                ),
            )
            skill_id = int(cursor.lastrowid)
            created = db.execute(
                "SELECT * FROM compiled_skills WHERE id=? AND project=?",
                (skill_id, self.state.project),
            ).fetchone()
            return _decode_skill_row(created)

    def get(self, skill_id: int) -> dict[str, Any] | None:
        """Return one compiled skill by ID for the active project, or None."""
        with self.state.transaction("BEGIN") as db:
            row = db.execute(
                "SELECT * FROM compiled_skills WHERE id=? AND project=?",
                (int(skill_id), self.state.project),
            ).fetchone()
            return _decode_skill_row(row) if row is not None else None

    def get_by_name(self, name: str, *, version: int | None = None) -> dict[str, Any] | None:
        """Return a compiled skill by name (latest version by default), or None."""
        safe_name = str(name or "").strip().lower()
        if not safe_name:
            return None
        with self.state.transaction("BEGIN") as db:
            if version is None:
                row = db.execute(
                    """SELECT * FROM compiled_skills
                       WHERE project=? AND name=?
                       ORDER BY version DESC, id DESC
                       LIMIT 1""",
                    (self.state.project, safe_name),
                ).fetchone()
            else:
                row = db.execute(
                    """SELECT * FROM compiled_skills
                       WHERE project=? AND name=? AND version=?""",
                    (self.state.project, safe_name, int(version)),
                ).fetchone()
            return _decode_skill_row(row) if row is not None else None

    def get_latest_for_intent(self, intent_pattern: str) -> dict[str, Any] | None:
        """Return the latest compiled skill row for intent_pattern, or None."""
        with self.state.transaction("BEGIN") as db:
            row = db.execute(
                """SELECT * FROM compiled_skills
                   WHERE project=? AND intent_pattern=?
                   ORDER BY version DESC, id DESC
                   LIMIT 1""",
                (self.state.project, str(intent_pattern)),
            ).fetchone()
            return _decode_skill_row(row) if row is not None else None

    def list(
        self,
        *,
        status: str | None = None,
        intent_pattern: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """List compiled skills for the active project, newest first."""
        where = ["project=?"]
        params: list[Any] = [self.state.project]
        if status is not None:
            where.append("status=?")
            params.append(_validate_status(status))
        if intent_pattern is not None:
            where.append("intent_pattern=?")
            params.append(str(intent_pattern))
        params.append(max(1, int(limit)))
        with self.state.transaction("BEGIN") as db:
            rows = db.execute(
                f"""SELECT * FROM compiled_skills
                    WHERE {' AND '.join(where)}
                    ORDER BY id DESC
                    LIMIT ?""",
                tuple(params),
            ).fetchall()
            return [_decode_skill_row(row) for row in rows]

    def promote(self, skill_id: int) -> dict[str, Any]:
        """Promote a verified skill from 'pending_approval' to 'active'."""
        now = utc_now()
        with self.state.transaction("BEGIN IMMEDIATE") as db:
            row = db.execute(
                "SELECT * FROM compiled_skills WHERE id=? AND project=?",
                (int(skill_id), self.state.project),
            ).fetchone()
            if row is None:
                raise JarvisError(f"Compiled skill {skill_id} was not found in project {self.state.project}.")
            current_status = str(row["status"])
            if current_status != "pending_approval":
                raise JarvisError(
                    f"Compiled skill {skill_id} has status {current_status!r}; only 'pending_approval' "
                    "skills can be promoted to 'active'."
                )
            db.execute(
                """UPDATE compiled_skills
                   SET status='active', updated_at=?
                   WHERE id=? AND project=?""",
                (now, int(skill_id), self.state.project),
            )
            updated = db.execute(
                "SELECT * FROM compiled_skills WHERE id=? AND project=?",
                (int(skill_id), self.state.project),
            ).fetchone()
            return _decode_skill_row(updated)

    approve = promote

    def disable(self, skill_id: int, *, reason: str | None = None) -> dict[str, Any]:
        """Disable a compiled skill so it will not be matched or executed."""
        now = utc_now()
        with self.state.transaction("BEGIN IMMEDIATE") as db:
            row = db.execute(
                "SELECT * FROM compiled_skills WHERE id=? AND project=?",
                (int(skill_id), self.state.project),
            ).fetchone()
            if row is None:
                raise JarvisError(f"Compiled skill {skill_id} was not found in project {self.state.project}.")
            if reason is not None:
                db.execute(
                    """UPDATE compiled_skills
                       SET status='disabled', last_error=?, updated_at=?
                       WHERE id=? AND project=?""",
                    (str(reason), now, int(skill_id), self.state.project),
                )
            else:
                db.execute(
                    """UPDATE compiled_skills
                       SET status='disabled', updated_at=?
                       WHERE id=? AND project=?""",
                    (now, int(skill_id), self.state.project),
                )
            updated = db.execute(
                "SELECT * FROM compiled_skills WHERE id=? AND project=?",
                (int(skill_id), self.state.project),
            ).fetchone()
            return _decode_skill_row(updated)

    def mark_needs_repair(self, skill_id: int, error: str) -> dict[str, Any]:
        """Mark an existing skill as 'needs_repair' with an error note so the compiler can rebuild it."""
        now = utc_now()
        with self.state.transaction("BEGIN IMMEDIATE") as db:
            row = db.execute(
                "SELECT * FROM compiled_skills WHERE id=? AND project=?",
                (int(skill_id), self.state.project),
            ).fetchone()
            if row is None:
                raise JarvisError(f"Compiled skill {skill_id} was not found in project {self.state.project}.")
            db.execute(
                """UPDATE compiled_skills
                   SET status='needs_repair', last_error=?, updated_at=?
                   WHERE id=? AND project=?""",
                (str(error), now, int(skill_id), self.state.project),
            )
            updated = db.execute(
                "SELECT * FROM compiled_skills WHERE id=? AND project=?",
                (int(skill_id), self.state.project),
            ).fetchone()
            return _decode_skill_row(updated)

    def record_outcome(self, skill_id: int, *, passed: bool, error: str | None = None) -> dict[str, Any]:
        """Increment pass_count or fail_count for a compiled skill and update last_error."""
        now = utc_now()
        with self.state.transaction("BEGIN IMMEDIATE") as db:
            row = db.execute(
                "SELECT * FROM compiled_skills WHERE id=? AND project=?",
                (int(skill_id), self.state.project),
            ).fetchone()
            if row is None:
                raise JarvisError(f"Compiled skill {skill_id} was not found in project {self.state.project}.")
            if passed:
                db.execute(
                    """UPDATE compiled_skills
                       SET pass_count=pass_count+1, last_error=NULL, updated_at=?
                       WHERE id=? AND project=?""",
                    (now, int(skill_id), self.state.project),
                )
            else:
                db.execute(
                    """UPDATE compiled_skills
                       SET fail_count=fail_count+1, last_error=?, updated_at=?
                       WHERE id=? AND project=?""",
                    (str(error or "Execution failed."), now, int(skill_id), self.state.project),
                )
            updated = db.execute(
                "SELECT * FROM compiled_skills WHERE id=? AND project=?",
                (int(skill_id), self.state.project),
            ).fetchone()
            return _decode_skill_row(updated)

    def latest_intent_statuses(self) -> dict[str, dict[str, Any]]:
        """Return latest skill metadata (id, name, version, status) keyed by intent_pattern."""
        with self.state.transaction("BEGIN") as db:
            rows = db.execute(
                """SELECT id, name, version, intent_pattern, status
                   FROM compiled_skills
                   WHERE project=?
                   ORDER BY version DESC, id DESC""",
                (self.state.project,),
            ).fetchall()
        latest: dict[str, dict[str, Any]] = {}
        for row in rows:
            pattern = str(row["intent_pattern"])
            if pattern not in latest:
                latest[pattern] = dict(row)
        return latest

    def counts_by_status(self) -> dict[str, int]:
        """Return counts of compiled skills grouped by status for the active project."""
        with self.state.transaction("BEGIN") as db:
            rows = db.execute(
                "SELECT status, COUNT(*) AS cnt FROM compiled_skills WHERE project=? GROUP BY status",
                (self.state.project,),
            ).fetchall()
        return {str(row["status"]): int(row["cnt"]) for row in rows}
