import json
import sqlite3
from contextlib import contextmanager, nullcontext
from pathlib import Path

from .config import JarvisError, ROLES
from .context_budget import block_start, history_block
from .entities import ensure_entities
from .knowledge_vec import load_sqlite_vec
from .memory import (SUGGESTIONS_SCHEMA, ensure_assertion_columns, ensure_episodes, ensure_suggestion_columns,
                     validate_staged)
from .skill_bank import ensure_skill_bank_schema
from .skill_traces import ensure_skill_traces_schema
from .sleep_cycle import ensure_sleep_schema
from .sleep_queue import SLEEP_QUEUE_SCHEMA
from .persistence import (
    CURRENT_SQLITE_SCHEMA_VERSION,
    mark_earlier_turns,
    migrate_sqlite,
)


STATE_FIELDS = ("constraints", "facts", "artifacts", "pending_questions", "pending_action", "memory")
OBJECTIVES_PER_SPRINT = 3
_UNSET = object()

_TURN_BRANCHES_SCHEMA = """
CREATE TABLE IF NOT EXISTS turn_branches (
    turn_id INTEGER PRIMARY KEY REFERENCES turns(id),
    task_id INTEGER NOT NULL REFERENCES tasks(id),
    parent_turn_id INTEGER REFERENCES turns(id),
    branch_group TEXT NOT NULL,
    is_active INTEGER NOT NULL DEFAULT 1 CHECK(is_active IN (0, 1))
);
CREATE INDEX IF NOT EXISTS idx_turn_branches_task ON turn_branches(task_id, parent_turn_id, turn_id);
CREATE INDEX IF NOT EXISTS idx_turn_branches_group ON turn_branches(task_id, branch_group, turn_id);
"""

# Tool turns save a code-built note plus the reply as final_text for later prompts.
# shown keeps the exact text the user saw, so transcripts display it unchanged.
_TOOL_TURNS_SCHEMA = """
CREATE TABLE IF NOT EXISTS tool_turns (
    turn_id INTEGER PRIMARY KEY REFERENCES turns(id),
    shown TEXT NOT NULL
);
"""

# A short target for a tool outcome, so the session-state block can say what an action touched.
_TOOL_TARGETS_SCHEMA = """
CREATE TABLE IF NOT EXISTS tool_targets (
    event_id INTEGER PRIMARY KEY REFERENCES tool_events(id),
    target TEXT NOT NULL
);
"""

# Turns whose saved text came from outside content, named in taint.LABELS. A reply is marked when its parent is,
# because the earlier text was in its prompt.
_TAINTED_TURNS_SCHEMA = """
CREATE TABLE tainted_turns (
    turn_id INTEGER PRIMARY KEY REFERENCES turns(id),
    sources TEXT NOT NULL
)
"""

# Chats in plan mode, which can only read until the user approves a plan.
_PLAN_MODE_SCHEMA = """
CREATE TABLE IF NOT EXISTS plan_mode (
    task_id INTEGER PRIMARY KEY REFERENCES tasks(id)
);
"""

# The user's own headings in the chat history. A chat without a row in chat_section_items is in no section.
_CHAT_SECTIONS_SCHEMA = """
CREATE TABLE IF NOT EXISTS chat_sections (
    id INTEGER PRIMARY KEY,
    project TEXT NOT NULL REFERENCES projects(name),
    name TEXT NOT NULL,
    position INTEGER NOT NULL,
    collapsed INTEGER NOT NULL DEFAULT 0 CHECK(collapsed IN (0, 1))
);
CREATE TABLE IF NOT EXISTS chat_section_items (
    task_id INTEGER PRIMARY KEY REFERENCES tasks(id) ON DELETE CASCADE,
    section_id INTEGER NOT NULL REFERENCES chat_sections(id) ON DELETE CASCADE
);
"""
MAX_SECTION_NAME = 60

# The latest result of each check that must pass before a task is complete. See stop_hooks.py.
_STOP_CHECKS_SCHEMA = """
CREATE TABLE IF NOT EXISTS stop_checks (
    task_id INTEGER NOT NULL REFERENCES tasks(id),
    hook TEXT NOT NULL,
    subject TEXT NOT NULL,
    data TEXT NOT NULL,
    passed INTEGER NOT NULL CHECK(passed IN (0, 1)),
    detail TEXT NOT NULL,
    checked_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (task_id, hook, subject)
);
"""

_MODEL_REGISTRY_SCHEMA = """
CREATE TABLE IF NOT EXISTS model_profiles (
    id TEXT PRIMARY KEY,
    profile_json TEXT NOT NULL,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS model_registry_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
"""

def validate_state(state: dict) -> None:
    if not isinstance(state, dict) or set(state) - set(STATE_FIELDS):
        raise JarvisError("State must be an object with only the documented task fields.")
    for field, value in state.items():
        if field == "memory":
            validate_staged(value)
            continue
        if field == "pending_action":
            valid = value is None or isinstance(value, str)
        else:
            valid = isinstance(value, list) and all(isinstance(item, str) for item in value)
        if not valid:
            raise JarvisError(f"Invalid value for task state field {field}.")


class State:
    def __init__(self, path: Path, project: str):
        self.path, self.project = Path(path), project
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.migration_report = migrate_sqlite(self.path)
        with self.transaction("BEGIN IMMEDIATE") as db:
            db.executescript(_TURN_BRANCHES_SCHEMA)
            db.executescript(_TOOL_TURNS_SCHEMA)
            db.executescript(_TOOL_TARGETS_SCHEMA)
            db.executescript(_PLAN_MODE_SCHEMA)
            db.executescript(_CHAT_SECTIONS_SCHEMA)
            db.executescript(_STOP_CHECKS_SCHEMA)
            db.executescript(_MODEL_REGISTRY_SCHEMA)
            db.execute("DROP TABLE IF EXISTS system_one_audit")  # The log of a removed feature.
            db.executescript(SUGGESTIONS_SCHEMA)
            db.executescript(SLEEP_QUEUE_SCHEMA)
            ensure_sleep_schema(db)
            ensure_skill_traces_schema(db)
            ensure_skill_bank_schema(db)
            ensure_suggestion_columns(db)
            ensure_assertion_columns(db)
            ensure_episodes(db)
        with self.transaction("BEGIN IMMEDIATE") as db:
            if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='tainted_turns'").fetchone() is None:
                db.execute(_TAINTED_TURNS_SCHEMA)
                mark_earlier_turns(db)
            db.execute("INSERT OR IGNORE INTO projects(name) VALUES (?)", (project,))
            db.execute(
                "INSERT OR IGNORE INTO project_metadata(project, schema_version, metadata) VALUES (?, ?, '{}')",
                (project, CURRENT_SQLITE_SCHEMA_VERSION),
            )
            ensure_entities(db)

    def schema_version(self) -> int:
        with self.transaction("BEGIN") as db:
            return int(db.execute("PRAGMA user_version").fetchone()[0])

    def applied_migrations(self) -> list[dict]:
        with self.transaction("BEGIN") as db:
            rows = db.execute("SELECT version, name, applied_at FROM schema_migrations ORDER BY version").fetchall()
            return [dict(row) for row in rows]

    def project_metadata(self) -> dict:
        with self.transaction("BEGIN") as db:
            row = db.execute(
                "SELECT project, schema_version, created_at, updated_at, metadata "
                "FROM project_metadata WHERE project=?",
                (self.project,),
            ).fetchone()
            if row is None:
                return {"project": self.project, "schema_version": self.schema_version(), "metadata": {}}
            info = dict(row)
            info["metadata"] = json.loads(info["metadata"]) if info["metadata"] else {}
            return info

    def log_error(
        self,
        code: str,
        user_message: str,
        *,
        detail: str = "",
        recoverable: bool = True,
        category: str = "runtime",
        task_id: int | None = None,
        run_id: str | None = None,
        turn_id: str | None = None,
    ) -> int:
        with self.transaction("BEGIN IMMEDIATE") as db:
            return db.execute(
                """INSERT INTO error_events(project, task_id, run_id, turn_id, code, user_message, detail,
                   recoverable, category) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (self.project, task_id, run_id, turn_id, code, user_message, detail, int(bool(recoverable)), category),
            ).lastrowid

    def error_events(self, limit: int = 50) -> list[dict]:
        with self.transaction("BEGIN") as db:
            rows = db.execute(
                """SELECT id, task_id, run_id, turn_id, code, user_message, detail, recoverable, category, created_at
                   FROM error_events WHERE project=? ORDER BY id DESC LIMIT ?""",
                (self.project, limit),
            ).fetchall()
            return [dict(row) | {"recoverable": bool(row["recoverable"])} for row in rows]

    def permission_records(self, limit: int = 100) -> list[dict]:
        with self.transaction("BEGIN") as db:
            rows = db.execute(
                """SELECT request_id, task_id, run_id, tool, summary, decision, reason, idempotency_key,
                   created_at, resolved_at FROM permission_records WHERE project=? ORDER BY rowid DESC LIMIT ?""",
                (self.project, limit),
            ).fetchall()
            return [dict(row) for row in rows]

    def workflow_runs(self, limit: int = 100) -> list[dict]:
        with self.transaction("BEGIN") as db:
            rows = db.execute(
                """SELECT run_id, turn_id, task_id, kind, status, resumable, idempotent, side_effect_committed,
                   checkpoint, error_code, error_message, started_at, updated_at, finished_at
                   FROM workflow_runs WHERE project=? ORDER BY rowid DESC LIMIT ?""",
                (self.project, limit),
            ).fetchall()
            result = []
            for row in rows:
                item = dict(row)
                item["resumable"] = bool(item["resumable"])
                item["idempotent"] = bool(item["idempotent"])
                item["side_effect_committed"] = bool(item["side_effect_committed"])
                item["checkpoint"] = json.loads(item["checkpoint"]) if item["checkpoint"] else {}
                # The stored request is only for resuming. It holds the user's words, and diagnostics reads these rows.
                item["checkpoint"].pop("request", None)
                result.append(item)
            return result

    def uncertain_tool_writes(self) -> list[dict]:
        with self.transaction("BEGIN") as db:
            rows = db.execute(
                """SELECT w.task_id, w.intent, w.fingerprint
                   FROM tool_writes w JOIN tasks t ON t.id = w.task_id
                   WHERE t.project=? AND w.receipt IS NULL ORDER BY w.task_id, w.intent""",
                (self.project,),
            ).fetchall()
            return [dict(row) for row in rows]

    def load_model_profiles(self) -> dict[str, dict]:
        with self.transaction("BEGIN") as db:
            rows = db.execute("SELECT id, profile_json FROM model_profiles ORDER BY id").fetchall()
            result: dict[str, dict] = {}
            for row in rows:
                try:
                    data = json.loads(row["profile_json"])
                    if isinstance(data, dict):
                        result[str(row["id"])] = data
                except ValueError:
                    continue
            return result

    def save_model_profile(self, model_id: str, profile_data: dict) -> None:
        serialized = json.dumps(profile_data, ensure_ascii=False)
        with self.transaction("BEGIN IMMEDIATE") as db:
            db.execute(
                """INSERT INTO model_profiles(id, profile_json, updated_at)
                   VALUES (?, ?, CURRENT_TIMESTAMP)
                   ON CONFLICT(id) DO UPDATE SET
                     profile_json=excluded.profile_json,
                     updated_at=CURRENT_TIMESTAMP""",
                (str(model_id), serialized),
            )

    def delete_model_profile(self, model_id: str) -> None:
        with self.transaction("BEGIN IMMEDIATE") as db:
            db.execute("DELETE FROM model_profiles WHERE id=?", (str(model_id),))

    def load_model_registry_meta(self) -> dict[str, str]:
        with self.transaction("BEGIN") as db:
            rows = db.execute("SELECT key, value FROM model_registry_meta").fetchall()
            return {str(row["key"]): str(row["value"]) for row in rows}

    def save_model_registry_meta(self, pairs: dict[str, str]) -> None:
        with self.transaction("BEGIN IMMEDIATE") as db:
            for key, value in pairs.items():
                db.execute(
                    """INSERT INTO model_registry_meta(key, value, updated_at)
                       VALUES (?, ?, CURRENT_TIMESTAMP)
                       ON CONFLICT(key) DO UPDATE SET
                         value=excluded.value,
                         updated_at=CURRENT_TIMESTAMP""",
                    (str(key), str(value)),
                )

    def log_screen(self, task_id, target, capture_mode, status, source, ocr_status, vision_status, elapsed_ms):
        with self.transaction() as db:
            db.execute(
                "INSERT INTO screen_events(project, task_id, target, capture_mode, status, source, "
                "ocr_status, vision_status, elapsed_ms) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (self.project, task_id, target, capture_mode, status, source, ocr_status, vision_status, elapsed_ms),
            )

    def screen_events(self, limit=30):
        with self.transaction() as db:
            return [dict(row) for row in db.execute(
                "SELECT time, task_id, target, capture_mode, status, source, ocr_status, vision_status, elapsed_ms "
                "FROM screen_events WHERE project=? ORDER BY id DESC LIMIT ?", (self.project, limit),
            )]

    @contextmanager
    def transaction(self, begin=None):
        db = sqlite3.connect(self.path, timeout=5, isolation_level=None)
        db.row_factory = sqlite3.Row
        load_sqlite_vec(db)
        try:
            db.execute("PRAGMA foreign_keys=ON")
            if begin:
                db.execute(begin)
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def writing(self, db=None):
        """A write transaction, or the caller's open one, so that several changes are saved together or not at all."""
        return self.transaction("BEGIN IMMEDIATE") if db is None else nullcontext(db)

    def _task(self, db, task_id):
        row = db.execute("SELECT * FROM tasks WHERE id=? AND project=?", (task_id, self.project)).fetchone()
        if row is None:
            raise JarvisError(f"Task {task_id} was not found in project {self.project}.")
        task = dict(row)
        task["state"] = json.loads(task["state"])
        return task

    def _sprint(self, db):
        row = db.execute("SELECT * FROM projects WHERE name=?", (self.project,)).fetchone()
        return {"generation": row["generation"], "completed": row["completed"], "limit": OBJECTIVES_PER_SPRINT}

    def create(self, role, goal, source_id=None, *, db=None):
        if role not in ROLES or not goal.strip():
            raise JarvisError("Provide a valid role and a nonempty objective.")
        with self.writing(db) as db:
            if source_id is not None and self._task(db, source_id)["status"] != "completed":
                raise JarvisError("A linked task must be completed before its explicit state can be reused.")
            return db.execute(
                "INSERT INTO tasks(project, role, goal, source_id) VALUES (?, ?, ?, ?)",
                (self.project, role, goal, source_id),
            ).lastrowid

    def update(self, task_id, patch, status=None):
        validate_state(patch)
        if status not in {None, "active", "waiting", "canceled"}:
            raise JarvisError("Use the complete command to record a completed objective.")
        with self.transaction("BEGIN IMMEDIATE") as db:
            task = self._task(db, task_id)
            if task["status"] in {"completed", "canceled"}:
                raise JarvisError("Terminal tasks are read-only. Create a new objective to continue the work.")
            db.execute("UPDATE tasks SET state=?, status=?, revision=revision+1 WHERE id=?", (
                json.dumps(task["state"] | patch, ensure_ascii=False), status or task["status"], task_id,
            ))

    def rename(self, task_id, goal):
        if not goal.strip():
            raise JarvisError("Enter an objective.")
        with self.transaction("BEGIN IMMEDIATE") as db:
            if self._task(db, task_id)["status"] in {"completed", "canceled"}:
                raise JarvisError("Terminal tasks are read-only. Create a new objective to continue the work.")
            db.execute("UPDATE tasks SET goal=?, revision=revision+1 WHERE id=?", (goal, task_id))

    def complete(self, task_id):
        with self.transaction("BEGIN IMMEDIATE") as db:
            task, sprint = self._task(db, task_id), self._sprint(db)
            if task["status"] == "completed":
                return sprint | {"reset": False, "counted": False}
            if task["status"] != "active":
                raise JarvisError("Only an active objective can be completed.")
            failing = db.execute("SELECT detail FROM stop_checks WHERE task_id=? AND passed=0 ORDER BY rowid",
                                 (task_id,)).fetchall()
            if failing:
                raise JarvisError(f"Task {task_id} is not complete. " + " ".join(row["detail"] for row in failing))
            complete_count = sprint["completed"] + 1
            reset = complete_count == OBJECTIVES_PER_SPRINT
            db.execute(
                "UPDATE tasks SET status='completed', completed_generation=?, revision=revision+1 WHERE id=?",
                (sprint["generation"], task_id),
            )
            db.execute("UPDATE projects SET generation=?, completed=? WHERE name=?", (
                sprint["generation"] + int(reset), 0 if reset else complete_count, self.project,
            ))
            if reset:
                db.execute("INSERT INTO sprint_memory_jobs(project,generation) VALUES (?,?)",
                           (self.project, sprint["generation"]))
            return self._sprint(db) | {"reset": reset, "counted": True}

    def plan_mode(self, task_id) -> bool:
        with self.transaction("BEGIN") as db:
            return db.execute("SELECT 1 FROM plan_mode WHERE task_id=?", (task_id,)).fetchone() is not None

    def set_plan_mode(self, task_id, on) -> None:
        with self.transaction("BEGIN IMMEDIATE") as db:
            self._task(db, task_id)
            db.execute("INSERT OR IGNORE INTO plan_mode VALUES (?)" if on else "DELETE FROM plan_mode WHERE task_id=?",
                       (task_id,))

    def stop_checks(self, task_id) -> list[dict]:
        with self.transaction("BEGIN") as db:
            rows = db.execute("SELECT hook, subject, data, passed, detail FROM stop_checks WHERE task_id=? "
                              "ORDER BY rowid", (task_id,)).fetchall()
            return [dict(row) | {"data": json.loads(row["data"]), "passed": bool(row["passed"])} for row in rows]

    def save_stop_check(self, task_id, hook, subject, data, passed, detail) -> None:
        with self.transaction("BEGIN IMMEDIATE") as db:
            db.execute("""INSERT INTO stop_checks(task_id, hook, subject, data, passed, detail) VALUES (?, ?, ?, ?, ?, ?)
                          ON CONFLICT(task_id, hook, subject) DO UPDATE SET data=excluded.data, passed=excluded.passed,
                          detail=excluded.detail, checked_at=CURRENT_TIMESTAMP""",
                       (task_id, hook, subject, json.dumps(data, ensure_ascii=False), int(passed), detail))

    def drop_stop_check(self, task_id, hook, subject) -> None:
        with self.transaction("BEGIN IMMEDIATE") as db:
            db.execute("DELETE FROM stop_checks WHERE task_id=? AND hook=? AND subject=?", (task_id, hook, subject))

    def status(self, task_id=None):
        with self.transaction("BEGIN") as db:
            if task_id is None:
                return self._sprint(db)
            return self._task(db, task_id) | {"sprint": self._sprint(db)}

    def list_tasks(self):
        with self.transaction("BEGIN") as db:
            rows = db.execute("SELECT id, role, goal, status FROM tasks WHERE project=? ORDER BY id", (self.project,))
            return [dict(row) for row in rows]

    def chat_sections(self) -> list[dict]:
        """The sections of the chat history from top to bottom, each with the ids of its chats."""
        with self.transaction("BEGIN") as db:
            sections = {row["id"]: {"id": row["id"], "name": row["name"], "collapsed": bool(row["collapsed"]),
                                    "task_ids": []}
                        for row in db.execute("SELECT id, name, collapsed FROM chat_sections WHERE project=? "
                                              "ORDER BY position, id", (self.project,))}
            for row in db.execute("SELECT task_id, section_id FROM chat_section_items ORDER BY task_id"):
                if row["section_id"] in sections:
                    sections[row["section_id"]]["task_ids"].append(row["task_id"])
            return list(sections.values())

    def _section(self, db, section_id):
        row = db.execute("SELECT * FROM chat_sections WHERE id=? AND project=?", (section_id, self.project)).fetchone()
        if row is None:
            raise JarvisError("That section no longer exists.")
        return row

    def _section_name(self, db, name, section_id=None) -> str:
        name = " ".join(name.split())
        if not name:
            raise JarvisError("Enter a name for the section.")
        if len(name) > MAX_SECTION_NAME:
            raise JarvisError(f"Use at most {MAX_SECTION_NAME} characters for a section name.")
        others = db.execute("SELECT id, name FROM chat_sections WHERE project=?", (self.project,))
        if any(row["name"].casefold() == name.casefold() and row["id"] != section_id for row in others):
            raise JarvisError(f"You already have a section named {name}.")
        return name

    def create_chat_section(self, name, task_id=None) -> int:
        """Add a section below the others, and move a chat into it when one is given."""
        with self.transaction("BEGIN IMMEDIATE") as db:
            name = self._section_name(db, name)
            section_id = db.execute(
                "INSERT INTO chat_sections(project, name, position) SELECT ?, ?, COALESCE(MAX(position), 0) + 1 "
                "FROM chat_sections WHERE project=?", (self.project, name, self.project)).lastrowid
            if task_id is not None:
                self._move_to_section(db, task_id, section_id)
            return section_id

    def rename_chat_section(self, section_id, name) -> None:
        with self.transaction("BEGIN IMMEDIATE") as db:
            self._section(db, section_id)
            db.execute("UPDATE chat_sections SET name=? WHERE id=?",
                       (self._section_name(db, name, section_id), section_id))

    def collapse_chat_section(self, section_id, collapsed) -> None:
        with self.transaction("BEGIN IMMEDIATE") as db:
            self._section(db, section_id)
            db.execute("UPDATE chat_sections SET collapsed=? WHERE id=?", (int(bool(collapsed)), section_id))

    def shift_chat_section(self, section_id, step) -> None:
        """Move a section up (-1) or down (1) by one place. At either end it stays where it is."""
        with self.transaction("BEGIN IMMEDIATE") as db:
            self._section(db, section_id)
            order = [row["id"] for row in db.execute(
                "SELECT id FROM chat_sections WHERE project=? ORDER BY position, id", (self.project,))]
            old = order.index(section_id)
            order.insert(max(0, min(len(order) - 1, old + step)), order.pop(old))
            db.executemany("UPDATE chat_sections SET position=? WHERE id=?",
                           [(place, row_id) for place, row_id in enumerate(order, 1)])

    def delete_chat_section(self, section_id) -> None:
        """Remove a section. Its chats are kept, in no section."""
        with self.transaction("BEGIN IMMEDIATE") as db:
            self._section(db, section_id)
            db.execute("DELETE FROM chat_sections WHERE id=?", (section_id,))

    def _move_to_section(self, db, task_id, section_id) -> None:
        self._task(db, task_id)
        if section_id is None:
            db.execute("DELETE FROM chat_section_items WHERE task_id=?", (task_id,))
            return
        self._section(db, section_id)
        db.execute("INSERT INTO chat_section_items(task_id, section_id) VALUES (?, ?) "
                   "ON CONFLICT(task_id) DO UPDATE SET section_id=excluded.section_id", (task_id, section_id))

    def move_chat(self, task_id, section_id) -> None:
        """Put a chat in a section, or in none when section_id is None."""
        with self.transaction("BEGIN IMMEDIATE") as db:
            self._move_to_section(db, task_id, section_id)

    def delete_task(self, task_id):
        """Permanently delete a conversation with its turns and activity records. Saved memory facts are kept."""
        with self.transaction("BEGIN IMMEDIATE") as db:
            task = self._task(db, task_id)
            saved = db.execute("SELECT 1 FROM memory_assertions WHERE task_id=? LIMIT 1", (task_id,)).fetchone()
            if saved or (task["status"] == "completed" and task["state"].get("memory")):
                raise JarvisError("This chat is the source of facts in Memory, so it can't be deleted.")
            for table in ("desktop_references", "tool_turns", "tainted_turns"):
                db.execute(f"DELETE FROM {table} WHERE turn_id IN (SELECT id FROM turns WHERE task_id=?)", (task_id,))
            db.execute("DELETE FROM tool_targets WHERE event_id IN (SELECT id FROM tool_events WHERE task_id=?)",
                       (task_id,))
            for table in ("run_events", "run_steps"):
                db.execute(f"DELETE FROM {table} WHERE run_id IN (SELECT run_id FROM workflow_runs WHERE task_id=?)",
                           (task_id,))
            # One statement removes every branch row, so parent links never point at a missing turn.
            for table in ("turn_branches", "turns", "tool_events", "tool_writes", "screen_events", "error_events",
                          "permission_records", "workflow_runs", "workflow_traces", "plan_mode", "stop_checks"):
                db.execute(f"DELETE FROM {table} WHERE task_id=?", (task_id,))
            db.execute("UPDATE tasks SET source_id=NULL WHERE source_id=?", (task_id,))
            db.execute("DELETE FROM tasks WHERE id=?", (task_id,))

    @staticmethod
    def _branch_group(task_id: int, parent_turn_id: int | None) -> str:
        return f"root:{task_id}" if parent_turn_id is None else f"child:{parent_turn_id}"

    def _ensure_linear_lineage(self, db, task_id: int, *, exclude_turn_id: int | None = None) -> None:
        """Backfill turn_branches for any turns inserted without explicit branch metadata."""
        rows = db.execute(
            "SELECT id FROM turns WHERE task_id=? ORDER BY id",
            (task_id,),
        ).fetchall()
        existing = {
            row["turn_id"]: row["parent_turn_id"]
            for row in db.execute(
                "SELECT turn_id, parent_turn_id FROM turn_branches WHERE task_id=?",
                (task_id,),
            ).fetchall()
        }
        prev_id: int | None = None
        for row in rows:
            tid = int(row["id"])
            if exclude_turn_id is not None and tid == exclude_turn_id:
                continue
            if tid not in existing:
                group = self._branch_group(task_id, prev_id)
                db.execute(
                    "UPDATE turn_branches SET is_active=0 WHERE task_id=? AND branch_group=?",
                    (task_id, group),
                )
                db.execute(
                    "INSERT INTO turn_branches(turn_id, task_id, parent_turn_id, branch_group, is_active) "
                    "VALUES (?, ?, ?, ?, 1)",
                    (tid, task_id, prev_id, group),
                )
                existing[tid] = prev_id
            prev_id = tid

    def _active_branch_chain(
        self,
        db,
        task_id: int,
        *,
        exclude_turn_id: int | None = None,
    ) -> tuple[list[int], dict[int, int | None], dict[str, list[int]]]:
        """Return (active_turn_ids, parent_by_turn, siblings_by_group) for task_id."""
        turn_rows = db.execute("SELECT id FROM turns WHERE task_id=? ORDER BY id", (task_id,)).fetchall()
        if exclude_turn_id is not None:
            turn_rows = [r for r in turn_rows if int(r["id"]) != exclude_turn_id]
        if not turn_rows:
            return [], {}, {}
        branch_rows = db.execute(
            "SELECT turn_id, parent_turn_id, branch_group, is_active "
            "FROM turn_branches WHERE task_id=? ORDER BY turn_id",
            (task_id,),
        ).fetchall()
        if not branch_rows or len(branch_rows) < len(turn_rows):
            # Read-only fallback for linear turns without mutating DB inside a BEGIN read txn.
            known = {int(r["turn_id"]): r for r in branch_rows}
            children: dict[int | None, list[tuple[int, int]]] = {}
            parent_by_turn: dict[int, int | None] = {}
            siblings_by_group: dict[str, list[int]] = {}
            prev_id: int | None = None
            for trow in turn_rows:
                tid = int(trow["id"])
                if tid in known:
                    rec = known[tid]
                    pid = int(rec["parent_turn_id"]) if rec["parent_turn_id"] is not None else None
                    grp = str(rec["branch_group"])
                    active = int(rec["is_active"])
                else:
                    pid = prev_id
                    grp = self._branch_group(task_id, pid)
                    active = 1
                parent_by_turn[tid] = pid
                siblings_by_group.setdefault(grp, []).append(tid)
                children.setdefault(pid, []).append((tid, active))
                prev_id = tid
        else:
            children = {}
            parent_by_turn = {}
            siblings_by_group = {}
            for rec in branch_rows:
                tid = int(rec["turn_id"])
                pid = int(rec["parent_turn_id"]) if rec["parent_turn_id"] is not None else None
                grp = str(rec["branch_group"])
                active = int(rec["is_active"])
                parent_by_turn[tid] = pid
                siblings_by_group.setdefault(grp, []).append(tid)
                children.setdefault(pid, []).append((tid, active))

        active_ids: list[int] = []
        visited: set[int] = set()
        cursor: int | None = None
        while True:
            opts = children.get(cursor)
            if not opts:
                break
            chosen = next((tid for tid, act in reversed(opts) if act), opts[-1][0])
            if chosen in visited:
                break
            visited.add(chosen)
            active_ids.append(chosen)
            cursor = chosen
        return active_ids, parent_by_turn, siblings_by_group

    def _activate_path(self, db, task_id: int, leaf_turn_id: int) -> None:
        """Mark leaf_turn_id and all its ancestors active (deactivating their siblings)."""
        cursor: int | None = leaf_turn_id
        seen: set[int] = set()
        while cursor is not None and cursor not in seen:
            seen.add(cursor)
            row = db.execute(
                "SELECT parent_turn_id, branch_group FROM turn_branches WHERE task_id=? AND turn_id=?",
                (task_id, cursor),
            ).fetchone()
            if row is None:
                break
            db.execute(
                "UPDATE turn_branches SET is_active=0 WHERE task_id=? AND branch_group=?",
                (task_id, row["branch_group"]),
            )
            db.execute(
                "UPDATE turn_branches SET is_active=1 WHERE task_id=? AND turn_id=?",
                (task_id, cursor),
            )
            cursor = int(row["parent_turn_id"]) if row["parent_turn_id"] is not None else None

    def _record_branch_turn(self, db, task_id: int, new_turn_id: int, *, parent_turn_id=_UNSET,
                            taint=()) -> None:
        self._ensure_linear_lineage(db, task_id, exclude_turn_id=new_turn_id)
        if parent_turn_id is _UNSET:
            active_ids, _, _ = self._active_branch_chain(db, task_id, exclude_turn_id=new_turn_id)
            resolved_parent = active_ids[-1] if active_ids else None
        else:
            resolved_parent = parent_turn_id
            if resolved_parent is not None:
                exists = db.execute(
                    "SELECT 1 FROM turns WHERE id=? AND task_id=?",
                    (resolved_parent, task_id),
                ).fetchone()
                if exists is None:
                    raise JarvisError(f"Parent turn {resolved_parent} was not found in task {task_id}.")
                self._activate_path(db, task_id, resolved_parent)
        group = self._branch_group(task_id, resolved_parent)
        db.execute(
            "UPDATE turn_branches SET is_active=0 WHERE task_id=? AND branch_group=?",
            (task_id, group),
        )
        db.execute(
            "INSERT INTO turn_branches(turn_id, task_id, parent_turn_id, branch_group, is_active) "
            "VALUES (?, ?, ?, ?, 1)",
            (new_turn_id, task_id, resolved_parent, group),
        )
        sources = set(taint) | (self._turn_taint(db, resolved_parent) if resolved_parent is not None else set())
        if sources:
            db.execute("INSERT INTO tainted_turns VALUES (?, ?)", (new_turn_id, ",".join(sorted(sources))))

    @staticmethod
    def _turn_taint(db, turn_id) -> set[str]:
        row = db.execute("SELECT sources FROM tainted_turns WHERE turn_id=?", (turn_id,)).fetchone()
        return set(row["sources"].split(",")) if row is not None else set()

    def turn_taint(self, turn_id: int) -> set[str]:
        """Untrusted sources, such as web or email, that a saved turn's text may derive from."""
        with self.transaction("BEGIN") as db:
            return self._turn_taint(db, turn_id)

    def chat_taint(self, task_id: int, parent_turn_id=_UNSET) -> set[str]:
        """Untrusted sources behind the turn that a new request continues: the given one, or the newest active one."""
        with self.transaction("BEGIN") as db:
            if parent_turn_id is _UNSET:
                active_ids, _, _ = self._active_branch_chain(db, task_id)
                parent_turn_id = active_ids[-1] if active_ids else None
            return self._turn_taint(db, parent_turn_id) if parent_turn_id is not None else set()

    def last_turn_id(self, task_id: int) -> int:
        with self.transaction("BEGIN") as db:
            return int(db.execute("SELECT coalesce(max(id), 0) FROM turns WHERE task_id=?", (task_id,)).fetchone()[0])

    def saved_since(self, task_id: int, turn_id: int, user_text: str) -> str | None:
        """The reply to user_text if it was saved after turn_id."""
        with self.transaction("BEGIN") as db:
            row = db.execute("SELECT final_text FROM turns WHERE task_id=? AND id>? AND user_text=? ORDER BY id LIMIT 1",
                             (task_id, turn_id, user_text)).fetchone()
            return row["final_text"] if row is not None else None

    def turn_lineage(self, task_id: int, turn_id: int) -> dict:
        """Return persisted metadata and sibling lineage for a specific turn."""
        with self.transaction("BEGIN") as db:
            self._task(db, task_id)
            row = db.execute(
                "SELECT id, user_text, COALESCE(tool_turns.shown, final_text) AS final_text FROM turns "
                "LEFT JOIN tool_turns ON tool_turns.turn_id=turns.id WHERE id=? AND task_id=?",
                (turn_id, task_id),
            ).fetchone()
            if row is None:
                raise JarvisError(f"Turn {turn_id} was not found in task {task_id}.")
            _, parent_by_turn, siblings_by_group = self._active_branch_chain(db, task_id)
            pid = parent_by_turn.get(turn_id)
            grp = self._branch_group(task_id, pid)
            siblings = siblings_by_group.get(grp, [turn_id])
            return {
                "id": int(row["id"]),
                "user_text": row["user_text"],
                "final_text": row["final_text"],
                "parent_turn_id": pid,
                "sibling_ids": list(siblings),
                "sibling_index": siblings.index(turn_id) if turn_id in siblings else 0,
                "sibling_count": len(siblings),
            }

    def select_branch(self, task_id: int, turn_id: int) -> list[dict]:
        """Switch the active conversation branch to include turn_id without losing sibling history."""
        with self.transaction("BEGIN IMMEDIATE") as db:
            self._task(db, task_id)
            exists = db.execute(
                "SELECT 1 FROM turns WHERE id=? AND task_id=?",
                (turn_id, task_id),
            ).fetchone()
            if exists is None:
                raise JarvisError(f"Turn {turn_id} was not found in task {task_id}.")
            self._ensure_linear_lineage(db, task_id)
            self._activate_path(db, task_id, turn_id)
        return self.history(task_id)

    def history(self, task_id, limit=100):
        """Display recent saved replies along the active branch, including sibling branch metadata."""
        with self.transaction("BEGIN") as db:
            self._task(db, task_id)
            active_ids, parent_by_turn, siblings_by_group = self._active_branch_chain(db, task_id)
            if not active_ids:
                return []
            selected_ids = active_ids[-limit:] if limit and len(active_ids) > limit else active_ids
            placeholders = ",".join("?" for _ in selected_ids)
            rows = db.execute(
                f"SELECT turns.id, user_text, COALESCE(tool_turns.shown, final_text) AS final_text, links "
                f"FROM turns LEFT JOIN desktop_references ON desktop_references.turn_id=turns.id "
                f"LEFT JOIN tool_turns ON tool_turns.turn_id=turns.id WHERE turns.id IN ({placeholders})",
                tuple(selected_ids),
            ).fetchall()
            by_id = {int(row["id"]): row for row in rows}
            result = []
            for tid in selected_ids:
                row = by_id.get(tid)
                if row is None:
                    continue
                pid = parent_by_turn.get(tid)
                grp = self._branch_group(task_id, pid)
                siblings = siblings_by_group.get(grp, [tid])
                result.append({
                    "id": tid,
                    "user_text": row["user_text"],
                    "final_text": row["final_text"],
                    "links": json.loads(row["links"]) if row["links"] else [],
                    "parent_turn_id": pid,
                    "sibling_ids": list(siblings),
                    "sibling_index": siblings.index(tid) if tid in siblings else 0,
                    "sibling_count": len(siblings),
                })
            return result

    def save_reference_turn(self, task_id, user_text, final_text, links, *, parent_turn_id=_UNSET, taint=(), db=None):
        """Keep desktop receipts available without feeding web or document evidence into later turns."""
        with self.writing(db) as db:
            if self._task(db, task_id)["status"] not in {"active", "waiting"}:
                return None
            turn_id = db.execute(
                "INSERT INTO turns(task_id,generation,user_text,final_text) VALUES(?,?,?,?)",
                (task_id, self._sprint(db)["generation"], user_text, final_text),
            ).lastrowid
            db.execute("INSERT INTO desktop_references VALUES(?,?)", (turn_id, json.dumps(links)))
            self._record_branch_turn(db, task_id, int(turn_id), parent_turn_id=parent_turn_id, taint=taint)
            return int(turn_id)

    def attach_links(self, turn_id, links):
        """Keep the sources of a turn that is already saved, to show them when the chat is opened again."""
        with self.writing() as db:
            db.execute("INSERT OR REPLACE INTO desktop_references VALUES(?,?)", (turn_id, json.dumps(links)))

    def snapshot(self, task_id, history_limit, *, parent_turn_id=_UNSET):
        with self.transaction("BEGIN") as db:
            return self.request_snapshot(db, task_id, history_limit, parent_turn_id=parent_turn_id)

    def request_snapshot(self, db, task_id, history_limit, *, parent_turn_id=_UNSET):
        task, sprint = self._task(db, task_id), self._sprint(db)
        if task["status"] not in {"active", "waiting"}:
            raise JarvisError("Use an active or waiting objective to ask a question.")
        linked = self._task(db, task["source_id"]) if task["source_id"] is not None else None
        if history_limit <= 0:
            return task, linked, [], sprint["generation"]
        active_ids, parent_by_turn, _ = self._active_branch_chain(db, task_id)
        if parent_turn_id is _UNSET:
            lineage_ids = active_ids
        elif parent_turn_id is None:
            lineage_ids = []
        else:
            if parent_turn_id not in parent_by_turn:
                raise JarvisError(f"Parent turn {parent_turn_id} was not found in task {task_id}.")
            lineage_ids = []
            cursor: int | None = parent_turn_id
            seen: set[int] = set()
            while cursor is not None and cursor not in seen:
                seen.add(cursor)
                lineage_ids.append(cursor)
                cursor = parent_by_turn.get(cursor)
            lineage_ids.reverse()
        if not lineage_ids:
            return task, linked, [], sprint["generation"]
        placeholders = ",".join("?" for _ in lineage_ids)
        rows = db.execute(
            f"SELECT id, user_text, final_text FROM turns WHERE task_id=? AND generation=? "
            f"AND id IN ({placeholders}) "
            # A turn with links only shows its evidence. One saved with a note of what ran may be built on.
            f"AND (NOT EXISTS (SELECT 1 FROM desktop_references WHERE turn_id=turns.id) "
            f"OR EXISTS (SELECT 1 FROM tool_turns WHERE turn_id=turns.id))",
            (task_id, sprint["generation"], *lineage_ids),
        ).fetchall()
        by_id = {int(row["id"]): row for row in rows}
        ordered = [by_id[tid] for tid in lineage_ids if tid in by_id]
        # Drop old turns in blocks, so the history sent starts at the same turn for several turns.
        start = block_start(len(ordered), len(ordered) - history_limit, history_block(history_limit))
        return task, linked, ordered[start:], sprint["generation"]

    def save_turn(self, task, generation, user_text, final_text, *, parent_turn_id=_UNSET, note=None, shown=None,
                  taint=()):
        """Save a turn. A tool turn passes note, which leads final_text, and shown, the text the user saw.

        taint names the untrusted sources that final_text derives from.
        """
        if note is not None:
            final_text = f"{note}\n\n{final_text}" if final_text else note
        with self.transaction("BEGIN IMMEDIATE") as db:
            latest = self._task(db, task["id"])
            if latest["revision"] != task["revision"] or self._sprint(db)["generation"] != generation:
                raise JarvisError("Task state changed while generating. The reply was not saved. Retry the turn.")
            turn_id = db.execute("INSERT INTO turns(task_id,generation,user_text,final_text) VALUES(?,?,?,?)",
                                 (task["id"], generation, user_text, final_text)).lastrowid
            if shown is not None:
                db.execute("INSERT INTO tool_turns VALUES(?,?)", (turn_id, shown))
            self._record_branch_turn(db, task["id"], int(turn_id), parent_turn_id=parent_turn_id, taint=taint)
            db.execute("UPDATE tasks SET revision=revision+1 WHERE id=?", (task["id"],))
            return int(turn_id)

    def tool_events(self, task_id):
        with self.transaction("BEGIN") as db:
            self._task(db, task_id)
            rows = db.execute(
                "SELECT attempt, time, stage, channel, names, code FROM tool_events WHERE task_id=? ORDER BY id",
                (task_id,),
            )
            return [dict(row) | {"names": json.loads(row["names"])} for row in rows]

    def log_tool(self, task_id, attempt, stage, channel, names, code, target=None):
        with self.transaction() as db:
            event_id = db.execute(
                "INSERT INTO tool_events(task_id, attempt, stage, channel, names, code) VALUES (?, ?, ?, ?, ?, ?)",
                (task_id, attempt, stage, channel, json.dumps(names), code),
            ).lastrowid
            if target:
                db.execute("INSERT INTO tool_targets VALUES (?, ?)", (event_id, target))

    def completed_tools(self, task_id, statuses, limit):
        """Newest completed tool outcomes for one objective: tool, status, short target and UTC time."""
        statuses = sorted(statuses)
        with self.transaction("BEGIN") as db:
            rows = db.execute(
                f"SELECT names, code, time, target FROM tool_events LEFT JOIN tool_targets "
                f"ON tool_targets.event_id=tool_events.id WHERE task_id=? AND stage='outcome' "
                f"AND code IN ({','.join('?' for _ in statuses)}) ORDER BY tool_events.id DESC LIMIT ?",
                (task_id, *statuses, limit),
            ).fetchall()
        result = []
        for row in rows:
            names = json.loads(row["names"])
            if names:
                result.append({"tool": names[0], "status": row["code"], "target": row["target"], "time": row["time"]})
        return result

    def tool_guard(self, db, task, generation, *, writes):
        latest = self._task(db, task["id"])
        return (latest["revision"] == task["revision"] and self._sprint(db)["generation"] == generation
                and (not writes or latest["status"] == "active"))
