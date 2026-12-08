"""Sprint memory stores only explicitly staged objective facts and user edits."""

import json
import re
from collections import defaultdict

from .config import JarvisError


KEY = re.compile(r"[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*){1,3}\Z")
SCHEMA = """
CREATE TABLE IF NOT EXISTS sprint_memory_jobs (
    project TEXT NOT NULL REFERENCES projects(name), generation INTEGER NOT NULL,
    queued_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, finished_at TEXT,
    PRIMARY KEY(project,generation)
);
CREATE TABLE IF NOT EXISTS memory_assertions (
    id INTEGER PRIMARY KEY, project TEXT NOT NULL REFERENCES projects(name), key TEXT NOT NULL,
    value TEXT, authority TEXT NOT NULL CHECK(authority IN ('objective','explicit')),
    task_id INTEGER REFERENCES tasks(id), generation INTEGER NOT NULL,
    source TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(project,key,task_id),
    CHECK((authority='objective' AND task_id IS NOT NULL AND value IS NOT NULL)
        OR (authority='explicit' AND task_id IS NULL))
);
CREATE INDEX IF NOT EXISTS memory_keys ON memory_assertions(project,key,id);
CREATE INDEX IF NOT EXISTS sprint_job_tasks ON tasks(project,completed_generation,id);
"""


def validate_entry(key, value):
    if not isinstance(key, str) or len(key) > 64 or not KEY.fullmatch(key):
        raise JarvisError("Use a dotted memory key such as product.name or outreach.constraints.")
    if (not isinstance(value, str) or not value.strip() or len(value.encode("utf-8")) > 512
            or any(ord(char) < 32 and char != "\n" for char in value)):
        raise JarvisError("Memory values must be nonempty text of at most 512 UTF-8 bytes.")


def validate_staged(values):
    if not isinstance(values, dict) or len(values) > 12:
        raise JarvisError("The memory field accepts up to 12 named facts in a JSON object.")
    for key, value in values.items():
        validate_entry(key, value)


class Memory:
    def __init__(self, state):
        self.state = state

    def run(self):
        jobs = []
        with self.state.transaction("BEGIN") as db:
            pending = db.execute("SELECT 1 FROM sprint_memory_jobs WHERE project=? AND finished_at IS NULL",
                                 (self.state.project,)).fetchone()
        if not pending:
            return jobs
        with self.state.transaction("BEGIN IMMEDIATE") as db:
            project = self.state.project
            rows = db.execute("""SELECT generation FROM sprint_memory_jobs WHERE project=? AND finished_at IS NULL
                                 ORDER BY generation""", (project,)).fetchall()
            for (generation,) in rows:
                tasks = db.execute("SELECT id,state FROM tasks WHERE project=? AND completed_generation=? ORDER BY id",
                                   (project, generation)).fetchall()
                count = 0
                for task_id, state_json in tasks:
                    for key, value in json.loads(state_json).get("memory", {}).items():
                        db.execute("""INSERT INTO memory_assertions(project,key,value,authority,task_id,generation,source)
                                      VALUES(?,?,?,'objective',?,?,?)""",
                                   (project, key, value, task_id, generation, f"task {task_id} / state.memory.{key}"))
                        count += 1
                db.execute("UPDATE sprint_memory_jobs SET finished_at=CURRENT_TIMESTAMP WHERE project=? AND generation=?",
                           (project, generation))
                jobs.append({"generation": generation, "assertions": count})
        return jobs

    def jobs(self, db):
        return [dict(row) for row in db.execute("""SELECT generation,queued_at,finished_at FROM sprint_memory_jobs
            WHERE project=? ORDER BY generation""", (self.state.project,))]

    def check_conflicts(self, key, value, *, system_one=None):
        """Opt-in System One conflict check against top similar existing durable memory facts."""
        validate_entry(key, value)
        from .system_one import check_memory_conflicts
        with self.state.transaction("BEGIN") as db:
            existing = self.prompt_records(db)
        return check_memory_conflicts(key, value, existing, system_one)

    def propose_fact(self, key, value, source, *, system_one=None):
        """Propose a durable memory fact; flags contradictions for user review when System One check is enabled."""
        conflict = self.check_conflicts(key, value, system_one=system_one)
        if conflict.has_conflict:
            return {
                "status": "conflict_review_required",
                "key": key,
                "value": value,
                "source": source.strip(),
                "conflict": conflict.as_dict(),
            }
        committed = self.edit(key, value, source)
        return committed | {"status": "committed", "conflict": conflict.as_dict()}

    def edit(self, key, value, source):
        validate_entry(key, value if value is not None else "Forget")
        validate_entry(key, source)
        with self.state.transaction("BEGIN IMMEDIATE") as db:
            generation = self.state._sprint(db)["generation"]
            row_id = db.execute("""INSERT INTO memory_assertions(project,key,value,authority,generation,source)
                                  VALUES(?,?,?,'explicit',?,?)""",
                                (self.state.project, key, value, generation, source.strip())).lastrowid
            return {"revision": row_id, "key": key, "value": value, "source": source.strip()}

    def resolve(self, db, *, history=False):
        grouped = defaultdict(list)
        for row in db.execute("SELECT * FROM memory_assertions WHERE project=? ORDER BY key,id", (self.state.project,)):
            entry = dict(row)
            grouped[entry.pop("key")].append(entry)
        result = {}
        for key, entries in grouped.items():
            explicit = next((row for row in reversed(entries) if row["authority"] == "explicit"), None)
            if explicit:
                current = {"status": "active" if explicit["value"] is not None else "forgotten", "sources": [explicit]}
            elif len({row["value"] for row in entries}) == 1:
                current = {"status": "active", "sources": entries}
            else:
                current = {"status": "conflict", "sources": []}
            if history:
                current["history"] = entries
            result[key] = current
        return result

    def prompt_records(self, db):
        records = {}
        for key, item in self.resolve(db).items():
            if item["status"] == "active":
                latest = item["sources"][-1]
                records[key] = {"value": latest["value"], "source": latest["source"], "revision": latest["id"]}
            elif item["status"] == "conflict":
                records[key] = {"status": "conflict"}
        return records
