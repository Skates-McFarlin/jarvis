"""Sprint memory stores only explicitly staged objective facts, user edits and suggestions the user accepted.

Suggested facts wait in memory_suggestions until the user accepts them. A fact accepted in this
prompt session enters the durable memory block only in the next session, so the cached system
prefix stays the same for the rest of this one.
"""

import json
import re
from collections import defaultdict
from datetime import date, datetime, time, timezone
from uuid import uuid4

from .config import JarvisError
from .decisions import CONFLICT


KEY = re.compile(r"[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*){1,3}\Z")
MAX_PENDING = 12
MAX_COMPARED = 5  # Saved facts the main model compares with a new one.
PENDING_DAYS = 14
SOURCE_BYTES = 512
_prompt_session = uuid4().hex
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
    valid_from TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, entity_id TEXT,
    UNIQUE(project,key,task_id),
    CHECK((authority='objective' AND task_id IS NOT NULL AND value IS NOT NULL)
        OR (authority='explicit' AND task_id IS NULL))
);
CREATE INDEX IF NOT EXISTS memory_keys ON memory_assertions(project,key,id);
CREATE INDEX IF NOT EXISTS sprint_job_tasks ON tasks(project,completed_generation,id);
"""
# Created by State on every start, so databases already past the baseline migration get it too.
SUGGESTIONS_SCHEMA = """
CREATE TABLE IF NOT EXISTS memory_suggestions (
    id INTEGER PRIMARY KEY, project TEXT NOT NULL REFERENCES projects(name), key TEXT NOT NULL,
    value TEXT NOT NULL, quote TEXT NOT NULL, replaces_key TEXT, replaces_value TEXT,
    status TEXT NOT NULL DEFAULT 'pending' CHECK(status IN ('pending','accepted','dismissed','expired')),
    task_id INTEGER, provenance TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    decided_at TEXT, prompt_session TEXT, assertion_ids TEXT NOT NULL DEFAULT '[]',
    conflicts TEXT NOT NULL DEFAULT '[]'
);
CREATE INDEX IF NOT EXISTS memory_suggestion_status ON memory_suggestions(project,status,id);
"""


def ensure_suggestion_columns(db):
    """Add columns that databases made before them lack."""
    columns = {row[1] for row in db.execute("PRAGMA table_info(memory_suggestions)")}
    if "conflicts" not in columns:
        db.execute("ALTER TABLE memory_suggestions ADD COLUMN conflicts TEXT NOT NULL DEFAULT '[]'")


def ensure_assertion_columns(db):
    """Add the validity columns to databases made before them, dating each old fact from when it was saved.

    The facts one sprint job saved share one date, the latest of them, so they still compare as one set.
    """
    columns = {row[1] for row in db.execute("PRAGMA table_info(memory_assertions)")}
    if "valid_from" not in columns:
        db.execute("ALTER TABLE memory_assertions ADD COLUMN valid_from TEXT")
        db.execute("""UPDATE memory_assertions SET valid_from=CASE authority WHEN 'objective' THEN
                          (SELECT MAX(o.created_at) FROM memory_assertions AS o WHERE o.authority='objective'
                           AND o.project=memory_assertions.project AND o.generation=memory_assertions.generation)
                      ELSE created_at END""")
    if "entity_id" not in columns:
        db.execute("ALTER TABLE memory_assertions ADD COLUMN entity_id TEXT")
    db.execute("CREATE INDEX IF NOT EXISTS memory_valid ON memory_assertions(project,key,valid_from,id)")


def utc_now():
    """The current time in the form SQLite's CURRENT_TIMESTAMP gives, which every stored date uses."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def parse_when(text, *, end_of_day=False):
    """A stored timestamp for a date or a date and time the user gave.

    A bare date starts at midnight, or ends at 23:59:59 with *end_of_day*, so "as of 2026-03-15" includes facts
    dated during that day. A time without a zone is local time.
    """
    text = str(text).strip()
    try:
        day = date.fromisoformat(text)
    except ValueError:
        try:
            moment = datetime.fromisoformat(text)
        except ValueError:
            raise JarvisError("Give a date as YYYY-MM-DD, or a date and time as YYYY-MM-DD HH:MM.") from None
        moment = moment.astimezone(timezone.utc)
    else:
        moment = datetime.combine(day, time(23, 59, 59) if end_of_day else time())
    return moment.strftime("%Y-%m-%d %H:%M:%S")


def prompt_session():
    return _prompt_session


def new_prompt_session():
    """Start a new prompt session, as after a model switch, so accepted facts enter the next prompt."""
    global _prompt_session
    _prompt_session = uuid4().hex
    return _prompt_session


def fact_words(key, value):
    return set(re.findall(r"[a-z0-9_]{2,}", f"{key} {value}".lower()))


def same_fact(left, right):
    return " ".join(str(left or "").casefold().split()) == " ".join(str(right or "").casefold().split())


def possible_conflicts(key, value, active, flagged=(), *, exclude=None):
    """Saved facts a suggestion may contradict, for the user to see when they review it.

    *flagged* holds keys the conflict check named. Without it, a saved fact under another key
    with the same last part (user.name and profile.name) and a different value is still shown.
    """
    leaf = key.rsplit(".", 1)[-1]
    found = []
    for name, known in sorted(active.items()):
        if name in (key, exclude) or same_fact(known, value):
            continue
        if name in flagged or name.rsplit(".", 1)[-1] == leaf:
            found.append({"key": name, "value": known})
    return found


def clip_source(text):
    data = " ".join(str(text).split()).encode("utf-8")
    return data[:SOURCE_BYTES].decode("utf-8", "ignore").strip() or "suggestion"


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


def with_ends(entries):
    """Copies of a key's rows, in timeline order, with valid_until: the date the next row of the same kind ended it.

    The end is derived, never stored. An objective row ends at the next sprint job's date, and None means it
    still holds.
    """
    ended = []
    for index, row in enumerate(entries):
        later = (other["valid_from"] for other in entries[index + 1:] if other["authority"] == row["authority"]
                 and (row["authority"] == "explicit" or other["valid_from"] > row["valid_from"]))
        ended.append(row | {"valid_until": next(later, None)})
    return ended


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
                count, now = 0, utc_now()  # A job's facts share a date, so differing values among them conflict.
                for task_id, state_json in tasks:
                    for key, value in json.loads(state_json).get("memory", {}).items():
                        db.execute("""INSERT INTO memory_assertions(project,key,value,authority,task_id,generation,source,
                                      valid_from) VALUES(?,?,?,'objective',?,?,?,?)""",
                                   (project, key, value, task_id, generation, f"task {task_id} / state.memory.{key}", now))
                        count += 1
                db.execute("UPDATE sprint_memory_jobs SET finished_at=CURRENT_TIMESTAMP WHERE project=? AND generation=?",
                           (project, generation))
                jobs.append({"generation": generation, "assertions": count})
        return jobs

    def jobs(self, db):
        return [dict(row) for row in db.execute("""SELECT generation,queued_at,finished_at FROM sprint_memory_jobs
            WHERE project=? ORDER BY generation""", (self.state.project,))]

    def check_conflicts(self, key, value, decisions):
        """Keys of the most similar saved facts that the main model says this one contradicts."""
        if decisions is None:
            return []
        with self.state.transaction("BEGIN") as db:
            existing = self.prompt_records(db)
        prefix, words = key.split(".")[0], fact_words(key, value)
        ranked = []
        for name, record in existing.items():
            known = record.get("value")
            if isinstance(known, str) and known.strip():
                score = (10 * (name == key) + 4 * (name.split(".")[0] == prefix)
                         + len(words & fact_words(name, known)))
                if score:
                    ranked.append((-score, name, known))
        found = []
        for _, name, known in sorted(ranked)[:MAX_COMPARED]:
            likely = decisions.conflict(known, value)
            if likely is None:
                break  # The model is busy or stopped, so the other facts would fare no better.
            if likely >= CONFLICT:
                found.append(name)
        return found

    def propose_fact(self, key, value, source, *, quote=None, task_id=None, replaces=None, decisions=None):
        """Stage a suggested fact for the user to accept or dismiss. Nothing reaches a prompt from here.

        Returns status "pending" for a new suggestion, "updated" when it replaced a pending suggestion
        for the same key, or "duplicate" / "dismissed" when it repeats a known or dismissed fact.
        """
        validate_entry(key, value)
        quote = " ".join(str(quote or value).split())[:SOURCE_BYTES]
        provenance = clip_source(source)
        flagged = self.check_conflicts(key, value, decisions)
        result = {"key": key, "value": value, "source": provenance}
        with self.state.transaction("BEGIN IMMEDIATE") as db:
            project = self.state.project
            self._expire(db)
            active = {name: record["value"] for name, record in self.prompt_records(db).items() if "value" in record}
            pending = [dict(row) for row in db.execute(
                "SELECT id,key,value FROM memory_suggestions WHERE project=? AND status='pending'", (project,))]
            if any(same_fact(known, value) for known in active.values()) or any(
                    same_fact(row["value"], value) for row in pending):
                return result | {"status": "duplicate"}
            dismissed = db.execute("SELECT value FROM memory_suggestions WHERE project=? AND key=? AND status='dismissed'",
                                   (project, key)).fetchall()
            if any(same_fact(row["value"], value) for row in dismissed):
                return result | {"status": "dismissed"}
            # Conflicts the model names stay a note: accepting a replacement forgets the old key, so only the
            # same key or the extractor's explicit choice may name it.
            replaces_key = key if key in active else replaces if replaces in active else None
            replaces_value = active.get(replaces_key)
            # Facts under other keys that this one may contradict are shown at review, not replaced.
            conflicts = possible_conflicts(key, value, active, flagged, exclude=replaces_key)
            result["possible_conflicts"] = conflicts
            same_key = next((row["id"] for row in pending if row["key"] == key), None)
            fields = (value, quote, replaces_key, replaces_value, task_id, provenance, json.dumps(conflicts))
            if same_key is not None:
                db.execute("""UPDATE memory_suggestions SET value=?,quote=?,replaces_key=?,replaces_value=?,task_id=?,
                              provenance=?,conflicts=?,created_at=CURRENT_TIMESTAMP WHERE id=?""",
                           (*fields, same_key))
                return result | {"status": "updated", "id": same_key, "replaces_key": replaces_key,
                                 "replaces_value": replaces_value}
            row_id = db.execute("""INSERT INTO memory_suggestions(value,quote,replaces_key,replaces_value,task_id,
                                   provenance,conflicts,project,key) VALUES(?,?,?,?,?,?,?,?,?)""",
                                (*fields, project, key)).lastrowid
            db.execute("""UPDATE memory_suggestions SET status='expired',decided_at=CURRENT_TIMESTAMP
                          WHERE id IN (SELECT id FROM memory_suggestions WHERE project=? AND status='pending'
                                       ORDER BY created_at DESC,id DESC LIMIT -1 OFFSET ?)""", (project, MAX_PENDING))
            return result | {"status": "pending", "id": row_id, "replaces_key": replaces_key,
                             "replaces_value": replaces_value}

    def _expire(self, db):
        db.execute("""UPDATE memory_suggestions SET status='expired',decided_at=CURRENT_TIMESTAMP
                      WHERE project=? AND status='pending' AND created_at < datetime('now', ?)""",
                   (self.state.project, f"-{PENDING_DAYS} days"))

    def pending(self):
        """Suggestions waiting for review, newest first. Suggestions older than PENDING_DAYS expire."""
        with self.state.transaction("BEGIN IMMEDIATE") as db:
            self._expire(db)
            rows = [dict(row) for row in db.execute(
                """SELECT id,key,value,quote,replaces_key,replaces_value,task_id,provenance,created_at,conflicts
                   FROM memory_suggestions WHERE project=? AND status='pending' ORDER BY created_at DESC,id DESC""",
                (self.state.project,))]
        for row in rows:
            row["conflicts"] = json.loads(row["conflicts"] or "[]")
        return rows

    def accept(self, suggestion_id, value=None):
        """Save a pending suggestion, edited if *value* is given. It enters prompts from the next session."""
        with self.state.transaction("BEGIN IMMEDIATE") as db:
            row = db.execute("SELECT * FROM memory_suggestions WHERE id=? AND project=?",
                             (suggestion_id, self.state.project)).fetchone()
            if row is None or row["status"] != "pending":
                raise JarvisError("This memory suggestion was already handled or has expired.")
            value = row["value"] if value is None else " ".join(str(value).split())
            validate_entry(row["key"], value)
            ids = [self._insert(db, row["key"], value, f"accepted suggestion {row['id']}: {row['provenance']}")]
            if row["replaces_key"] and row["replaces_key"] != row["key"]:
                ids.append(self._insert(db, row["replaces_key"], None,
                                        f"replaced by {row['key']} (suggestion {row['id']})"))
            db.execute("""UPDATE memory_suggestions SET status='accepted',value=?,decided_at=CURRENT_TIMESTAMP,
                          prompt_session=?,assertion_ids=? WHERE id=?""",
                       (value, _prompt_session, json.dumps(ids), row["id"]))
            return {"id": row["id"], "key": row["key"], "value": value, "revisions": ids,
                    "replaces_key": row["replaces_key"], "applies": "next_session"}

    def dismiss(self, suggestion_id):
        with self.state.transaction("BEGIN IMMEDIATE") as db:
            changed = db.execute("""UPDATE memory_suggestions SET status='dismissed',decided_at=CURRENT_TIMESTAMP
                                    WHERE id=? AND project=? AND status='pending'""",
                                 (suggestion_id, self.state.project)).rowcount
        if not changed:
            raise JarvisError("This memory suggestion was already handled or has expired.")
        return {"id": suggestion_id, "status": "dismissed"}

    def _insert(self, db, key, value, source, *, valid_from=None, entity_id=None):
        source = clip_source(source)
        generation = self.state._sprint(db)["generation"]
        return db.execute("""INSERT INTO memory_assertions(project,key,value,authority,generation,source,valid_from,
                             entity_id) VALUES(?,?,?,'explicit',?,?,?,?)""",
                          (self.state.project, key, value, generation, source, valid_from or utc_now(),
                           entity_id)).lastrowid

    def edit(self, key, value, source, *, valid_from=None, entity_id=None):
        """Save a revision of *key*, or forget it when *value* is None. Rows are only ever added.

        *valid_from* backdates it ("I moved in March"): it holds from that date until the next row for the key.
        """
        validate_entry(key, value if value is not None else "Forget")
        validate_entry(key, source)
        since = parse_when(valid_from) if valid_from is not None else utc_now()
        if since > utc_now():
            raise JarvisError("A fact cannot start in the future.")
        if entity_id is not None and (not isinstance(entity_id, str) or not entity_id.strip()
                                      or len(entity_id) > 128):
            raise JarvisError("An entity ID is nonempty text of at most 128 characters.")
        with self.state.transaction("BEGIN IMMEDIATE") as db:
            row_id = self._insert(db, key, value, source.strip(), valid_from=since, entity_id=entity_id)
            return {"revision": row_id, "key": key, "value": value, "source": source.strip(), "valid_from": since,
                    "entity_id": entity_id}

    def deferred_revisions(self, db):
        """Assertion ids from suggestions accepted in this prompt session, kept out of its prompts."""
        ids = set()
        for (raw,) in db.execute("""SELECT assertion_ids FROM memory_suggestions
                                    WHERE project=? AND status='accepted' AND prompt_session=?""",
                                 (self.state.project, _prompt_session)):
            ids.update(json.loads(raw))
        return ids

    def resolve(self, db, *, history=False, exclude=(), as_of=None):
        """Each key's fact as of a moment, by default now: active, forgotten or in conflict.

        A row holds from its valid_from until the valid_from of the next row for the key, so rows are never
        edited and a backdated row takes its place in the timeline. A row without a value means "no longer
        true". Explicit rows (the user's) outrank objective ones (sprint jobs) once any is in force. A sprint
        job's rows share a date; if they disagree the key is in conflict until a later row settles it. A key
        with no row in force yet is left out. *as_of* is a stored timestamp (see parse_when).
        """
        at = as_of or utc_now()
        grouped = defaultdict(list)
        for row in db.execute("""SELECT * FROM memory_assertions WHERE project=?
                                 ORDER BY key,COALESCE(valid_from,created_at),id""", (self.state.project,)):
            entry = dict(row)
            if entry["id"] in exclude:
                continue
            entry["valid_from"] = entry["valid_from"] or entry["created_at"]
            grouped[entry.pop("key")].append(entry)
        result = {}
        for key, entries in grouped.items():
            known = [row for row in entries if row["valid_from"] <= at]
            if not known:
                continue
            explicit = [row for row in known if row["authority"] == "explicit"]
            if explicit:
                latest = explicit[-1]
                current = {"status": "active" if latest["value"] is not None else "forgotten", "sources": [latest]}
            else:
                last = max((row["valid_from"], row["generation"]) for row in known)
                group = [row for row in known if (row["valid_from"], row["generation"]) == last]
                status = "active" if len({row["value"] for row in group}) == 1 else "conflict"
                current = {"status": status, "sources": group}
            if history:
                current["history"] = with_ends(entries)
            result[key] = current
        return result

    def prompt_facts(self, db, *, frozen=False):
        """prompt_records for the system prompt: each fact's value only, or its conflict status.

        A source carries a date and time and a revision is a row id. Neither helps the model answer, and
        both cost prompt tokens on every turn.
        """
        return {key: {"value": record["value"]} if "value" in record else record
                for key, record in self.prompt_records(db, frozen=frozen).items()}

    def prompt_records(self, db, *, frozen=False):
        """Active facts by key. *frozen* leaves out facts accepted in this prompt session."""
        records = {}
        for key, item in self.resolve(db, exclude=self.deferred_revisions(db) if frozen else ()).items():
            if item["status"] == "active":
                latest = item["sources"][-1]
                records[key] = {"value": latest["value"], "source": latest["source"], "revision": latest["id"]}
            elif item["status"] == "conflict":
                records[key] = {"status": "conflict"}
        return records
