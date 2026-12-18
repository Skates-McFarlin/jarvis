"""Sprint memory stores only explicitly staged objective facts, user edits and suggestions the user accepted.

Suggested facts wait in memory_suggestions until the user accepts them. Saved facts reach a prompt only by the
per-turn lookup in fact_search.py, after the user's message, so a fact applies from the next turn.

Every assertion and suggestion points to the episode it came from: a chat turn, an email, a file or the
user's own edit. An episode keeps a reference to the source and a hash of its content when it was captured,
so explain() can open the exact source and tell whether it has changed since.

Every assertion also names the entity it is about (see entities.py): the one the user gave, else the one the first
part of its key names, so user.name is about the user.
"""

import hashlib
import json
import re
from collections import defaultdict
from datetime import date, datetime, time, timezone
from pathlib import Path

from .config import JarvisError
from .decisions import CONFLICT
from .entities import canonical, lookup as entity_lookup, resolve_name, subject_of


KEY = re.compile(r"[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*){1,3}\Z")
MAX_PENDING = 12
MAX_COMPARED = 5  # Saved facts the main model compares with a new one.
PENDING_DAYS = 14
SOURCE_BYTES = 512
EPISODE_KINDS = ("turn", "email", "file", "edit")
TAINT_LEVELS = ("trusted", "untrusted")
EDGE_DIRECTIONS = ("both", "outgoing", "incoming")
# ref is a turn id, a Fastmail message id, a file path, or for an edit the user's note.
EPISODES_SCHEMA = """
CREATE TABLE IF NOT EXISTS episodes (
    id INTEGER PRIMARY KEY, kind TEXT NOT NULL CHECK(kind IN ('turn','email','file','edit')),
    ref TEXT NOT NULL, content_hash TEXT NOT NULL, captured_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS episode_refs ON episodes(kind,ref,content_hash);
"""
SCHEMA = EPISODES_SCHEMA + """
CREATE TABLE IF NOT EXISTS sprint_memory_jobs (
    project TEXT NOT NULL REFERENCES projects(name), generation INTEGER NOT NULL,
    queued_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, finished_at TEXT,
    PRIMARY KEY(project,generation)
);
CREATE TABLE IF NOT EXISTS memory_assertions (
    id INTEGER PRIMARY KEY, project TEXT NOT NULL REFERENCES projects(name), key TEXT NOT NULL,
    value TEXT, authority TEXT NOT NULL CHECK(authority IN ('objective','explicit')),
    task_id INTEGER REFERENCES tasks(id), generation INTEGER NOT NULL,
    episode_id INTEGER NOT NULL REFERENCES episodes(id), created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    valid_from TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, entity_id INTEGER REFERENCES entities(id),
    object_entity_id INTEGER REFERENCES entities(id),
    taint_level TEXT NOT NULL DEFAULT 'trusted' CHECK(taint_level IN ('trusted','untrusted')),
    confidence REAL NOT NULL DEFAULT 1.0 CHECK(confidence >= 0.0 AND confidence <= 1.0),
    UNIQUE(project,key,task_id),
    CHECK((authority='objective' AND task_id IS NOT NULL AND value IS NOT NULL)
        OR (authority='explicit' AND task_id IS NULL))
);
CREATE INDEX IF NOT EXISTS memory_keys ON memory_assertions(project,key,id);
CREATE INDEX IF NOT EXISTS sprint_job_tasks ON tasks(project,completed_generation,id);
"""
# Created by State on every start, so databases already past the baseline migration get it too.
SUGGESTIONS_SCHEMA = EPISODES_SCHEMA + """
CREATE TABLE IF NOT EXISTS memory_suggestions (
    id INTEGER PRIMARY KEY, project TEXT NOT NULL REFERENCES projects(name), key TEXT NOT NULL,
    value TEXT NOT NULL, quote TEXT NOT NULL, replaces_key TEXT, replaces_value TEXT,
    status TEXT NOT NULL DEFAULT 'pending' CHECK(status IN ('pending','accepted','dismissed','expired')),
    task_id INTEGER, episode_id INTEGER NOT NULL REFERENCES episodes(id),
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    decided_at TEXT, prompt_session TEXT, assertion_ids TEXT NOT NULL DEFAULT '[]',
    conflicts TEXT NOT NULL DEFAULT '[]',
    taint_level TEXT NOT NULL DEFAULT 'trusted' CHECK(taint_level IN ('trusted','untrusted')),
    confidence REAL NOT NULL DEFAULT 1.0 CHECK(confidence >= 0.0 AND confidence <= 1.0),
    object_entity_id INTEGER REFERENCES entities(id)
);
CREATE INDEX IF NOT EXISTS memory_suggestion_status ON memory_suggestions(project,status,id);
"""


def ensure_suggestion_columns(db):
    """Add columns that databases made before them lack."""
    columns = {row[1] for row in db.execute("PRAGMA table_info(memory_suggestions)")}
    if "conflicts" not in columns:
        db.execute("ALTER TABLE memory_suggestions ADD COLUMN conflicts TEXT NOT NULL DEFAULT '[]'")
    if "taint_level" not in columns:
        db.execute("ALTER TABLE memory_suggestions ADD COLUMN taint_level TEXT NOT NULL DEFAULT 'trusted' "
                   "CHECK(taint_level IN ('trusted','untrusted'))")
    if "confidence" not in columns:
        db.execute("ALTER TABLE memory_suggestions ADD COLUMN confidence REAL NOT NULL DEFAULT 1.0 "
                   "CHECK(confidence >= 0.0 AND confidence <= 1.0)")
    if "object_entity_id" not in columns:
        db.execute("ALTER TABLE memory_suggestions ADD COLUMN object_entity_id INTEGER REFERENCES entities(id)")


def ensure_assertion_columns(db):
    """Add validity, taint, confidence and object-entity columns to databases made before them.

    Existing rows are backfilled with valid_from (from when saved; a sprint job's facts share their latest date),
    taint_level='trusted', and confidence=1.0 without mutating existing fact values.
    """
    columns = {row[1] for row in db.execute("PRAGMA table_info(memory_assertions)")}
    if "valid_from" not in columns:
        db.execute("ALTER TABLE memory_assertions ADD COLUMN valid_from TEXT")
        db.execute("""UPDATE memory_assertions SET valid_from=CASE authority WHEN 'objective' THEN
                          (SELECT MAX(o.created_at) FROM memory_assertions AS o WHERE o.authority='objective'
                           AND o.project=memory_assertions.project AND o.generation=memory_assertions.generation)
                      ELSE created_at END""")
    if "taint_level" not in columns:
        db.execute("ALTER TABLE memory_assertions ADD COLUMN taint_level TEXT NOT NULL DEFAULT 'trusted' "
                   "CHECK(taint_level IN ('trusted','untrusted'))")
    if "confidence" not in columns:
        db.execute("ALTER TABLE memory_assertions ADD COLUMN confidence REAL NOT NULL DEFAULT 1.0 "
                   "CHECK(confidence >= 0.0 AND confidence <= 1.0)")
    if "object_entity_id" not in columns:
        db.execute("ALTER TABLE memory_assertions ADD COLUMN object_entity_id INTEGER REFERENCES entities(id)")
    db.execute("CREATE INDEX IF NOT EXISTS memory_valid ON memory_assertions(project,key,valid_from,id)")
    db.execute("CREATE INDEX IF NOT EXISTS memory_object_entity ON memory_assertions(project,object_entity_id)")


def content_hash(content):
    """SHA-256 of text (as UTF-8) or bytes, as stored in episodes.content_hash."""
    data = content if isinstance(content, bytes) else str(content).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def capture(db, kind, ref, content, *, captured_at=None, reuse=True):
    """The id of the episode for *content* at *ref*, adding it unless the same one is already stored.

    An edit is always a new episode (*reuse* False), since each edit happened at its own time.
    """
    if kind not in EPISODE_KINDS:
        raise JarvisError(f"Unknown episode kind {kind!r}.")
    ref, digest = str(ref), content_hash(content)
    if reuse:
        row = db.execute("SELECT id FROM episodes WHERE kind=? AND ref=? AND content_hash=? ORDER BY id LIMIT 1",
                         (kind, ref, digest)).fetchone()
        if row is not None:
            return row[0]
    return db.execute("INSERT INTO episodes(kind,ref,content_hash,captured_at) VALUES(?,?,?,?)",
                      (kind, ref, digest, captured_at or utc_now())).lastrowid


def capture_turn(db, turn_id):
    """The episode for a saved chat turn: the user's message, as saved."""
    row = db.execute("SELECT user_text FROM turns WHERE id=?", (turn_id,)).fetchone()
    if row is None:
        raise JarvisError(f"Chat turn {turn_id} was not found.")
    return capture(db, "turn", turn_id, row[0])


def capture_edit(db, note, key, value, *, captured_at=None):
    """The episode for the user's own edit. *note* is what they said about it, such as "Memory panel"."""
    return capture(db, "edit", clip_source(note), f"{key}\n{'' if value is None else value}",
                   captured_at=captured_at, reuse=False)


def sprint_episode(db, task_id, staged):
    """The episode for the memory map the user staged on a completed objective."""
    return capture(db, "edit", f"task {task_id} state.memory", json.dumps(staged, sort_keys=True, ensure_ascii=False))


def find_turn(db, task_id, user_text):
    """The newest saved turn of *task_id* with this user text, else the newest turn of the task."""
    row = db.execute("SELECT id FROM turns WHERE task_id=? AND user_text=? ORDER BY id DESC LIMIT 1",
                     (task_id, user_text)).fetchone() or db.execute(
        "SELECT id FROM turns WHERE task_id=? ORDER BY id DESC LIMIT 1", (task_id,)).fetchone()
    return None if row is None else row[0]


def _flat(text):
    return " ".join(str(text or "").casefold().split())


def _legacy_turn(db, task_id, quote, provenance, created_at):
    """The episode for a suggestion saved before episodes: the newest turn of its chat that holds the quote.

    When that turn is gone, the episode keeps the old source text as its ref, so the label still reads.
    """
    if task_id is not None:
        for turn_id, text in db.execute("SELECT id,user_text FROM turns WHERE task_id=? ORDER BY id DESC", (task_id,)):
            if _flat(quote) and _flat(quote) in _flat(text):
                return capture(db, "turn", turn_id, text, captured_at=created_at)
    return capture(db, "turn", provenance, quote, captured_at=created_at)


def ensure_episodes(db):
    """Move databases made before episodes from short source text to episode ids.

    Suggestions map to the chat turn that holds their quote, accepted ones carry that turn to their facts, sprint
    facts to their objective's staged map, and every other fact to an edit episode that keeps its old note.
    """
    for statement in EPISODES_SCHEMA.split(";"):
        if statement.strip():
            db.execute(statement)
    suggestion_columns = {row[1] for row in db.execute("PRAGMA table_info(memory_suggestions)")}
    if "provenance" in suggestion_columns:
        if "episode_id" not in suggestion_columns:
            db.execute("ALTER TABLE memory_suggestions ADD COLUMN episode_id INTEGER REFERENCES episodes(id)")
        for row in db.execute("SELECT id,task_id,quote,provenance,created_at FROM memory_suggestions").fetchall():
            episode = _legacy_turn(db, row[1], row[2], row[3], row[4])
            db.execute("UPDATE memory_suggestions SET episode_id=? WHERE id=?", (episode, row[0]))
        db.execute("ALTER TABLE memory_suggestions DROP COLUMN provenance")
    assertion_columns = {row[1] for row in db.execute("PRAGMA table_info(memory_assertions)")}
    if "source" not in assertion_columns:
        return
    if "episode_id" not in assertion_columns:
        db.execute("ALTER TABLE memory_assertions ADD COLUMN episode_id INTEGER REFERENCES episodes(id)")
    suggestion_episodes = dict(db.execute("SELECT id,episode_id FROM memory_suggestions"))
    tasks = {}
    for row in db.execute("SELECT id,key,value,task_id,source,created_at FROM memory_assertions").fetchall():
        assertion_id, key, value, task_id, source, created_at = row
        found = re.match(r"(?:accepted suggestion |replaced by \S+ \(suggestion )(\d+)", source or "")
        if found and suggestion_episodes.get(int(found.group(1))) is not None:
            episode = suggestion_episodes[int(found.group(1))]
        elif task_id is not None:
            if task_id not in tasks:
                state = db.execute("SELECT state FROM tasks WHERE id=?", (task_id,)).fetchone()
                staged = json.loads(state[0]).get("memory", {}) if state else {}
                tasks[task_id] = sprint_episode(db, task_id, staged)
            episode = tasks[task_id]
        else:
            episode = capture_edit(db, source or "edit", key, value, captured_at=created_at)
        db.execute("UPDATE memory_assertions SET episode_id=? WHERE id=?", (episode, assertion_id))
    db.execute("ALTER TABLE memory_assertions DROP COLUMN source")


def episode_label(episode):
    """A short, readable name for an episode, such as "chat turn 41" or "your edit (Memory panel)"."""
    kind, ref = episode["kind"], episode["ref"]
    if kind == "turn":
        return f"chat turn {ref}" if str(ref).isdigit() else str(ref)
    if kind == "email":
        return f"email {ref}"
    if kind == "file":
        return f"file {ref}"
    return f"your edit ({ref})"


def _check(content, episode):
    if content is None:
        return "missing"
    return "unchanged" if content_hash(content) == episode["content_hash"] else "changed"


def open_episode(db, episode, key=None):
    """An episode with its source opened: the text, path or id it points to, and whether that source changed."""
    kind, ref = episode["kind"], episode["ref"]
    opened = {"episode_id": episode["id"], "kind": kind, "ref": ref, "captured_at": episode["captured_at"],
              "label": episode_label(episode)}
    if kind == "turn":
        row = None if not ref.isdigit() else db.execute("SELECT task_id,user_text FROM turns WHERE id=?",
                                                        (int(ref),)).fetchone()
        quote = db.execute("""SELECT quote FROM memory_suggestions WHERE episode_id=? AND (? IS NULL OR key=?)
                              ORDER BY id DESC LIMIT 1""", (episode["id"], key, key)).fetchone()
        opened |= {"task_id": row[0] if row else None, "text": row[1] if row else None,
                   "quote": quote[0] if quote else None, "check": _check(row[1] if row else None, episode)}
    elif kind == "file":
        path = Path(ref)
        try:
            content = path.read_bytes() if path.is_file() else None
        except OSError:
            content = None
        opened |= {"path": ref, "check": _check(content, episode)}
    elif kind == "email":
        opened |= {"message_id": ref, "check": "not_checked"}
    else:
        staged = re.fullmatch(r"task (\d+) state\.memory", ref)
        if staged:
            row = db.execute("SELECT state FROM tasks WHERE id=?", (int(staged.group(1)),)).fetchone()
            content = None if row is None else json.dumps(json.loads(row[0]).get("memory", {}), sort_keys=True,
                                                          ensure_ascii=False)
            opened |= {"task_id": int(staged.group(1)), "check": _check(content, episode)}
        else:
            opened |= {"note": ref, "check": "unchanged"}  # The edit itself is the source.
    return opened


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


def _validate_taint(taint_level):
    if taint_level not in TAINT_LEVELS:
        raise JarvisError("Taint level must be 'trusted' or 'untrusted'.")
    return taint_level


def _validate_confidence(confidence):
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        raise JarvisError("Confidence must be a number between 0.0 and 1.0.")
    value = float(confidence)
    if not (0.0 <= value <= 1.0):
        raise JarvisError("Confidence must be a number between 0.0 and 1.0.")
    return value


def _validate_entity_arg(entity):
    if entity is not None and not (isinstance(entity, int) and not isinstance(entity, bool)) and (
            not isinstance(entity, str) or not entity.strip() or len(entity) > 128):
        raise JarvisError("An entity is an entity ID or a name of at most 128 characters.")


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
                    staged = json.loads(state_json).get("memory", {})
                    if not staged:
                        continue
                    episode = sprint_episode(db, task_id, staged)
                    for key, value in staged.items():
                        db.execute("""INSERT INTO memory_assertions(project,key,value,authority,task_id,generation,
                                      episode_id,valid_from,entity_id) VALUES(?,?,?,'objective',?,?,?,?,?)""",
                                   (project, key, value, task_id, generation, episode, now,
                                    subject_of(db, project, key)))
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

    def propose_fact(self, key, value, episode_id, *, quote=None, task_id=None, replaces=None, decisions=None,
                     taint_level="trusted", confidence=1.0, object_entity=None):
        """Stage a suggested fact for the user to accept or dismiss. Nothing reaches a prompt from here.

        *episode_id* is the episode the fact came from (see capture_turn).

        Returns status "pending" for a new suggestion, "updated" when it replaced a pending suggestion
        for the same key, or "duplicate" / "dismissed" when it repeats a known or dismissed fact.
        """
        validate_entry(key, value)
        taint_level = _validate_taint(taint_level)
        confidence = _validate_confidence(confidence)
        _validate_entity_arg(object_entity)
        quote = " ".join(str(quote or value).split())[:SOURCE_BYTES]
        flagged = self.check_conflicts(key, value, decisions)
        result = {"key": key, "value": value, "episode_id": episode_id,
                  "taint_level": taint_level, "confidence": confidence}
        with self.state.transaction("BEGIN IMMEDIATE") as db:
            project = self.state.project
            if db.execute("SELECT 1 FROM episodes WHERE id=?", (episode_id,)).fetchone() is None:
                raise JarvisError("A memory suggestion needs the episode it came from.")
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
            object_entity_id = None if object_entity is None else self._entity(db, object_entity)
            result["object_entity_id"] = object_entity_id
            # Conflicts the model names stay a note: accepting a replacement forgets the old key, so only the
            # same key or the extractor's explicit choice may name it.
            replaces_key = key if key in active else replaces if replaces in active else None
            replaces_value = active.get(replaces_key)
            # Facts under other keys that this one may contradict are shown at review, not replaced.
            conflicts = possible_conflicts(key, value, active, flagged, exclude=replaces_key)
            result["possible_conflicts"] = conflicts
            same_key = next((row["id"] for row in pending if row["key"] == key), None)
            fields = (value, quote, replaces_key, replaces_value, task_id, episode_id, json.dumps(conflicts),
                      taint_level, confidence, object_entity_id)
            if same_key is not None:
                db.execute("""UPDATE memory_suggestions SET value=?,quote=?,replaces_key=?,replaces_value=?,task_id=?,
                              episode_id=?,conflicts=?,taint_level=?,confidence=?,object_entity_id=?,
                              created_at=CURRENT_TIMESTAMP WHERE id=?""",
                           (*fields, same_key))
                return result | {"status": "updated", "id": same_key, "replaces_key": replaces_key,
                                 "replaces_value": replaces_value}
            row_id = db.execute("""INSERT INTO memory_suggestions(value,quote,replaces_key,replaces_value,task_id,
                                   episode_id,conflicts,taint_level,confidence,object_entity_id,project,key)
                                   VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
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
                """SELECT s.id,key,value,quote,replaces_key,replaces_value,task_id,episode_id,created_at,conflicts,
                          s.taint_level,s.confidence,s.object_entity_id,e.kind,e.ref,e.captured_at
                   FROM memory_suggestions AS s JOIN episodes AS e ON e.id=s.episode_id WHERE project=? AND status='pending' ORDER BY created_at DESC,s.id DESC""",
                (self.state.project,))]
        for row in rows:
            row["conflicts"] = json.loads(row["conflicts"] or "[]")
            row["source"] = episode_label(row)
        return rows

    def accept(self, suggestion_id, value=None):
        """Save a pending suggestion, edited if *value* is given. The next turn's lookup can find it."""
        with self.state.transaction("BEGIN IMMEDIATE") as db:
            row = db.execute("SELECT * FROM memory_suggestions WHERE id=? AND project=?",
                             (suggestion_id, self.state.project)).fetchone()
            if row is None or row["status"] != "pending":
                raise JarvisError("This memory suggestion was already handled or has expired.")
            value = row["value"] if value is None else " ".join(str(value).split())
            validate_entry(row["key"], value)
            ids = [self._insert(db, row["key"], value, row["episode_id"],
                                object_entity_id=row["object_entity_id"],
                                taint_level="trusted", confidence=row["confidence"])]
            if row["replaces_key"] and row["replaces_key"] != row["key"]:
                ids.append(self._insert(db, row["replaces_key"], None, row["episode_id"]))
            db.execute("""UPDATE memory_suggestions SET status='accepted',value=?,decided_at=CURRENT_TIMESTAMP,
                          assertion_ids=? WHERE id=?""",
                       (value, json.dumps(ids), row["id"]))
            return {"id": row["id"], "key": row["key"], "value": value, "revisions": ids,
                    "replaces_key": row["replaces_key"], "applies": "next_turn"}

    def dismiss(self, suggestion_id):
        with self.state.transaction("BEGIN IMMEDIATE") as db:
            changed = db.execute("""UPDATE memory_suggestions SET status='dismissed',decided_at=CURRENT_TIMESTAMP
                                    WHERE id=? AND project=? AND status='pending'""",
                                 (suggestion_id, self.state.project)).rowcount
        if not changed:
            raise JarvisError("This memory suggestion was already handled or has expired.")
        return {"id": suggestion_id, "status": "dismissed"}

    def _insert(self, db, key, value, episode_id, *, valid_from=None, entity_id=None,
                object_entity_id=None, taint_level="trusted", confidence=1.0):
        taint_level = _validate_taint(taint_level)
        confidence = _validate_confidence(confidence)
        generation = self.state._sprint(db)["generation"]
        if entity_id is None:
            entity_id = subject_of(db, self.state.project, key)
        return db.execute("""INSERT INTO memory_assertions(project,key,value,authority,generation,episode_id,valid_from,
                             entity_id,object_entity_id,taint_level,confidence)
                             VALUES(?,?,?,'explicit',?,?,?,?,?,?,?)""",
                          (self.state.project, key, value, generation, episode_id, valid_from or utc_now(),
                           entity_id, object_entity_id, taint_level, confidence)).lastrowid

    def _entity(self, db, entity):
        """The entity id for *entity*: an id, or a name matched exactly against aliases, else a new entity."""
        if isinstance(entity, int) and not isinstance(entity, bool):
            found = canonical(db, entity)
            row = None if found is None else db.execute("SELECT project FROM entities WHERE id=?", (found,)).fetchone()
            if row is None or row[0] != self.state.project:
                raise JarvisError(f"Entity {entity} was not found.")
            return found
        return resolve_name(db, self.state.project, entity)

    def _find_entity(self, db, entity):
        """Resolve an existing entity id or alias without creating a new entity, or None if not found."""
        if isinstance(entity, int) and not isinstance(entity, bool):
            found = canonical(db, entity)
            row = None if found is None else db.execute("SELECT project FROM entities WHERE id=?", (found,)).fetchone()
            return found if row is not None and row[0] == self.state.project else None
        if not isinstance(entity, str) or not entity.strip():
            return None
        return entity_lookup(db, self.state.project, entity)

    def edit(self, key, value, source, *, valid_from=None, entity=None, object_entity=None,
             taint_level="trusted", confidence=1.0):
        """Save a revision of *key*, or forget it when *value* is None. Rows are only ever added.

        *valid_from* backdates it ("I moved in March"): it holds from that date until the next row for the key.
        *entity* says who or what it is about, as an entity id or a name; by default the first part of the key.
        *object_entity* optionally links the fact to a target entity (forming a subject -> object edge).
        A name that matches no alias becomes a new entity, which Entities.compare_new() may suggest merging.
        """
        validate_entry(key, value if value is not None else "Forget")
        validate_entry(key, source)
        taint_level = _validate_taint(taint_level)
        confidence = _validate_confidence(confidence)
        since = parse_when(valid_from) if valid_from is not None else utc_now()
        if since > utc_now():
            raise JarvisError("A fact cannot start in the future.")
        _validate_entity_arg(entity)
        _validate_entity_arg(object_entity)
        with self.state.transaction("BEGIN IMMEDIATE") as db:
            episode = capture_edit(db, source.strip(), key, value)
            entity_id = None if entity is None else self._entity(db, entity)
            object_entity_id = None if object_entity is None else self._entity(db, object_entity)
            row_id = self._insert(db, key, value, episode, valid_from=since, entity_id=entity_id,
                                  object_entity_id=object_entity_id, taint_level=taint_level, confidence=confidence)
            entity_id = canonical(db, db.execute("SELECT entity_id FROM memory_assertions WHERE id=?",
                                                 (row_id,)).fetchone()[0])
            name = db.execute("SELECT name FROM entities WHERE id=?", (entity_id,)).fetchone()[0]
            obj_id = canonical(db, object_entity_id) if object_entity_id is not None else None
            obj_name = (None if obj_id is None else
                        db.execute("SELECT name FROM entities WHERE id=?", (obj_id,)).fetchone()[0])
            return {"revision": row_id, "key": key, "value": value, "source": source.strip(), "episode_id": episode,
                    "valid_from": since, "entity_id": entity_id, "entity": name,
                    "object_entity_id": obj_id, "object_entity": obj_name,
                    "taint_level": taint_level, "confidence": confidence}

    def promote(self, assertion_id, source="promoted to trusted", *, confidence=None, valid_from=None):
        """Promote an untrusted assertion by appending a new trusted revision rather than mutating the old row."""
        if confidence is not None:
            confidence = _validate_confidence(confidence)
        since = parse_when(valid_from) if valid_from is not None else utc_now()
        if since > utc_now():
            raise JarvisError("A fact cannot start in the future.")
        with self.state.transaction("BEGIN IMMEDIATE") as db:
            row = db.execute("SELECT * FROM memory_assertions WHERE id=? AND project=?",
                             (assertion_id, self.state.project)).fetchone()
            if row is None:
                raise JarvisError(f"Memory assertion {assertion_id} was not found.")
            if row["taint_level"] == "trusted":
                raise JarvisError(f"Memory assertion {assertion_id} is already trusted.")
            validate_entry(row["key"], source)
            new_confidence = row["confidence"] if confidence is None else confidence
            episode = capture_edit(db, source.strip(), row["key"], row["value"])
            entity_id = canonical(db, row["entity_id"])
            obj_id = canonical(db, row["object_entity_id"]) if row["object_entity_id"] is not None else None
            row_id = self._insert(db, row["key"], row["value"], episode, valid_from=since, entity_id=entity_id,
                                  object_entity_id=obj_id, taint_level="trusted", confidence=new_confidence)
            name = None if entity_id is None else db.execute("SELECT name FROM entities WHERE id=?",
                                                            (entity_id,)).fetchone()[0]
            obj_name = None if obj_id is None else db.execute("SELECT name FROM entities WHERE id=?",
                                                              (obj_id,)).fetchone()[0]
            return {"revision": row_id, "promoted_from": assertion_id, "key": row["key"], "value": row["value"],
                    "source": source.strip(), "episode_id": episode, "valid_from": since,
                    "entity_id": entity_id, "entity": name, "object_entity_id": obj_id, "object_entity": obj_name,
                    "taint_level": "trusted", "confidence": new_confidence}

    def resolve(self, db, *, history=False, exclude=(), as_of=None, include_untrusted=False):
        """Each key's fact as of a moment, by default now: active, forgotten or in conflict.

        A row holds from its valid_from until the valid_from of the next row for the key, so rows are never
        edited and a backdated row takes its place in the timeline. A row without a value means "no longer
        true". Explicit rows (the user's) outrank objective ones (sprint jobs) once any is in force. A sprint
        job's rows share a date; if they disagree the key is in conflict until a later row settles it. A key
        with no row in force yet is left out. *as_of* is a stored timestamp (see parse_when).
        By default only rows with taint_level='trusted' are considered; pass *include_untrusted=True* for audit.
        """
        at = as_of or utc_now()
        grouped = defaultdict(list)
        names = {}

        def entity_info(eid):
            if eid is None:
                return None, None
            if eid not in names:
                found = canonical(db, eid)
                found_name = None if found is None else db.execute(
                    "SELECT name FROM entities WHERE id=?", (found,)).fetchone()
                names[eid] = (found, found_name[0] if found_name else None)
            return names[eid]

        taint_filter = "" if include_untrusted else " AND a.taint_level='trusted'"
        for row in db.execute(f"""SELECT a.*,e.kind AS episode_kind,e.ref AS episode_ref FROM memory_assertions AS a
                                 JOIN episodes AS e ON e.id=a.episode_id WHERE a.project=?{taint_filter}
                                 ORDER BY key,COALESCE(valid_from,created_at),a.id""", (self.state.project,)):
            entry = dict(row)
            if entry["id"] in exclude:
                continue
            # A merged entity reads as the one it joined.
            entry["entity_id"], entry["entity"] = entity_info(entry["entity_id"])
            entry["object_entity_id"], entry["object_entity"] = entity_info(entry.get("object_entity_id"))
            entry["source"] = episode_label({"kind": entry.pop("episode_kind"), "ref": entry.pop("episode_ref")})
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

    def edges(self, entity, *, include_untrusted=False, as_of=None, direction="both"):
        """Active facts connected to *entity* as subject (outgoing), object (incoming), or both."""
        if direction not in EDGE_DIRECTIONS:
            raise JarvisError("Direction must be 'both', 'outgoing', or 'incoming'.")
        with self.state.transaction("BEGIN") as db:
            target_id = self._find_entity(db, entity)
            if target_id is None:
                return []
            resolved = self.resolve(db, as_of=as_of, include_untrusted=include_untrusted)
        found = []
        for key, item in resolved.items():
            if item["status"] != "active":
                continue
            row = item["sources"][-1]
            is_subject = row["entity_id"] == target_id
            is_object = row["object_entity_id"] == target_id
            if direction == "outgoing" and not is_subject:
                continue
            if direction == "incoming" and not is_object:
                continue
            if direction == "both" and not (is_subject or is_object):
                continue
            edge_dir = "self" if (is_subject and is_object) else "outgoing" if is_subject else "incoming"
            found.append({
                "revision": row["id"], "key": key, "value": row["value"],
                "entity_id": row["entity_id"], "entity": row["entity"],
                "object_entity_id": row["object_entity_id"], "object_entity": row["object_entity"],
                "direction": edge_dir, "taint_level": row["taint_level"], "confidence": row["confidence"],
                "valid_from": row["valid_from"], "source": row["source"],
            })
        return found

    def explain(self, key, *, as_of=None, include_untrusted=True):
        """Why Jarvis holds *key*: each row in force for it, with its episode opened to the exact source.

        A chat turn gives the saved message and its chat, a file its path, an email its Fastmail message id and an
        edit the user's note. "check" compares the source now with the hash taken when it was captured: unchanged,
        changed, missing, or not_checked for an email, which is not fetched here.
        Includes untrusted facts by default for audit/review.
        """
        with self.state.transaction("BEGIN") as db:
            item = self.resolve(db, as_of=as_of, include_untrusted=include_untrusted).get(key)
            if item is None:
                raise JarvisError(f"Nothing is saved under {key}.")
            sources = []
            for row in item["sources"]:
                episode = dict(db.execute("SELECT * FROM episodes WHERE id=?", (row["episode_id"],)).fetchone())
                sources.append({"revision": row["id"], "value": row["value"], "valid_from": row["valid_from"],
                                "taint_level": row["taint_level"], "confidence": row["confidence"],
                                "entity_id": row["entity_id"], "entity": row["entity"],
                                "object_entity_id": row["object_entity_id"], "object_entity": row["object_entity"],
                                **open_episode(db, episode, key)})
        return {"key": key, "status": item["status"], "sources": sources}

    def prompt_records(self, db):
        """Active trusted facts by key, and trusted keys in conflict."""
        records = {}
        for key, item in self.resolve(db, include_untrusted=False).items():
            if item["status"] == "active":
                latest = item["sources"][-1]
                if latest.get("taint_level", "trusted") != "trusted":
                    continue
                records[key] = {"value": latest["value"], "source": latest["source"], "revision": latest["id"]}
            elif item["status"] == "conflict":
                records[key] = {"status": "conflict"}
        return records
