"""Who or what each saved fact is about: entities and the names (aliases) that point to them.

Every project starts with the user ("you"), its projects, and the organizations and contacts in its outreach
ledger, each linked to its own entity. A fact's subject is the first part of its key (the "user" in user.name)
unless the user names one. A name that matches an alias exactly is that entity. Any other name becomes a new
entity, and compare_new() only suggests merging it with a similar one, by embedding similarity: nothing is merged
until the user accepts the suggestion.

A merge moves the aliases and points the merged entity at the one it joined (merged_into). Facts and ledger rows
keep the id they were saved with and are read through canonical(), so saved rows are never edited.
"""

import re
import struct

from .config import JarvisError


KINDS = ("user", "project", "organization", "contact", "other")
# Lowest cosine similarity (BAAI/bge-small-en-v1.5) at which a new name is suggested as the same entity. Measured on
# made-up names: variants such as "jon smith"/"John Smith" (0.83) and "mary"/"Maria" (0.76) score above it,
# unrelated names such as "initech"/"Initrode" (0.69) and "john smith"/"jsmith@acme.com" (0.64) below.
SIMILAR_FROM = 0.75
MAX_CANDIDATES = 3  # Merge suggestions kept for one new entity.
USER_ALIASES = ("user", "me", "you")
SCHEMA = """
CREATE TABLE IF NOT EXISTS entities (
    id INTEGER PRIMARY KEY, project TEXT NOT NULL REFERENCES projects(name),
    kind TEXT NOT NULL CHECK(kind IN ('user','project','organization','contact','other')),
    name TEXT NOT NULL, merged_into INTEGER REFERENCES entities(id),
    compared INTEGER NOT NULL DEFAULT 1, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS entity_kinds ON entities(project,kind,name);
CREATE TABLE IF NOT EXISTS entity_aliases (
    project TEXT NOT NULL REFERENCES projects(name), alias TEXT NOT NULL, label TEXT NOT NULL,
    entity_id INTEGER NOT NULL REFERENCES entities(id), embedding BLOB, PRIMARY KEY(project,alias)
);
CREATE INDEX IF NOT EXISTS entity_alias_owner ON entity_aliases(entity_id);
CREATE TABLE IF NOT EXISTS entity_merges (
    id INTEGER PRIMARY KEY, project TEXT NOT NULL REFERENCES projects(name),
    entity_id INTEGER NOT NULL REFERENCES entities(id), into_id INTEGER NOT NULL REFERENCES entities(id),
    alias TEXT NOT NULL, similar_to TEXT NOT NULL, similarity REAL NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending' CHECK(status IN ('pending','accepted','dismissed','superseded')),
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, decided_at TEXT, UNIQUE(entity_id,into_id)
);
CREATE INDEX IF NOT EXISTS entity_merge_status ON entity_merges(project,status,id);
"""
LEDGER_TABLES = {"organizations": ("domain", "organization"), "contacts": ("email", "contact")}


def alias_key(text):
    """How a name is matched: case and spacing ignored, and "_" read as a space, so acme_corp matches Acme Corp."""
    return " ".join(str(text).replace("_", " ").casefold().split())


def _columns(db, table):
    return {row[1]: (row[2] or "").upper() for row in db.execute(f"PRAGMA table_info({table})")}


def _has_table(db, name):
    return db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone() is not None


def canonical(db, entity_id):
    """The entity *entity_id* now stands for, after any merges, or None."""
    seen = set()
    while entity_id is not None and entity_id not in seen:
        seen.add(entity_id)
        row = db.execute("SELECT merged_into FROM entities WHERE id=?", (entity_id,)).fetchone()
        if row is None:
            return None
        if row[0] is None:
            return entity_id
        entity_id = row[0]
    return entity_id


def lookup(db, project, name):
    """The entity whose alias is exactly *name* (see alias_key), or None."""
    row = db.execute("SELECT entity_id FROM entity_aliases WHERE project=? AND alias=?",
                     (project, alias_key(name))).fetchone()
    return None if row is None else canonical(db, row[0])


def create(db, project, kind, name, *, compared=False):
    """A new entity named *name*. Unless *compared*, compare_new() looks for one it may be the same as."""
    if kind not in KINDS:
        raise JarvisError(f"Unknown entity kind {kind!r}.")
    return db.execute("INSERT INTO entities(project,kind,name,compared) VALUES(?,?,?,?)",
                      (project, kind, name, int(compared))).lastrowid


def add_alias(db, project, entity_id, label):
    """Point *label* at the entity. Returns the entity that already holds it, or None when it was free or its own."""
    alias = alias_key(label)
    if not alias:
        return None
    owner = db.execute("SELECT entity_id FROM entity_aliases WHERE project=? AND alias=?", (project, alias)).fetchone()
    if owner is None:
        db.execute("INSERT INTO entity_aliases(project,alias,label,entity_id) VALUES(?,?,?,?)",
                   (project, alias, str(label).strip(), entity_id))
        return None
    holder = canonical(db, owner[0])
    return None if holder == canonical(db, entity_id) else holder


def _suggest(db, project, entity_id, into_id, alias, similar_to, similarity):
    """Record a pending merge, the less specific entity into the more specific one, or the newer into the older."""
    def rank(row):
        return (row["kind"] != "user", row["kind"] == "other", row["id"])
    pair = sorted((dict(db.execute("SELECT id,kind FROM entities WHERE id=?", (entity,)).fetchone())
                   for entity in (entity_id, into_id)), key=rank)
    into, merged = pair[0]["id"], pair[1]["id"]
    if merged == entity_id:
        names = (alias, similar_to)
    else:
        names = (similar_to, alias)
    if db.execute("""SELECT 1 FROM entity_merges WHERE (entity_id=? AND into_id=?) OR (entity_id=? AND into_id=?)""",
                  (merged, into, into, merged)).fetchone():
        return None
    return db.execute("""INSERT INTO entity_merges(project,entity_id,into_id,alias,similar_to,similarity)
                         VALUES(?,?,?,?,?,?)""", (project, merged, into, *names, round(float(similarity), 4))).lastrowid


def resolve_name(db, project, name, kind="other"):
    """The entity for *name*: the one with that exact alias, else a new one that compare_new() will check."""
    if not alias_key(name):
        raise JarvisError("An entity needs a name.")
    found = lookup(db, project, name)
    if found is not None:
        return found
    entity_id = create(db, project, kind, " ".join(str(name).split()))
    add_alias(db, project, entity_id, name)
    return entity_id


def subject_of(db, project, key):
    """The entity a fact under *key* is about: the first part of the key names it."""
    return resolve_name(db, project, key.split(".", 1)[0].replace("_", " "))


def link_ledger_row(db, project, table, ident, name, *, compared=False):
    """Give an organization (by domain) or contact (by email) its entity, with its identifier and name as aliases.

    The identifier decides: a row whose domain or email is already an alias joins that entity. A name that another
    entity already holds stays with it, and the two are suggested for a merge rather than joined.
    """
    column, kind = LEDGER_TABLES[table]
    entity_id = lookup(db, project, ident)
    if entity_id is None:
        entity_id = create(db, project, kind, name, compared=compared)
        add_alias(db, project, entity_id, ident)
    holder = add_alias(db, project, entity_id, name)
    if holder is not None:
        _suggest(db, project, entity_id, holder, alias_key(name), alias_key(name), 1.0)
    db.execute(f"UPDATE {table} SET entity_id=? WHERE project=? AND {column}=?", (entity_id, project, ident))
    return entity_id


def ensure_ledger_columns(db):
    for table in LEDGER_TABLES:
        if _has_table(db, table) and "entity_id" not in _columns(db, table):
            db.execute(f"ALTER TABLE {table} ADD COLUMN entity_id INTEGER REFERENCES entities(id)")


def _ensure_assertion_entities(db):
    """Give memory_assertions an entity id column, moving the free-text entity notes of older databases to entities.

    Facts saved before entities take the subject their key names.
    """
    columns = _columns(db, "memory_assertions")
    if columns.get("entity_id") == "INTEGER":
        return
    if "entity_id" in columns:
        db.execute("ALTER TABLE memory_assertions RENAME COLUMN entity_id TO entity_note")
    db.execute("ALTER TABLE memory_assertions ADD COLUMN entity_id INTEGER REFERENCES entities(id)")
    note = "entity_note" if "entity_id" in columns else "NULL"
    rows = db.execute(f"SELECT id,project,key,{note} FROM memory_assertions ORDER BY id").fetchall()
    for assertion_id, project, key, text in rows:
        entity_id = (resolve_name(db, project, text) if text and alias_key(text) else subject_of(db, project, key))
        db.execute("UPDATE memory_assertions SET entity_id=? WHERE id=?", (entity_id, assertion_id))
    if note != "NULL":
        db.execute("ALTER TABLE memory_assertions DROP COLUMN entity_note")


def ensure_entities(db):
    """Create the tables and seed each project's entities: the user, every project, and unlinked ledger rows.

    Runs on every start and changes nothing once everything is linked. Seeded entities are not compared, since
    they are not new names; a ledger name already held by another entity is suggested for a merge. Older facts
    get their entities last, so the seeded aliases are there for their keys to match.
    """
    for statement in SCHEMA.split(";"):
        if statement.strip():
            db.execute(statement)
    ensure_ledger_columns(db)
    projects = [row[0] for row in db.execute("SELECT name FROM projects ORDER BY name").fetchall()]
    for project in projects:
        _seed(db, project, projects)
    if _has_table(db, "memory_assertions"):
        _ensure_assertion_entities(db)


def _seed(db, project, projects):
    if db.execute("SELECT 1 FROM entities WHERE project=? AND kind='user'", (project,)).fetchone() is None:
        user = create(db, project, "user", "You", compared=True)
        for alias in USER_ALIASES:
            add_alias(db, project, user, alias)
    for name in projects:
        if db.execute("SELECT 1 FROM entities WHERE project=? AND kind='project' AND name=?",
                      (project, name)).fetchone() is None:
            entity_id = create(db, project, "project", name, compared=True)
            holder = add_alias(db, project, entity_id, name)
            if holder is not None:
                _suggest(db, project, entity_id, holder, alias_key(name), alias_key(name), 1.0)
    own = db.execute("SELECT id FROM entities WHERE project=? AND kind='project' AND name=?", (project, project)).fetchone()
    if own is not None:
        add_alias(db, project, own[0], "project")
    for table, (column, _) in LEDGER_TABLES.items():
        if _has_table(db, table):
            for ident, name in db.execute(f"SELECT {column},name FROM {table} WHERE project=? AND entity_id IS NULL "
                                          f"ORDER BY {column}", (project,)).fetchall():
                link_ledger_row(db, project, table, ident, name, compared=True)


def identifier(alias):
    """True for an email address or domain. They are matched exactly but never compared: a contact's email
    looks like their organization's domain."""
    return "@" in alias or ("." in alias and " " not in alias)


def _comparable(left, right):
    """A person is never an organization or a project: two entities of different known kinds are not suggested."""
    return left == right or "other" in (left, right)


def _pack(vector):
    return struct.pack(f"<{len(vector)}f", *vector)


def _unpack(blob):
    return struct.unpack(f"<{len(blob) // 4}f", blob)


def _cosine(left, right):
    # Embeddings are L2-normalized, so the dot product is the cosine similarity.
    return sum(a * b for a, b in zip(left, right))


class Entities:
    def __init__(self, state, *, embedder=None):
        self.state = state
        self._embedder = embedder

    @property
    def embedder(self):
        if self._embedder is None:
            from .knowledge_vec import FastEmbedCpuEmbedder
            self._embedder = FastEmbedCpuEmbedder()
        return self._embedder

    def list(self):
        """Every entity still in use, with its aliases and what was merged into it."""
        project = self.state.project
        with self.state.transaction("BEGIN") as db:
            entities = [dict(row) for row in db.execute(
                "SELECT id,kind,name FROM entities WHERE project=? AND merged_into IS NULL ORDER BY kind,name,id",
                (project,))]
            for entity in entities:
                entity["aliases"] = [row[0] for row in db.execute(
                    "SELECT label FROM entity_aliases WHERE entity_id=? ORDER BY alias", (entity["id"],))]
                entity["merged"] = [row[0] for row in db.execute(
                    "SELECT id FROM entities WHERE merged_into=? ORDER BY id", (entity["id"],))]
        return entities

    def compare_new(self):
        """Suggest merges for entities not yet compared: each with up to MAX_CANDIDATES others with a similar alias.

        Embeddings run outside any write transaction and are kept on the alias, and are made again when the embedding
        model's name changes. When the embedding model is not available, nothing is marked compared, so the next call
        tries again. Returns the new suggestions.
        """
        from .knowledge_vec import use_vector_model

        project = self.state.project
        # Alias embeddings from another model are not comparable with new ones: clear them in every project.
        use_vector_model(self.state, "entity_aliases", self.embedder,
                         lambda db: db.execute("UPDATE entity_aliases SET embedding=NULL"))
        with self.state.transaction("BEGIN") as db:
            fresh = [row[0] for row in db.execute(
                "SELECT id FROM entities WHERE project=? AND compared=0 AND merged_into IS NULL ORDER BY id", (project,))]
            if not fresh:
                return []
            aliases = [dict(row) for row in db.execute(
                """SELECT a.alias,a.label,a.entity_id,a.embedding FROM entity_aliases AS a
                   JOIN entities AS e ON e.id=a.entity_id WHERE a.project=? AND e.merged_into IS NULL""", (project,))
                       if not identifier(row["alias"])]
            kinds = dict(db.execute("SELECT id,kind FROM entities WHERE project=?", (project,)).fetchall())
        missing = [row for row in aliases if row["embedding"] is None]
        if missing:
            vectors = self.embedder.embed_batch([row["alias"] for row in missing])
            if len(vectors) != len(missing):
                return []
            for row, vector in zip(missing, vectors):
                row["embedding"] = _pack(vector)
        found = []
        with self.state.transaction("BEGIN IMMEDIATE") as db:
            db.executemany("UPDATE entity_aliases SET embedding=? WHERE project=? AND alias=?",
                           [(row["embedding"], project, row["alias"]) for row in missing])
            vectors = {row["alias"]: _unpack(row["embedding"]) for row in aliases}
            for entity_id in fresh:
                if canonical(db, entity_id) != entity_id:
                    continue
                own = [row for row in aliases if row["entity_id"] == entity_id]
                best = {}
                for other in aliases:
                    target = canonical(db, other["entity_id"])
                    if target is None or target == entity_id or not _comparable(kinds[entity_id], kinds[target]):
                        continue
                    for mine in own:
                        score = _cosine(vectors[mine["alias"]], vectors[other["alias"]])
                        if score >= SIMILAR_FROM and score > best.get(target, (0,))[0]:
                            best[target] = (score, mine["alias"], other["alias"])
                ranked = sorted(best.items(), key=lambda item: -item[1][0])[:MAX_CANDIDATES]
                for target, (score, mine, theirs) in ranked:
                    suggestion = _suggest(db, project, entity_id, target, mine, theirs, score)
                    if suggestion is not None:
                        found.append(suggestion)
                db.execute("UPDATE entities SET compared=1 WHERE id=?", (entity_id,))
        return found

    def pending(self):
        """Merge suggestions waiting for the user, highest similarity first, with both entities named."""
        with self.state.transaction("BEGIN") as db:
            return [dict(row) for row in db.execute(
                """SELECT m.id,m.entity_id,a.name AS entity_name,a.kind AS entity_kind,m.into_id,
                          b.name AS into_name,b.kind AS into_kind,m.alias,m.similar_to,m.similarity,m.created_at
                   FROM entity_merges AS m JOIN entities AS a ON a.id=m.entity_id JOIN entities AS b ON b.id=m.into_id
                   WHERE m.project=? AND m.status='pending' ORDER BY m.similarity DESC,m.id""",
                (self.state.project,))]

    def _pending(self, db, merge_id):
        row = db.execute("SELECT * FROM entity_merges WHERE id=? AND project=?",
                         (merge_id, self.state.project)).fetchone()
        if row is None or row["status"] != "pending":
            raise JarvisError("This merge suggestion was already handled.")
        return row

    def accept(self, merge_id):
        """Merge as suggested: the entity's aliases move to the one it joins, and its facts follow through merged_into."""
        with self.state.transaction("BEGIN IMMEDIATE") as db:
            row = self._pending(db, merge_id)
            merged, into = canonical(db, row["entity_id"]), canonical(db, row["into_id"])
            if merged != into:
                if db.execute("SELECT kind FROM entities WHERE id=?", (merged,)).fetchone()[0] == "user":
                    merged, into = into, merged  # You stay you.
                db.execute("UPDATE entity_aliases SET entity_id=? WHERE entity_id=?", (into, merged))
                db.execute("UPDATE entities SET merged_into=? WHERE id=?", (into, merged))
            db.execute("UPDATE entity_merges SET status='accepted',decided_at=CURRENT_TIMESTAMP WHERE id=?", (merge_id,))
            # Other suggestions for the merged entity now concern the entity it joined.
            for other in db.execute("""SELECT id,entity_id,into_id FROM entity_merges WHERE project=? AND status='pending'
                                       AND (entity_id=? OR into_id=?)""", (self.state.project, merged, merged)).fetchall():
                left, right = canonical(db, other["entity_id"]), canonical(db, other["into_id"])
                taken = db.execute("""SELECT 1 FROM entity_merges WHERE id!=? AND ((entity_id=? AND into_id=?)
                                      OR (entity_id=? AND into_id=?))""", (other["id"], left, right, right, left)).fetchone()
                if left == right or taken:
                    db.execute("UPDATE entity_merges SET status='superseded',decided_at=CURRENT_TIMESTAMP WHERE id=?",
                               (other["id"],))
                else:
                    db.execute("UPDATE entity_merges SET entity_id=?,into_id=? WHERE id=?", (left, right, other["id"]))
            name = db.execute("SELECT name FROM entities WHERE id=?", (into,)).fetchone()[0]
        return {"id": merge_id, "status": "accepted", "entity_id": into, "name": name}

    def dismiss(self, merge_id):
        """Keep the two apart. The same pair is not suggested again."""
        with self.state.transaction("BEGIN IMMEDIATE") as db:
            self._pending(db, merge_id)
            db.execute("UPDATE entity_merges SET status='dismissed',decided_at=CURRENT_TIMESTAMP WHERE id=?", (merge_id,))
        return {"id": merge_id, "status": "dismissed"}
