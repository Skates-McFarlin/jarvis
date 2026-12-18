"""Per-turn lookup of saved memory facts: full-text and vector search over each fact's entity, key and value.

The two tables hold only the facts that are true right now (Memory.resolve as of now), and they are brought up to
date just before each lookup. Rows in memory_assertions are only ever added, so a fact leaves the tables once a
later row replaces or forgets it, and both searches also skip any row that is no longer current. The full-text and
vector rankings are merged with the same reciprocal rank fusion as document search.

Standing facts, whose keys name a preference, tone, style or constraint, apply to every reply rather than to one
topic, so each lookup returns all of them first, whatever the message says.

Vectors come from the CPU fastembed model document search uses. Without it, the lookup uses full-text search alone.
When that model's name or size differs from the one recorded for the vector table, the vectors are cleared and every
fact is embedded again.
"""

import hashlib
import json
import time

from .knowledge import _get_query_embed_executor, query_words
from .knowledge_vec import (
    DEFAULT_EMBEDDING_DIMS,
    DEFAULT_HYBRID_CANDIDATES,
    DEFAULT_RRF_K,
    FastEmbedCpuEmbedder,
    RetrievalTelemetry,
    reciprocal_rank_fusion,
    serialize_float32,
    use_vector_model,
)
from .entities import lookup as entity_named
from .memory import Memory


FACT_LIMIT = 8  # Ranked facts per lookup, not counting standing ones.
# Cosine distance cut-off for a vector match. A fact is a few words, so it sits further from a question about it than
# a document passage does. With BAAI/bge-small-en-v1.5 on six test questions over five facts, the matching fact was
# at 0.30 to 0.41 and unrelated ones mostly at 0.39 or more; the document cut-off of 0.36 missed some matches.
DEFAULT_FACT_MAX_DISTANCE = 0.42
STANDING_WORDS = ("preference", "tone", "style", "constraint")
MAX_KNN = 4096  # The most neighbours sqlite-vec returns from one query.
# What each indexed row was made from, so a fact is indexed again when its entity's name changes (after a merge).
INDEX_SCHEMA = """
CREATE TABLE IF NOT EXISTS memory_fact_index (
    project TEXT NOT NULL, assertion_id INTEGER NOT NULL, digest TEXT NOT NULL,
    embedded INTEGER NOT NULL DEFAULT 0, PRIMARY KEY(project, assertion_id)
)
"""


def is_standing(key):
    return any(word in key.lower() for word in STANDING_WORDS)


def fact_text(fact):
    return f"{fact['entity']}\n{fact['key']}\n{fact['value']}"


def _digest(fact):
    return hashlib.sha256(fact_text(fact).encode("utf-8")).hexdigest()


class FactIndex:
    def __init__(self, state, *, embedder=None, enable_vectors=True, max_vec_distance=DEFAULT_FACT_MAX_DISTANCE):
        self.state = state
        # Project-isolated, like the document index. The names use only hex digits from a digest.
        digest = hashlib.sha256(state.project.encode()).hexdigest()
        self.fts = "memory_facts_fts_" + digest
        self.vec_table = "memory_facts_vec_" + digest
        self._embedder = None if not enable_vectors else embedder if embedder is not None else FastEmbedCpuEmbedder()
        self._dims = int(getattr(self._embedder, "dimensions", DEFAULT_EMBEDDING_DIMS)) if self._embedder else 0
        self._max_vec_distance = float(max_vec_distance)
        self._vec_enabled = False
        self.last_search_telemetry = None
        with state.transaction() as db:
            db.execute(INDEX_SCHEMA)
            db.execute(f"CREATE VIRTUAL TABLE IF NOT EXISTS {self.fts} USING fts5(entity, key, value, tokenize='porter unicode61')")
            if self._embedder is not None:
                try:
                    self._create_vec(db)
                    self._vec_enabled = True
                except Exception:
                    self._vec_enabled = False
        if self._vec_enabled:
            use_vector_model(state, self.vec_table, self._embedder, self._clear_vectors)

    def _create_vec(self, db):
        db.execute(f"CREATE VIRTUAL TABLE IF NOT EXISTS {self.vec_table} USING "
                   f"vec0(assertion_id INTEGER PRIMARY KEY, embedding float[{self._dims}] distance_metric=cosine)")

    def _clear_vectors(self, db):
        """Remove vectors from another embedding model, so the next sync embeds every fact again."""
        db.execute(f"DROP TABLE IF EXISTS {self.vec_table}")
        self._create_vec(db)
        db.execute("UPDATE memory_fact_index SET embedded=0 WHERE project=?", (self.state.project,))

    def _vectors_on(self):
        return bool(self._vec_enabled and self._embedder is not None and self._embedder.is_available())

    def current(self, db):
        """The trusted facts true right now, by assertion id: active keys only, so untrusted, forgotten and
        conflicting ones are left out.

        "named" is True when the fact is about another entity than the one the first part of its key names.
        """
        facts = {}
        for key, item in Memory(self.state).resolve(db, include_untrusted=False).items():
            if item["status"] == "active":
                row = item["sources"][-1]
                if row.get("taint_level", "trusted") != "trusted":
                    continue
                named = row["entity_id"] is not None and row["entity_id"] != entity_named(
                    db, self.state.project, key.split(".", 1)[0])
                facts[row["id"]] = {"id": row["id"], "key": key, "value": row["value"], "entity": row["entity"] or "",
                                    "named": named}
        return facts

    def sync(self):
        """Bring both tables to the facts true now, embedding new ones outside the write lock. Returns those facts."""
        project = self.state.project
        with self.state.transaction("BEGIN") as db:
            facts = self.current(db)
            indexed = {row[0]: (row[1], row[2]) for row in db.execute(
                "SELECT assertion_id,digest,embedded FROM memory_fact_index WHERE project=?", (project,))}
        digests = {fact_id: _digest(fact) for fact_id, fact in facts.items()}
        stale = [fact_id for fact_id, (digest, _) in indexed.items() if digests.get(fact_id) != digest]
        fresh = [fact_id for fact_id in facts if fact_id not in indexed or fact_id in stale]
        vectors_on = self._vectors_on()
        unembedded = [fact_id for fact_id in facts if vectors_on and (fact_id in fresh or not indexed[fact_id][1])]
        vectors = self._embedder.embed_batch([fact_text(facts[i]) for i in unembedded]) if unembedded else []
        if len(vectors) != len(unembedded):
            unembedded, vectors = [], []  # The model failed; the facts stay findable by text and are embedded later.
        if not (stale or fresh or unembedded):
            return facts
        with self.state.transaction("BEGIN IMMEDIATE") as db:
            for fact_id in {*stale, *fresh, *unembedded}:
                if fact_id in stale or fact_id in fresh:
                    db.execute(f"DELETE FROM {self.fts} WHERE rowid=?", (fact_id,))
                if self._vec_enabled:
                    db.execute(f"DELETE FROM {self.vec_table} WHERE assertion_id=?", (fact_id,))
            db.executemany("DELETE FROM memory_fact_index WHERE project=? AND assertion_id=?",
                           [(project, fact_id) for fact_id in stale])
            for fact_id in fresh:
                fact = facts[fact_id]
                db.execute(f"INSERT INTO {self.fts}(rowid,entity,key,value) VALUES(?,?,?,?)",
                           (fact_id, fact["entity"], fact["key"], fact["value"]))
                db.execute("INSERT OR REPLACE INTO memory_fact_index(project,assertion_id,digest,embedded) "
                           "VALUES(?,?,?,0)", (project, fact_id, digests[fact_id]))
            for fact_id, vector in zip(unembedded, vectors):
                db.execute(f"INSERT INTO {self.vec_table}(assertion_id,embedding) VALUES(?,?)",
                           (fact_id, serialize_float32(vector)))
                db.execute("UPDATE memory_fact_index SET embedded=1 WHERE project=? AND assertion_id=?",
                           (project, fact_id))
        return facts

    def _fts_search(self, db, query, ids, limit):
        words = query_words(query)
        if not words:
            return []
        match = " OR ".join(f'"{word}"' for word in words)
        rows = db.execute(f"""SELECT rowid FROM {self.fts} WHERE {self.fts} MATCH ?
                              AND rowid IN (SELECT value FROM json_each(?))
                              ORDER BY bm25({self.fts},1.0,2.0,1.0),rowid LIMIT ?""",
                          (match, json.dumps(ids), limit))
        return [row[0] for row in rows]

    def _vec_search(self, db, vector, ids, limit):
        if not vector:
            return []
        try:
            rows = db.execute(f"""SELECT assertion_id,distance FROM {self.vec_table}
                                  WHERE embedding MATCH ? AND k=? ORDER BY distance""",
                              (serialize_float32(vector), min(MAX_KNN, max(int(limit), len(ids)))))
            wanted = set(ids)
            return [row[0] for row in rows if row[0] in wanted and row[1] <= self._max_vec_distance][:limit]
        except Exception:
            return []

    def lookup(self, query, *, limit=FACT_LIMIT):
        """The standing facts, then the other facts true now that best match *query*, best first.

        Each has id, key, value, entity and retrieval_source ("standing", "fts", "vec" or "hybrid").
        """
        started = time.perf_counter()
        facts = self.sync()
        standing = [facts[fact_id] | {"retrieval_source": "standing"}
                    for fact_id in sorted(facts, key=lambda fact_id: facts[fact_id]["key"])
                    if is_standing(facts[fact_id]["key"])]
        ids = sorted(fact_id for fact_id in facts if not is_standing(facts[fact_id]["key"]))
        if not ids or not str(query or "").strip():
            self.last_search_telemetry = None
            return [self._public(row) for row in standing]
        candidates = max(DEFAULT_HYBRID_CANDIDATES, int(limit))
        embedder_ok = self._vectors_on()
        with self.state.transaction("BEGIN") as db:
            use_vectors = embedder_ok and db.execute(
                "SELECT 1 FROM memory_fact_index WHERE project=? AND embedded=1 LIMIT 1",
                (self.state.project,)).fetchone() is not None
            if use_vectors:
                future = _get_query_embed_executor().submit(self._embedder.embed_query, query)
                try:
                    fts_ids = self._fts_search(db, query, ids, candidates)
                except BaseException:
                    future.cancel()
                    raise
                vec_ids = self._vec_search(db, future.result(), ids, candidates)
            else:
                fts_ids, vec_ids = self._fts_search(db, query, ids, candidates), []

        # Each fact's key stands in for a document path: keys are unique among current facts, so no two overlap.
        def rows(found):
            return [facts[fact_id] | {"path": facts[fact_id]["key"]} for fact_id in found]

        if vec_ids:
            hits, total = reciprocal_rank_fusion(rows(fts_ids), rows(vec_ids), k=DEFAULT_RRF_K, limit=limit)
        else:
            hits, total = [row | {"retrieval_source": "fts"} for row in rows(fts_ids[:limit])], len(fts_ids)
        mode = "hybrid" if fts_ids and vec_ids else "vec" if vec_ids else "fts"
        self.last_search_telemetry = RetrievalTelemetry(
            mode=mode, fts_hits=len(fts_ids), vec_hits=len(vec_ids), fused_hits=total, returned_hits=len(hits),
            sources=tuple(row["retrieval_source"] for row in standing + hits), vec_available=self._vec_enabled,
            embedder_available=embedder_ok, elapsed_ms=round((time.perf_counter() - started) * 1000.0, 2))
        return [self._public(row) for row in standing + hits]

    @staticmethod
    def _public(row):
        return {key: row[key] for key in ("id", "key", "value", "entity", "named", "retrieval_source")}


def prompt_facts(hits):
    """Lookup hits as the prompt shows them: each key's value, with who or what it is about when the key does not
    already say so. Sources and revisions stay out: they do not help the model answer and cost tokens every turn."""
    return {hit["key"]: {"value": hit["value"], "about": hit["entity"]} if hit["named"] else hit["value"]
            for hit in hits}
