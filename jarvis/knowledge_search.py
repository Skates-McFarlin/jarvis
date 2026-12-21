"""Hybrid FTS5, vector, and code-symbol retrieval mixin for Knowledge."""

"""Project-isolated full-text indexes and local source reconciliation."""

import atexit
import hashlib
import math
import os
import re
import sqlite3
import stat
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from .config import JarvisError
from .document_extract import MAX_DOCUMENT_BYTES, DocumentError, extract_document
from .knowledge_split import code_passages, html_passages
from .knowledge_vec import (
    DEFAULT_EMBEDDING_DIMS,
    DEFAULT_HYBRID_CANDIDATES,
    DEFAULT_MAX_VEC_DISTANCE,
    DEFAULT_RRF_K,
    FastEmbedCpuEmbedder,
    RetrievalTelemetry,
    reciprocal_rank_fusion,
    serialize_float32,
    use_vector_model,
)
from .sleep_queue import enqueue_row
from .tool_io import pinned_directory, relative_parts, win_open
from .tool_schema import ToolError
from .knowledge_docs import (
    CODE_EXTENSIONS,
    CODE_PARSER_VERSION,
    DATA_EXTENSIONS,
    DOCUMENT_PARSER_VERSION,
    DOC_TEXT_EXTENSIONS,
    EMBED_BATCH_SIZE,
    EXCLUDED_DIRS,
    EXCLUDED_FILES,
    EXCLUDED_SUFFIXES,
    FENCE,
    HEADING,
    HTML_EXTENSIONS,
    INCLUDED_HIDDEN_DIRS,
    LITERAL_EXTENSIONS,
    MAX_CHARS,
    MAX_DATA_BYTES,
    MAX_FILE_BYTES,
    NAME_PART,
    PARSER_VERSION,
    RECLAIM_BYTES,
    SCHEMA,
    SECTION,
    STAGING,
    STOP_WORDS,
    SUPPORTED,
    SyncStopped,
    TEXT_EXTENSIONS,
    VENV_NAME,
    WORD,
    _QUERY_EMBED_ATEXIT_REGISTERED,
    _QUERY_EMBED_EXECUTOR,
    _QUERY_EMBED_LOCK,
    _emit_progress,
    _get_query_embed_executor,
    _indexed_root_prefix,
    absolute_root,
    assign_root_labels,
    check_stop,
    close_query_embed_executor,
    code_words,
    document_sections,
    excluded_directory_name,
    is_code,
    normalize_root_key,
    parser_version,
    query_words,
    sections,
    source_files,
    words_in,
    workspace_candidates,
)


class _KnowledgeSearchMixin:
    """Space reclamation and hybrid retrieval methods mixed into Knowledge."""

    def _reclaim_space(self, db):
        """Return disk space to Windows after a large removal. Skipped while another connection is busy."""
        try:
            free = db.execute("PRAGMA freelist_count").fetchone()[0] * db.execute("PRAGMA page_size").fetchone()[0]
            wal = self.state.path.with_name(self.state.path.name + "-wal")
            if free >= RECLAIM_BYTES:
                # VACUUM may renumber rows that sqlite-vec addresses by rowid, so it only
                # runs on an empty index. It also enables the incremental form used otherwise.
                if db.execute("SELECT 1 FROM knowledge_files LIMIT 1").fetchone() is None:
                    db.execute("PRAGMA auto_vacuum=INCREMENTAL")
                    db.execute("VACUUM")
                else:
                    # execute() would stop after the first freed page.
                    db.executescript("PRAGMA incremental_vacuum")
            elif not wal.exists() or wal.stat().st_size < RECLAIM_BYTES:
                return
            db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
        except (OSError, sqlite3.OperationalError):
            pass

    def evidence_roots(self, db):
        """Map the label leading each stored path to its folder, or "" to the only folder."""
        roots = [absolute_root(row["root"]) for row in self._configured_roots(db)]
        if len(roots) > 1:
            return {label: str(root) for root, label in assign_root_labels(roots)}
        indexed = self._source(db)["indexed_root"]
        return {"": indexed} if indexed else {}

    def _fts_search(self, db, query, limit):
        words = query_words(query)
        if not words:
            return []
        match = " OR ".join(f'"{word}"' for word in words)
        rows = db.execute(f"""{SECTION} JOIN {self.fts} ON {self.fts}.rowid=s.id
            WHERE s.project=? AND {self.fts} MATCH ?
            ORDER BY bm25({self.fts},2.0,1.0),s.path,s.first_line,s.part,s.id LIMIT ?""",
                          (self.state.project, match, limit))
        return [dict(row) for row in rows]

    def _vec_search(self, db, query_vector, limit):
        if not self._vec_enabled or not query_vector:
            return []
        try:
            blob = serialize_float32(query_vector)
            rows = db.execute(
                f"""WITH knn AS (
                        SELECT chunk_id, distance
                        FROM {self.vec_table}
                        WHERE embedding MATCH ? AND k = ?
                        ORDER BY distance
                    )
                    SELECT s.id, s.path, s.heading, s.first_line, s.last_line, s.part, s.body,
                           f.sha256, l.location, knn.distance
                    FROM knn
                    JOIN knowledge_sections s ON s.id = knn.chunk_id
                    JOIN knowledge_files f USING(project, path)
                    LEFT JOIN knowledge_locations l ON l.section_id = s.id
                    WHERE s.project = ? AND knn.distance <= ?
                    ORDER BY knn.distance, s.path, s.first_line, s.part, s.id""",
                (blob, int(limit), self.state.project, self._max_vec_distance),
            )
            return [dict(row) for row in rows if not is_code(row["path"])]
        except Exception:
            return []

    def _code_search(self, db, query, limit):
        """Search the indexed source lines for the query's words, including words inside longer identifiers.

        Passages keep their line numbers, so each hit is a short line range. Rare words count for
        more, as do words in the name of the function or class around a passage.
        """
        words = code_words(query)
        if not words:
            return []
        db.create_function("is_code", 1, is_code, deterministic=True)
        found, counts = [], dict.fromkeys(words, 0)
        for row in db.execute(f"{SECTION} WHERE s.project=? AND is_code(s.path)", (self.state.project,)):
            if present := words_in(words, row["body"]):
                found.append((present, row))
                for word in present:
                    counts[word] += 1
        weights = {word: math.log(1 + len(found) / count) for word, count in counts.items() if count}

        def score(present, row):
            named = words_in(words, row["heading"])
            return sum(weights[word] for word in present) + sum(weights.get(word, 0) for word in named)

        ranked = sorted(found, key=lambda hit: (-score(*hit), hit[1]["path"], hit[1]["first_line"], hit[1]["part"]))
        return [dict(row) for _, row in ranked[:limit]]

    def _has_vectors(self, db) -> bool:
        if not self._vec_enabled:
            return False
        try:
            return db.execute(f"SELECT 1 FROM {self.vec_table} LIMIT 1").fetchone() is not None
        except Exception:
            return False

    def search(self, db, query, limit=3):
        """Fuse full-text matches with vector matches for prose and literal line matches for source code."""
        started = time.perf_counter()
        embedder_ok = bool(self._embedder is not None and self._embedder.is_available())
        use_vectors = bool(query and query.strip() and self._vec_enabled and embedder_ok and self._has_vectors(db))
        candidates = max(DEFAULT_HYBRID_CANDIDATES, int(limit))
        if use_vectors:
            # Run CPU query embedding concurrently with the text searches on the shared worker.
            pool = _get_query_embed_executor()
            vec_future = pool.submit(self._embedder.embed_query, query)
            try:
                fts_rows = self._fts_search(db, query, candidates)
                code_rows = self._code_search(db, query, candidates)
            except BaseException:
                vec_future.cancel()
                raise
            query_vec = vec_future.result()
            vec_rows = self._vec_search(db, query_vec, candidates) if query_vec else []
        else:
            code_rows = self._code_search(db, query, candidates)
            fts_rows = self._fts_search(db, query, candidates if code_rows else limit)
            vec_rows = []

        if use_vectors or code_rows:
            hits, total = reciprocal_rank_fusion(
                fts_rows, vec_rows, code_rows=code_rows, k=DEFAULT_RRF_K, limit=limit)
        else:
            hits, total = [row | {"retrieval_source": "fts"} for row in fts_rows], len(fts_rows)
        if not use_vectors or (fts_rows or code_rows) and not vec_rows:
            mode = "fts"
        elif vec_rows and not fts_rows and not code_rows:
            mode = "vec"
        else:
            mode = "hybrid"
        self.last_search_telemetry = RetrievalTelemetry(
            mode=mode,
            fts_hits=len(fts_rows),
            vec_hits=len(vec_rows),
            fused_hits=total,
            returned_hits=len(hits),
            sources=tuple(row["retrieval_source"] for row in hits),
            vec_available=self._vec_enabled,
            embedder_available=embedder_ok,
            elapsed_ms=round((time.perf_counter() - started) * 1000.0, 2),
            code_hits=len(code_rows),
        )
        return hits

    def has_documents(self, db):
        row = db.execute(
            """SELECT 1 FROM knowledge_files f WHERE project=? AND EXISTS (
               SELECT 1 FROM knowledge_sections s WHERE s.project=f.project AND s.path=f.path) LIMIT 1""",
            (self.state.project,),
        ).fetchone()
        return row is not None

    def budgeted_search(self, db, query, *, max_tokens=None, limit=3):
        """Return citation-preserving evidence dict fitted to max_tokens (if given)."""
        from .context_budget import fit_knowledge_evidence

        rows = self.search(db, query, limit=limit)
        evidence = {}
        for index, row in enumerate(rows, 1):
            location = ({"location": row["location"]} if row.get("location")
                        else {"lines": [row["first_line"], row["last_line"]]})
            evidence[f"D{index}"] = {
                "path": row["path"],
                "section": row["heading"],
                **location,
                "sha256": row["sha256"],
                "text": row["body"],
            }
        if max_tokens is None:
            return evidence, False
        return fit_knowledge_evidence(evidence, max_tokens, query=query)

    def corpus(self, db):
        return [dict(row) for row in db.execute(f"{SECTION} WHERE s.project=? ORDER BY s.id", (self.state.project,))]


