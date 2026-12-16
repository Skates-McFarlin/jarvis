"""Single-file hybrid search primitives: sqlite-vec loading, CPU-only embeddings, and RRF fusion.

Strict import boundary: this module must never import PySide6 or any GUI toolkit.
All embeddings execute strictly on CPU (never allocating GPU VRAM).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import importlib.util
import logging
import math
import os
import sqlite3
import struct
import threading
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence


logger = logging.getLogger(__name__)

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_EMBEDDING_DIMS = 384
DEFAULT_RRF_K = 60
DEFAULT_HYBRID_CANDIDATES = 20
DEFAULT_MAX_VEC_DISTANCE = 0.36
# Single-threaded inference on one passage at a time, run side by side, measured about
# three times faster than padded batches of 32 on an i7-14650HX, with the same vectors.
DEFAULT_EMBED_WORKERS = max(1, min(12, (os.cpu_count() or 2) // 2))


# Which embedding model made the vectors in each vector store, so the database file can move between installs: the
# rest of it does not depend on any model, and vectors from another model are cleared and embedded again.
VECTOR_MODELS_SCHEMA = """
CREATE TABLE IF NOT EXISTS vector_models (
    vector_table TEXT PRIMARY KEY, model TEXT NOT NULL, dimensions INTEGER NOT NULL
)
"""
# Vectors saved before vector_models existed: Jarvis had only ever used this model.
LEGACY_VECTOR_MODEL = (DEFAULT_EMBEDDING_MODEL, DEFAULT_EMBEDDING_DIMS)


def use_vector_model(state, table: str, embedder, clear) -> bool:
    """Record *embedder*'s model as the one behind *table*'s vectors.

    When the vectors there came from another model or have another size, clear(db) removes them in the same write
    transaction, and the caller embeds again. Returns True when it did. The usual case, where the recorded model
    matches, takes no write lock.
    """
    model = (str(embedder.model_name), int(embedder.dimensions))

    def recorded(db):
        db.execute(VECTOR_MODELS_SCHEMA)
        row = db.execute("SELECT model,dimensions FROM vector_models WHERE vector_table=?", (table,)).fetchone()
        return None if row is None else (str(row[0]), int(row[1]))

    with state.transaction() as db:
        if recorded(db) == model:
            return False
    with state.transaction("BEGIN IMMEDIATE") as db:
        stored = recorded(db)
        if stored == model:
            return False
        changed = (stored or LEGACY_VECTOR_MODEL) != model
        if changed:
            clear(db)
        db.execute("INSERT OR REPLACE INTO vector_models(vector_table,model,dimensions) VALUES(?,?,?)",
                   (table, *model))
    return changed


def default_embedding_cache() -> str | None:
    """Keep model weights out of Temp, where a disk cleanup would silently turn off semantic search."""
    local = os.environ.get("LOCALAPPDATA")
    if os.environ.get("FASTEMBED_CACHE_PATH") or not local:
        return None  # fastembed applies its own setting or default.
    return str(Path(local) / "JarvisRuntime" / "fastembed")


_MODEL_CACHE_LOCK = threading.Lock()
_MODEL_CACHE: dict[tuple[str, int | None, str | None], Any] = {}


class CpuEmbedder(Protocol):
    """Protocol for CPU-only dense text embedders."""

    @property
    def dimensions(self) -> int: ...

    @property
    def model_name(self) -> str: ...

    def is_available(self) -> bool: ...

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


def is_sqlite_vec_installed() -> bool:
    return importlib.util.find_spec("sqlite_vec") is not None


def load_sqlite_vec(conn: sqlite3.Connection) -> bool:
    """Attempt to load the sqlite-vec extension on an open SQLite connection.

    Returns True if loaded successfully, or False gracefully if sqlite-vec is
    unavailable or extension loading is unsupported.
    """
    try:
        import sqlite_vec  # type: ignore[import-not-found]
    except Exception:
        return False
    try:
        conn.enable_load_extension(True)
        try:
            sqlite_vec.load(conn)
        finally:
            conn.enable_load_extension(False)
        return True
    except Exception as exc:
        logger.debug("sqlite-vec extension could not be loaded: %s", exc)
        return False


def serialize_float32(vector: Sequence[float]) -> bytes:
    """Serialize a float sequence into compact little-endian float32 bytes for sqlite-vec."""
    return struct.pack(f"<{len(vector)}f", *(float(v) for v in vector))


def normalize_vector(vector: Sequence[float]) -> list[float]:
    """L2-normalize a dense vector for cosine similarity."""
    floats = [float(v) for v in vector]
    norm = math.sqrt(sum(v * v for v in floats))
    if norm <= 1e-12:
        return floats
    return [v / norm for v in floats]


class FastEmbedCpuEmbedder:
    """Lazy, strictly CPU-only ONNX embedder backed by fastembed (BAAI/bge-small-en-v1.5, 384 dims).

    Never uses GPU VRAM: always passes providers=["CPUExecutionProvider"].
    Falls back cleanly if fastembed or local model weights are unavailable.
    """

    def __init__(
        self,
        *,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        dimensions: int = DEFAULT_EMBEDDING_DIMS,
        batch_size: int = 1,
        threads: int | None = 1,
        workers: int = DEFAULT_EMBED_WORKERS,
        cache_dir: str | None = None,
    ) -> None:
        self._model_name = model_name
        self._dimensions = int(dimensions)
        self._batch_size = max(1, int(batch_size))
        self._threads = threads
        self._workers = max(1, int(workers))
        self._cache_dir = cache_dir if cache_dir is not None else default_embedding_cache()
        self._lock = threading.Lock()
        self._model: Any | None = None
        self._failed: bool = False
        self._last_error: str | None = None

    @property
    def dimensions(self) -> int:
        return self._dimensions

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def last_error(self) -> str | None:
        return self._last_error

    def is_available(self) -> bool:
        if self._failed:
            return False
        return importlib.util.find_spec("fastembed") is not None

    def _ensure_model(self) -> Any | None:
        with self._lock:
            if self._model is not None:
                return self._model
            if self._failed:
                return None
            cache_key = (
                self._model_name,
                max(1, int(self._threads)) if self._threads is not None else None,
                str(self._cache_dir) if self._cache_dir is not None else None,
            )
            with _MODEL_CACHE_LOCK:
                cached = _MODEL_CACHE.get(cache_key)
                if cached is not None:
                    self._model = cached
                    return self._model
            try:
                from fastembed import TextEmbedding  # type: ignore[import-not-found]

                kwargs: dict[str, Any] = {
                    "model_name": self._model_name,
                    "providers": ["CPUExecutionProvider"],
                }
                if self._threads is not None:
                    kwargs["threads"] = max(1, int(self._threads))
                if self._cache_dir is not None:
                    kwargs["cache_dir"] = str(self._cache_dir)
                model = TextEmbedding(**kwargs)
                with _MODEL_CACHE_LOCK:
                    _MODEL_CACHE.setdefault(cache_key, model)
                    self._model = _MODEL_CACHE[cache_key]
                return self._model
            except Exception as exc:
                self._failed = True
                self._last_error = str(exc)
                logger.info("CPU embedder (%s) unavailable; falling back to FTS5-only: %s", self._model_name, exc)
                return None

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._ensure_model()
        if model is None:
            return []
        try:
            items = list(texts)
            batches = [items[start:start + self._batch_size] for start in range(0, len(items), self._batch_size)]

            def encode(batch: list[str]) -> list[list[float]]:
                return [normalize_vector(vec.tolist() if hasattr(vec, "tolist") else list(vec))
                        for vec in model.embed(batch, batch_size=self._batch_size)]

            if len(batches) == 1:
                return encode(batches[0])
            with ThreadPoolExecutor(max_workers=min(self._workers, len(batches))) as pool:
                return [vec for group in pool.map(encode, batches) for vec in group]
        except Exception as exc:
            with self._lock:
                self._failed = True
                self._last_error = str(exc)
            logger.warning("CPU embedding batch failed; falling back to FTS5-only: %s", exc)
            return []

    def embed_query(self, text: str) -> list[float]:
        batch = self.embed_batch([text])
        return batch[0] if batch else []


@dataclass(frozen=True)
class RetrievalTelemetry:
    """Diagnostics metadata recorded for each knowledge retrieval query."""

    mode: str  # "hybrid" | "fts" | "vec"
    fts_hits: int
    vec_hits: int
    fused_hits: int
    returned_hits: int
    sources: tuple[str, ...]
    vec_available: bool
    embedder_available: bool
    elapsed_ms: float = 0.0
    code_hits: int = 0

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["sources"] = list(self.sources)
        return data


def _passages_overlap(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    """Return True if two passages refer to the same or overlapping region of a document."""
    if a.get("id") is not None and a.get("id") == b.get("id"):
        return True
    if a.get("path") != b.get("path"):
        # The same passage in a byte-identical copy of the file adds nothing.
        return bool(a.get("sha256")) and all(
            a.get(key) == b.get(key) for key in ("sha256", "location", "first_line", "part", "body"))
    loc_a = a.get("location")
    loc_b = b.get("location")
    if loc_a or loc_b:
        return bool(loc_a and loc_b and loc_a == loc_b and a.get("part") == b.get("part"))
    if a.get("heading") != b.get("heading"):
        return False
    a_start, a_end = int(a.get("first_line", 0)), int(a.get("last_line", 0))
    b_start, b_end = int(b.get("first_line", 0)), int(b.get("last_line", 0))
    return a_start <= b_end and b_start <= a_end


def reciprocal_rank_fusion(
    fts_rows: Sequence[Mapping[str, Any]],
    vec_rows: Sequence[Mapping[str, Any]],
    *,
    code_rows: Sequence[Mapping[str, Any]] = (),
    k: int = DEFAULT_RRF_K,
    limit: int = 3,
) -> tuple[list[dict[str, Any]], int]:
    """Fuse FTS5 BM25 and sqlite-vec KNN results using Reciprocal Rank Fusion (k=60).

    score(d) = 1/(k + rank_fts(d)) + 1/(k + rank_vec(d))

    Deduplicates overlapping passages while preserving exact provenance metadata
    (path, heading, first_line, last_line, location, sha256) and tagging each row
    with `retrieval_source` ("fts", "vec", "code", or "hybrid") and `rrf_score`.

    code_rows are literal matches in source code, which has no vectors. They take the vector ranking's place for
    code, so a code passage and a prose passage can each collect two votes.
    """
    rrf_k = max(1, int(k))
    scores: dict[int, float] = {}
    rows_by_id: dict[int, dict[str, Any]] = {}
    in_fts: set[int] = set()
    in_vec: set[int] = set()
    in_code = {int(row["id"]) for row in code_rows}

    for rank, row in enumerate(fts_rows, start=1):
        doc_id = int(row["id"])
        in_fts.add(doc_id)
        rows_by_id.setdefault(doc_id, dict(row))
        scores[doc_id] = scores.get(doc_id, 0.0) + (1.0 / (rrf_k + rank))

    for rank, row in enumerate(vec_rows, start=1):
        doc_id = int(row["id"])
        in_vec.add(doc_id)
        rows_by_id.setdefault(doc_id, dict(row))
        scores[doc_id] = scores.get(doc_id, 0.0) + (1.0 / (rrf_k + rank))

    for rank, row in enumerate(code_rows, start=1):
        doc_id = int(row["id"])
        rows_by_id.setdefault(doc_id, dict(row))
        scores[doc_id] = scores.get(doc_id, 0.0) + (1.0 / (rrf_k + rank))

    ranked_ids = sorted(
        scores.keys(),
        key=lambda doc_id: (
            -scores[doc_id],
            0 if doc_id in in_fts and (doc_id in in_vec or doc_id in in_code) else 1,
            str(rows_by_id[doc_id].get("path", "")),
            int(rows_by_id[doc_id].get("first_line", 0)),
            doc_id,
        ),
    )

    wanted = max(1, int(limit))
    # One long file should not take every place while other files also match.
    per_file = max(2, wanted // 2)
    fused: list[dict[str, Any]] = []
    extra: list[dict[str, Any]] = []
    used: dict[str, int] = {}
    for doc_id in ranked_ids:
        candidate = dict(rows_by_id[doc_id])
        if any(_passages_overlap(candidate, kept) for kept in fused + extra):
            continue
        if doc_id in in_fts and doc_id in in_vec:
            source = "hybrid"
        elif doc_id in in_vec:
            source = "vec"
        elif doc_id in in_code:
            source = "code"
        else:
            source = "fts"
        candidate["retrieval_source"] = source
        candidate["rrf_score"] = round(scores[doc_id], 8)
        path = str(candidate.get("path", ""))
        used[path] = used.get(path, 0) + 1
        (fused if used[path] <= per_file else extra).append(candidate)
        if len(fused) >= wanted:
            break

    fused += extra[:wanted - len(fused)]
    fused.sort(key=lambda row: -row["rrf_score"])
    return fused, len(ranked_ids)
