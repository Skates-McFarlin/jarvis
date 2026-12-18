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


MAX_FILE_BYTES = 1024 * 1024
# Structured data says little per passage and can swamp an index, so it gets a
# much smaller allowance than prose and source code.
MAX_DATA_BYTES = 64 * 1024
MAX_CHARS = 750
EMBED_BATCH_SIZE = 64
RECLAIM_BYTES = 32 * 1024 * 1024
PARSER_VERSION = 1
DOCUMENT_PARSER_VERSION = 2
CODE_PARSER_VERSION = 3
DOC_TEXT_EXTENSIONS = frozenset({
    ".md", ".markdown", ".txt", ".rst", ".csv",
})
CODE_EXTENSIONS = frozenset({
    ".py", ".pyw", ".pyi",
    ".js", ".jsx", ".mjs", ".cjs",
    ".ts", ".tsx", ".mts", ".cts",
    ".json", ".jsonc", ".toml", ".yaml", ".yml", ".ini", ".cfg", ".xml",
    ".html", ".htm", ".css", ".scss", ".less",
    ".sql", ".graphql", ".gql",
    ".sh", ".bash", ".zsh", ".ps1", ".bat", ".cmd",
    ".qml", ".c", ".h", ".cpp", ".hpp", ".cc", ".cxx",
    ".cs", ".java", ".kt", ".kts", ".go", ".rs", ".rb", ".php",
    ".swift", ".r", ".lua", ".dart", ".vue", ".svelte", ".astro",
    ".prisma", ".tf", ".hcl",
})
DATA_EXTENSIONS = frozenset({".json", ".jsonc", ".csv", ".xml", ".yaml", ".yml"})
TEXT_EXTENSIONS = DOC_TEXT_EXTENSIONS | CODE_EXTENSIONS
SUPPORTED = set(TEXT_EXTENSIONS | {".pdf", ".docx"})
HTML_EXTENSIONS = frozenset({".html", ".htm"})
# Source code is found by its text and names, so it gets no vectors. HTML is indexed by its visible prose.
LITERAL_EXTENSIONS = CODE_EXTENSIONS - HTML_EXTENSIONS
EXCLUDED_FILES = frozenset({
    "package-lock.json", "pnpm-lock.yaml", "yarn.lock", "bun.lockb",
    "uv.lock", "poetry.lock", "cargo.lock", "composer.lock", "gemfile.lock",
})
EXCLUDED_SUFFIXES = (".min.js", ".min.css", ".map")
EXCLUDED_DIRS = frozenset({
    ".git", ".hg", ".svn",
    "node_modules", "bower_components",
    ".venv", "venv", ".conda", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".tox", ".nox",
    "dist", "build", "out", "target", "coverage", ".next", ".nuxt", ".svelte-kit", ".astro",
    ".cloudflare", ".wrangler", ".vercel", ".turbo", ".cache", ".parcel-cache",
    ".idea", ".vscode", ".vs", ".claude", ".jarvis",
    "site-packages", "vendor", "backup", "backups",
})
# Hidden folders hold tool state and caches. These are the exceptions worth reading.
INCLUDED_HIDDEN_DIRS = frozenset({".github"})
VENV_NAME = re.compile(r"venv(?:[-_.].*)?")
HEADING = re.compile(r"^ {0,3}#{1,6}\s+(.+?)\s*#*\s*$")
FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
WORD = re.compile(r"[^\W_]+", re.UNICODE)
NAME_PART = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+")
STOP_WORDS = set("a an and are as at be can did do does for from how i in is it me of on or our should "
                 "that the their them these to was we were what when where which who why will with you your".split())
SCHEMA = """
CREATE TABLE IF NOT EXISTS knowledge_files (
    project TEXT NOT NULL REFERENCES projects(name), path TEXT NOT NULL,
    sha256 TEXT NOT NULL, parser INTEGER NOT NULL, PRIMARY KEY(project, path)
);
CREATE TABLE IF NOT EXISTS knowledge_sections (
    id INTEGER PRIMARY KEY, project TEXT NOT NULL, path TEXT NOT NULL,
    heading TEXT NOT NULL, first_line INTEGER NOT NULL, last_line INTEGER NOT NULL,
    part INTEGER NOT NULL, body TEXT NOT NULL,
    FOREIGN KEY(project,path) REFERENCES knowledge_files(project,path) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS knowledge_sections_path ON knowledge_sections(project,path);
CREATE TABLE IF NOT EXISTS knowledge_locations (
    section_id INTEGER PRIMARY KEY REFERENCES knowledge_sections(id) ON DELETE CASCADE,
    location TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS knowledge_file_warnings (
    project TEXT NOT NULL, path TEXT NOT NULL, code TEXT NOT NULL, detail TEXT NOT NULL,
    PRIMARY KEY(project, path),
    FOREIGN KEY(project,path) REFERENCES knowledge_files(project,path) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS knowledge_sources (
    project TEXT PRIMARY KEY REFERENCES projects(name),
    selected_root TEXT, indexed_root TEXT, last_success TEXT,
    status TEXT NOT NULL DEFAULT 'idle', detail TEXT
);
CREATE TABLE IF NOT EXISTS knowledge_roots (
    project TEXT NOT NULL REFERENCES projects(name),
    root TEXT NOT NULL,
    label TEXT NOT NULL,
    indexed INTEGER NOT NULL DEFAULT 0,
    added_at TEXT NOT NULL,
    PRIMARY KEY(project, root)
);
CREATE TABLE IF NOT EXISTS knowledge_issues (
    project TEXT NOT NULL REFERENCES projects(name), path TEXT NOT NULL,
    code TEXT NOT NULL, detail TEXT NOT NULL, sha256 TEXT, parser INTEGER,
    PRIMARY KEY(project,path)
);
"""
SECTION = """SELECT s.id, s.path, s.heading, s.first_line, s.last_line, s.part, s.body, f.sha256, l.location
             FROM knowledge_sections s JOIN knowledge_files f USING(project,path)
             LEFT JOIN knowledge_locations l ON l.section_id=s.id"""
STAGING = """
CREATE TEMP TABLE changes(path TEXT PRIMARY KEY, sha256 TEXT, parser INTEGER);
CREATE TEMP TABLE passages(path TEXT, heading TEXT, first_line INTEGER, last_line INTEGER,
                           part INTEGER, body TEXT, location TEXT);
CREATE INDEX temp.passages_path ON passages(path);
"""

_QUERY_EMBED_LOCK = threading.Lock()
_QUERY_EMBED_EXECUTOR: ThreadPoolExecutor | None = None
_QUERY_EMBED_ATEXIT_REGISTERED = False


def _get_query_embed_executor() -> ThreadPoolExecutor:
    """Lazily initialize the shared single-worker executor for CPU query embeddings."""
    global _QUERY_EMBED_EXECUTOR, _QUERY_EMBED_ATEXIT_REGISTERED
    with _QUERY_EMBED_LOCK:
        if _QUERY_EMBED_EXECUTOR is None:
            _QUERY_EMBED_EXECUTOR = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="jarvis-query-embed",
            )
            if not _QUERY_EMBED_ATEXIT_REGISTERED:
                atexit.register(close_query_embed_executor)
                _QUERY_EMBED_ATEXIT_REGISTERED = True
        return _QUERY_EMBED_EXECUTOR


def close_query_embed_executor(*, wait: bool = True) -> None:
    """Shut down the shared query-embedding executor cleanly."""
    global _QUERY_EMBED_EXECUTOR
    with _QUERY_EMBED_LOCK:
        executor = _QUERY_EMBED_EXECUTOR
        _QUERY_EMBED_EXECUTOR = None
    if executor is not None:
        executor.shutdown(wait=wait)


class SyncStopped(Exception):
    """The desktop is closing and the current scan should be discarded."""


def check_stop(stop):
    if stop is not None and stop.is_set():
        raise SyncStopped


def absolute_root(root):
    return Path(os.path.abspath(root)) if root is not None else None


def normalize_root_key(root) -> str:
    target = absolute_root(root)
    return os.path.normcase(str(target)) if target is not None else ""


def assign_root_labels(roots: list[Path]) -> list[tuple[Path, str]]:
    """Assign clean, unique display/prefix labels for a list of root folders."""
    used: dict[str, int] = {}
    labeled: list[tuple[Path, str]] = []
    for root in roots:
        base = (root.name or str(root)).strip() or "Folder"
        key = base.casefold()
        count = used.get(key, 0) + 1
        used[key] = count
        label = base if count == 1 else f"{base} ({count})"
        labeled.append((root, label))
    return labeled


def parser_version(suffix):
    """The version of the rules that split this kind of file. Raising one re-indexes those files."""
    if suffix in {".pdf", ".docx"}:
        return DOCUMENT_PARSER_VERSION
    return CODE_PARSER_VERSION if suffix in CODE_EXTENSIONS else PARSER_VERSION


def query_words(text):
    return list(dict.fromkeys(word for word in WORD.findall(text.lower()) if word not in STOP_WORDS))[:32]


def is_code(path):
    return os.path.splitext(path)[1].lower() in LITERAL_EXTENSIONS


def code_words(query):
    """The query's words, plus the words inside its identifiers, without plural endings."""
    words = set(query_words(query)) | ({part.lower() for part in NAME_PART.findall(query)} - STOP_WORDS)
    return {word[:-1] if len(word) > 4 and word.endswith("s") and not word.endswith("ss") else word
            for word in words if len(word) > 2}


def words_in(words, text):
    """The words that text holds whole, as a plural, or as one part of an identifier such as sellThrough."""
    lowered, found = text.lower(), set()
    for word in words:
        start = lowered.find(word)
        while start >= 0:
            end = start + len(word)
            end += lowered.startswith("s", end)
            opens = start == 0 or not text[start - 1].isalpha() or text[start - 1].islower() and text[start:start + 1].isupper()
            for stop in {end, start + len(word)}:
                after = text[stop:stop + 1]
                if opens and (not after.isalpha() or after.isupper() and text[stop - 1].islower()):
                    found.add(word)
                    break
            if word in found:
                break
            start = lowered.find(word, start + 1)
    return found


def sections(body, title, markdown):
    heading, pending, part, fence = title, [], 0, None
    length = 0
    for number, line in enumerate(body.splitlines(), 1):
        boundary = FENCE.match(line) if markdown else None
        match = HEADING.match(line) if markdown and not fence and not boundary else None
        if match:
            if pending:
                yield heading, pending[0][0], pending[-1][0], part, "\n".join(row for _, row in pending)
            heading, pending, part, length = match[1].strip()[:160], [], 0, 0
            continue
        if boundary:
            marker, rest = boundary.groups()
            if fence is None:
                fence = marker
            elif marker.startswith(fence) and not rest.strip():
                fence = None
        for offset in range(0, max(1, len(line)), MAX_CHARS):
            piece = line[offset:offset + MAX_CHARS]
            if pending and length + len(piece) > MAX_CHARS:
                yield heading, pending[0][0], pending[-1][0], part, "\n".join(row for _, row in pending)
                pending, part, length = [], part + 1, 0
            if piece.strip() or pending:
                pending.append((number, piece))
                length += len(piece) + 1
    if pending:
        yield heading, pending[0][0], pending[-1][0], part, "\n".join(row for _, row in pending)


def excluded_directory_name(name):
    folded = name.casefold()
    return (folded in EXCLUDED_DIRS or VENV_NAME.fullmatch(folded) is not None
            or folded.startswith(".") and folded not in INCLUDED_HIDDEN_DIRS)


def source_files(directory, excluded, problem, stop):
    with os.scandir(directory) as entries:
        for entry in entries:
            check_stop(stop)
            target = Path(entry.path)
            if excluded(target):
                continue
            try:
                info = entry.stat(follow_symlinks=False)
            except OSError as exc:
                problem(target, exc)
                continue
            if info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                problem(target, ToolError("linked_path", "Linked paths are outside knowledge scope."))
            elif stat.S_ISDIR(info.st_mode):
                # pyvenv.cfg identifies a virtual environment whatever its folder is called.
                if excluded_directory_name(entry.name) or os.path.exists(os.path.join(entry.path, "pyvenv.cfg")):
                    continue
                try:
                    with win_open(target, directory=True):
                        yield from source_files(target, excluded, problem, stop)
                except (OSError, ToolError) as exc:
                    problem(target, exc)
            elif stat.S_ISREG(info.st_mode):
                yield target


def _emit_progress(on_progress, stage: str, fraction: float, detail: str, *, current: int = 0, total: int = 0) -> None:
    if on_progress is None:
        return
    try:
        on_progress({
            "stage": stage,
            "fraction": max(0.0, min(1.0, float(fraction))),
            "detail": detail,
            "current": int(current),
            "total": int(total),
        })
    except Exception:
        pass


def document_sections(path, data, *, stop=None):
    suffix = path.suffix.lower()
    if suffix in TEXT_EXTENSIONS:
        try:
            body = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise DocumentError("unreadable", "Text must use UTF-8 encoding.") from None
        if "\0" in body:
            raise DocumentError("unreadable", "Text contains a NUL character.")
        if suffix in HTML_EXTENSIONS:
            rows = html_passages(body, path.stem, MAX_CHARS)
        elif suffix in CODE_EXTENSIONS:
            rows = code_passages(body, path.stem, MAX_CHARS)
        else:
            rows = sections(body, path.stem, suffix in {".md", ".markdown"})
        return (tuple(row) + (None,) for row in rows), None
    try:
        units, warning = extract_document(suffix, data, stop=stop)
    except InterruptedError:
        raise SyncStopped from None
    chunks = (
        (heading or path.stem, order, order, part, chunk, location)
        for order, (heading, location, body) in enumerate(units, 1)
        for _, _, _, part, chunk in sections(body.encode("utf-8", errors="replace").decode("utf-8"), "", False)
    )
    return chunks, warning


class Knowledge:
    def __init__(self, state, *, embedder=None, enable_vectors: bool = True, max_vec_distance: float = DEFAULT_MAX_VEC_DISTANCE):
        self.state = state
        # BM25 statistics and vector indexes are project-isolated. These identifiers
        # use only hex digits from a digest, never arbitrary SQL from project names.
        digest = hashlib.sha256(state.project.encode()).hexdigest()
        self.fts = "knowledge_fts_" + digest
        self.vec_table = "knowledge_chunks_vec_" + digest
        self._embedder = embedder if embedder is not None else (FastEmbedCpuEmbedder() if enable_vectors else None)
        self._vec_dims = int(getattr(self._embedder, "dimensions", DEFAULT_EMBEDDING_DIMS)) if self._embedder is not None else DEFAULT_EMBEDDING_DIMS
        self._max_vec_distance = float(max_vec_distance)
        self._vec_enabled = False
        self.last_search_telemetry: RetrievalTelemetry | None = None
        with state.transaction() as db:
            db.executescript(SCHEMA)
            self._create_fts(db)
            if enable_vectors:
                try:
                    self._create_vec(db)
                    self._vec_enabled = True
                except Exception:
                    self._vec_enabled = False
        if self._vec_enabled:
            # Passages that lose their vectors here are embedded again by the next sync (_embed_missing).
            use_vector_model(state, self.vec_table, self._embedder, self._recreate_vec)

    def _recreate_vec(self, db):
        db.execute(f"DROP TABLE IF EXISTS {self.vec_table}")
        self._create_vec(db)

    def _create_fts(self, db):
        db.execute(f"CREATE VIRTUAL TABLE IF NOT EXISTS {self.fts} USING fts5(heading, body)")

    def _create_vec(self, db):
        db.execute(
            f"CREATE VIRTUAL TABLE IF NOT EXISTS {self.vec_table} "
            f"USING vec0(chunk_id INTEGER PRIMARY KEY, embedding float[{self._vec_dims}] distance_metric=cosine)"
        )

    @property
    def vector_search_enabled(self) -> bool:
        return bool(self._vec_enabled and self._embedder is not None and self._embedder.is_available())

    @contextmanager
    def _sync_lock(self, stop):
        import msvcrt

        # Each database/project gets a Windows byte-range lock shared by desktop
        # and CLI processes. The OS releases it even if a process exits abruptly.
        locks = self.state.path.parent / "knowledge-locks"
        locks.mkdir(exist_ok=True)
        name = f"{self.state.path.name}.{self.fts.removeprefix('knowledge_fts_')}.lock"
        with (locks / name).open("a+b") as handle:
            deadline = time.monotonic() + 30
            while True:
                check_stop(stop)
                try:
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    if stop is None and time.monotonic() >= deadline:
                        raise JarvisError("This project's knowledge index is busy. Retry sync.") from None
                    if stop is None:
                        time.sleep(0.1)
                    else:
                        stop.wait(0.1)
            try:
                yield
            finally:
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)

    def _source(self, db):
        row = db.execute("SELECT * FROM knowledge_sources WHERE project=?", (self.state.project,)).fetchone()
        return dict(row) if row else dict(selected_root=None, indexed_root=None, last_success=None,
                                          status="idle", detail=None)

    def _configured_roots(self, db) -> list[dict]:
        rows = [
            dict(row)
            for row in db.execute(
                "SELECT root, label, indexed, added_at FROM knowledge_roots WHERE project=? ORDER BY rowid",
                (self.state.project,),
            )
        ]
        if rows:
            return rows
        info = self._source(db)
        selected = info.get("selected_root")
        indexed = info.get("indexed_root")
        if selected:
            p = absolute_root(selected)
            is_indexed = bool(indexed and normalize_root_key(indexed) == normalize_root_key(selected))
            return [{
                "root": str(p),
                "label": (p.name or str(p)) if p is not None else "",
                "indexed": 1 if is_indexed else 0,
                "added_at": info.get("last_success") or "",
            }]
        return []

    def status(self, fallback=None):
        with self.state.transaction("BEGIN") as db:
            info = self._source(db)
            roots = self._configured_roots(db)
            info["selected_root"] = info["selected_root"] or (str(absolute_root(fallback)) if fallback else None)
            if not roots and info["selected_root"]:
                p = absolute_root(info["selected_root"])
                roots = [{
                    "root": str(p),
                    "label": (p.name or str(p)) if p is not None else "",
                    "indexed": 1 if (info.get("indexed_root") and normalize_root_key(info["indexed_root"]) == normalize_root_key(info["selected_root"])) else 0,
                }]
            info["roots"] = [
                {"path": r["root"], "label": r["label"], "indexed": bool(r["indexed"])}
                for r in roots
            ]
            info["root_count"] = len(info["roots"])
            info["document_count"] = db.execute(
                """SELECT count(*) FROM knowledge_files f WHERE project=? AND EXISTS (
                   SELECT 1 FROM knowledge_sections s WHERE s.project=f.project AND s.path=f.path)""",
                (self.state.project,),
            ).fetchone()[0]
            info["issues"] = [dict(row) for row in db.execute(
                "SELECT path,code,detail FROM knowledge_issues WHERE project=? ORDER BY path COLLATE NOCASE",
                (self.state.project,),
            )]
            vec_count = 0
            if self._vec_enabled:
                try:
                    vec_count = int(db.execute(f"SELECT count(*) FROM {self.vec_table}").fetchone()[0])
                except Exception:
                    vec_count = 0
            embedder_ok = bool(self._embedder is not None and self._embedder.is_available())
            info["hybrid_search"] = {
                "vec_available": self._vec_enabled,
                "embedder_available": embedder_ok,
                "mode": "hybrid" if (self._vec_enabled and embedder_ok) else "fts",
                "vector_count": vec_count,
                "dimensions": self._vec_dims,
            }
        return info

    def excludes(self, root, path):
        try:
            rel = path.relative_to(root)
        except ValueError:
            rel = None
        if rel is not None and (any(part.casefold() in EXCLUDED_DIRS for part in rel.parts)
                                or any(excluded_directory_name(part) for part in rel.parts[:-1])):
            return True
        lower_name = path.name.casefold()
        if lower_name in EXCLUDED_FILES or lower_name.endswith(EXCLUDED_SUFFIXES):
            return True
        db = absolute_root(self.state.path)
        state_dir = db.parent
        # Avoid indexing our own activity when the user selects a parent directory.
        if root != state_dir and state_dir.is_relative_to(root) and path.is_relative_to(state_dir):
            return True
        return (path.is_relative_to(state_dir / "knowledge-locks") or
                path.parent == state_dir and path.name.casefold() in {
                    (db.name + suffix).casefold() for suffix in ("", "-wal", "-shm", "-journal")
                })

    def has_syncable_files(self, root=None, *, stop=None) -> bool:
        """Return True if *root* exists and contains at least one non-excluded file or traversal issue."""
        target = absolute_root(root)
        if target is None or not target.is_dir():
            return False
        found_problem = False

        def on_problem(_path, _exc):
            nonlocal found_problem
            found_problem = True

        for _path in source_files(target, lambda path: self.excludes(target, path), on_problem, stop):
            return True
        return found_problem

    def _save_roots(self, db, roots: list[Path], *, indexed_keys: set[str] | None = None) -> list[tuple[Path, str]]:
        project = self.state.project
        labeled = assign_root_labels(roots)
        existing_indexed = {
            normalize_root_key(row["root"]): int(row["indexed"])
            for row in db.execute("SELECT root, indexed FROM knowledge_roots WHERE project=?", (project,))
        }
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        db.execute("DELETE FROM knowledge_roots WHERE project=?", (project,))
        for path_obj, label in labeled:
            key = normalize_root_key(path_obj)
            if indexed_keys is not None:
                is_indexed = 1 if key in indexed_keys else 0
            else:
                is_indexed = existing_indexed.get(key, 0)
            db.execute(
                "INSERT INTO knowledge_roots(project, root, label, indexed, added_at) VALUES(?,?,?,?,?)",
                (project, str(path_obj), label, is_indexed, now),
            )
        return labeled

    @contextmanager
    def _sync_session(self, stop):
        """Hold the project's sync lock and leave a truthful status if the run is interrupted."""
        with self._sync_lock(stop), self.state.transaction() as db:
            try:
                yield db
            except SyncStopped:
                if db.in_transaction:
                    db.rollback()
                db.execute(
                    "UPDATE knowledge_sources SET status='idle',detail=? WHERE project=? AND status='syncing'",
                    ("Sync was interrupted. Sync again to finish.", self.state.project),
                )
                raise

    @staticmethod
    def _path_prefixes(roots: list[Path]) -> dict[str, str]:
        """Map each root to the prefix its stored paths carry: none for one folder, its label for several."""
        if len(roots) == 1:
            return {normalize_root_key(roots[0]): ""}
        return {normalize_root_key(root): label + "/" for root, label in assign_root_labels(roots)}

    def _change_roots(self, db, old: list[Path], new: list[Path]) -> int:
        """Drop departed folders and relabel kept ones in place, so their passages and vectors survive.

        Runs inside the caller's transaction. Reconciliation still compares every file
        hash afterwards, so this only saves work and never decides what is current.
        """
        project = self.state.project
        before, after = self._path_prefixes(old), self._path_prefixes(new)
        removed = 0
        for key, prefix in before.items():
            if key in after:
                continue
            scope = (project, len(prefix), prefix)
            for (path,) in db.execute(
                "SELECT path FROM knowledge_files WHERE project=? AND substr(path,1,?)=?", scope,
            ).fetchall():
                self._delete(db, path)
                removed += 1
            db.execute("DELETE FROM knowledge_issues WHERE project=? AND substr(path,1,?)=?", scope)
        moves = [(prefix, after[key]) for key, prefix in before.items() if after.get(key, prefix) != prefix]
        if moves:
            db.execute("PRAGMA defer_foreign_keys=ON")
            for table in ("knowledge_files", "knowledge_sections", "knowledge_file_warnings", "knowledge_issues"):
                # A marker keeps renamed rows from colliding with ones still to be renamed.
                for prefix, target in moves:
                    db.execute(
                        f"UPDATE {table} SET path=char(1)||?||substr(path,?) WHERE project=? AND substr(path,1,?)=?",
                        (target, len(prefix) + 1, project, len(prefix), prefix),
                    )
                db.execute(f"UPDATE {table} SET path=substr(path,2) WHERE project=? AND substr(path,1,1)=char(1)",
                           (project,))
        self._save_roots(db, new)
        return removed

    def _mark_syncing(self, db, root):
        db.execute(
            """INSERT INTO knowledge_sources(project,selected_root,status,detail) VALUES(?,?,'syncing',NULL)
               ON CONFLICT(project) DO UPDATE SET selected_root=excluded.selected_root,status='syncing',detail=NULL""",
            (self.state.project, str(root)),
        )

    def remove_root(self, root, *, stop=None, on_progress=None):
        """Remove a configured knowledge folder and reconcile remaining roots."""
        project = self.state.project
        target_key = normalize_root_key(root)
        _emit_progress(on_progress, "scanning", 0.05, "Removing folder…")
        with self._sync_session(stop) as db:
            configured = [absolute_root(r["root"]) for r in self._configured_roots(db) if r.get("root")]
            remaining = [p for p in configured if normalize_root_key(p) != target_key]
            db.execute("BEGIN IMMEDIATE")
            if not remaining:
                removed = db.execute("SELECT count(*) FROM knowledge_files WHERE project=?", (project,)).fetchone()[0]
                self._clear(db)
                for table in ("knowledge_issues", "knowledge_roots", "knowledge_sources"):
                    db.execute(f"DELETE FROM {table} WHERE project=?", (project,))
                db.execute("INSERT INTO knowledge_sources(project) VALUES(?)", (project,))
                db.commit()
                self._reclaim_space(db)
                _emit_progress(on_progress, "done", 1.0, "Folder removed")
                return {"added": 0, "updated": 0, "deleted": removed, "unchanged": 0, "status": "idle", "issues": []}
            removed = self._change_roots(db, configured, remaining)
            self._mark_syncing(db, remaining[0])
            db.execute("UPDATE knowledge_sources SET indexed_root=? WHERE project=?", (str(remaining[0]), project))
            db.commit()
            if len(remaining) == 1:
                result = self._reconcile_one(db, remaining[0], False, True, stop, allow_empty=True, on_progress=on_progress)
            else:
                result = self._reconcile_multi(db, remaining, stop, on_progress=on_progress)
            self._reclaim_space(db)
            return result | {"deleted": result["deleted"] + removed}

    def sync(self, root=None, *, select=False, add=False, stop=None, on_progress=None):
        """Reconcile configured root folder(s), or the TOML fallback when none was picked."""
        _emit_progress(on_progress, "scanning", 0.02, "Preparing sync…")
        with self._sync_session(stop) as db:
            result = self._sync(db, root, select, add, stop, on_progress)
            self._reclaim_space(db)
            return result

    def _sync(self, db, root, select, add, stop, on_progress):
        info = self._source(db)
        configured = [absolute_root(r["root"]) for r in self._configured_roots(db) if r.get("root")]
        adding = add and root is not None
        if not adding and not select and len(configured) > 1:
            return self._reconcile_multi(db, configured, stop, on_progress=on_progress)

        target = absolute_root(root if adding or select else info["selected_root"] or root)
        if target is None:
            raise JarvisError("Choose a Knowledge folder or set knowledge.source_root in the project TOML.")
        changing = adding or select and normalize_root_key(target) != normalize_root_key(info["selected_root"])
        if changing and target.is_dir() and not self.has_syncable_files(target, stop=stop):
            _emit_progress(on_progress, "done", 1.0, "Nothing to sync")
            return {
                "added": 0, "updated": 0, "deleted": 0, "unchanged": 0,
                "status": "skipped", "skipped": True, "reason": "no_files", "issues": [],
            }
        if adding:
            # Preserve existing indexed_root if knowledge_roots wasn't populated yet
            if not configured and info["indexed_root"]:
                previous = absolute_root(info["indexed_root"])
                if previous.is_dir():
                    configured.append(previous)
            roots = list(configured)
            if normalize_root_key(target) not in {normalize_root_key(p) for p in roots}:
                roots.append(target)
            db.execute("BEGIN IMMEDIATE")
            self._change_roots(db, configured, roots)
            self._mark_syncing(db, roots[0])
            db.commit()
            if len(roots) > 1:
                return self._reconcile_multi(db, roots, stop, on_progress=on_progress)
        elif select:
            db.execute("BEGIN IMMEDIATE")
            self._save_roots(db, [target])
            if changing:
                self._mark_syncing(db, target)
                db.execute("DELETE FROM knowledge_issues WHERE project=?", (self.state.project,))
            db.commit()
        switching = normalize_root_key(target) != normalize_root_key(info["indexed_root"])
        return self._reconcile_one(db, target, switching, info["indexed_root"] is not None, stop,
                                   on_progress=on_progress)

    def _reconcile_one(self, db, target, switching, has_snapshot, stop, *, allow_empty=False, on_progress=None):
        try:
            with pinned_directory(target):
                return self._reconcile(
                    db, target, switching, has_snapshot, stop,
                    allow_empty_init=allow_empty,
                    on_progress=on_progress,
                )
        except (OSError, ToolError) as exc:
            reason = exc.strerror if isinstance(exc, OSError) and exc.strerror else str(exc)
            detail = f"Folder unavailable: {reason}"
            self._publish(db, target, "unavailable", detail, {} if switching else None, changes=None)
            raise JarvisError(detail) from exc

    def _index_files(self, db, files, previous, cached_issues, warnings, issues, stop, on_progress):
        """Stage new and changed files. *files* holds (path, path inside its root, stored path)."""
        counts = dict(added=0, updated=0, unchanged=0, deleted=0)
        seen, dropped, retry = set(), set(), False
        total_files = len(files)
        _emit_progress(on_progress, "indexing", 0.08, f"Found {total_files} files…", current=0, total=total_files)
        last_emit = 0.0
        for idx, (path, inner, relative) in enumerate(files, 1):
            check_stop(stop)
            now = time.monotonic()
            if idx == total_files or total_files <= 40 or (now - last_emit) >= 0.06:
                last_emit = now
                _emit_progress(on_progress, "indexing", 0.08 + 0.20 * (idx / total_files),
                               f"Indexing {idx}/{total_files}: {path.name}", current=idx, total=total_files)
            seen.add(relative)
            suffix = path.suffix.lower()
            if suffix not in SUPPORTED:
                issues[relative] = (
                    "legacy_doc" if suffix == ".doc" else "unsupported",
                    "Legacy Word format. Open the file and save as .docx." if suffix == ".doc"
                    else "Unsupported file format. Supported formats include docs (.md, .txt, .pdf, .docx) and source code files.",
                    None, None,
                )
                continue
            is_document, is_data = suffix in {".pdf", ".docx"}, suffix in DATA_EXTENSIONS
            parser = parser_version(suffix)
            limit = MAX_DOCUMENT_BYTES if is_document else MAX_DATA_BYTES if is_data else MAX_FILE_BYTES
            digest = None
            try:
                relative_parts(inner, extensions=SUPPORTED)
                with win_open(path) as file:
                    data = file.read(limit + 1)
                if len(data) > limit and is_data:
                    raise DocumentError("data_file", f"Data file over {limit // 1024} KiB. "
                                                     "Skipped to keep search focused on documents and code.")
                if len(data) > limit:
                    raise DocumentError("size_limit", f"File exceeds the {limit // (1024 * 1024)} MiB extraction limit.")
                digest = hashlib.sha256(data).hexdigest()
                cached = cached_issues.get(relative)
                if cached and (cached["sha256"], cached["parser"]) == (digest, parser):
                    issues[relative] = (cached["code"], cached["detail"], digest, parser)
                    counts["unchanged"] += 1
                    continue
                if previous.get(relative) == (digest, parser):
                    if relative in warnings:
                        issues[relative] = (*warnings[relative], digest, parser)
                    counts["unchanged"] += 1
                    continue
                rows, warning = document_sections(path, data, stop=stop)
                db.execute("INSERT INTO changes VALUES (?,?,?)", (relative, digest, parser))
                db.executemany("INSERT INTO passages VALUES (?,?,?,?,?,?,?)",
                               ((relative, *row) for row in rows if row[4].strip()))
                if warning:
                    issues[relative] = (*warning, digest, parser)
                counts["updated" if relative in previous else "added"] += 1
            except OSError as exc:
                transient = getattr(exc, "winerror", None) in {2, 3, 21, 32, 33, 303} or isinstance(exc, FileNotFoundError)
                retry |= transient
                issues[relative] = ("busy" if transient else "unreadable",
                                    "File is busy or changing. Jarvis will retry." if transient else
                                    "File could not be read. Check its permissions or whether another app is using it.",
                                    None, None)
            except ToolError as exc:
                issues[relative] = (exc.code, str(exc), None, None)
                dropped.add(relative)
            except DocumentError as exc:
                # A valid previous parse remains useful if a parser dependency is missing.
                if exc.code != "parser_unavailable":
                    dropped.add(relative)
                issues[relative] = (exc.code, str(exc), digest if exc.code != "parser_unavailable" else None, parser)
        check_stop(stop)
        return counts, seen, dropped, retry

    def _reconcile_multi(self, db, roots: list[Path], stop, *, on_progress=None):
        """Reconcile multiple configured root folders under unique `{label}/...` prefixes."""
        project = self.state.project
        labeled = assign_root_labels(roots)
        indexed = {row["path"]: (row["sha256"], row["parser"]) for row in db.execute(
            "SELECT path,sha256,parser FROM knowledge_files WHERE project=?", (project,))}
        cached_issues = {row["path"]: dict(row) for row in db.execute(
            "SELECT * FROM knowledge_issues WHERE project=? AND sha256 IS NOT NULL", (project,))}
        warnings = {row["path"]: (row["code"], row["detail"]) for row in db.execute(
            "SELECT path,code,detail FROM knowledge_file_warnings WHERE project=?", (project,))}
        protected, issues = set(), {}
        indexed_keys: set[str] = set()
        retry = False
        db.executescript(STAGING)

        _emit_progress(on_progress, "scanning", 0.04, f"Scanning {len(labeled)} folders…")
        discovered: list[tuple[Path, str, str]] = []
        for root, label in labeled:
            check_stop(stop)
            try:
                with pinned_directory(root):
                    def traversal_problem(path, exc, _root=root, _label=label):
                        nonlocal retry
                        relative = f"{_label}/{path.relative_to(_root).as_posix()}"
                        if isinstance(exc, OSError):
                            protected.add(relative)
                            retry = True
                            issues[relative] = ("unavailable", "Entry could not be scanned. Jarvis will retry.", None, None)
                        else:
                            issues[relative] = ("linked_path", str(exc), None, None)

                    for path in source_files(root, lambda p, _r=root: self.excludes(_r, p), traversal_problem, stop):
                        inner = path.relative_to(root).as_posix()
                        discovered.append((path, inner, f"{label}/{inner}"))
                indexed_keys.add(normalize_root_key(root))
            except (OSError, ToolError) as exc:
                reason = exc.strerror if isinstance(exc, OSError) and exc.strerror else str(exc)
                protected.add(label)
                retry = True
                issues[label] = ("unavailable", f"Folder unavailable: {reason}", None, None)

        counts, seen, dropped, busy = self._index_files(
            db, discovered, indexed, cached_issues, warnings, issues, stop, on_progress)
        retry |= busy
        removals = {
            path for path in indexed
            if path in dropped or (
                path not in seen and
                not any(path == prefix or path.startswith(prefix + "/") for prefix in protected)
            )
        }
        counts["deleted"] = len(removals)
        status = "retrying" if retry else "warnings" if issues else "ready"
        detail = "Some entries are temporarily unavailable. Jarvis will retry." if retry else None
        self._publish(
            db, roots[0], status, detail, issues, removals,
            stop=stop, roots=roots, indexed_keys=indexed_keys, on_progress=on_progress,
        )
        return counts | {"status": status, "issues": self._issue_list(issues)}

    def _reconcile(self, db, root, switching, has_snapshot, stop, *, allow_empty_init=False, on_progress=None):
        project = self.state.project
        indexed = {row["path"]: (row["sha256"], row["parser"]) for row in db.execute(
            "SELECT path,sha256,parser FROM knowledge_files WHERE project=?", (project,))}
        previous = {} if switching else indexed
        cached_issues = {} if switching else {row["path"]: dict(row) for row in db.execute(
            "SELECT * FROM knowledge_issues WHERE project=? AND sha256 IS NOT NULL", (project,))}
        warnings = {} if switching else {row["path"]: (row["code"], row["detail"]) for row in db.execute(
            "SELECT path,code,detail FROM knowledge_file_warnings WHERE project=?", (project,))}
        protected, issues = set(), {}
        retry = False
        db.executescript(STAGING)

        def traversal_problem(path, exc):
            nonlocal retry
            relative = path.relative_to(root).as_posix()
            if isinstance(exc, OSError):
                protected.add(relative)
                retry = True
                issues[relative] = ("unavailable", "Entry could not be scanned. Jarvis will retry.", None, None)
            else:
                issues[relative] = ("linked_path", str(exc), None, None)

        _emit_progress(on_progress, "scanning", 0.04, f"Scanning {root.name or str(root)}…")
        discovered = []
        for path in source_files(root, lambda path: self.excludes(root, path), traversal_problem, stop):
            relative = path.relative_to(root).as_posix()
            discovered.append((path, relative, relative))
        counts, seen, dropped, busy = self._index_files(
            db, discovered, previous, cached_issues, warnings, issues, stop, on_progress)
        retry |= busy
        if switching and retry and (has_snapshot or indexed):
            detail = "The selected folder has entries that could not be scanned yet. Search still uses the previous folder."
            self._publish(db, root, "retrying", detail, issues, changes=None, on_progress=on_progress)
            return dict.fromkeys(counts, 0) | {"status": "retrying", "issues": self._issue_list(issues)}
        removals = set(indexed) if switching else {
            path for path in previous
            if path in dropped or path not in seen and
            not any(path == prefix or path.startswith(prefix + "/") for prefix in protected)
        }
        counts["deleted"] = len(removals)
        if not seen and not removals and not issues and not retry and not allow_empty_init:
            _emit_progress(on_progress, "done", 1.0, "Nothing to sync")
            return counts | {"status": "skipped", "skipped": True, "reason": "no_files", "issues": []}
        status = "retrying" if retry else "warnings" if issues else "ready"
        no_doc_changes = (
            not switching
            and not retry
            and has_snapshot
            and counts["added"] == 0
            and counts["updated"] == 0
            and counts["deleted"] == 0
        )
        if no_doc_changes:
            existing_issues = {
                row["path"]: (row["code"], row["detail"])
                for row in db.execute(
                    "SELECT path, code, detail FROM knowledge_issues WHERE project=?",
                    (project,),
                )
            }
            current_issues = {path: (item[0], item[1]) for path, item in issues.items()}
            current_source = self._source(db)
            if existing_issues == current_issues and current_source.get("status") == status:
                if self._embed_missing(db, stop=stop, on_progress=on_progress):
                    _emit_progress(on_progress, "done", 1.0, "Sync complete")
                    return counts | {"status": status, "issues": self._issue_list(issues)}
                _emit_progress(on_progress, "done", 1.0, "Up to date")
                return counts | {
                    "status": status,
                    "skipped": True,
                    "reason": "up_to_date",
                    "issues": self._issue_list(issues),
                }
        detail = "Some entries are temporarily unavailable. Jarvis will retry." if retry else None
        self._publish(db, root, status, detail, issues, removals, stop=stop, on_progress=on_progress)
        return counts | {"status": status, "issues": self._issue_list(issues)}

    @staticmethod
    def _issue_list(issues):
        return [{"path": path, "code": item[0], "detail": item[1]} for path, item in sorted(issues.items())]

    def _embed_missing(self, db, stop=None, *, on_progress=None) -> int:
        """Embed every prose passage that has no vector yet, so an interrupted sync resumes where it stopped.

        Source code gets none, and vectors that an earlier version stored for it are removed here.

        Each batch commits separately, without holding the SQLite write lock while embedding.
        """
        if not self.vector_search_enabled:
            return 0
        wanted = {row[0] for row in db.execute(
            "SELECT id,path FROM knowledge_sections WHERE project=?", (self.state.project,)) if not is_code(row[1])}
        present = {row[0] for row in db.execute(f"SELECT chunk_id FROM {self.vec_table}")}
        if orphans := present - wanted:
            db.execute("BEGIN IMMEDIATE")
            db.executemany(f"DELETE FROM {self.vec_table} WHERE chunk_id=?", ((row_id,) for row_id in orphans))
            db.commit()
        missing = sorted(wanted - present)
        total, done = len(missing), 0
        if total:
            _emit_progress(on_progress, "embedding", 0.32, f"Embedding 0/{total} chunks…", current=0, total=total)
        for start in range(0, total, EMBED_BATCH_SIZE):
            check_stop(stop)
            ids = missing[start:start + EMBED_BATCH_SIZE]
            rows = db.execute(
                f"SELECT id,heading,body FROM knowledge_sections WHERE id IN ({','.join('?' * len(ids))})", ids,
            ).fetchall()
            vectors = self._embedder.embed_batch(
                [f"{heading}\n{body}" if heading else body for _, heading, body in rows])
            check_stop(stop)
            if not vectors or len(vectors) != len(rows):
                break
            db.execute("BEGIN IMMEDIATE")
            try:
                db.executemany(f"INSERT INTO {self.vec_table}(chunk_id, embedding) VALUES(?,?)",
                               [(row[0], serialize_float32(vec)) for row, vec in zip(rows, vectors)])
                db.commit()
            except BaseException:
                db.rollback()
                raise
            done += len(rows)
            _emit_progress(on_progress, "embedding", 0.32 + 0.67 * (done / total),
                           f"Embedding {done}/{total} chunks…", current=done, total=total)
        return done

    def _publish(self, db, root, status, detail, issues, changes, *, stop=None, roots=None, indexed_keys=None, on_progress=None):
        project = self.state.project
        _emit_progress(on_progress, "saving", 0.29, "Saving text index…")
        db.execute("BEGIN IMMEDIATE")
        try:
            db.execute("INSERT OR IGNORE INTO knowledge_sources(project) VALUES (?)", (project,))
            db.execute("UPDATE knowledge_sources SET status=?,detail=? WHERE project=?", (status, detail, project))
            if issues is not None:
                db.execute("DELETE FROM knowledge_issues WHERE project=?", (project,))
                db.executemany("INSERT INTO knowledge_issues VALUES(?,?,?,?,?,?)",
                               ((project, path, *issue) for path, issue in issues.items()))
            if changes is not None:
                existing = {row[0] for row in db.execute("SELECT path FROM knowledge_files WHERE project=?", (project,))}
                if existing and existing <= set(changes):
                    self._clear(db)
                    existing = set()
                for path in existing.intersection(changes):
                    check_stop(stop)
                    self._delete(db, path)
                for path, digest, parser in db.execute("SELECT * FROM changes"):
                    check_stop(stop)
                    if path in existing:
                        self._delete(db, path)
                    db.execute("INSERT INTO knowledge_files VALUES(?,?,?,?)", (project, path, digest, parser))
                    enqueue_row(
                        db, project, "file", path,
                        payload={"content_hash": digest, "source": "knowledge_sync"},
                    )
                    if path in issues:
                        db.execute("INSERT INTO knowledge_file_warnings VALUES(?,?,?,?)", (project, path, *issues[path][:2]))
                    for heading, first, last, part, body, location in db.execute(
                        "SELECT heading,first_line,last_line,part,body,location FROM passages WHERE path=? ORDER BY rowid",
                        (path,),
                    ):
                        row_id = db.execute("""INSERT INTO knowledge_sections
                            (project,path,heading,first_line,last_line,part,body) VALUES(?,?,?,?,?,?,?)""",
                            (project, path, heading, first, last, part, body)).lastrowid
                        db.execute(f"INSERT INTO {self.fts}(rowid,heading,body) VALUES(?,?,?)", (row_id, heading, body))
                        if location:
                            db.execute("INSERT INTO knowledge_locations VALUES(?,?)", (row_id, location))
                db.execute("UPDATE knowledge_sources SET indexed_root=? WHERE project=?", (str(root), project))
                if roots is not None:
                    self._save_roots(db, roots, indexed_keys=indexed_keys)
                else:
                    root_key = normalize_root_key(root)
                    existing_roots = [
                        absolute_root(r["root"])
                        for r in db.execute("SELECT root FROM knowledge_roots WHERE project=? ORDER BY rowid", (project,))
                    ]
                    if not existing_roots:
                        self._save_roots(db, [absolute_root(root)], indexed_keys={root_key})
                    else:
                        db.execute(
                            "UPDATE knowledge_roots SET indexed=1 WHERE project=? AND lower(root)=lower(?)",
                            (project, str(root)),
                        )
                if status != "retrying":
                    db.execute("UPDATE knowledge_sources SET last_success=? WHERE project=?",
                               (datetime.now(timezone.utc).isoformat(timespec="seconds"), project))
            db.commit()
        except BaseException:
            db.rollback()
            raise
        if changes is not None:
            self._embed_missing(db, stop=stop, on_progress=on_progress)
        _emit_progress(on_progress, "done", 1.0, "Sync complete")

    def _delete(self, db, path):
        key = (self.state.project, path)
        db.execute(f"DELETE FROM {self.fts} WHERE rowid IN "
                   "(SELECT id FROM knowledge_sections WHERE project=? AND path=?)", key)
        try:
            # Passage ids are reused, so remove old vectors even when this instance searches text only.
            db.execute(
                f"DELETE FROM {self.vec_table} WHERE chunk_id IN "
                "(SELECT id FROM knowledge_sections WHERE project=? AND path=?)",
                key,
            )
        except sqlite3.Error:
            pass
        db.execute("DELETE FROM knowledge_files WHERE project=? AND path=?", key)

    def _clear(self, db):
        """Empty this project's index. Dropping the search tables avoids unindexing each passage in turn."""
        db.execute(f"DROP TABLE {self.fts}")
        self._create_fts(db)
        try:
            db.execute(f"DROP TABLE IF EXISTS {self.vec_table}")
        except sqlite3.Error:
            pass  # sqlite-vec is not loaded on this connection.
        if self._vec_enabled:
            self._create_vec(db)
        db.execute("DELETE FROM knowledge_files WHERE project=?", (self.state.project,))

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


def _indexed_root_prefix(db, project: str, root: Path) -> str | None:
    """Return the stored knowledge_files path prefix if *root* is an indexed root (or inside one), else None."""
    tables = {
        row[0]
        for row in db.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name IN ('knowledge_sources', 'knowledge_roots')"
        )
    }
    if not tables:
        return None
    configured = []
    if "knowledge_roots" in tables:
        configured = [
            dict(row)
            for row in db.execute(
                "SELECT root, indexed FROM knowledge_roots WHERE project=? ORDER BY rowid",
                (project,),
            )
        ]
    if not configured and "knowledge_sources" in tables:
        row = db.execute(
            "SELECT selected_root, indexed_root FROM knowledge_sources WHERE project=?",
            (project,),
        ).fetchone()
        if row and row["selected_root"]:
            is_indexed = bool(
                row["indexed_root"]
                and normalize_root_key(row["indexed_root"]) == normalize_root_key(row["selected_root"])
            )
            configured = [{"root": row["selected_root"], "indexed": 1 if is_indexed else 0}]
    if not configured:
        return None
    root_paths = [absolute_root(r["root"]) for r in configured]
    prefixes = Knowledge._path_prefixes(root_paths)
    target_abs = absolute_root(root)
    target_key = normalize_root_key(target_abs)
    for item, indexed_abs in zip(configured, root_paths):
        if item["indexed"] and normalize_root_key(indexed_abs) == target_key:
            return prefixes.get(target_key, "")
    for item, indexed_abs in zip(configured, root_paths):
        if not item["indexed"]:
            continue
        try:
            rel_sub = target_abs.relative_to(indexed_abs)
        except ValueError:
            continue
        base_prefix = prefixes.get(normalize_root_key(indexed_abs), "")
        sub_prefix = rel_sub.as_posix().strip("/")
        return f"{base_prefix}{sub_prefix}/" if sub_prefix else base_prefix
    return None


def workspace_candidates(state, root, query: str, *, limit: int = 5) -> list[dict]:
    """Return compact candidate {path, lines, heading?} hints from the project index for *root*."""
    if not query or not query.strip() or limit <= 0:
        return []
    target_abs = absolute_root(root)
    if target_abs is None:
        return []
    with state.transaction("BEGIN") as db:
        prefix = _indexed_root_prefix(db, state.project, target_abs)
    if prefix is None:
        return []
    knowledge = Knowledge(state)
    with state.transaction("BEGIN") as db:
        if not knowledge.has_documents(db):
            return []
        rows = knowledge.search(db, query, limit=max(limit * 3, 15))
    results, seen, per_file = [], set(), {}
    for row in rows:
        stored = str(row["path"])
        if prefix:
            if not stored.startswith(prefix):
                continue
            rel_path = stored[len(prefix):]
        else:
            rel_path = stored
        if not rel_path:
            continue
        first_line, last_line = int(row["first_line"]), int(row["last_line"])
        key = (rel_path, first_line, last_line)
        if key in seen or per_file.get(rel_path, 0) >= 2:
            continue
        if not (target_abs / rel_path).is_file():
            continue
        seen.add(key)
        per_file[rel_path] = per_file.get(rel_path, 0) + 1
        entry = {"path": rel_path, "lines": [first_line, last_line]}
        heading = str(row.get("heading") or "").strip()
        if heading and heading != rel_path:
            entry["heading"] = heading[:120]
        results.append(entry)
        if len(results) >= limit:
            break
    return results
