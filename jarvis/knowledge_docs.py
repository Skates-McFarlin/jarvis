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
    from .knowledge import Knowledge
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
    from .knowledge import Knowledge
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
