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
from .knowledge_search import _KnowledgeSearchMixin


class Knowledge(_KnowledgeSearchMixin):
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

