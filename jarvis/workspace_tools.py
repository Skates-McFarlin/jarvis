"""Incremental workspace file tools with atomic writes, unified diffs, and reversible checkpoints."""

from __future__ import annotations

import codecs
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .cancellation import check_turn
from .tool_io import pinned_directory, win_open
from .tool_schema import ToolError
from .workspace_files import (
    Create,
    Delete,
    Edit,
    ENTRY_LIMIT,
    Folder,
    decode,
    diff as unified_diff,
    fingerprint,
    rel,
)
from .workspace_git import GitView
from .workspace_preview import LIST_LIMIT


@dataclass(frozen=True)
class FileCheckpoint:
    """Reversible snapshot recorded before a single incremental workspace file mutation."""

    path: str
    existed: bool
    previous_bytes: bytes | None
    new_bytes: bytes | None
    diff_text: str


class WorkspaceToolExecutor:
    """Incremental read, navigate, edit, write, delete, git, and undo primitives for a pinned workspace."""

    def __init__(self, root: Path | str, cancel=None, *, context_tokens: int = 24576) -> None:
        self.folder = Folder(root)
        self.cancel = cancel
        self.context_tokens = int(context_tokens or 24576)
        self.checkpoints: list[FileCheckpoint] = []
        self.modified_paths: list[str] = []

    def _excerpt_max_chars(self) -> int:
        if self.context_tokens >= 24576:
            return 16000
        if self.context_tokens >= 16384:
            return 8000
        if self.context_tokens >= 8192:
            return 4800
        return 2400

    def _record_modified(self, path: str) -> None:
        if path not in self.modified_paths:
            self.modified_paths.append(path)

    def _mark_fully_observed(self, path: str, raw: bytes) -> None:
        text = decode(raw)
        line_count = len(text.splitlines())
        self.folder.observed[path.casefold()] = (fingerprint(raw), set(range(1, line_count + 1)))

    # --- Read & navigation ---

    def list_dir(self, path: str = ".") -> dict[str, Any]:
        entries, clipped = self.folder.children(path, self.cancel)
        result: dict[str, Any] = {
            "path": path,
            "entries": entries[:LIST_LIMIT],
            "truncated": clipped or len(entries) > LIST_LIMIT,
        }
        if len(entries) > LIST_LIMIT:
            result["entries_left_out"] = len(entries) - LIST_LIMIT
        if clipped:
            result["listing_stopped_at"] = ENTRY_LIMIT
        return result

    def find_files(self, pattern: str, path: str = ".", limit: int = 40) -> dict[str, Any]:
        return self.folder.find(pattern, path, self.cancel, limit=max(1, min(100, int(limit))))

    def grep_search(
        self,
        query: str,
        path: str = ".",
        *,
        regex: bool = False,
        glob: str | None = None,
        limit: int = 25,
    ) -> dict[str, Any]:
        return self.folder.fast_search(
            query, path, self.cancel, regex=bool(regex), glob=glob, limit=max(1, min(60, int(limit)))
        )

    def read_file(self, path: str, start: int = 1, count: int = 160) -> dict[str, Any]:
        bounded_start = max(1, min(100000, int(start)))
        bounded_count = max(1, min(200, int(count)))
        return self.folder.excerpt(path, bounded_start, bounded_count, max_chars=self._excerpt_max_chars())

    def list_symbols(self, path: str) -> dict[str, Any]:
        return self.folder.symbols(path)

    def git_status(self) -> dict[str, Any]:
        return GitView(self.folder, self.cancel).status()

    def git_diff(self, path: str) -> dict[str, Any]:
        return GitView(self.folder, self.cancel).diff(path)

    def git_log(self, *, limit: int = 15, path: str | None = None) -> dict[str, Any]:
        return GitView(self.folder, self.cancel).log(limit=limit, path=path)

    # --- Preview & atomic apply with reversible checkpoints ---

    def preview_edit(
        self,
        path: str,
        before: str,
        after: str,
        *,
        replace_all: bool = False,
    ) -> tuple[Edit, str]:
        name = rel(path)
        key = name.casefold()
        raw = self.folder.read(name)
        digest, inspected = self.folder.observed.get(key, (None, set()))
        if digest is None:
            raise ToolError("uninspected", f"Read {name} with read_file before editing it.")
        if digest != fingerprint(raw):
            raise ToolError("stale_file", f"{name} changed since you read it. Read it again first.")
        source = decode(raw)
        crlf = "\r\n" in source
        if "\r" in source.replace("\r\n", "") or (crlf and "\n" in source.replace("\r\n", "")):
            raise ToolError("patch_rejected", f"{name} has mixed or unsupported line endings.")
        norm_source = source.replace("\r\n", "\n")
        norm_before = before.replace("\r\n", "\n")
        norm_after = after.replace("\r\n", "\n")
        if not norm_before or "\0" in norm_before or "\0" in norm_after or "\r" in norm_before or "\r" in norm_after:
            raise ToolError("patch_rejected", f"Invalid replacement text for {name}.")
        if norm_before == norm_after:
            raise ToolError("patch_rejected", f"Replacement text is identical to original in {name}.")

        occurrences: list[int] = []
        pos = 0
        while True:
            found = norm_source.find(norm_before, pos)
            if found < 0:
                break
            occurrences.append(found)
            pos = found + len(norm_before)
        if not occurrences:
            raise ToolError("patch_rejected", f"Target text was not found in {name}.")
        if len(occurrences) > 1 and not replace_all:
            raise ToolError(
                "patch_rejected",
                f"Target text matched {len(occurrences)} times in {name}. Include more surrounding context or set replace_all=true.",
            )
        for left in occurrences:
            right = left + len(norm_before)
            touched = range(norm_source.count("\n", 0, left) + 1, norm_source.count("\n", 0, max(left, right - 1)) + 2)
            if not all(number in inspected for number in touched):
                raise ToolError("uninspected", f"Read the lines touched by this edit in {name} before editing.")

        patched_text = norm_source.replace(norm_before, norm_after) if replace_all else (
            norm_source[: occurrences[0]] + norm_after + norm_source[occurrences[0] + len(norm_before) :]
        )
        if crlf:
            patched_text = patched_text.replace("\n", "\r\n")
        updated = patched_text.encode("utf-8-sig" if raw.startswith(codecs.BOM_UTF8) else "utf-8")
        decode(updated)
        edit = Edit(name, raw, updated)
        return edit, edit.diff()

    def apply_edit(self, edit: Edit) -> dict[str, Any]:
        check_turn(self.cancel)
        target = self.folder.target(edit.path)
        diff_text = edit.diff()
        with self.folder.pinned(), pinned_directory(target.parent), win_open(target, writable=True) as handle:
            current = self.folder.read(edit.path, handle)
            if current != edit.base:
                raise ToolError("stale_file", f"{edit.path} changed on disk before the edit could be saved.")
            handle.seek(0)
            handle.truncate(0)
            handle.write(edit.patched)
            handle.flush()
            os.fsync(handle.fileno())
        self.checkpoints.append(
            FileCheckpoint(edit.path, True, edit.base, edit.patched, diff_text)
        )
        self._mark_fully_observed(edit.path, edit.patched)
        self._record_modified(edit.path)
        return {"status": "edited", "path": edit.path, "diff": diff_text[:6000]}

    def preview_write(self, path: str, content: str) -> tuple[Create | Edit, str]:
        name = rel(path)
        if "\0" in content:
            raise ToolError("patch_rejected", f"Invalid binary content for {name}.")
        target = self.folder.target(name)
        with self.folder.pinned():
            exists = target.exists() or target.is_symlink()
        if exists:
            key = name.casefold()
            raw = self.folder.read(name)
            digest, _ = self.folder.observed.get(key, (None, set()))
            if digest is None:
                raise ToolError("uninspected", f"Read existing file {name} before overwriting it.")
            if digest != fingerprint(raw):
                raise ToolError("stale_file", f"{name} changed since you read it. Read it again first.")
            old_text = decode(raw)
            crlf = "\r\n" in old_text
            normalized = content.replace("\r\n", "\n")
            if crlf:
                normalized = normalized.replace("\n", "\r\n")
            encoded = normalized.encode("utf-8-sig" if raw.startswith(codecs.BOM_UTF8) else "utf-8")
            decode(encoded)
            edit = Edit(name, raw, encoded)
            return edit, edit.diff()
        encoded = content.replace("\r\n", "\n").encode("utf-8")
        decode(encoded)
        created = Create(name, encoded)
        return created, created.diff()

    def apply_write(self, op: Create | Edit) -> dict[str, Any]:
        if isinstance(op, Edit):
            result = self.apply_edit(op)
            result["status"] = "overwritten"
            return result
        check_turn(self.cancel)
        target = self.folder.target(op.path)
        diff_text = op.diff()
        with self.folder.pinned(), pinned_directory(target.parent, create=True):
            if target.exists() or target.is_symlink():
                raise ToolError("file_exists", f"{op.path} already exists.")
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
            fd = os.open(str(target), flags, 0o644)
            with os.fdopen(fd, "wb") as handle:
                handle.write(op.content)
                handle.flush()
                os.fsync(handle.fileno())
        self.checkpoints.append(
            FileCheckpoint(op.path, False, None, op.content, diff_text)
        )
        self._mark_fully_observed(op.path, op.content)
        self._record_modified(op.path)
        return {"status": "created", "path": op.path, "diff": diff_text[:6000]}

    def preview_delete(self, path: str) -> tuple[Delete, str]:
        name = rel(path)
        key = name.casefold()
        raw = self.folder.read(name)
        digest, _ = self.folder.observed.get(key, (None, set()))
        if digest is None:
            raise ToolError("uninspected", f"Read {name} before deleting it.")
        if digest != fingerprint(raw):
            raise ToolError("stale_file", f"{name} changed since you read it. Read it again first.")
        decode(raw)
        deleted = Delete(name, raw)
        return deleted, deleted.diff()

    def apply_delete(self, op: Delete) -> dict[str, Any]:
        check_turn(self.cancel)
        target = self.folder.target(op.path)
        diff_text = op.diff()
        with self.folder.pinned(), pinned_directory(target.parent):
            current = self.folder.read(op.path)
            if current != op.base:
                raise ToolError("stale_file", f"{op.path} changed on disk before deletion.")
            os.unlink(target)
        self.checkpoints.append(
            FileCheckpoint(op.path, True, op.base, None, diff_text)
        )
        self.folder.observed.pop(op.path.casefold(), None)
        self._record_modified(op.path)
        return {"status": "deleted", "path": op.path, "diff": diff_text[:6000]}

    def undo_last_checkpoint(self) -> dict[str, Any]:
        """Revert the most recent file mutation made in this session."""
        if not self.checkpoints:
            raise ToolError("no_checkpoint", "There are no workspace edits to undo.")
        cp = self.checkpoints.pop()
        target = self.folder.target(cp.path)
        with self.folder.pinned():
            if not cp.existed:
                if target.exists() and not target.is_symlink():
                    with pinned_directory(target.parent):
                        os.unlink(target)
                self.folder.observed.pop(cp.path.casefold(), None)
                return {"status": "reverted_create", "path": cp.path}
            assert cp.previous_bytes is not None
            with pinned_directory(target.parent, create=True):
                if target.exists():
                    with win_open(target, writable=True) as handle:
                        handle.seek(0)
                        handle.truncate(0)
                        handle.write(cp.previous_bytes)
                        handle.flush()
                        os.fsync(handle.fileno())
                else:
                    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
                    fd = os.open(str(target), flags, 0o644)
                    with os.fdopen(fd, "wb") as handle:
                        handle.write(cp.previous_bytes)
                        handle.flush()
                        os.fsync(handle.fileno())
            self._mark_fully_observed(cp.path, cp.previous_bytes)
        return {"status": "reverted_edit", "path": cp.path}

    def session_diff(self) -> str:
        """Return combined unified diff of all checkpoints recorded in this session."""
        return "\n".join(cp.diff_text for cp in self.checkpoints if cp.diff_text)
