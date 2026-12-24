"""Incremental workspace file tools with atomic writes, unified diffs, and reversible checkpoints."""

from __future__ import annotations

import ast
import codecs
import json
import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .cancellation import check_turn
from .tool_io import pinned_directory, win_open
from .code_diagnostics import new_problems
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


def _quick_syntax_check(path: str, text: str) -> dict[str, Any] | None:
    """Sub-5ms stdlib syntax validation for Python, JSON, and TOML immediately after an edit."""
    suffix = Path(path).suffix.lower()
    if suffix in {".py", ".pyw", ".pyi"}:
        try:
            ast.parse(text, filename=path)
        except SyntaxError as exc:
            return {
                "language": "python",
                "line": exc.lineno,
                "column": exc.offset,
                "message": str(exc.msg or exc),
            }
        return None
    if suffix == ".json":
        try:
            json.loads(text)
        except json.JSONDecodeError as exc:
            return {
                "language": "json",
                "line": exc.lineno,
                "column": exc.colno,
                "message": str(exc.msg),
            }
        return None
    if suffix == ".toml":
        try:
            tomllib.loads(text)
        except tomllib.TOMLDecodeError as exc:
            return {
                "language": "toml",
                "message": str(exc),
            }
        return None
    return None


def _leading_ws(line: str) -> str:
    return line[: len(line) - len(line.lstrip(" \t"))]


def _reindent_replacement(before_lines: list[str], actual_lines: list[str], after_text: str) -> str:
    """Adjust uniform leading indentation on *after_text* when a fuzzy match shifted indentation."""
    before_anchor = next((_leading_ws(l) for l in before_lines if l.strip()), "")
    actual_anchor = next((_leading_ws(l) for l in actual_lines if l.strip()), "")
    if before_anchor == actual_anchor:
        return after_text
    out_lines: list[str] = []
    for line in after_text.splitlines(keepends=True):
        if not line.strip():
            out_lines.append(line)
            continue
        if before_anchor and line.startswith(before_anchor):
            out_lines.append(actual_anchor + line[len(before_anchor) :])
        elif not before_anchor:
            out_lines.append(actual_anchor + line)
        else:
            out_lines.append(line)
    return "".join(out_lines)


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
        start_line: int | None = None,
        end_line: int | None = None,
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

        # Optional line-range window to disambiguate repeated snippets.
        source_lines = norm_source.splitlines(keepends=True)
        line_starts: list[int] = []
        offset = 0
        for ln in source_lines:
            line_starts.append(offset)
            offset += len(ln)
        line_starts.append(offset)

        win_start = 0
        win_end = len(norm_source)
        min_idx = 0
        max_idx = len(source_lines)
        if start_line is not None:
            min_idx = max(0, min(len(source_lines), int(start_line) - 1))
            win_start = line_starts[min_idx]
        if end_line is not None:
            max_idx = max(min_idx, min(len(source_lines), int(end_line)))
            win_end = line_starts[max_idx]

        # Pass 1: exact substring match within window.
        occurrences: list[tuple[int, int, str]] = []
        pos = win_start
        while True:
            found = norm_source.find(norm_before, pos, win_end)
            if found < 0:
                break
            occurrences.append((found, found + len(norm_before), norm_after))
            pos = found + len(norm_before)

        # Pass 2: unique whitespace/indentation-tolerant line match fallback (helps local models avoid minor indent misses).
        if not occurrences and not replace_all:
            before_lines = norm_before.splitlines()
            if before_lines and any(l.strip() for l in before_lines):
                target_stripped = [l.strip() for l in before_lines]
                span_len = len(before_lines)
                fuzzy_starts: list[int] = []
                for idx in range(min_idx, max(min_idx, max_idx - span_len + 1)):
                    window_lines = source_lines[idx : idx + span_len]
                    if [l.strip() for l in window_lines] == target_stripped:
                        fuzzy_starts.append(idx)
                if len(fuzzy_starts) > 1:
                    raise ToolError(
                        "patch_rejected",
                        f"Whitespace-normalized target matched {len(fuzzy_starts)} places in {name}. "
                        "Provide more surrounding context or start_line/end_line.",
                    )
                if len(fuzzy_starts) == 1:
                    match_idx = fuzzy_starts[0]
                    matched_lines = source_lines[match_idx : match_idx + span_len]
                    left = line_starts[match_idx]
                    right = line_starts[match_idx + span_len]
                    # Match trailing newline behavior of the original matched block.
                    adjusted_after = _reindent_replacement(before_lines, matched_lines, norm_after)
                    if matched_lines[-1].endswith("\n") and not adjusted_after.endswith("\n") and adjusted_after:
                        adjusted_after += "\n"
                    elif not matched_lines[-1].endswith("\n") and adjusted_after.endswith("\n"):
                        adjusted_after = adjusted_after[:-1]
                    if norm_source[left:right] == adjusted_after:
                        raise ToolError("patch_rejected", f"Replacement text is identical to original in {name}.")
                    occurrences.append((left, right, adjusted_after))

        if not occurrences:
            raise ToolError("patch_rejected", f"Target text was not found in {name}.")
        if len(occurrences) > 1 and not replace_all:
            raise ToolError(
                "patch_rejected",
                f"Target text matched {len(occurrences)} times in {name}. Include more surrounding context, "
                "pass start_line/end_line, or set replace_all=true.",
            )
        for left, right, _ in occurrences:
            touched = range(norm_source.count("\n", 0, left) + 1, norm_source.count("\n", 0, max(left, right - 1)) + 2)
            if not all(number in inspected for number in touched):
                raise ToolError("uninspected", f"Read the lines touched by this edit in {name} before editing.")

        patched_text = norm_source
        for left, right, replacement in reversed(occurrences):
            patched_text = patched_text[:left] + replacement + patched_text[right:]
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
        result: dict[str, Any] = {"status": "edited", "path": edit.path, "diff": diff_text[:6000]}
        self._add_problems(result, edit.path, decode(edit.base), decode(edit.patched))
        return result

    @staticmethod
    def _add_problems(result: dict[str, Any], path: str, before: str, after: str) -> None:
        """Add what is wrong with the new version of a file, so the model can fix it in its next step."""
        warning = _quick_syntax_check(path, after)
        if warning is not None:
            result["syntax_warning"] = warning
        elif problems := new_problems(path, before, after):
            result["new_problems"] = problems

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

    def preview_append(self, path: str, content: str) -> tuple[Create | Edit, str]:
        """Add text to the end of a file that was read or written in this session."""
        name = rel(path)
        if not content:
            raise ToolError("patch_rejected", f"There is no text to add to {name}.")
        if not self.folder.target(name).exists():
            raise ToolError("not_found", f"{name} does not exist yet. Create it with write_file first.")
        text = decode(self.folder.read(name)).replace("\r\n", "\n")
        if text and not text.endswith("\n"):
            text += "\n"
        return self.preview_write(name, text + content)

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
        result: dict[str, Any] = {"status": "created", "path": op.path, "diff": diff_text[:6000]}
        self._add_problems(result, op.path, "", decode(op.content))
        return result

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
