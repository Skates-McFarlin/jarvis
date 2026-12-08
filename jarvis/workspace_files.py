"""File inspection and patch construction inside a selected Windows folder."""

import codecs
import difflib
import hashlib
import os
import stat
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from .cancellation import check_turn
from .tool_io import pinned_directory, relative_parts, win_open
from .tool_schema import ToolError


SOURCE_LIMIT = 128 * 1024
SCAN_LIMIT = 300
HIDDEN_DIRS = {"node_modules", "vendor", "__pycache__", "dist", "build"}
HIDDEN_SUFFIXES = {".pem", ".key", ".p12", ".pfx", ".kdbx", ".env"}


def source_name(name):
    return (not name.startswith(".") and name.lower() not in HIDDEN_DIRS
            and Path(name).suffix.lower() not in HIDDEN_SUFFIXES)


def rel(path):
    parts = relative_parts(path, extensions=None)
    if not all(map(source_name, parts)):
        raise ToolError("path_denied", "Hidden, dependency, and credential paths are outside workspace tools.")
    return "/".join(parts)


def fingerprint(data):
    return hashlib.sha256(data).hexdigest()


def decode(data):
    if len(data) > SOURCE_LIMIT or b"\0" in data:
        raise ToolError("source_unavailable", "The file must be a text file within 128 KiB.")
    try:
        return data.decode("utf-8-sig")
    except UnicodeError:
        raise ToolError("source_unavailable", "The file must be UTF-8 text.") from None


def diff(path, before, after, *labels):
    old, new = labels or ("a", "b")
    lines = difflib.unified_diff(before.splitlines(keepends=True), after.splitlines(keepends=True),
                                 f"{old}/{path}", f"{new}/{path}", n=3)
    return "".join(line if line.endswith("\n") else line + "\n\\ No newline at end of file\n" for line in lines)


@dataclass(frozen=True)
class Edit:
    path: str
    base: bytes
    patched: bytes

    def diff(self):
        return diff(self.path, decode(self.base), decode(self.patched))


@dataclass(frozen=True)
class Create:
    path: str
    content: bytes

    def diff(self):
        lines = difflib.unified_diff(
            [], decode(self.content).splitlines(keepends=True), "/dev/null", f"b/{self.path}", n=3
        )
        return "".join(line if line.endswith("\n") else line + "\n\\ No newline at end of file\n" for line in lines)


@dataclass(frozen=True)
class Delete:
    path: str
    base: bytes

    def diff(self):
        lines = difflib.unified_diff(
            decode(self.base).splitlines(keepends=True), [], f"a/{self.path}", "/dev/null", n=3
        )
        return "".join(line if line.endswith("\n") else line + "\n\\ No newline at end of file\n" for line in lines)


class Folder:
    def __init__(self, root):
        self.root = Path(os.path.abspath(root))
        with pinned_directory(self.root), win_open(self.root, directory=True) as identity:
            self.identity = identity
        self.observed = {}

    @contextmanager
    def pinned(self):
        with pinned_directory(self.root), win_open(self.root, directory=True) as identity:
            if identity != self.identity:
                raise ToolError("workspace_changed", "The selected workspace folder has changed.")
            yield

    def target(self, path):
        return self.root / rel(path)

    def read(self, path, handle=None):
        if handle is not None:
            handle.seek(0)
            return handle.read(SOURCE_LIMIT + 1)
        target = self.target(path)
        with self.pinned(), pinned_directory(target.parent), win_open(target) as source:
            return source.read(SOURCE_LIMIT + 1)

    def children(self, path, cancel):
        target = self.root if path == "." else self.target(path)
        entries = []
        with self.pinned(), pinned_directory(target), os.scandir(target) as listing:
            for index, entry in enumerate(listing):
                check_turn(cancel)
                if index >= SCAN_LIMIT:
                    return sorted(entries), True
                if not source_name(entry.name):
                    continue
                try:
                    info = os.stat(entry.path, follow_symlinks=False)
                except FileNotFoundError:
                    continue
                if (getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
                        or stat.S_ISLNK(info.st_mode)):
                    continue
                if stat.S_ISDIR(info.st_mode) or (stat.S_ISREG(info.st_mode) and info.st_nlink == 1):
                    entries.append(entry.name + ("/" if stat.S_ISDIR(info.st_mode) else ""))
        return sorted(entries), False

    def walk(self, path, cancel):
        pending = [path]
        count = 0
        while pending:
            parent = pending.pop()
            children, clipped = self.children(parent, cancel)
            for child in children:
                count += 1
                if count > SCAN_LIMIT:
                    yield None
                    return
                name = child.rstrip("/") if parent == "." else f"{parent}/{child.rstrip('/')}"
                if child.endswith("/"):
                    pending.append(name)
                else:
                    yield name
            if clipped:
                yield None
                return

    def search(self, query, path, cancel):
        hits = []
        needle = query.casefold()
        for name in self.walk(path, cancel):
            if name is None:
                return {"matches": hits, "truncated": True}
            check_turn(cancel)
            try:
                content = decode(self.read(name))
            except (ToolError, OSError):
                continue
            for index, line in enumerate(content.splitlines(), 1):
                offset = line.casefold().find(needle)
                if offset >= 0:
                    start = max(0, offset - 55)
                    hits.append([name, index, line[start:start + 180]])
                    if len(hits) == 9:
                        return {"matches": hits, "truncated": True}
        return {"matches": hits, "truncated": False}

    def excerpt(self, path, start, count):
        name = rel(path)
        raw = self.read(name)
        lines = decode(raw).splitlines(keepends=True)
        result, remaining = [], 1650
        complete = set()
        for number, line in enumerate(lines[start - 1:start + count - 1], start):
            if remaining < 40:
                break
            limit = min(300, remaining)
            value = line.rstrip("\r\n")
            if len(value) <= limit:
                complete.add(number)
            result.append([number, value[:limit], len(value) > limit])
            remaining -= len(value[:limit]) + 15
        digest = fingerprint(raw)
        previous, seen = self.observed.get(name.casefold(), (None, set()))
        self.observed[name.casefold()] = (digest, (seen if previous == digest else set()) | complete)
        return {"path": name, "lines": result, "total": len(lines)}

    def edits(self, hunks):
        files = {}
        for hunk in hunks:
            name = rel(hunk.path)
            key = name.casefold()
            if key not in files:
                raw = self.read(name)
                digest, inspected = self.observed.get(key, (None, set()))
                if digest is None:
                    raise ToolError("uninspected", f"Read a source range in {name} before proposing edits.")
                if digest != fingerprint(raw):
                    raise ToolError("stale_file", f"{name} changed since inspection. Inspect it again.")
                source = decode(raw)
                crlf = "\r\n" in source
                if "\r" in source.replace("\r\n", "") or (crlf and "\n" in source.replace("\r\n", "")):
                    raise ToolError("patch_rejected", f"{name} has mixed or unsupported line endings.")
                files[key] = (name, raw, source.replace("\r\n", "\n"), crlf, inspected, [])
            name, raw, source, crlf, inspected, changes = files[key]
            before, after = (value.replace("\r\n", "\n") for value in (hunk.before, hunk.after))
            if any("\r" in value or "\0" in value for value in (before, after)) or before == after:
                raise ToolError("patch_rejected", f"Invalid replacement for {name}.")
            left = source.find(before)
            if left < 0 or source.find(before, left + 1) >= 0:
                raise ToolError("patch_rejected", f"Replacement must match exactly once in {name}.")
            right = left + len(before)
            touched = range(source.count("\n", 0, left) + 1, source.count("\n", 0, right - 1) + 2)
            if not all(number in inspected for number in touched):
                raise ToolError("uninspected", f"Read the complete lines the replacement touches in {name}.")
            if any(left < end and right > begin for begin, end, _ in changes):
                raise ToolError("patch_rejected", f"Overlapping replacements in {name}.")
            changes.append((left, right, after))

        edits = []
        for name, raw, source, crlf, _, changes in files.values():
            for left, right, value in sorted(changes, reverse=True):
                source = source[:left] + value + source[right:]
            if crlf:
                source = source.replace("\n", "\r\n")
            updated = source.encode("utf-8-sig" if raw.startswith(codecs.BOM_UTF8) else "utf-8")
            decode(updated)
            if updated != raw:
                edits.append(Edit(name, raw, updated))
        return tuple(edits)

    def creates(self, items, reserved=()):
        seen = {item.casefold() for item in reserved}
        created = []
        with self.pinned():
            for item in items:
                name = rel(item.path)
                key = name.casefold()
                if key in seen:
                    raise ToolError("patch_rejected", f"Conflicting or duplicate operation for {name}.")
                target = self.target(name)
                if target.exists() or target.is_symlink():
                    raise ToolError("file_exists", f"{name} already exists. Read it and use edits instead.")
                if "\0" in item.content:
                    raise ToolError("patch_rejected", f"Invalid binary content for {name}.")
                encoded = item.content.replace("\r\n", "\n").encode("utf-8")
                decode(encoded)
                seen.add(key)
                created.append(Create(name, encoded))
        return tuple(created)

    def deletes(self, paths, reserved=()):
        seen = {item.casefold() for item in reserved}
        removed = []
        for path in paths:
            name = rel(path)
            key = name.casefold()
            if key in seen:
                raise ToolError("patch_rejected", f"Conflicting or duplicate operation for {name}.")
            raw = self.read(name)
            digest, _ = self.observed.get(key, (None, set()))
            if digest is None:
                raise ToolError("uninspected", f"Read {name} before proposing to delete it.")
            if digest != fingerprint(raw):
                raise ToolError("stale_file", f"{name} changed since inspection. Inspect it again.")
            decode(raw)
            seen.add(key)
            removed.append(Delete(name, raw))
        return tuple(removed)
