"""File inspection and patch construction inside a selected Windows folder."""

import codecs
import difflib
import hashlib
import json
import os
import queue
import re
import shutil
import stat
import struct
import subprocess
import sys
import threading
import time
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from .cancellation import check_turn
from .tool_io import pinned_directory, relative_parts, win_open
from .tool_schema import ToolError
from .win_job import KillOnCloseJob
from .workspace_process import capture_process
from .workspace_symbols import extract_symbols


SOURCE_LIMIT = 512 * 1024
# A search stops after FILE_LIMIT files or BYTE_LIMIT bytes read, so a project of a few thousand source files is
# covered in full. Each folder listing stops at ENTRY_LIMIT entries, and a walk at FOLDER_LIMIT folders.
FILE_LIMIT = 6000
BYTE_LIMIT = 64 * 1024 * 1024
ENTRY_LIMIT = 5000
FOLDER_LIMIT = 3000
REGEX_SECONDS = 1.0
EXCERPT_BASE_CHARS = 1650
EXCERPT_MAX_CHARS = 16000
EXCERPT_LINE_CHARS = 400
HIDDEN_DIRS = {"node_modules", "vendor", "__pycache__", "dist", "build"}
HIDDEN_SUFFIXES = {".pem", ".key", ".p12", ".pfx", ".kdbx", ".env", ".dpapi"}
ALLOWED_DOTFILES = frozenset({
    ".github", ".gitignore", ".gitattributes", ".gitmodules",
    ".editorconfig", ".dockerignore", ".python-version", ".nvmrc", ".node-version",
    ".flake8", ".pylintrc", ".coveragerc", ".pre-commit-config.yaml",
    ".browserslistrc", ".eslintignore", ".prettierignore", ".vscode", ".devcontainer",
    ".cursorignore", ".cursorrules", ".tool-versions", ".mise.toml", ".ruff.toml",
    ".clang-format", ".clang-tidy", ".mailmap",
})
ALLOWED_DOTFILE_PREFIXES = (
    ".eslintrc", ".prettierrc", ".stylelintrc", ".babelrc", ".markdownlint", ".yamllint",
)


def source_name(name):
    lower = name.lower()
    if lower in HIDDEN_DIRS or Path(name).suffix.lower() in HIDDEN_SUFFIXES:
        return False
    if name.startswith("."):
        if lower == ".env" or lower.startswith(".env."):
            return False
        return lower in ALLOWED_DOTFILES or lower.startswith(ALLOWED_DOTFILE_PREFIXES)
    return True


def rel(path):
    parts = relative_parts(path, extensions=None)
    if not all(map(source_name, parts)):
        raise ToolError("path_denied", "Hidden, dependency, and credential paths are outside workspace tools.")
    return "/".join(parts)


def fingerprint(data):
    return hashlib.sha256(data).hexdigest()


def decode(data):
    if len(data) > SOURCE_LIMIT or b"\0" in data:
        raise ToolError("source_unavailable", "The file must be a text file within 512 KiB.")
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
                if index >= ENTRY_LIMIT:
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
        return Walk(self, "." if path == "." else rel(path), cancel)

    def search(self, query, path, cancel, *, regex=False, glob=None, limit=9):
        matcher = glob_matcher(glob)
        walk = self.walk(path, cancel)
        hits, timed_out, files, read = [], [], 0, 0
        stopped = None
        if regex:
            try:
                re.compile(query, re.IGNORECASE)
            except (re.error, RecursionError, OverflowError) as error:
                raise ToolError("invalid_arguments", f"The regex does not compile: {error}") from None
            finder = PatternWorker(query, cancel)
        else:
            needle = query.casefold()
            finder = None
        try:
            for name in walk:
                if not matcher(walk.inner(name)):
                    continue
                if files >= FILE_LIMIT or read >= BYTE_LIMIT:
                    stopped = "file_limit" if files >= FILE_LIMIT else "byte_limit"
                    walk.stop(name)
                    break
                check_turn(cancel)
                try:
                    raw = self.read(name)
                    files += 1
                    read += len(raw)
                    content = decode(raw)
                except (ToolError, OSError):
                    continue
                lines = content.splitlines()
                if finder is None:
                    found = [(index, offset) for index, line in enumerate(lines)
                             if (offset := line.casefold().find(needle)) >= 0][:limit + 1]
                else:
                    found = finder.find(content, limit + 1)
                    if found is None:
                        timed_out.append(name)
                        continue
                for index, offset in found:
                    if len(hits) == limit:
                        stopped = "match_limit"
                        break
                    line = lines[index]
                    start = max(0, offset - 55)
                    hits.append([name, index + 1, line[start:start + 180]])
                if stopped:
                    break
        finally:
            if finder is not None:
                finder.close()
        result = {"matches": hits, "truncated": bool(stopped or walk.stopped), "files_searched": files}
        if timed_out:
            result["regex_timed_out"] = timed_out[:5]
        result.update(walk.report(stopped))
        return result

    def find(self, pattern, path, cancel, *, limit=40):
        matcher = glob_matcher(pattern)
        walk = self.walk(path, cancel)
        found, stopped = [], None
        for name in walk:
            if matcher(walk.inner(name)):
                if len(found) == limit:
                    stopped = "match_limit"
                    walk.stop(name)
                    break
                found.append(name)
        return {"files": found, "truncated": bool(stopped or walk.stopped), **walk.report(stopped)}

    def _ripgrep_exe(self):
        exe = shutil.which("rg", path=os.defpath + os.pathsep + os.environ.get("PATH", ""))
        if not exe:
            return None
        resolved = Path(exe).resolve()
        if resolved.is_relative_to(self.root.resolve()):
            return None
        return str(resolved)

    def fast_search(self, query, path, cancel, *, regex=False, glob=None, limit=25):
        """Ripgrep-accelerated search with strict rel() path post-filtering and pure-Python fallback."""
        rg = self._ripgrep_exe()
        if rg is None:
            return self.search(query, path, cancel, regex=regex, glob=glob, limit=limit)
        if regex:
            try:
                re.compile(query, re.IGNORECASE)
            except (re.error, RecursionError, OverflowError) as error:
                raise ToolError("invalid_arguments", f"The regex does not compile: {error}") from None
        target = self.root if path == "." else self.target(path)
        prefix = "" if path == "." else rel(path)
        argv = [
            rg, "--no-config", "--no-ignore", "--hidden", "--no-follow", "--json",
            "--ignore-case", "--max-filesize", f"{SOURCE_LIMIT // 1024}K",
            "--glob", "!.git/**", "--glob", "!.venv/**", "--glob", "!.jarvis/**",
            "--glob", "!node_modules/**", "--glob", "!vendor/**", "--glob", "!__pycache__/**",
            "--glob", "!dist/**", "--glob", "!build/**",
            "--glob", "!.env", "--glob", "!.env.*", "--glob", "!*.key", "--glob", "!*.pem",
        ]
        if not regex:
            argv.append("--fixed-strings")
        if glob:
            argv.extend(["--glob", glob])
        argv.extend(["--", query, "."])
        try:
            with self.pinned(), pinned_directory(target):
                proc = capture_process(
                    argv, cancel, cwd=target, timeout=6.0, limit=1024 * 1024, allowed_exit=None, clip=True
                )
        except (ToolError, OSError):
            return self.search(query, path, cancel, regex=regex, glob=glob, limit=limit)
        if proc.exit_code not in {0, 1}:
            return self.search(query, path, cancel, regex=regex, glob=glob, limit=limit)
        matcher = glob_matcher(glob)
        hits, truncated, seen_files = [], False, set()
        for raw_line in proc.output.splitlines():
            if not raw_line:
                continue
            try:
                frame = json.loads(raw_line.decode("utf-8", errors="replace"))
            except ValueError:
                continue
            if frame.get("type") != "match":
                continue
            data = frame.get("data") or {}
            rel_text = ((data.get("path") or {}).get("text") or "").replace("\\", "/").lstrip("./")
            full_candidate = f"{prefix}/{rel_text}" if prefix and rel_text else (rel_text or prefix)
            try:
                safe_name = rel(full_candidate)
            except ToolError:
                continue
            if not matcher(rel_text or safe_name):
                continue
            seen_files.add(safe_name)
            line_no = data.get("line_number")
            line_text = ((data.get("lines") or {}).get("text") or "").rstrip("\r\n")
            if not isinstance(line_no, int):
                continue
            if len(hits) >= limit:
                truncated = True
                break
            submatches = data.get("submatches") or ()
            offset = int(submatches[0].get("start", 0)) if submatches and isinstance(submatches[0], dict) else 0
            start = max(0, offset - 55)
            hits.append([safe_name, line_no, line_text[start:start + 180]])
        return {
            "matches": hits,
            "truncated": truncated,
            "files_matched": len(seen_files),
            "engine": "ripgrep",
        }

    def symbols(self, path, *, max_symbols=120):
        """Return the structural/AST symbol outline for one workspace file."""
        name = rel(path)
        content = decode(self.read(name))
        items = extract_symbols(name, content, max_symbols=max_symbols)
        return {
            "path": name,
            "total_lines": len(content.splitlines()),
            "symbols": items,
            "truncated": len(items) >= max_symbols,
        }

    def excerpt(self, path, start, count, *, max_chars=None):
        name = rel(path)
        raw = self.read(name)
        lines = decode(raw).splitlines(keepends=True)
        if max_chars is None:
            remaining = max(EXCERPT_BASE_CHARS, min(EXCERPT_MAX_CHARS, int(count) * 100))
        else:
            remaining = max(EXCERPT_BASE_CHARS, min(EXCERPT_MAX_CHARS, int(max_chars)))
        result = []
        complete = set()
        for number, line in enumerate(lines[start - 1:start + count - 1], start):
            if remaining < 40:
                break
            limit = min(EXCERPT_LINE_CHARS, remaining)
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


def glob_matcher(pattern):
    """Match a path below the searched folder against a glob, ignoring case. A glob without a slash matches the
    file name. * and ? stay within one folder name, **/ matches any number of folders, and [abc] one character."""
    if not pattern:
        return lambda _: True
    parts, index = [], 0
    while index < len(pattern):
        char = pattern[index]
        if pattern.startswith("**/", index):
            parts.append("(?:.*/)?")
            index += 3
            continue
        if pattern.startswith("**", index):
            parts.append(".*")
            index += 2
            continue
        if char == "*":
            parts.append("[^/]*")
        elif char == "?":
            parts.append("[^/]")
        elif char == "[" and (close := pattern.find("]", index + 2)) > 0:
            body = pattern[index + 1:close]
            negate = body.startswith("!")
            body = re.escape(body[1:] if negate else body).replace("\\-", "-")
            parts.append(f"[{'^' if negate else ''}{body}]")
            index = close + 1
            continue
        else:
            parts.append(re.escape(char))
        index += 1
    compiled = re.compile("".join(parts), re.IGNORECASE | re.DOTALL)
    if "/" in pattern.strip("/"):
        return lambda name: compiled.fullmatch(name) is not None
    return lambda name: compiled.fullmatch(name.rpartition("/")[2]) is not None


class Walk:
    """List source files breadth-first in sorted order, and say which folders a stopped walk did not reach."""

    def __init__(self, folder, path, cancel):
        self.folder, self.path, self.cancel = folder, path, cancel
        self.pending = deque([path])
        self.current = None
        self.unread = []
        self.clipped = []
        self.folders = 0
        self.stopped = None

    def inner(self, name):
        """The file's path below the walked folder."""
        return name if self.path == "." else name[len(self.path) + 1:]

    def __iter__(self):
        while self.pending:
            if self.folders >= FOLDER_LIMIT:
                self.stopped = "folder_limit"
                return
            parent = self.pending.popleft()
            self.current = parent
            self.folders += 1
            children, clipped = self.folder.children(parent, self.cancel)
            if clipped:
                self.clipped.append(parent)
            folders = [child.rstrip("/") for child in children if child.endswith("/")]
            # Queued before its files are yielded, so a walk that stops in this folder still names them.
            self.pending.extend(name if parent == "." else f"{parent}/{name}" for name in folders)
            self.unread = [child for child in children if not child.endswith("/")]
            while self.unread:
                child = self.unread.pop(0)
                yield child if parent == "." else f"{parent}/{child}"
            self.current = None

    def stop(self, name):
        """The caller stopped at name, which it did not handle."""
        self.unread.insert(0, name.rpartition("/")[2])

    def report(self, stopped=None):
        result = {}
        reason = stopped or self.stopped
        if reason:
            result["stopped"] = reason
        if self.current is not None and self.unread:
            result["partly_searched"] = self.current
            result["files_not_reached_there"] = len(self.unread)
        if self.pending:
            result["folders_not_reached"] = list(self.pending)[:12]
            if len(self.pending) > 12:
                result["more_folders_not_reached"] = len(self.pending) - 12
        if self.clipped:
            result["folders_listed_in_part"] = self.clipped[:6]
        return result


# Runs in a separate isolated Python, because a regex can backtrack for a very long time and Python's re cannot
# be interrupted. Messages are a 4-byte length and UTF-8. It answers each file with "line,offset" pairs.
REGEX_WORKER = r"""
import re, struct, sys
src, out = sys.stdin.buffer, sys.stdout.buffer
def take():
    head = src.read(4)
    if len(head) < 4:
        raise SystemExit
    return src.read(struct.unpack("<I", head)[0]).decode("utf-8")
pattern = re.compile(take(), re.IGNORECASE)
def send(text):
    data = text.encode("utf-8")
    out.write(struct.pack("<I", len(data)) + data)
    out.flush()
send("ready")
while True:
    limit, text = take().split("\n", 1)
    found = []
    for index, line in enumerate(text.splitlines()):
        match = pattern.search(line)
        if match:
            found.append(f"{index},{match.start()}")
            if len(found) >= int(limit):
                break
    send(";".join(found))
"""


class PatternWorker:
    """Search files line by line with a regex in a child Python that is stopped when one file takes too long."""

    def __init__(self, pattern, cancel, seconds=REGEX_SECONDS):
        self.pattern, self.cancel, self.seconds = pattern, cancel, seconds
        self.child = None

    def _start(self):
        self.job = KillOnCloseJob()
        try:
            self.child = subprocess.Popen(
                [sys.executable, "-I", "-X", "utf8", "-c", REGEX_WORKER], stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except BaseException:
            self.job.close()
            raise
        self.job.assign(self.child)
        self.answers = queue.Queue()
        threading.Thread(target=self._collect, args=(self.child, self.answers), daemon=True).start()
        self._send(self.pattern)
        if self._answer(15) != "ready":
            self.close()
            raise ToolError("search_unavailable", "The regex search could not start.")

    @staticmethod
    def _collect(child, answers):
        stream = child.stdout
        try:
            while len(head := stream.read(4)) == 4:
                answers.put(stream.read(struct.unpack("<I", head)[0]).decode("utf-8"))
        except (OSError, ValueError):
            pass
        answers.put(None)

    def _send(self, text):
        data = text.encode("utf-8")
        self.child.stdin.write(struct.pack("<I", len(data)) + data)
        self.child.stdin.flush()

    def _answer(self, seconds):
        deadline = time.monotonic() + seconds
        while True:
            check_turn(self.cancel)
            try:
                return self.answers.get(timeout=min(0.05, max(0.0, deadline - time.monotonic())))
            except queue.Empty:
                if time.monotonic() >= deadline:
                    return None

    def find(self, content, limit):
        """[(line index, offset)] for up to limit lines, or None when the file took too long."""
        if self.child is None:
            self._start()
        try:
            self._send(f"{limit}\n{content}")
        except OSError:
            self.close()
            return None
        answer = self._answer(self.seconds)
        if answer is None:
            self.close()
            return None
        return [tuple(map(int, pair.split(","))) for pair in answer.split(";") if pair]

    def close(self):
        if self.child is None:
            return
        if self.child.poll() is None:
            self.child.kill()
        self.child.wait()
        for stream in (self.child.stdin, self.child.stdout):
            try:
                stream.close()
            except OSError:
                pass
        self.job.close()
        self.child = None
