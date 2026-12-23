"""Inspect Git metadata with read-only plumbing and compare scoped file bytes locally."""

import hashlib
import os
import re
import shutil
from pathlib import Path

from .tool_io import pinned_directory, win_open
from .tool_schema import ToolError
from .workspace_files import SOURCE_LIMIT, decode, diff, rel
from .workspace_process import capture_process


OID = re.compile(rb"(?:[a-f0-9]{40}|[a-f0-9]{64})\Z")


class GitView:
    def __init__(self, folder, cancel):
        self.folder, self.cancel = folder, cancel
        self.git_dir = folder.root / ".git"
        directory = shutil.which("git.exe", path=os.defpath + os.pathsep + os.environ.get("PATH", ""))
        if directory is None or Path(directory).resolve().is_relative_to(folder.root.resolve()):
            raise ToolError("git_unavailable", "Install Git outside the selected project.")
        self.executable = Path(directory).resolve()
        if self.executable.parent.name.casefold() == "cmd":
            native = self.executable.parent.parent / "mingw64" / "bin" / "git.exe"
            if native.is_file():
                self.executable = native.resolve()
        self.env = {key: value for key, value in os.environ.items() if not key.upper().startswith("GIT_")}
        self.env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, GIT_OPTIONAL_LOCKS="0",
                        GIT_NO_LAZY_FETCH="1", GIT_TERMINAL_PROMPT="0", GIT_ATTR_NOSYSTEM="1")

    def command(self, *args, limit=100000, data=b""):
        with self.folder.pinned(), pinned_directory(self.git_dir), pinned_directory(self.git_dir / "objects"):
            # A linked Git directory or an alternate object store can refer outside the selected root.
            if any(os.path.lexists(self.git_dir / part) for part in ("commondir", "objects/info/alternates")):
                raise ToolError("git_unavailable", "Git inspection requires a standalone object store.")
            with win_open(self.git_dir / "config") as source:
                config = source.read(65537)
                if len(config) > 65536 or re.search(rb"(?im)^\s*\[\s*include", config):
                    raise ToolError("git_unavailable", "Git inspection requires local, self-contained configuration.")
                return capture_process(
                    [str(self.executable), "--no-pager", "--no-replace-objects", f"--git-dir={self.git_dir}",
                     f"--work-tree={self.folder.root}", "-c", "core.fsmonitor=false", "-c", "protocol.allow=never", "-c",
                     f"core.excludesFile={os.devnull}", *args],
                    self.cancel, cwd=self.executable.parent, env=self.env, data=data, limit=limit, allowed_exit=None,
                )

    def entries(self, path=None):
        if not self.git_dir.is_dir():
            raise ToolError("git_unavailable", "Select the root of a standalone Git checkout for Git inspection.")
        scope = ["--", ":(literal)" + path] if path else []
        index_reply = self.command("ls-files", "--stage", "-z", *scope)
        head_ref = self.command("rev-parse", "--verify", "--quiet", "HEAD")
        head = {}
        if head_ref.exit_code == 0:
            if not OID.fullmatch(head_ref.output.strip()):
                raise ToolError("git_unavailable", "Git did not return a valid HEAD object.")
            head = self.parse(self.command("ls-tree", "-r", "-z", "HEAD", *scope), index=False)
        elif head_ref.exit_code != 1:
            raise ToolError("git_unavailable", "Git could not resolve HEAD.")
        return head, self.parse(index_reply, index=True)

    @staticmethod
    def parse(reply, *, index):
        if reply.exit_code:
            raise ToolError("git_unavailable", "Git could not read the selected repository metadata.")
        items = {}
        for record in reply.output.split(b"\0"):
            if not record:
                continue
            meta, raw = record.split(b"\t", 1)
            try:
                name = rel(raw.decode("utf-8"))
            except (ToolError, UnicodeError):
                continue
            mode, second, third = meta.split()
            oid = second if index else third
            ordinary = mode in {b"100644", b"100755"} and OID.fullmatch(oid)
            items[name] = oid if ordinary and (not index or third == b"0") else None
        return items

    def status(self):
        head, index = self.entries()
        tracked = sorted(head.keys() | index.keys())
        changes, scanned = [], 0
        for name in tracked[:60]:
            staged = head.get(name) != index.get(name) or (name in head) != (name in index)
            if name in index and index[name] is not None:
                try:
                    data = self.folder.read(name)
                    oid = index[name]
                    hash_name = "sha1" if len(oid) == 40 else "sha256"
                    changed = ("over size limit" if len(data) > SOURCE_LIMIT else
                               hashlib.new(hash_name, f"blob {len(data)}\0".encode() + data).hexdigest().encode() != oid)
                except FileNotFoundError:
                    changed = "deleted"
                except (PermissionError, ToolError, OSError):
                    changed = "unavailable"
            else:
                changed = "unmerged or special entry" if name in index else False
            scanned += 1
            if staged or changed:
                changes.append({"path": name, "staged": staged, "worktree": changed})
                if len(changes) == 12:
                    break
        candidates, truncated = [], scanned < len(tracked)
        for name in self.folder.walk(".", self.cancel):
            if name is None:
                truncated = True
                break
            if name not in index:
                candidates.append(name)
        untracked = []
        if candidates:
            paths = ("\0".join(candidates) + "\0").encode()
            result = self.command("check-ignore", "-z", "--stdin", "--no-index", data=paths)
            if result.exit_code not in (0, 1):
                raise ToolError("git_unavailable", "Git could not check ignore rules for the selected repository.")
            ignored = set(result.output.split(b"\0"))
            untracked = [name for name in candidates if name.encode() not in ignored]
        return {"changes": changes, "untracked": untracked[:10], "truncated": truncated or len(untracked) > 10,
                "note": "Working files are compared byte for byte with the index. Git filters are skipped."}

    def blob(self, oid):
        reply = self.command("cat-file", "blob", oid.decode("ascii"), limit=SOURCE_LIMIT + 1)
        if reply.exit_code:
            raise ToolError("git_unavailable", "Git could not read a local tracked object.")
        return decode(reply.output)

    def diff(self, path):
        name = rel(path)
        head, index = self.entries(name)
        if ((name in head and head[name] is None) or (name in index and index[name] is None)):
            raise ToolError("git_unavailable", "Diffs are available for regular text entries without merge conflicts.")
        before = self.blob(head[name]) if name in head else ""
        staged = self.blob(index[name]) if name in index else ""
        try:
            working = decode(self.folder.read(name))
        except FileNotFoundError:
            working = ""
        # Do not report a skipped diff as clean.
        first, second = diff(name, before, staged, "HEAD", "index"), diff(name, staged, working, "index", "worktree")
        return {"staged": first[:800], "working": second[:800], "truncated": max(len(first), len(second)) > 800}

    def log(self, *, limit=15, path=None):
        """Inspect recent commit metadata using read-only git log."""
        if not self.git_dir.is_dir():
            raise ToolError("git_unavailable", "Select the root of a standalone Git checkout for Git inspection.")
        count = max(1, min(50, int(limit)))
        scope = ["--", ":(literal)" + rel(path)] if path else []
        reply = self.command(
            "log", f"-n{count}", "--date=short",
            "--format=%H%x1f%h%x1f%an%x1f%ad%x1f%s",
            *scope,
        )
        if reply.exit_code:
            raise ToolError("git_unavailable", "Git could not read commit history for this repository.")
        commits = []
        for raw_line in reply.output.decode("utf-8", errors="replace").splitlines():
            parts = raw_line.split("\x1f")
            if len(parts) == 5:
                commits.append({
                    "hash": parts[0],
                    "short": parts[1],
                    "author": parts[2],
                    "date": parts[3],
                    "subject": parts[4][:200],
                })
        return {"commits": commits, "count": len(commits)}
