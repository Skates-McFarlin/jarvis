"""Approval-gated shell command classifier and bounded runner for the unified coding agent."""

from __future__ import annotations

import atexit
import os
import re
import shlex
import subprocess
import sys
import threading
import time
import weakref
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from .secret_redaction import scrub_sensitive_text
from .tool_schema import ToolError
from .win32_system import subprocess_no_window_flags
from .win_job import KillOnCloseJob
from .workspace_preview import CHECK_CAPTURE, _resolve_run_check, check_tail
from .workspace_process import capture_process, readable_output


CommandRisk = Literal["read_only", "check", "mutating", "blocked"]

MAX_COMMAND_CHARS = 2000
OUTPUT_CAPTURE = 2 * 1024 * 1024  # Bytes kept of one command's output. The middle of a longer one is dropped.
DEFAULT_SHELL_TIMEOUT = 60.0
MAX_SHELL_TIMEOUT = 180.0

# Shell chaining, redirection, or subshell expansion operators.
_SHELL_META_RE = re.compile(r"[;&|<>`]|(?:\$\()")
# PowerShell also runs what is in parentheses and on every further line, so neither may skip approval.
_HIDDEN_COMMAND_RE = re.compile(r"[(\r\n]")

# Catastrophic or credential-exfiltration commands refused unconditionally.
_BLOCKED_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # "format" only with a drive, so formatters such as "ruff format" and options such as --format still run.
    (re.compile(r"\b(?:diskpart|bcdedit|format-volume|clear-disk|initialize-disk|remove-partition)\b"
                r"|(?<![\w-])format(?:\.com|\.exe)?\s+(?:/\S+\s+)*[\"']?[a-z]:(?![\\/]\w\w)", re.I),
     "Disk/boot administration commands are blocked."),
    (re.compile(r"(?:^|[;&|({\n\"']|\s/c|-command)\s*shutdown(?:\.exe)?\s+[-/]"
                r"|\b(?:restart-computer|stop-computer)\b", re.I), "System power commands are blocked."),
    (re.compile(r"\breg(?:\.exe)?\s+delete\b", re.I), "Registry deletion commands are blocked."),
    (re.compile(r"\bcipher\s+/w\b", re.I), "Disk wipe commands are blocked."),
    (re.compile(r"\brm\s+(?=(?:-\S+\s+)*-\S*r)(?:-\S+\s+)+(?:/|~|\$home|[a-z]:[\\/]?)\*?\s*$", re.I),
     "Recursive root deletion is blocked."),
    (re.compile(r"\b(?:del|erase|rd|rmdir)\b.*\b[a-z]:[\\/]\s*$", re.I), "Drive-root deletion is blocked."),
    (re.compile(r"\bremove-item\b.*-recurse.*\b(?:[a-z]:[\\/]\s*$|/|~)", re.I), "Recursive root deletion is blocked."),
    (re.compile(r"(?:bridge-auth|credentials)\.dpapi|\bCryptUnprotectData\b|\bmimikatz\b", re.I), "Credential store access is blocked."),
)

_READ_ONLY_GIT_SUBCOMMANDS = frozenset({
    "status", "diff", "log", "show", "blame", "rev-parse", "ls-files", "describe", "shortlog",
})
_READ_ONLY_VERSION_BINARIES = frozenset({
    "python", "python3", "py", "node", "npm", "pnpm", "yarn", "cargo", "rustc", "go", "git", "rg", "pytest", "ruff", "mypy",
})
_READ_ONLY_INFO_BINARIES = frozenset({"whoami", "hostname"})  # Without arguments, which can change the name.
# Options that only change what Git prints. Any other, such as --output or --ext-diff, can write files or run programs.
_SAFE_GIT_OPTIONS = frozenset("""
    --stat --shortstat --numstat --summary --name-only --name-status --patch --no-patch --unified --word-diff --color
    --no-color --cached --staged --check --minimal --histogram --patience --find-renames --find-copies --diff-filter
    --ignore-all-space --ignore-space-change --ignore-blank-lines --full-index --binary --raw --no-ext-diff
    --no-textconv --oneline --graph --decorate --no-decorate --all --branches --tags --remotes --max-count --skip
    --since --until --after --before --author --committer --grep --format --pretty --date --abbrev-commit --abbrev
    --reverse --first-parent --merges --no-merges --follow --topo-order --date-order --left-right --short --long
    --branch --porcelain --untracked-files --ignored --show-stash --others --modified --deleted --exclude-standard
    --stage --abbrev-ref --show-toplevel --is-inside-work-tree --verify --symbolic-full-name --git-dir --always
    --dirty --numbered --email --show-email --line-porcelain --root --list --show-current --verbose
""".split())
_SAFE_GIT_SHORT = re.compile(r"-(?:\d+|[psbzwuavretMC]+|[nULSGMCu]\S*)")
_SHELLS = frozenset({"powershell", "pwsh", "cmd", "bash", "sh", "wsl", "wscript", "cscript", "start"})


def _tokenize_simple(command: str) -> list[str] | None:
    if _SHELL_META_RE.search(command):
        return None
    try:
        tokens = shlex.split(command, posix=(os.name != "nt"))
    except ValueError:
        return None
    if not tokens:
        return None
    # Strip matching surrounding quotes left by Windows-mode shlex.split.
    cleaned = []
    for tok in tokens:
        if len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in {'"', "'"}:
            cleaned.append(tok[1:-1])
        else:
            cleaned.append(tok)
    return cleaned


def _named_program(token: str) -> str:
    """The program a command names, or empty when it is given by path and could be any file."""
    if re.search(r"[\\/:]", token):
        return ""
    name = token.lower()
    return name[:-4] if name.endswith((".exe", ".cmd", ".bat")) else name


def _prints_only(args: list[str]) -> bool:
    """True when these Git arguments can only change what is printed, about files inside the project."""
    for arg in args:
        if "$" in arg:  # PowerShell fills in variables, such as $env:NAME.
            return False
        if arg.startswith("-") and arg != "--":
            if arg.partition("=")[0] not in _SAFE_GIT_OPTIONS and not _SAFE_GIT_SHORT.fullmatch(arg):
                return False
        elif re.match(r"[~\\/]|[A-Za-z]:", arg) or ".." in re.split(r"[\\/:]", arg):
            return False
    return True


def classify_command(command: str) -> tuple[CommandRisk, str]:
    """Deterministically classify a shell command as read_only, check, mutating, or blocked."""
    if not isinstance(command, str) or not command.strip():
        raise ToolError("invalid_arguments", "Provide a nonempty shell command.")
    if "\0" in command or len(command) > MAX_COMMAND_CHARS:
        raise ToolError("invalid_arguments", f"Command must be valid text under {MAX_COMMAND_CHARS} characters.")
    stripped = command.strip()

    for pattern, reason in _BLOCKED_PATTERNS:
        if pattern.search(stripped):
            return "blocked", reason

    tokens = _tokenize_simple(stripped)
    if tokens is not None:
        head = _named_program(tokens[0])
        args = tokens[1:]
        if _HIDDEN_COMMAND_RE.search(stripped):
            # A check runs without a shell, so it stays safe. Anything else could run a second command.
            if _resolve_run_check(tokens) is not None:
                return "check", f"Allowlisted project check ({head})."
            return "mutating", "General shell command (may run more than one command)."
        if head == "git" and args:
            sub = args[0].lower()
            if sub in _READ_ONLY_GIT_SUBCOMMANDS and _prints_only(args[1:]):
                return "read_only", f"Read-only git {sub}."
            if sub == "branch" and all(a in {"-a", "-r", "-v", "-vv", "--all", "--remotes", "--list", "--show-current",
                                             "--verbose"} for a in args[1:]):
                return "read_only", "Read-only git branch listing."
            if sub == "remote" and args[1:] in ([], ["-v"], ["--verbose"]):
                return "read_only", "Read-only git remote listing."
        if head in _READ_ONLY_VERSION_BINARIES and (
                args in (["--version"], ["-V"]) or head in {"git", "go"} and args == ["version"]):
            return "read_only", f"Version query for {head}."
        if head in _READ_ONLY_INFO_BINARIES and not args:
            return "read_only", f"Read-only inspection command ({head})."
        if _resolve_run_check(tokens) is not None:
            return "check", f"Allowlisted project check ({head})."

    return "mutating", "General shell command (may modify files, install packages, or run arbitrary code)."


def command_rule(command: str) -> str:
    """The always-allow rule for a command: its program, or the exact text when it could run others."""
    stripped = command.strip()
    tokens = _tokenize_simple(stripped)
    program = _named_program(tokens[0]) if tokens else ""
    if not program or program in _SHELLS or _HIDDEN_COMMAND_RE.search(stripped):
        return f"run_command:={stripped}"
    return f"run_command:{program}"


def _powershell_exe() -> str:
    sysroot = os.environ.get("SYSTEMROOT", r"C:\Windows")
    candidate = Path(sysroot) / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
    return str(candidate) if candidate.is_file() else "powershell.exe"


def run_shell_command(
    command: str,
    cwd: Path,
    cancel,
    *,
    timeout: float = DEFAULT_SHELL_TIMEOUT,
    max_output_bytes: int = OUTPUT_CAPTURE,
) -> dict[str, Any]:
    """Execute *command* inside *cwd* with Job Object cleanup, bounded capture, and secret redaction.

    output is the end of what the command printed, and full_output is all of it.
    """
    risk, reason = classify_command(command)
    if risk == "blocked":
        raise ToolError("command_blocked", reason)

    bounded_timeout = max(1.0, min(MAX_SHELL_TIMEOUT, float(timeout)))
    tokens = _tokenize_simple(command.strip())
    argv: list[str]
    if risk == "check" and tokens is not None:
        resolved = _resolve_run_check(tokens)
        argv = resolved if resolved is not None else [_powershell_exe(), "-NoProfile", "-NonInteractive", "-Command", command]
    elif sys.platform == "win32":
        argv = [_powershell_exe(), "-NoProfile", "-NonInteractive", "-Command", command]
    else:
        argv = ["/bin/sh", "-c", command]

    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env.setdefault("GIT_TERMINAL_PROMPT", "0")

    try:
        result = capture_process(
            argv,
            cancel,
            cwd=cwd,
            env=env,
            timeout=bounded_timeout,
            limit=max_output_bytes,
            allowed_exit=None,
            clip=True,
        )
    except ToolError as exc:
        process = getattr(exc, "process_result", None)
        if exc.code != "timeout" or process is None:
            raise
        full = scrub_sensitive_text(readable_output(process.output))
        return {
            "command": command,
            "risk": risk,
            "exit_code": None,
            "timed_out": True,
            "detail": f"Command timed out after {bounded_timeout:g}s.",
            "output": check_tail(full),
            "full_output": full,
        }

    full = scrub_sensitive_text(readable_output(result.output))
    return {
        "command": command,
        "risk": risk,
        "exit_code": result.exit_code,
        "timed_out": False,
        "output": check_tail(full),
        "full_output": full,
    }


MAX_BG_PROCESSES = 4
BG_RING_BYTES = 16384


@dataclass
class _ManagedBgProcess:
    proc_id: str
    command: str
    cwd: Path
    process: subprocess.Popen
    job: KillOnCloseJob | None
    started_at: float
    buffer: bytearray = field(default_factory=bytearray)
    lock: threading.Lock = field(default_factory=threading.Lock)
    reader: threading.Thread | None = None


_LIVE_BG_MANAGERS: weakref.WeakSet[BackgroundProcessManager] = weakref.WeakSet()


def _cleanup_all_bg_managers() -> None:
    for mgr in list(_LIVE_BG_MANAGERS):
        try:
            mgr.stop_all()
        except Exception:
            pass


atexit.register(_cleanup_all_bg_managers)


class BackgroundProcessManager:
    """Managed long-running local dev servers with KillOnCloseJob tree cleanup and redacted output ring buffers."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._procs: dict[str, _ManagedBgProcess] = {}
        _LIVE_BG_MANAGERS.add(self)

    def start(self, command: str, cwd: Path, *, startup_wait: float = 0.4) -> dict[str, Any]:
        risk, reason = classify_command(command)
        if risk == "blocked":
            raise ToolError("command_blocked", reason)
        with self._lock:
            active = sum(1 for item in self._procs.values() if item.process.poll() is None)
            if active >= MAX_BG_PROCESSES:
                raise ToolError("process_limit", f"At most {MAX_BG_PROCESSES} background processes may run at once.")
        argv = (
            [_powershell_exe(), "-NoProfile", "-NonInteractive", "-Command", command]
            if sys.platform == "win32"
            else ["/bin/sh", "-c", command]
        )
        env = dict(os.environ)
        env["PYTHONUTF8"] = "1"
        job = KillOnCloseJob() if sys.platform == "win32" else None
        proc = subprocess.Popen(
            argv,
            cwd=cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            creationflags=subprocess_no_window_flags(),
        )
        if job is not None:
            try:
                job.assign(proc)
            except Exception:
                pass
        proc_id = uuid4().hex[:10]
        entry = _ManagedBgProcess(proc_id, command, cwd, proc, job, time.monotonic())

        def pump() -> None:
            stream = proc.stdout
            if stream is None:
                return
            try:
                while True:
                    chunk = stream.read(1024)
                    if not chunk:
                        break
                    with entry.lock:
                        entry.buffer.extend(chunk)
                        if len(entry.buffer) > BG_RING_BYTES:
                            del entry.buffer[:-BG_RING_BYTES]
            except (OSError, ValueError):
                pass

        entry.reader = threading.Thread(target=pump, name=f"jarvis-bg-{proc_id}", daemon=True)
        entry.reader.start()
        with self._lock:
            self._procs[proc_id] = entry
        if startup_wait > 0:
            time.sleep(min(2.0, float(startup_wait)))
        return self.status(proc_id)

    def status(self, proc_id: str) -> dict[str, Any]:
        with self._lock:
            entry = self._procs.get(proc_id)
        if entry is None:
            raise ToolError("not_found", f"Unknown background process '{proc_id}'.")
        rc = entry.process.poll()
        with entry.lock:
            raw = bytes(entry.buffer)
        output = scrub_sensitive_text(check_tail(readable_output(raw)))
        return {
            "id": entry.proc_id,
            "command": entry.command,
            "running": rc is None,
            "exit_code": rc,
            "uptime_s": round(time.monotonic() - entry.started_at, 2),
            "output": output[-3000:],
        }

    def stop(self, proc_id: str) -> dict[str, Any]:
        with self._lock:
            entry = self._procs.pop(proc_id, None)
        if entry is None:
            raise ToolError("not_found", f"Unknown background process '{proc_id}'.")
        if entry.job is not None:
            try:
                entry.job.close()
            except Exception:
                pass
        if entry.process.poll() is None:
            try:
                entry.process.kill()
            except OSError:
                pass
        try:
            entry.process.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            pass
        if entry.process.stdout is not None:
            try:
                entry.process.stdout.close()
            except OSError:
                pass
        with entry.lock:
            raw = bytes(entry.buffer)
        return {
            "id": entry.proc_id,
            "command": entry.command,
            "stopped": True,
            "exit_code": entry.process.poll(),
            "output": scrub_sensitive_text(check_tail(readable_output(raw)))[-2000:],
        }

    def list_processes(self) -> list[dict[str, Any]]:
        with self._lock:
            ids = list(self._procs)
        return [self.status(pid) for pid in ids]

    def stop_all(self) -> None:
        with self._lock:
            ids = list(self._procs)
        for pid in ids:
            try:
                self.stop(pid)
            except Exception:
                pass
