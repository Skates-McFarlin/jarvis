"""Approval-gated shell command classifier and bounded runner for the unified coding agent."""

from __future__ import annotations

import os
import re
import shlex
import sys
from pathlib import Path
from typing import Any, Literal

from .secret_redaction import scrub_sensitive_text
from .tool_schema import ToolError
from .workspace_preview import CHECK_CAPTURE, _resolve_run_check, check_tail
from .workspace_process import capture_process, readable_output


CommandRisk = Literal["read_only", "check", "mutating", "blocked"]

MAX_COMMAND_CHARS = 2000
DEFAULT_SHELL_TIMEOUT = 60.0
MAX_SHELL_TIMEOUT = 180.0

# Shell chaining, redirection, or subshell expansion operators.
_SHELL_META_RE = re.compile(r"[;&|<>`]|(?:\$\()")

# Catastrophic or credential-exfiltration commands refused unconditionally.
_BLOCKED_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:diskpart|bcdedit|format(?:\.com)?)\b", re.I), "Disk/boot administration commands are blocked."),
    (re.compile(r"\b(?:shutdown|restart-computer|stop-computer)\b", re.I), "System power commands are blocked."),
    (re.compile(r"\breg(?:\.exe)?\s+delete\b", re.I), "Registry deletion commands are blocked."),
    (re.compile(r"\bcipher\s+/w\b", re.I), "Disk wipe commands are blocked."),
    (re.compile(r"\brm\s+-[a-z]*r[a-z]*f[a-z]*\s+(?:/|~|\$home|c:[\\/])\s*$", re.I), "Recursive root deletion is blocked."),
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
_READ_ONLY_INFO_BINARIES = frozenset({"rg", "where", "whoami", "hostname"})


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
        head = Path(tokens[0]).name.lower()
        if head.endswith((".exe", ".cmd", ".bat")):
            head = head[:-4]
        args = tokens[1:]
        if head == "git" and args:
            sub = args[0].lower()
            if sub in _READ_ONLY_GIT_SUBCOMMANDS:
                return "read_only", f"Read-only git {sub}."
            if sub == "branch" and not any(a in {"-d", "-D", "-m", "-M", "-f", "--delete", "--move", "--force"} for a in args[1:]) and len(args) <= 2:
                return "read_only", "Read-only git branch listing."
            if sub == "remote" and args[1:] in ([], ["-v"], ["--verbose"]):
                return "read_only", "Read-only git remote listing."
        if head in _READ_ONLY_VERSION_BINARIES and args in (["--version"], ["-V"], ["version"]):
            return "read_only", f"Version query for {head}."
        if head in _READ_ONLY_INFO_BINARIES:
            return "read_only", f"Read-only inspection command ({head})."
        if _resolve_run_check(tokens) is not None:
            return "check", f"Allowlisted project check ({head})."

    return "mutating", "General shell command (may modify files, install packages, or run arbitrary code)."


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
    max_output_bytes: int = CHECK_CAPTURE,
) -> dict[str, Any]:
    """Execute *command* inside *cwd* with Job Object cleanup, bounded capture, and secret redaction."""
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
        cleaned = scrub_sensitive_text(check_tail(readable_output(process.output)))
        return {
            "command": command,
            "risk": risk,
            "exit_code": None,
            "timed_out": True,
            "detail": f"Command timed out after {bounded_timeout:g}s.",
            "output": cleaned,
        }

    cleaned = scrub_sensitive_text(check_tail(readable_output(result.output)))
    return {
        "command": command,
        "risk": risk,
        "exit_code": result.exit_code,
        "timed_out": False,
        "output": cleaned,
    }
