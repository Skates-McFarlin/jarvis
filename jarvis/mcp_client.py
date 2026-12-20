"""Hardened stdio MCP client supporting multiple operator-configured servers, resources, and tools."""

from __future__ import annotations

import atexit
import itertools
import json
import math
import os
import queue
import re
import subprocess
import sys
import threading
import time
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from pydantic import ValidationError

from .browser_mcp import (
    AllowedOrigin,
    BrowserProxy,
    augment_browser_launch,
    create_ephemeral_profile_dir,
    is_playwright_mcp_command,
    parse_allowed_origins,
    remove_ephemeral_profile_dir,
    validate_browser_call_arguments,
    validate_browser_command,
    validate_browser_tools,
)
from .config import JarvisError
from .tool_schema import McpRead, ToolError, strict_json
from .win_job import KillOnCloseJob


SUPPORTED_VERSIONS: tuple[str, ...] = ("2025-11-25", "2025-03-26", "2024-11-05")
VERSION = SUPPORTED_VERSIONS[0]

DEFAULT_MAX_TEXT_BYTES = 24576
DEFAULT_MAX_FRAME_BYTES = 65536
MIN_TEXT_BYTES = 1024
MAX_TEXT_BYTES_CAP = 1048576
MIN_FRAME_BYTES = 4096
MAX_FRAME_BYTES_CAP = 4194304

# Starting a server, such as a Python or Node one, can take longer than the per-call deadline.
STARTUP_SECONDS = 15.0
DEFAULT_IDLE_SECONDS = 60.0
MAX_SERVER_TIMEOUT = 120.0
MAX_IDLE_SECONDS = 3600.0
MAX_STDERR_BYTES = 2048

ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,127}$")
TOOL_NAME_RE = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
SHIM_NAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
CMD_METACHARS_RE = re.compile(r'[&|<>^%!\r\n"]')
CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")

_SAFE_BASE_ENV: tuple[str, ...] = (
    "SYSTEMROOT", "WINDIR", "COMSPEC", "SYSTEMDRIVE",
    "TEMP", "TMP", "PATH", "PATHEXT",
    "USERPROFILE", "LOCALAPPDATA", "APPDATA", "HOMEDRIVE", "HOMEPATH",
    "PROGRAMDATA", "PROGRAMFILES", "PROGRAMFILES(X86)",
    "NUMBER_OF_PROCESSORS", "OS",
)

_LEGACY_KEYS = frozenset({
    "command", "alias", "uri", "env", "timeout_seconds", "allow_shims", "max_bytes", "max_frame_bytes",
})
_SERVER_KEYS = frozenset({
    "command", "tools", "read_only_tools", "resources", "env",
    "timeout_seconds", "idle_seconds", "allow_shims", "max_bytes", "max_frame_bytes", "enabled",
    "kind", "allowed_origins", "proxy",
})

_LIVE_SESSIONS: weakref.WeakSet[McpSession] = weakref.WeakSet()


def _shutdown_all_sessions() -> None:
    for session in list(_LIVE_SESSIONS):
        try:
            session.close()
        except Exception:
            pass


atexit.register(_shutdown_all_sessions)


def mcp_limits(config) -> tuple[int, int]:
    """Return (max_text_bytes, max_frame_bytes) bounded by config/context instead of hardcoded 12 KiB."""
    prompt_cap = max(int(getattr(config, "max_prompt_bytes", 0) or 0), 12288)
    ctx = int(getattr(config, "context", 0) or 0)
    if ctx > 24576:
        prompt_cap = max(prompt_cap, int(round(ctx * 2.65)))
    max_text = min(max(12288, prompt_cap), 524288)
    max_frame = min(max(65536, max_text * 2), 2097152)
    return max_text, max_frame


def _sanitize_diagnostic(text: str, limit: int = MAX_STDERR_BYTES) -> str:
    cleaned = CONTROL_CHARS_RE.sub("", text).strip()
    if not cleaned:
        return ""
    data = cleaned.encode("utf-8", "replace")
    if len(data) > limit:
        cleaned = data[-limit:].decode("utf-8", "ignore").lstrip()
    return cleaned


def _allowed_mime(mime: Any) -> bool:
    if not isinstance(mime, str):
        return False
    base = mime.split(";", 1)[0].strip().lower()
    return base.startswith("text/") or base == "application/json"


def _validate_text_payload(text: str, max_bytes: int) -> str:
    if not isinstance(text, str):
        raise ToolError("invalid_text", "MCP text payload must be a string.")
    if "\0" in text:
        raise ToolError("invalid_text", "MCP text payload must contain no NUL.")
    try:
        data = text.encode("utf-8")
    except UnicodeError:
        raise ToolError("invalid_text", "MCP text payload must be valid Unicode.") from None
    if len(data) > max_bytes:
        raise ToolError("size_limit", f"MCP payload exceeds the {max_bytes}-byte limit.")
    return text


def _validate_alias(value: Any, label: str) -> str:
    try:
        return McpRead.model_validate({"source": value}).source
    except ValidationError:
        raise JarvisError(f"Set a valid MCP alias for {label}.") from None


def _validate_uri(uri: Any, label: str) -> str:
    try:
        valid = (
            isinstance(uri, str)
            and 0 < len(uri) <= 1024
            and not any(c.isspace() or ord(c) < 32 for c in uri)
            and bool(urlsplit(uri).scheme)
        )
    except ValueError:
        valid = False
    if not valid:
        raise JarvisError(f"Set a valid absolute URI for {label}.")
    return uri


def _validate_positive_number(value: Any, label: str, *, upper: float, allow_zero: bool = False) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or (value < 0 if allow_zero else value <= 0)
        or value > upper
    ):
        bound = f"0 and {upper:g}" if allow_zero else f"positive and at most {upper:g}"
        raise JarvisError(f"Set {label} to a number between {bound}.")
    return float(value)


def _validate_int_bound(value: Any, label: str, *, low: int, high: int) -> int:
    if type(value) is not int or not (low <= value <= high):
        raise JarvisError(f"Set {label} to an integer between {low} and {high}.")
    return value


def _validate_env_allowlist(value: Any, label: str) -> tuple[str, ...]:
    if not isinstance(value, list) or len(value) > 64:
        raise JarvisError(f"Set {label} to a list of at most 64 environment variable names.")
    names: list[str] = []
    for item in value:
        if not isinstance(item, str) or not ENV_NAME_RE.fullmatch(item):
            raise JarvisError(f"Each entry in {label} must be a valid environment variable name.")
        if item not in names:
            names.append(item)
    return tuple(names)


def _validate_tool_names(value: Any, label: str) -> frozenset[str]:
    if not isinstance(value, list) or len(value) > 128:
        raise JarvisError(f"Set {label} to a list of at most 128 MCP tool names.")
    names: set[str] = set()
    for item in value:
        if not isinstance(item, str) or not TOOL_NAME_RE.fullmatch(item):
            raise JarvisError(f"Each entry in {label} must be a valid MCP tool name.")
        names.add(item)
    return frozenset(names)


def _validate_command(command: Any, *, allow_shims: bool, label: str) -> tuple[str, ...]:
    if (
        not isinstance(command, list)
        or not command
        or len(command) > 12
        or any(not isinstance(arg, str) or not arg or "\0" in arg or len(arg) > 2048 for arg in command)
    ):
        raise JarvisError(f"Set {label} to an executable and fixed argument list.")
    exe = command[0]
    if exe == "python":
        return (sys.executable, *command[1:])
    first = Path(exe)
    suffix = first.suffix.lower()
    if first.is_absolute():
        if suffix == ".exe":
            return tuple(command)
        if suffix == ".cmd":
            if not allow_shims:
                raise JarvisError(
                    f"Set {label} to an absolute Windows .exe path or python, or set allow_shims = true for .cmd shims."
                )
            if any(CMD_METACHARS_RE.search(part) for part in command):
                raise JarvisError(f"{label} contains characters that are not allowed with a .cmd shim.")
            return tuple(command)
        raise JarvisError(f"Set {label} executable to an absolute Windows .exe path or python.")
    if not allow_shims:
        raise JarvisError(f"Set {label} executable to an absolute Windows .exe path or python.")
    if (
        not SHIM_NAME_RE.fullmatch(exe)
        or exe in {".", ".."}
        or suffix not in {"", ".exe", ".cmd"}
    ):
        raise JarvisError(f"Set {label} shim to a bare .exe/.cmd command name without path separators.")
    if suffix == ".cmd" and any(CMD_METACHARS_RE.search(part) for part in command[1:]):
        raise JarvisError(f"{label} contains characters that are not allowed with a .cmd shim.")
    return tuple(command)


def _cmd_exe_path() -> str:
    comspec = os.environ.get("COMSPEC", "").strip()
    if comspec and Path(comspec).is_absolute() and Path(comspec).suffix.lower() == ".exe":
        return comspec
    sysroot = os.environ.get("SYSTEMROOT", r"C:\Windows")
    return str(Path(sysroot) / "System32" / "cmd.exe")


def _wrap_cmd_shim(shim_path: Path, args: tuple[str, ...]) -> list[str]:
    if CMD_METACHARS_RE.search(str(shim_path)) or any(CMD_METACHARS_RE.search(arg) for arg in args):
        raise ToolError("mcp_unavailable", "The configured MCP .cmd shim or arguments contain unsafe characters.")
    return [_cmd_exe_path(), "/d", "/c", str(shim_path), *args]


def resolve_launch_command(command: tuple[str, ...], *, allow_shims: bool) -> list[str]:
    """Resolve an operator-configured MCP command safely without searching CWD for bare names."""
    exe = command[0]
    args = command[1:]
    first = Path(exe)
    suffix = first.suffix.lower()
    if first.is_absolute():
        if suffix == ".exe":
            return [exe, *args]
        if suffix == ".cmd" and allow_shims:
            if not first.is_file():
                raise ToolError("mcp_unavailable", "The configured MCP .cmd shim does not exist.")
            return _wrap_cmd_shim(first, args)
        raise ToolError("mcp_unavailable", "The configured MCP executable is not allowed.")
    if not allow_shims:
        raise ToolError("mcp_unavailable", "The configured MCP executable requires an absolute path.")
    candidates = (exe,) if suffix in {".exe", ".cmd"} else (exe + ".exe", exe + ".cmd")
    # Search ONLY absolute directories in PATH so Windows never resolves a planted file from CWD.
    for entry in os.environ.get("PATH", "").split(os.pathsep):
        cleaned = entry.strip().strip('"')
        if not cleaned:
            continue
        directory = Path(cleaned)
        if not directory.is_absolute():
            continue
        for candidate in candidates:
            target = directory / candidate
            try:
                if target.is_file():
                    if target.suffix.lower() == ".exe":
                        return [str(target), *args]
                    if target.suffix.lower() == ".cmd":
                        return _wrap_cmd_shim(target, args)
            except OSError:
                continue
    raise ToolError("mcp_unavailable", "The configured MCP shim could not be resolved on PATH.")


def build_child_env(env_allowlist: tuple[str, ...]) -> dict[str, str]:
    """Build a minimal child environment containing only safe OS defaults plus operator-allowlisted keys."""
    child_env: dict[str, str] = {}
    for key in _SAFE_BASE_ENV:
        value = os.environ.get(key)
        if value is not None:
            child_env[key] = value
    child_env["PYTHONUTF8"] = "1"
    for key in env_allowlist:
        value = os.environ.get(key)
        if value is not None:
            child_env[key] = value
    return child_env


@dataclass(frozen=True)
class McpServerConfig:
    name: str
    command: tuple[str, ...]
    cwd: Path
    timeout: float
    idle_seconds: float
    max_text_bytes: int
    max_frame_bytes: int
    env: tuple[str, ...] = ()
    allow_shims: bool = False
    resources: dict[str, str] = None  # type: ignore[assignment]
    tools: frozenset[str] = frozenset()
    read_only_tools: frozenset[str] = frozenset()
    kind: str = "generic"
    allowed_origins: tuple[AllowedOrigin, ...] = ()
    proxy: str = "auto"

    def __post_init__(self) -> None:
        if self.resources is None:
            object.__setattr__(self, "resources", {})

    @property
    def is_browser(self) -> bool:
        return self.kind == "browser"

    @property
    def allowed_tools(self) -> frozenset[str]:
        return self.tools | self.read_only_tools

    def is_allowed_tool(self, tool_name: str) -> bool:
        return tool_name in self.allowed_tools

    def is_read_only_tool(self, tool_name: str) -> bool:
        return tool_name in self.read_only_tools


def parse_legacy_mcp(
    opts: Any,
    cwd: Path,
    default_timeout: float,
    *,
    max_text_bytes: int = DEFAULT_MAX_TEXT_BYTES,
    max_frame_bytes: int = DEFAULT_MAX_FRAME_BYTES,
) -> McpServerConfig:
    if not isinstance(opts, dict) or not {"command", "alias", "uri"} <= set(opts) or set(opts) - _LEGACY_KEYS:
        raise JarvisError("Set tools.mcp.command, tools.mcp.alias and tools.mcp.uri.")
    alias = _validate_alias(opts["alias"], "tools.mcp.alias")
    uri = _validate_uri(opts["uri"], "tools.mcp.uri")
    allow_shims = opts.get("allow_shims", False)
    if type(allow_shims) is not bool:
        raise JarvisError("Set tools.mcp.allow_shims to true or false.")
    command = _validate_command(opts["command"], allow_shims=allow_shims, label="tools.mcp.command")
    env = _validate_env_allowlist(opts["env"], "tools.mcp.env") if "env" in opts else ()
    timeout = (
        _validate_positive_number(opts["timeout_seconds"], "tools.mcp.timeout_seconds", upper=MAX_SERVER_TIMEOUT)
        if "timeout_seconds" in opts
        else float(default_timeout)
    )
    text_limit = (
        _validate_int_bound(opts["max_bytes"], "tools.mcp.max_bytes", low=MIN_TEXT_BYTES, high=MAX_TEXT_BYTES_CAP)
        if "max_bytes" in opts
        else max_text_bytes
    )
    frame_limit = (
        _validate_int_bound(
            opts["max_frame_bytes"], "tools.mcp.max_frame_bytes", low=MIN_FRAME_BYTES, high=MAX_FRAME_BYTES_CAP
        )
        if "max_frame_bytes" in opts
        else max(max_frame_bytes, text_limit + 4096) if "max_bytes" in opts else max_frame_bytes
    )
    return McpServerConfig(
        name="_legacy",
        command=command,
        cwd=Path(cwd),
        timeout=timeout,
        idle_seconds=0.0,
        max_text_bytes=text_limit,
        max_frame_bytes=frame_limit,
        env=env,
        allow_shims=allow_shims,
        resources={alias: uri},
    )


def parse_server_config(
    name: str,
    opts: Any,
    cwd: Path,
    default_timeout: float,
    *,
    max_text_bytes: int = DEFAULT_MAX_TEXT_BYTES,
    max_frame_bytes: int = DEFAULT_MAX_FRAME_BYTES,
) -> McpServerConfig | None:
    server_name = _validate_alias(name, f"tools.mcp_servers.{name}")
    if not isinstance(opts, dict) or "command" not in opts or set(opts) - _SERVER_KEYS:
        raise JarvisError(f"Set valid options and command under [tools.mcp_servers.{server_name}].")
    enabled = opts.get("enabled", True)
    if type(enabled) is not bool:
        raise JarvisError(f"Set tools.mcp_servers.{server_name}.enabled to true or false.")
    allow_shims = opts.get("allow_shims", False)
    if type(allow_shims) is not bool:
        raise JarvisError(f"Set tools.mcp_servers.{server_name}.allow_shims to true or false.")
    command = _validate_command(
        opts["command"], allow_shims=allow_shims, label=f"tools.mcp_servers.{server_name}.command"
    )
    env = _validate_env_allowlist(opts["env"], f"tools.mcp_servers.{server_name}.env") if "env" in opts else ()
    timeout = (
        _validate_positive_number(
            opts["timeout_seconds"], f"tools.mcp_servers.{server_name}.timeout_seconds", upper=MAX_SERVER_TIMEOUT
        )
        if "timeout_seconds" in opts
        else float(default_timeout)
    )
    idle_seconds = (
        _validate_positive_number(
            opts["idle_seconds"],
            f"tools.mcp_servers.{server_name}.idle_seconds",
            upper=MAX_IDLE_SECONDS,
            allow_zero=True,
        )
        if "idle_seconds" in opts
        else DEFAULT_IDLE_SECONDS
    )
    text_limit = (
        _validate_int_bound(
            opts["max_bytes"],
            f"tools.mcp_servers.{server_name}.max_bytes",
            low=MIN_TEXT_BYTES,
            high=MAX_TEXT_BYTES_CAP,
        )
        if "max_bytes" in opts
        else max_text_bytes
    )
    frame_limit = (
        _validate_int_bound(
            opts["max_frame_bytes"],
            f"tools.mcp_servers.{server_name}.max_frame_bytes",
            low=MIN_FRAME_BYTES,
            high=MAX_FRAME_BYTES_CAP,
        )
        if "max_frame_bytes" in opts
        else max(max_frame_bytes, text_limit + 4096) if "max_bytes" in opts else max_frame_bytes
    )
    read_only = (
        _validate_tool_names(opts["read_only_tools"], f"tools.mcp_servers.{server_name}.read_only_tools")
        if "read_only_tools" in opts
        else frozenset()
    )
    tools = (
        _validate_tool_names(opts["tools"], f"tools.mcp_servers.{server_name}.tools")
        if "tools" in opts
        else frozenset()
    )
    # Deny-by-default: tools explicitly in read_only_tools are read-only; all other allowlisted tools are writes.
    write_tools = tools - read_only
    kind = opts.get("kind", "browser" if server_name == "browser" else "generic")
    if not isinstance(kind, str) or kind not in {"generic", "browser"}:
        raise JarvisError(f'Set tools.mcp_servers.{server_name}.kind to "generic" or "browser".')
    allowed_origins: tuple[AllowedOrigin, ...] = ()
    proxy = "auto"
    if kind == "browser":
        validate_browser_command(command, f"tools.mcp_servers.{server_name}.command")
        validate_browser_tools(read_only, write_tools, f"tools.mcp_servers.{server_name}")
        if "allowed_origins" in opts:
            allowed_origins = parse_allowed_origins(
                opts["allowed_origins"], f"tools.mcp_servers.{server_name}.allowed_origins"
            )
        proxy = opts.get("proxy", "auto")
        if not isinstance(proxy, str) or proxy not in {"auto", "on", "off"}:
            raise JarvisError(f'Set tools.mcp_servers.{server_name}.proxy to "auto", "on", or "off".')
    else:
        if "allowed_origins" in opts or "proxy" in opts:
            raise JarvisError(
                f"allowed_origins and proxy are only valid for browser MCP servers (set kind = \"browser\" under [tools.mcp_servers.{server_name}])."
            )
    resources: dict[str, str] = {}
    if "resources" in opts:
        raw_resources = opts["resources"]
        if not isinstance(raw_resources, dict) or len(raw_resources) > 128:
            raise JarvisError(f"Set tools.mcp_servers.{server_name}.resources to a table of alias = uri pairs.")
        for raw_alias, raw_uri in raw_resources.items():
            alias = _validate_alias(raw_alias, f"tools.mcp_servers.{server_name}.resources.{raw_alias}")
            uri = _validate_uri(raw_uri, f"tools.mcp_servers.{server_name}.resources.{alias}")
            resources[alias] = uri
    if not enabled:
        return None
    return McpServerConfig(
        name=server_name,
        command=command,
        cwd=Path(cwd),
        timeout=timeout,
        idle_seconds=idle_seconds,
        max_text_bytes=text_limit,
        max_frame_bytes=frame_limit,
        env=env,
        allow_shims=allow_shims,
        resources=resources,
        tools=write_tools,
        read_only_tools=read_only,
        kind=kind,
        allowed_origins=allowed_origins,
        proxy=proxy,
    )


def validate_mcp_config(tools: Any, cwd: Path, default_timeout: float = 2.0) -> None:
    """Validate [tools.mcp] and [tools.mcp_servers.*] tables at Config.load time."""
    if not isinstance(tools, dict):
        return
    seen_aliases: set[str] = set()
    if "mcp" in tools:
        legacy = parse_legacy_mcp(tools["mcp"], cwd, default_timeout)
        seen_aliases.update(legacy.resources)
    if "mcp_servers" in tools:
        servers = tools["mcp_servers"]
        if not isinstance(servers, dict):
            raise JarvisError("Set [tools.mcp_servers] to a TOML table of named servers.")
        for name, opts in servers.items():
            parsed = parse_server_config(name, opts, cwd, default_timeout)
            if parsed is None:
                continue
            overlap = seen_aliases.intersection(parsed.resources)
            if overlap:
                dup = sorted(overlap)[0]
                raise JarvisError(f"Duplicate MCP resource alias '{dup}' across configured servers.")
            seen_aliases.update(parsed.resources)


class McpSession:
    """One reusable stdio MCP server session with Job Object cleanup, idle shutdown, and crash restart."""

    def __init__(self, config: McpServerConfig) -> None:
        self.config = config
        self._op_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._stderr_lock = threading.Lock()
        self._process: subprocess.Popen | None = None
        self._job: KillOnCloseJob | None = None
        self._stdout_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._ids = itertools.count(1)
        self._pending: dict[int, queue.SimpleQueue] = {}
        self._stderr_buf = bytearray()
        self._last_stderr = ""
        self._protocol_error: ToolError | None = None
        self._dead = True
        self._protocol_version: str | None = None
        self._capabilities: dict[str, Any] = {}
        self._idle_timer: threading.Timer | None = None
        self._ephemeral_dir: Path | None = None
        self._proxy: BrowserProxy | None = None
        _LIVE_SESSIONS.add(self)

    @property
    def ephemeral_dir(self) -> Path | None:
        return self._ephemeral_dir

    @property
    def proxy_url(self) -> str | None:
        return self._proxy.url if self._proxy is not None else None

    @property
    def protocol_version(self) -> str | None:
        return self._protocol_version

    @property
    def last_stderr(self) -> str:
        with self._stderr_lock:
            if self._stderr_buf:
                return _sanitize_diagnostic(self._stderr_buf.decode("utf-8", "replace"))
            return self._last_stderr

    @property
    def pid(self) -> int | None:
        proc = self._process
        if proc is not None and not self._dead and proc.poll() is None:
            return proc.pid
        return None

    def _with_stderr(self, detail: str) -> str:
        tail = self.last_stderr
        if not tail:
            return detail
        return f"{detail} (stderr: {tail})"

    def _cancel_idle_timer(self) -> None:
        with self._state_lock:
            timer, self._idle_timer = self._idle_timer, None
        if timer is not None:
            timer.cancel()

    def _arm_idle_timer(self) -> None:
        if self.config.idle_seconds <= 0:
            self._close_process()
            return
        with self._state_lock:
            if self._dead or self._process is None:
                return
            if self._idle_timer is not None:
                self._idle_timer.cancel()
            timer = threading.Timer(self.config.idle_seconds, self._on_idle)
            timer.daemon = True
            self._idle_timer = timer
            timer.start()

    def _on_idle(self) -> None:
        if self._op_lock.acquire(blocking=False):
            try:
                self._close_process()
            finally:
                self._op_lock.release()

    def _is_alive(self) -> bool:
        proc = self._process
        return proc is not None and not self._dead and proc.poll() is None

    def _read_stderr(self, stream) -> None:
        try:
            while True:
                chunk = stream.read(512)
                if not chunk:
                    break
                with self._stderr_lock:
                    self._stderr_buf.extend(chunk)
                    if len(self._stderr_buf) > MAX_STDERR_BYTES:
                        del self._stderr_buf[:-MAX_STDERR_BYTES]
        except (OSError, ValueError):
            pass

    def _fail_stream(self, error: ToolError | None) -> None:
        with self._state_lock:
            if error is not None and self._protocol_error is None:
                self._protocol_error = error
            self._dead = True
            waiters = list(self._pending.values())
            self._pending.clear()
        for waiter in waiters:
            waiter.put(None)

    def _read_stdout(self, stream) -> None:
        max_frame = self.config.max_frame_bytes
        protocol_error: ToolError | None = None
        try:
            while True:
                line = stream.readline(max_frame + 1)
                if not line:
                    break
                if not line.endswith(b"\n") or len(line) > max_frame:
                    protocol_error = ToolError(
                        "mcp_protocol", "The MCP server returned an oversized or incomplete JSON-RPC frame."
                    )
                    break
                try:
                    frame = strict_json(line.decode("utf-8"), limit=max_frame)
                except (ToolError, UnicodeError):
                    protocol_error = ToolError(
                        "mcp_protocol", "The MCP server returned an invalid JSON-RPC frame."
                    )
                    break
                if not isinstance(frame, dict) or frame.get("jsonrpc") != "2.0":
                    protocol_error = ToolError(
                        "mcp_protocol", "The MCP server returned a non-JSON-RPC 2.0 frame."
                    )
                    break
                if "method" in frame:
                    method = frame["method"]
                    # Drain unlimited server notifications/* frames without failing.
                    if "id" not in frame and isinstance(method, str) and method.startswith("notifications/"):
                        continue
                    protocol_error = ToolError(
                        "mcp_protocol", "The MCP server sent an unsupported server-initiated request."
                    )
                    break
                frame_id = frame.get("id")
                if type(frame_id) is not int:
                    protocol_error = ToolError(
                        "mcp_protocol", "The MCP server returned an unexpected JSON-RPC response ID."
                    )
                    break
                with self._state_lock:
                    waiter = self._pending.pop(frame_id, None)
                if waiter is None:
                    protocol_error = ToolError(
                        "mcp_protocol", "The MCP server returned an unmatched JSON-RPC response."
                    )
                    break
                waiter.put(frame)
        except (OSError, ValueError):
            pass
        self._fail_stream(protocol_error)

    def _send_frame(self, method: str, params: dict[str, Any], request_id: int | None = None) -> None:
        proc = self._process
        if proc is None or proc.stdin is None or self._dead:
            raise ToolError("mcp_unavailable", self._with_stderr("The MCP server is not running."))
        message: dict[str, Any] = {"jsonrpc": "2.0", "method": method, "params": params}
        if request_id is not None:
            message["id"] = request_id
        payload = json.dumps(message, ensure_ascii=False).encode("utf-8") + b"\n"
        try:
            proc.stdin.write(payload)
            proc.stdin.flush()
        except (OSError, ValueError):
            self._dead = True
            raise ToolError("mcp_unavailable", self._with_stderr("The MCP server closed its input pipe.")) from None

    def _rpc(
        self,
        method: str,
        params: dict[str, Any],
        *,
        timeout: float,
        cancel=None,
        timeout_message: str,
    ) -> dict[str, Any]:
        request_id = next(self._ids)
        waiter: queue.SimpleQueue = queue.SimpleQueue()
        with self._state_lock:
            if self._dead:
                err = self._protocol_error
                if err is not None:
                    raise ToolError(err.code, self._with_stderr(str(err)))
                raise ToolError("mcp_unavailable", self._with_stderr("The MCP server stopped unexpectedly."))
            self._pending[request_id] = waiter
        try:
            self._send_frame(method, params, request_id)
            deadline = time.monotonic() + timeout
            frame = None
            while True:
                if cancel is not None and cancel.is_set():
                    raise ToolError("canceled", "MCP request canceled.")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise ToolError("timeout", self._with_stderr(timeout_message))
                poll = min(0.05 if cancel is not None else 0.25, remaining)
                try:
                    frame = waiter.get(timeout=poll)
                    break
                except queue.Empty:
                    if self._dead and waiter.empty():
                        frame = None
                        break
        finally:
            with self._state_lock:
                self._pending.pop(request_id, None)
        if frame is None:
            # Give stderr thread a brief moment to drain final lines from a crashed server.
            if self._stderr_thread is not None:
                self._stderr_thread.join(timeout=0.1)
            if self._protocol_error is not None:
                raise ToolError(self._protocol_error.code, self._with_stderr(str(self._protocol_error)))
            raise ToolError(
                "mcp_protocol",
                self._with_stderr("The MCP server returned an invalid or incomplete response."),
            )
        return frame

    def _start_process(self, *, cancel=None) -> None:
        self._close_process()
        launch_cmd = resolve_launch_command(self.config.command, allow_shims=self.config.allow_shims)
        child_env = build_child_env(self.config.env)
        with self._stderr_lock:
            self._stderr_buf.clear()
            self._last_stderr = ""
        self._protocol_error = None
        self._protocol_version = None
        self._capabilities = {}

        ephemeral_dir: Path | None = None
        proxy: BrowserProxy | None = None
        if self.config.is_browser:
            is_cmd_wrapped = len(launch_cmd) >= 3 and Path(launch_cmd[0]).name.lower() == "cmd.exe"
            use_proxy = self.config.proxy == "on" or (
                self.config.proxy == "auto" and is_playwright_mcp_command(self.config.command)
            )
            try:
                ephemeral_dir = create_ephemeral_profile_dir()
                child_env["JARVIS_BROWSER_PROFILE_DIR"] = str(ephemeral_dir)
                child_env["JARVIS_BROWSER_ISOLATED"] = "1"
                if use_proxy:
                    proxy = BrowserProxy(allowed_origins=self.config.allowed_origins)
                    child_env["JARVIS_BROWSER_PROXY_URL"] = proxy.url
                launch_cmd = augment_browser_launch(
                    launch_cmd,
                    is_cmd_wrapped=is_cmd_wrapped,
                    proxy_url=proxy.url if proxy is not None else None,
                )
            except BaseException:
                if proxy is not None:
                    proxy.close()
                remove_ephemeral_profile_dir(ephemeral_dir)
                raise

        job = KillOnCloseJob()
        try:
            process = subprocess.Popen(
                launch_cmd,
                cwd=self.config.cwd,
                env=child_env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError:
            job.close()
            if proxy is not None:
                proxy.close()
            remove_ephemeral_profile_dir(ephemeral_dir)
            raise ToolError("mcp_unavailable", "The configured MCP process could not be started.") from None
        job.assign(process)

        self._job = job
        self._process = process
        self._ephemeral_dir = ephemeral_dir
        self._proxy = proxy
        self._dead = False
        self._stderr_thread = threading.Thread(
            target=self._read_stderr,
            args=(process.stderr,),
            name=f"jarvis-mcp-stderr-{self.config.name}",
            daemon=True,
        )
        self._stdout_thread = threading.Thread(
            target=self._read_stdout,
            args=(process.stdout,),
            name=f"jarvis-mcp-stdout-{self.config.name}",
            daemon=True,
        )
        self._stderr_thread.start()
        self._stdout_thread.start()

        try:
            self._negotiate(cancel=cancel)
        except BaseException:
            self._close_process()
            raise

    def _negotiate(self, *, cancel=None) -> None:
        startup_timeout = max(self.config.timeout, STARTUP_SECONDS)
        deadline = time.monotonic() + startup_timeout
        for version in SUPPORTED_VERSIONS:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ToolError("timeout", self._with_stderr("The MCP server did not start before its deadline."))
            frame = self._rpc(
                "initialize",
                {
                    "protocolVersion": version,
                    "capabilities": {},
                    "clientInfo": {"name": "Jarvis", "version": "1.0"},
                },
                timeout=remaining,
                cancel=cancel,
                timeout_message="The MCP server did not start before its deadline.",
            )
            if "error" in frame:
                # Some legacy servers return an error for newer protocolVersion instead of downgrading in result.
                if self._is_alive():
                    continue
                raise ToolError("mcp_protocol", self._with_stderr("The MCP server rejected protocol initialization."))
            result = frame.get("result")
            if not isinstance(result, dict):
                raise ToolError("mcp_protocol", self._with_stderr("The MCP server returned an invalid initialize result."))
            negotiated = result.get("protocolVersion")
            capabilities = result.get("capabilities")
            if (
                not isinstance(negotiated, str)
                or negotiated not in SUPPORTED_VERSIONS
                or not isinstance(capabilities, dict)
            ):
                raise ToolError(
                    "mcp_protocol",
                    self._with_stderr("The MCP server must support a compatible MCP protocol version and capabilities."),
                )
            self._protocol_version = negotiated
            self._capabilities = capabilities
            self._send_frame("notifications/initialized", {})
            return
        raise ToolError("mcp_protocol", self._with_stderr("The MCP server rejected all supported protocol versions."))

    def _close_process(self) -> None:
        self._cancel_idle_timer()
        with self._state_lock:
            self._dead = True
            waiters = list(self._pending.values())
            self._pending.clear()
        for waiter in waiters:
            waiter.put(None)

        proc, self._process = self._process, None
        job, self._job = self._job, None
        ephemeral_dir, self._ephemeral_dir = self._ephemeral_dir, None
        proxy, self._proxy = self._proxy, None
        stdout_thread, self._stdout_thread = self._stdout_thread, None
        stderr_thread, self._stderr_thread = self._stderr_thread, None

        if proxy is not None:
            proxy.close()
        if proc is not None and proc.stdin is not None:
            try:
                proc.stdin.close()
            except OSError:
                pass
        if job is not None:
            job.close()
        if proc is not None:
            if proc.poll() is None:
                try:
                    proc.kill()
                except OSError:
                    pass
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                pass
            for pipe in (proc.stdout, proc.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except OSError:
                        pass
        remove_ephemeral_profile_dir(ephemeral_dir)
        if stderr_thread is not None and stderr_thread is not threading.current_thread():
            stderr_thread.join(timeout=0.25)
        if stdout_thread is not None and stdout_thread is not threading.current_thread():
            stdout_thread.join(timeout=0.25)
        with self._stderr_lock:
            if self._stderr_buf:
                self._last_stderr = _sanitize_diagnostic(self._stderr_buf.decode("utf-8", "replace"))
                self._stderr_buf.clear()

    def close(self) -> None:
        with self._op_lock:
            self._close_process()

    def _request(
        self,
        method: str,
        params: dict[str, Any],
        *,
        required_capability: str,
        error_code: str,
        error_message: str,
        timeout_message: str,
        cancel=None,
        retry_on_crash: bool = False,
    ) -> dict[str, Any]:
        with self._op_lock:
            self._cancel_idle_timer()
            attempts = 2 if retry_on_crash else 1
            for attempt_idx in range(attempts):
                reused = self._is_alive()
                if not reused:
                    self._start_process(cancel=cancel)
                if not isinstance(self._capabilities.get(required_capability), dict):
                    self._close_process()
                    raise ToolError(
                        "mcp_protocol",
                        self._with_stderr(f"The MCP server does not advertise the '{required_capability}' capability."),
                    )
                try:
                    frame = self._rpc(
                        method,
                        params,
                        timeout=self.config.timeout,
                        cancel=cancel,
                        timeout_message=timeout_message,
                    )
                except ToolError as exc:
                    self._close_process()
                    # If a previously idle/reused server crashed before responding on a read-only call, restart once.
                    if (
                        reused
                        and retry_on_crash
                        and attempt_idx == 0
                        and exc.code in {"mcp_unavailable", "mcp_protocol"}
                        and self._protocol_error is None
                    ):
                        continue
                    raise
                if "error" in frame:
                    self._arm_idle_timer()
                    raise ToolError(error_code, error_message)
                result = frame.get("result")
                if not isinstance(result, dict):
                    self._close_process()
                    raise ToolError(
                        "mcp_protocol",
                        self._with_stderr("The MCP server returned an unexpected JSON-RPC result."),
                    )
                self._arm_idle_timer()
                return result
            raise ToolError("mcp_unavailable", self._with_stderr("The MCP server stopped unexpectedly."))

    def read_resource(self, uri: str, *, cancel=None) -> str:
        result = self._request(
            "resources/read",
            {"uri": uri},
            required_capability="resources",
            error_code="mcp_read_failed",
            error_message="The MCP server rejected the configured resource request.",
            timeout_message="MCP resource read exceeded its deadline.",
            cancel=cancel,
            retry_on_crash=True,
        )
        contents = result.get("contents")
        if not isinstance(contents, list) or len(contents) != 1 or not isinstance(contents[0], dict):
            raise ToolError("mcp_protocol", "Expected one text response for the configured MCP resource.")
        content = contents[0]
        mime = content.get("mimeType", "text/plain")
        if (
            content.get("uri") != uri
            or not isinstance(content.get("text"), str)
            or "blob" in content
            or not _allowed_mime(mime)
        ):
            raise ToolError("mcp_scope", "MCP returned a different resource or a non-text result.")
        return _validate_text_payload(content["text"], self.config.max_text_bytes)

    def list_tools(self, *, cancel=None) -> list[dict[str, Any]]:
        if not self.config.allowed_tools:
            return []
        result = self._request(
            "tools/list",
            {},
            required_capability="tools",
            error_code="mcp_list_failed",
            error_message="The MCP server rejected the tools/list request.",
            timeout_message="MCP tools/list exceeded its deadline.",
            cancel=cancel,
            retry_on_crash=True,
        )
        raw_tools = result.get("tools")
        if not isinstance(raw_tools, list):
            raise ToolError("mcp_protocol", "The MCP server returned an invalid tools list.")
        allowed: list[dict[str, Any]] = []
        for item in raw_tools:
            if not isinstance(item, dict):
                continue
            name = item.get("name")
            if not isinstance(name, str) or name not in self.config.allowed_tools:
                continue
            description = item.get("description", "")
            if not isinstance(description, str):
                description = ""
            schema = item.get("inputSchema")
            if not isinstance(schema, dict):
                schema = {"type": "object"}
            allowed.append({
                "server": self.config.name,
                "name": name,
                "read_only": self.config.is_read_only_tool(name),
                "description": _sanitize_diagnostic(description, 500),
                "inputSchema": schema,
            })
        _validate_text_payload(json.dumps(allowed, ensure_ascii=False), self.config.max_text_bytes)
        return allowed

    def validate_call(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if not self.config.is_allowed_tool(tool_name):
            raise ToolError("permission_denied", f"MCP tool '{tool_name}' is not allowlisted on server '{self.config.name}'.")
        if self.config.is_browser:
            return validate_browser_call_arguments(
                tool_name,
                arguments,
                allowed_origins=self.config.allowed_origins,
            )
        return arguments

    def call_tool(self, tool_name: str, arguments: dict[str, Any], *, cancel=None) -> str:
        validated_arguments = self.validate_call(tool_name, arguments)
        read_only = self.config.is_read_only_tool(tool_name)
        result = self._request(
            "tools/call",
            {"name": tool_name, "arguments": validated_arguments},
            required_capability="tools",
            error_code="mcp_call_failed",
            error_message="The MCP server rejected the tool call.",
            timeout_message="MCP tool call exceeded its deadline.",
            cancel=cancel,
            retry_on_crash=read_only,
        )
        if result.get("isError") is True:
            raise ToolError("mcp_call_failed", "The MCP tool reported an error.")
        parts: list[str] = []
        content = result.get("content")
        structured = result.get("structuredContent")
        if content is not None:
            if not isinstance(content, list):
                raise ToolError("mcp_protocol", "The MCP tool returned a non-list content field.")
            for item in content:
                if not isinstance(item, dict):
                    raise ToolError("mcp_protocol", "The MCP tool returned a malformed content item.")
                kind = item.get("type")
                if kind == "text":
                    text = item.get("text")
                    mime = item.get("mimeType", "text/plain")
                    if not isinstance(text, str) or not _allowed_mime(mime):
                        raise ToolError("mcp_scope", "MCP tool returned a non-text payload.")
                    parts.append(text)
                elif kind == "resource":
                    resource = item.get("resource")
                    if not isinstance(resource, dict):
                        raise ToolError("mcp_scope", "MCP tool returned an invalid embedded resource.")
                    mime = resource.get("mimeType", "text/plain")
                    if not isinstance(resource.get("text"), str) or "blob" in resource or not _allowed_mime(mime):
                        raise ToolError("mcp_scope", "MCP tool returned a non-text embedded resource.")
                    parts.append(resource["text"])
                else:
                    raise ToolError("mcp_scope", "MCP tool returned an unsupported non-text content type.")
        if not parts and isinstance(structured, dict):
            parts.append(json.dumps(structured, ensure_ascii=False))
        elif content is None and structured is None:
            raise ToolError("mcp_protocol", "The MCP tool returned neither content nor structuredContent.")
        combined = "\n".join(parts)
        return _validate_text_payload(combined, self.config.max_text_bytes)


class McpManager:
    """Registry and session manager for legacy [tools.mcp] and multi-server [tools.mcp_servers.*]."""

    def __init__(
        self,
        sessions: dict[str, McpSession],
        *,
        legacy: McpSession | None = None,
    ) -> None:
        self._sessions = dict(sessions)
        self._legacy = legacy
        self._aliases: dict[str, tuple[McpSession, str]] = {}
        all_sessions: list[McpSession] = []
        if legacy is not None:
            all_sessions.append(legacy)
        all_sessions.extend(self._sessions.values())
        for session in all_sessions:
            for alias, uri in session.config.resources.items():
                if alias in self._aliases:
                    raise JarvisError(f"Duplicate MCP resource alias '{alias}' across configured servers.")
                self._aliases[alias] = (session, uri)
        self._finalizer = weakref.finalize(self, _close_sessions, list(all_sessions))

    @classmethod
    def from_tools(
        cls,
        tools_opts: dict[str, Any],
        cwd: Path,
        default_timeout: float,
        *,
        max_text_bytes: int = DEFAULT_MAX_TEXT_BYTES,
        max_frame_bytes: int = DEFAULT_MAX_FRAME_BYTES,
    ) -> McpManager | None:
        has_legacy = "mcp" in tools_opts
        has_multi = "mcp_servers" in tools_opts
        if not has_legacy and not has_multi:
            return None
        legacy_session: McpSession | None = None
        if has_legacy:
            legacy_cfg = parse_legacy_mcp(
                tools_opts["mcp"],
                cwd,
                default_timeout,
                max_text_bytes=max_text_bytes,
                max_frame_bytes=max_frame_bytes,
            )
            legacy_session = McpSession(legacy_cfg)
        sessions: dict[str, McpSession] = {}
        if has_multi:
            raw_servers = tools_opts["mcp_servers"]
            if not isinstance(raw_servers, dict):
                raise JarvisError("Set [tools.mcp_servers] to a TOML table of named servers.")
            for name, opts in raw_servers.items():
                cfg = parse_server_config(
                    name,
                    opts,
                    cwd,
                    default_timeout,
                    max_text_bytes=max_text_bytes,
                    max_frame_bytes=max_frame_bytes,
                )
                if cfg is not None:
                    sessions[cfg.name] = McpSession(cfg)
        if legacy_session is None and not sessions:
            return None
        return cls(sessions, legacy=legacy_session)

    @property
    def has_resources(self) -> bool:
        return bool(self._aliases)

    @property
    def has_servers(self) -> bool:
        return bool(self._sessions)

    def server_names(self) -> tuple[str, ...]:
        return tuple(sorted(self._sessions))

    def session(self, server: str) -> McpSession:
        session = self._sessions.get(server)
        if session is None:
            raise ToolError("permission_denied", f"MCP server '{server}' is not configured.")
        return session

    def read(self, alias: str) -> str:
        return self.read_from(alias)

    def read_from(self, alias: str, *, server: str | None = None, cancel=None) -> str:
        if server is not None:
            session = self.session(server)
            uri = session.config.resources.get(alias)
            if uri is None:
                raise ToolError("permission_denied", "That MCP source alias is outside the configured scope.")
            return session.read_resource(uri, cancel=cancel)
        entry = self._aliases.get(alias)
        if entry is None:
            raise ToolError("permission_denied", "That MCP source alias is outside the configured scope.")
        session, uri = entry
        return session.read_resource(uri, cancel=cancel)

    def is_allowed_tool(self, server: str, tool: str) -> bool:
        session = self._sessions.get(server)
        return session is not None and session.config.is_allowed_tool(tool)

    def is_read_only_tool(self, server: str, tool: str) -> bool:
        session = self._sessions.get(server)
        return session is not None and session.config.is_read_only_tool(tool)

    def is_browser_server(self, server: str | None) -> bool:
        if server is None:
            return False
        session = self._sessions.get(server)
        return session is not None and session.config.is_browser

    def taint_sources(self, server: str | None) -> tuple[str, ...]:
        return ("web", "mcp") if self.is_browser_server(server) else ("mcp",)

    def validate_call(self, server: str, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
        return self.session(server).validate_call(tool, arguments)

    def list_tools(self, server: str | None = None, *, cancel=None) -> list[dict[str, Any]]:
        if server is not None:
            return self.session(server).list_tools(cancel=cancel)
        found: list[dict[str, Any]] = []
        for name in sorted(self._sessions):
            found.extend(self._sessions[name].list_tools(cancel=cancel))
        return found

    def call_tool(self, server: str, tool: str, arguments: dict[str, Any], *, cancel=None) -> str:
        return self.session(server).call_tool(tool, arguments, cancel=cancel)

    def close(self) -> None:
        if self._legacy is not None:
            self._legacy.close()
        for session in self._sessions.values():
            session.close()


def _close_sessions(sessions: list[McpSession]) -> None:
    for session in sessions:
        try:
            session.close()
        except Exception:
            pass
