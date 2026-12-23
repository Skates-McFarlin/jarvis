"""Configuration schema, command validation, and TOML parsing for stdio MCP servers.

Strict import boundary: this module must never import PySide6 or any GUI toolkit.
"""

from __future__ import annotations

import math
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from pydantic import ValidationError

from .browser_mcp import (
    AllowedOrigin,
    is_playwright_mcp_command,
    parse_allowed_origins,
    validate_browser_command,
    validate_browser_tools,
)
from .config import JarvisError
from .tool_schema import McpRead, ToolError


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
    "command", "url", "transport", "headers", "tools", "read_only_tools", "resources", "env",
    "timeout_seconds", "idle_seconds", "allow_shims", "max_bytes", "max_frame_bytes", "enabled",
    "kind", "allowed_origins", "proxy",
})
HEADER_NAME_RE = re.compile(r"^[A-Za-z0-9-]{1,64}$")
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})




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


def _validate_http_url(value: Any, label: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or len(value) > 1024
        or any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in value)
    ):
        raise JarvisError(f"Set {label} to a valid http:// or https:// MCP endpoint URL.")
    parsed = urlsplit(value)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").strip().lower()
    if scheme not in {"http", "https"} or not host or parsed.username is not None or parsed.password is not None:
        raise JarvisError(f"Set {label} to a valid http:// or https:// URL without embedded credentials.")
    if scheme == "http" and host not in _LOOPBACK_HOSTS:
        raise JarvisError(f"{label} must use https:// for non-loopback MCP servers.")
    return value


def _validate_headers(value: Any, label: str) -> tuple[tuple[str, str], ...]:
    if not isinstance(value, dict) or len(value) > 16:
        raise JarvisError(f"Set {label} to a table of at most 16 HTTP headers.")
    pairs: list[tuple[str, str]] = []
    for key, raw_val in value.items():
        if not isinstance(key, str) or not HEADER_NAME_RE.fullmatch(key):
            raise JarvisError(f"Each header name in {label} must be a valid HTTP header token.")
        if not isinstance(raw_val, str) or len(raw_val) > 1024 or any(c in raw_val for c in "\r\n\0"):
            raise JarvisError(f"Each header value in {label} must be a single-line string.")
        pairs.append((key, raw_val))
    return tuple(pairs)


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
    transport: str = "stdio"
    url: str = ""
    headers: tuple[tuple[str, str], ...] = ()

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
    if not isinstance(opts, dict) or set(opts) - _SERVER_KEYS:
        raise JarvisError(f"Set valid options and command under [tools.mcp_servers.{server_name}].")
    raw_transport = opts.get("transport")
    if raw_transport is None:
        transport = "http" if ("url" in opts and "command" not in opts) else "stdio"
    elif isinstance(raw_transport, str) and raw_transport in {"stdio", "http"}:
        transport = raw_transport
    else:
        raise JarvisError(f'Set tools.mcp_servers.{server_name}.transport to "stdio" or "http".')
    enabled = opts.get("enabled", True)
    if type(enabled) is not bool:
        raise JarvisError(f"Set tools.mcp_servers.{server_name}.enabled to true or false.")
    allow_shims = opts.get("allow_shims", False)
    if type(allow_shims) is not bool:
        raise JarvisError(f"Set tools.mcp_servers.{server_name}.allow_shims to true or false.")
    command: tuple[str, ...] = ()
    url = ""
    headers: tuple[tuple[str, str], ...] = ()
    if transport == "http":
        if "url" not in opts or "command" in opts:
            raise JarvisError(f"Set url (and not command) for HTTP server [tools.mcp_servers.{server_name}].")
        url = _validate_http_url(opts["url"], f"tools.mcp_servers.{server_name}.url")
        if "headers" in opts:
            headers = _validate_headers(opts["headers"], f"tools.mcp_servers.{server_name}.headers")
        env: tuple[str, ...] = ()
    else:
        if "command" not in opts or "url" in opts or "headers" in opts:
            raise JarvisError(f"Set valid options and command under [tools.mcp_servers.{server_name}].")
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
        if transport != "stdio":
            raise JarvisError(f"Browser MCP server [tools.mcp_servers.{server_name}] must use stdio transport.")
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
        transport=transport,
        url=url,
        headers=headers,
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


