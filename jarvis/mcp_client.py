"""Hardened stdio MCP client supporting multiple operator-configured servers, resources, and tools."""

from __future__ import annotations

import atexit
import hashlib
import itertools
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
import weakref
from pathlib import Path
from typing import Any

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
from .mcp_http import HttpMcpSession
from .mcp_config import (
    CMD_METACHARS_RE,
    CONTROL_CHARS_RE,
    DEFAULT_IDLE_SECONDS,
    DEFAULT_MAX_FRAME_BYTES,
    DEFAULT_MAX_TEXT_BYTES,
    ENV_NAME_RE,
    MAX_FRAME_BYTES_CAP,
    MAX_IDLE_SECONDS,
    MAX_SERVER_TIMEOUT,
    MAX_STDERR_BYTES,
    MAX_TEXT_BYTES_CAP,
    MIN_FRAME_BYTES,
    MIN_TEXT_BYTES,
    McpServerConfig,
    SHIM_NAME_RE,
    STARTUP_SECONDS,
    SUPPORTED_VERSIONS,
    TOOL_NAME_RE,
    VERSION,
    _LEGACY_KEYS,
    _SAFE_BASE_ENV,
    _SERVER_KEYS,
    _allowed_mime,
    _cmd_exe_path,
    _sanitize_diagnostic,
    _validate_alias,
    _validate_command,
    _validate_env_allowlist,
    _validate_int_bound,
    _validate_positive_number,
    _validate_text_payload,
    _validate_tool_names,
    _validate_uri,
    _wrap_cmd_shim,
    build_child_env,
    mcp_limits,
    parse_legacy_mcp,
    parse_server_config,
    resolve_launch_command,
    validate_mcp_config,
)
from .tool_schema import McpRead, ToolError, strict_json
from .win32_system import subprocess_no_window_flags
from .win_job import KillOnCloseJob


_LIVE_SESSIONS: weakref.WeakSet[McpSession] = weakref.WeakSet()


def _shutdown_all_sessions() -> None:
    for session in list(_LIVE_SESSIONS):
        try:
            session.close()
        except Exception:
            pass


atexit.register(_shutdown_all_sessions)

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
                creationflags=subprocess_no_window_flags(),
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


def projected_mcp_tool_name(server: str, tool: str) -> str:
    """Map an MCP (server, tool) pair to a valid OpenAI/llama.cpp function name (<= 64 chars)."""
    safe_tool = re.sub(r"[^A-Za-z0-9_-]", "_", tool)
    base = f"mcp__{server}__{safe_tool}"
    if len(base) <= 64 and safe_tool == tool:
        return base
    digest = hashlib.sha256(f"{server}\0{tool}".encode("utf-8")).hexdigest()[:8]
    prefix = base[: 64 - 9].rstrip("_")
    return f"{prefix}_{digest}"


def _sanitize_projected_schema(schema: Any) -> dict[str, Any]:
    if not isinstance(schema, dict) or schema.get("type") != "object":
        return {"type": "object", "properties": {}}
    clean = dict(schema)
    if not isinstance(clean.get("properties"), dict):
        clean["properties"] = {}
    return clean


class McpManager:
    """Registry and session manager for legacy [tools.mcp] and multi-server [tools.mcp_servers.*]."""

    def __init__(
        self,
        sessions: dict[str, McpSession | HttpMcpSession],
        *,
        legacy: McpSession | None = None,
    ) -> None:
        self._sessions = dict(sessions)
        self._legacy = legacy
        self._aliases: dict[str, tuple[McpSession | HttpMcpSession, str]] = {}
        self._tool_cache: dict[str, list[dict[str, Any]]] = {}
        self._cache_lock = threading.Lock()
        all_sessions: list[McpSession | HttpMcpSession] = []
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
        sessions: dict[str, McpSession | HttpMcpSession] = {}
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
                    sessions[cfg.name] = HttpMcpSession(cfg) if cfg.transport == "http" else McpSession(cfg)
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

    def overview(self) -> list[dict[str, Any]]:
        """Each configured server with what it may offer, and its tools once they were listed. Starts nothing."""
        rows = []
        legacy = [("mcp", self._legacy)] if self._legacy is not None else []
        with self._cache_lock:
            cache = {name: list(tools) for name, tools in self._tool_cache.items()}
        for name, session in [*legacy, *sorted(self._sessions.items())]:
            config = session.config
            rows.append({"name": name, "transport": config.transport, "allowed": len(config.allowed_tools),
                         "resources": len(config.resources), "tools": cache.get(name)})
        return rows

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
            tools = self.session(server).list_tools(cancel=cancel)
            with self._cache_lock:
                self._tool_cache[server] = list(tools)
            return tools
        found: list[dict[str, Any]] = []
        for name in sorted(self._sessions):
            tools = self._sessions[name].list_tools(cancel=cancel)
            with self._cache_lock:
                self._tool_cache[name] = list(tools)
            found.extend(tools)
        return found

    def projected_tools(
        self,
        *,
        read_only_only: bool = False,
        cancel=None,
        refresh: bool = False,
    ) -> tuple[list[dict[str, Any]], dict[str, tuple[str, str]]]:
        """Project allowlisted MCP server tools directly into native OpenAI/llama.cpp function definitions.

        Returns (definitions, dispatch_map) where dispatch_map[projected_name] = (server, real_tool_name).
        Servers that are temporarily unreachable are skipped gracefully so the rest of the turn succeeds.
        """
        definitions: list[dict[str, Any]] = []
        dispatch: dict[str, tuple[str, str]] = {}
        for server_name in sorted(self._sessions):
            session = self._sessions[server_name]
            if not session.config.allowed_tools:
                continue
            with self._cache_lock:
                cached = None if refresh else self._tool_cache.get(server_name)
            if cached is None:
                try:
                    cached = session.list_tools(cancel=cancel)
                except (ToolError, OSError):
                    continue
                with self._cache_lock:
                    self._tool_cache[server_name] = list(cached)
            for item in cached:
                real_name = str(item.get("name") or "")
                if not real_name or not session.config.is_allowed_tool(real_name):
                    continue
                is_ro = bool(session.config.is_read_only_tool(real_name))
                if read_only_only and not is_ro:
                    continue
                fn_name = projected_mcp_tool_name(server_name, real_name)
                if fn_name in dispatch:
                    continue
                mode_tag = "read-only" if is_ro else "requires approval"
                desc = str(item.get("description") or "").strip()
                full_desc = f"[MCP {server_name}, {mode_tag}] {desc}" if desc else f"[MCP {server_name}, {mode_tag}] {real_name}"
                definitions.append({
                    "type": "function",
                    "function": {
                        "name": fn_name,
                        "description": full_desc[:512],
                        "parameters": _sanitize_projected_schema(item.get("inputSchema")),
                    },
                })
                dispatch[fn_name] = (server_name, real_name)
        return definitions, dispatch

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
