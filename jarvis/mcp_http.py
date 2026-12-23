"""Hardened Streamable HTTP MCP client session (JSON-RPC 2.0 over HTTP/HTTPS + SSE)."""

from __future__ import annotations

import http.client
import itertools
import json
import ssl
import threading
import time
from typing import Any
from urllib.parse import urlsplit

from .cancellation import check_turn
from .mcp_config import (
    McpServerConfig,
    SUPPORTED_VERSIONS,
    VERSION,
    _allowed_mime,
    _sanitize_diagnostic,
    _validate_text_payload,
)
from .public_http import resolve_public
from .tool_schema import ToolError, strict_json


_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


class HttpMcpSession:
    """One reusable Streamable HTTP MCP client session matching McpSession's interface."""

    def __init__(self, config: McpServerConfig) -> None:
        self.config = config
        self._op_lock = threading.Lock()
        self._ids = itertools.count(1)
        self._initialized = False
        self._protocol_version: str | None = None
        self._capabilities: dict[str, Any] = {}
        self._session_id: str | None = None
        self._last_error = ""

    @property
    def protocol_version(self) -> str | None:
        return self._protocol_version

    @property
    def last_stderr(self) -> str:
        return self._last_error

    @property
    def pid(self) -> int | None:
        return None

    def _connect(self, timeout: float) -> tuple[http.client.HTTPConnection, str, str]:
        parsed = urlsplit(self.config.url)
        scheme = parsed.scheme.lower()
        host = (parsed.hostname or "").strip().lower()
        port = parsed.port or (443 if scheme == "https" else 80)
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"

        is_loopback = host in _LOOPBACK_HOSTS
        if not is_loopback:
            if scheme != "https":
                raise ToolError("mcp_scope", "Remote HTTP MCP servers must use https://.")
            try:
                resolved_ips = resolve_public(host, port)
            except Exception as exc:
                raise ToolError("mcp_scope", f"Blocked non-public MCP host: {exc}") from None
            connect_host = resolved_ips[0] if resolved_ips else host
        else:
            connect_host = "127.0.0.1" if host == "localhost" else host

        host_header = f"{host}:{port}" if parsed.port is not None else host
        if scheme == "https":
            context = ssl.create_default_context()
            conn: http.client.HTTPConnection = http.client.HTTPSConnection(
                connect_host, port, timeout=timeout, context=context
            )
            # Ensure SNI & certificate hostname check use the original hostname when pinning resolved IP.
            if connect_host != host:
                conn._tunnel_host = None
                orig_connect = conn.connect

                def _sni_connect():
                    sock = http.client.socket.create_connection((connect_host, port), timeout)
                    conn.sock = context.wrap_socket(sock, server_hostname=host)

                conn.connect = _sni_connect  # type: ignore[method-assign]
        else:
            conn = http.client.HTTPConnection(connect_host, port, timeout=timeout)
        return conn, path, host_header

    def _headers(self, host_header: str) -> dict[str, str]:
        headers = {
            "Host": host_header,
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "MCP-Protocol-Version": self._protocol_version or VERSION,
        }
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id
        for key, value in self.config.headers:
            headers[key] = value
        return headers

    def _read_bounded(self, response: http.client.HTTPResponse, limit: int, cancel=None) -> bytes:
        chunks = bytearray()
        while True:
            check_turn(cancel)
            chunk = response.read(min(8192, limit + 1 - len(chunks)))
            if not chunk:
                break
            chunks.extend(chunk)
            if len(chunks) > limit:
                raise ToolError("mcp_protocol", "The HTTP MCP server returned an oversized response.")
        return bytes(chunks)

    def _parse_sse_response(self, raw: bytes, expected_id: int) -> dict[str, Any]:
        data_lines: list[str] = []
        matched: dict[str, Any] | None = None

        def flush_event() -> None:
            nonlocal matched
            if not data_lines:
                return
            payload = "\n".join(data_lines).strip()
            data_lines.clear()
            if not payload or payload == "[DONE]":
                return
            frame = strict_json(payload, limit=self.config.max_frame_bytes)
            if not isinstance(frame, dict) or frame.get("jsonrpc") != "2.0":
                raise ToolError("mcp_protocol", "The HTTP MCP server returned a non-JSON-RPC 2.0 SSE frame.")
            if "method" in frame and "id" not in frame:
                return  # Server notification.
            if frame.get("id") == expected_id:
                matched = frame

        for line_bytes in raw.splitlines():
            line = line_bytes.decode("utf-8", errors="strict").rstrip("\r")
            if line.startswith("data:"):
                data_lines.append(line[5:].lstrip(" "))
            elif line == "":
                flush_event()
                if matched is not None:
                    return matched
        flush_event()
        if matched is None:
            raise ToolError("mcp_protocol", "The HTTP MCP SSE stream ended without a matching JSON-RPC response.")
        return matched

    def _post_jsonrpc(
        self,
        payload: dict[str, Any],
        *,
        expect_response: bool = True,
        timeout: float | None = None,
        cancel=None,
    ) -> dict[str, Any] | None:
        check_turn(cancel)
        eff_timeout = float(timeout if timeout is not None else self.config.timeout)
        encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        if len(encoded) > self.config.max_frame_bytes:
            raise ToolError("size_limit", "The HTTP MCP request exceeds the frame size limit.")
        conn, path, host_header = self._connect(eff_timeout)
        started = time.monotonic()
        try:
            conn.request("POST", path, body=encoded, headers=self._headers(host_header))
            response = conn.getresponse()
            if response.status == 404 and self._session_id:
                # Session expired on server side.
                self._session_id = None
                self._initialized = False
                raise ToolError("mcp_unavailable", "The HTTP MCP session expired.")
            if not expect_response and response.status in {200, 202, 204}:
                response.read(1024)
                return None
            if response.status not in {200, 202}:
                detail = _sanitize_diagnostic(response.read(512).decode("utf-8", errors="replace"), 300)
                self._last_error = f"HTTP {response.status}: {detail}" if detail else f"HTTP {response.status}"
                raise ToolError("mcp_unavailable", f"The HTTP MCP server returned HTTP {response.status}.")
            session_header = response.getheader("Mcp-Session-Id")
            if session_header and len(session_header) <= 256 and "\r" not in session_header and "\n" not in session_header:
                self._session_id = session_header.strip()
            raw = self._read_bounded(response, self.config.max_frame_bytes, cancel=cancel)
            if not expect_response:
                return None
            ctype = (response.getheader("Content-Type") or "").split(";", 1)[0].strip().lower()
            expected_id = payload.get("id")
            if ctype == "text/event-stream":
                return self._parse_sse_response(raw, int(expected_id))
            frame = strict_json(raw.decode("utf-8"), limit=self.config.max_frame_bytes)
            if not isinstance(frame, dict) or frame.get("jsonrpc") != "2.0" or frame.get("id") != expected_id:
                raise ToolError("mcp_protocol", "The HTTP MCP server returned an invalid JSON-RPC 2.0 response.")
            return frame
        except ToolError:
            raise
        except TimeoutError:
            elapsed = time.monotonic() - started
            raise ToolError("timeout", f"HTTP MCP request exceeded its deadline ({elapsed:.1f}s).") from None
        except (OSError, http.client.HTTPException, ssl.SSLError, UnicodeError) as exc:
            self._last_error = _sanitize_diagnostic(str(exc), 300)
            raise ToolError("mcp_unavailable", f"HTTP MCP connection failed: {self._last_error or type(exc).__name__}") from None
        finally:
            try:
                conn.close()
            except Exception:
                pass

    def _ensure_initialized(self, *, cancel=None) -> None:
        if self._initialized:
            return
        init_id = next(self._ids)
        frame = self._post_jsonrpc(
            {
                "jsonrpc": "2.0",
                "id": init_id,
                "method": "initialize",
                "params": {
                    "protocolVersion": VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "jarvis", "version": "1.0"},
                },
            },
            expect_response=True,
            cancel=cancel,
        )
        if not frame or "error" in frame or not isinstance(frame.get("result"), dict):
            raise ToolError("mcp_protocol", "The HTTP MCP server rejected initialize.")
        result = frame["result"]
        negotiated = result.get("protocolVersion")
        if not isinstance(negotiated, str) or negotiated not in SUPPORTED_VERSIONS:
            raise ToolError("mcp_protocol", "The HTTP MCP server returned an unsupported protocol version.")
        self._protocol_version = negotiated
        self._capabilities = result.get("capabilities") if isinstance(result.get("capabilities"), dict) else {}
        self._post_jsonrpc(
            {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
            expect_response=False,
            cancel=cancel,
        )
        self._initialized = True

    def _request(
        self,
        method: str,
        params: dict[str, Any],
        *,
        required_capability: str,
        error_code: str,
        error_message: str,
        cancel=None,
        retry_on_reset: bool = False,
    ) -> dict[str, Any]:
        with self._op_lock:
            attempts = 2 if retry_on_reset else 1
            for attempt_idx in range(attempts):
                try:
                    self._ensure_initialized(cancel=cancel)
                    if not isinstance(self._capabilities.get(required_capability), dict):
                        raise ToolError(
                            "mcp_protocol",
                            f"The HTTP MCP server does not advertise the '{required_capability}' capability.",
                        )
                    req_id = next(self._ids)
                    frame = self._post_jsonrpc(
                        {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params},
                        expect_response=True,
                        cancel=cancel,
                    )
                except ToolError as exc:
                    if retry_on_reset and attempt_idx == 0 and exc.code == "mcp_unavailable":
                        self._initialized = False
                        self._session_id = None
                        continue
                    raise
                if not frame:
                    raise ToolError("mcp_protocol", "The HTTP MCP server returned an empty response.")
                if "error" in frame:
                    raise ToolError(error_code, error_message)
                result = frame.get("result")
                if not isinstance(result, dict):
                    raise ToolError("mcp_protocol", "The HTTP MCP server returned an unexpected JSON-RPC result.")
                return result
            raise ToolError("mcp_unavailable", "The HTTP MCP server failed to respond.")

    def read_resource(self, uri: str, *, cancel=None) -> str:
        result = self._request(
            "resources/read",
            {"uri": uri},
            required_capability="resources",
            error_code="mcp_read_failed",
            error_message="The HTTP MCP server rejected the configured resource request.",
            cancel=cancel,
            retry_on_reset=True,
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
            error_message="The HTTP MCP server rejected the tools/list request.",
            cancel=cancel,
            retry_on_reset=True,
        )
        raw_tools = result.get("tools")
        if not isinstance(raw_tools, list):
            raise ToolError("mcp_protocol", "The HTTP MCP server returned an invalid tools list.")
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
        return arguments

    def call_tool(self, tool_name: str, arguments: dict[str, Any], *, cancel=None) -> str:
        validated_arguments = self.validate_call(tool_name, arguments)
        read_only = self.config.is_read_only_tool(tool_name)
        result = self._request(
            "tools/call",
            {"name": tool_name, "arguments": validated_arguments},
            required_capability="tools",
            error_code="mcp_call_failed",
            error_message="The HTTP MCP server rejected the tool call.",
            cancel=cancel,
            retry_on_reset=read_only,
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

    def close(self) -> None:
        with self._op_lock:
            session_id = self._session_id
            self._session_id = None
            self._initialized = False
        if not session_id:
            return
        try:
            conn, path, host_header = self._connect(2.0)
            try:
                headers = self._headers(host_header)
                headers["Mcp-Session-Id"] = session_id
                conn.request("DELETE", path, headers=headers)
                conn.getresponse().read(256)
            finally:
                conn.close()
        except Exception:
            pass
