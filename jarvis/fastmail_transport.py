"""Authenticated Streamable HTTP MCP requests to Fastmail. Only the credential process uses this module."""

from __future__ import annotations

import http.client
import itertools
import json
import math
import socket
import ssl
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import urlsplit

from .config import JarvisError
from .credentials import DRAFT_UNKNOWN
from .tool_schema import ToolError, strict_json


DEFAULT_URL = "https://api.fastmail.com/mcp"
DEFAULT_TIMEOUT = 15.0
PROTOCOL_VERSION = "2025-11-25"
MAX_RESPONSE_BYTES = 262144
MAX_RETRY_AFTER = 10.0
MIN_RETRY_BUDGET = 0.25
TLS_CONTEXT = ssl.create_default_context()


@dataclass(frozen=True)
class McpSession:
    session_id: str | None
    protocol_version: str = PROTOCOL_VERSION


def _retry_after_seconds(value: str | None) -> float | None:
    if not value or not isinstance(value, str):
        return None
    stripped = value.strip()
    if not stripped:
        return None
    try:
        seconds = float(stripped)
    except ValueError:
        pass
    else:
        return seconds if math.isfinite(seconds) and seconds >= 0 else None
    try:
        when = parsedate_to_datetime(stripped)
    except (TypeError, ValueError, IndexError, OverflowError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return max(0.0, (when - datetime.now(timezone.utc)).total_seconds())


def valid_url(url: str) -> tuple[str, str, int, str]:
    if not isinstance(url, str) or not url or len(url) > 1024 or any(c.isspace() or ord(c) < 32 for c in url):
        raise JarvisError("Set tools.fastmail.url to a valid https:// (or localhost http://) MCP URL.")
    parsed = urlsplit(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme == "https" and host:
        port = parsed.port or 443
    elif parsed.scheme == "http" and host in {"127.0.0.1", "localhost", "::1"}:
        port = parsed.port or 80
    else:
        raise JarvisError("Set tools.fastmail.url to an https:// URL (or http://localhost for local testing).")
    path = parsed.path or "/"
    if parsed.query:
        path = f"{path}?{parsed.query}"
    return parsed.scheme, host, port, path


def _extract_error_text(result: dict, tool: str) -> str:
    content = result.get("content")
    if isinstance(content, list):
        parts = [
            item.get("text", "").strip()
            for item in content
            if isinstance(item, dict) and isinstance(item.get("text"), str) and item.get("text", "").strip()
        ]
        if parts:
            return " ".join(parts)[:300]
    return f"Fastmail MCP rejected the {tool} request."


class FastmailTransport:
    def __init__(self, url: str = DEFAULT_URL, timeout_seconds: float = DEFAULT_TIMEOUT):
        self._scheme, self._host, self._port, self._path = valid_url(url)
        self.timeout = float(timeout_seconds)
        self._id_lock = threading.Lock()
        self._next_id = itertools.count(1)

    def _allocate_id(self) -> int:
        with self._id_lock:
            return next(self._next_id)

    def _post(self, payload: dict, token: str, session_id: str | None = None, *,
              protocol_version: str | None = None, expect_result: bool = True,
              unknown: tuple[str, str] | None = None):
        """Send one request. unknown is the error to raise when the server may have acted but its answer was lost."""
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "User-Agent": "Jarvis-MCP/1.0",
        }
        if session_id:
            headers["Mcp-Session-Id"] = session_id
        if protocol_version:
            headers["MCP-Protocol-Version"] = protocol_version

        deadline = time.monotonic() + self.timeout
        for attempt in range(2):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ToolError("timeout", "Fastmail MCP request exceeded its deadline.")
            conn = (
                http.client.HTTPSConnection(self._host, self._port, timeout=remaining, context=TLS_CONTEXT)
                if self._scheme == "https"
                else http.client.HTTPConnection(self._host, self._port, timeout=remaining)
            )
            sent = False
            try:
                conn.connect()
                sent = True
                conn.request("POST", self._path, body=body, headers=headers)
                resp = conn.getresponse()
                raw = resp.read(MAX_RESPONSE_BYTES + 1)
                status = resp.status
                content_type = (resp.getheader("Content-Type") or "").lower()
                retry_after = resp.getheader("Retry-After")
                next_session = resp.getheader("Mcp-Session-Id") or session_id
            except (TimeoutError, socket.timeout):
                raise ToolError(*sent and unknown or (
                    "timeout", "Fastmail MCP request exceeded its deadline.")) from None
            except (OSError, http.client.HTTPException):
                raise ToolError(*sent and unknown or (
                    "mcp_unavailable", "Could not connect to the Fastmail MCP server.")) from None
            finally:
                conn.close()

            if status == 429:
                delay = _retry_after_seconds(retry_after)
                remaining = deadline - time.monotonic()
                min_budget = min(MIN_RETRY_BUDGET, self.timeout * 0.25)
                if attempt == 0 and delay is not None and delay <= MAX_RETRY_AFTER and delay <= remaining - min_budget:
                    if delay > 0:
                        time.sleep(delay)
                    continue
                detail = (
                    f"Fastmail MCP rate limit exceeded. Retry after {math.ceil(delay)} seconds."
                    if delay is not None and delay > 0
                    else "Fastmail MCP rate limit exceeded. Try again shortly."
                )
                raise ToolError("fastmail_rate_limit", detail)
            break

        if status in {401, 403}:
            raise ToolError("fastmail_auth", "Fastmail rejected the MCP API token or its scopes.")
        if status == 404 and session_id:
            raise ToolError("mcp_session_expired", "Fastmail MCP session expired.")
        if not 200 <= status < 300:
            # A gateway can report an error for a request that Fastmail completed.
            raise ToolError(*status >= 500 and unknown or (
                "mcp_unavailable", f"Fastmail MCP returned HTTP {status}."))
        if len(raw) > MAX_RESPONSE_BYTES:
            raise ToolError(*unknown or ("mcp_protocol", "Fastmail MCP returned an oversized response."))
        if not expect_result:
            return None, next_session

        request_id = payload.get("id")
        try:
            frame = self._parse_frame(raw, content_type, request_id)
        except ToolError as exc:
            raise ToolError(*unknown or (exc.code, str(exc))) from None
        if "error" in frame:
            err = frame["error"]
            detail = err.get("message") if isinstance(err, dict) and isinstance(err.get("message"), str) else None
            raise ToolError("fastmail_failed", detail or "Fastmail MCP rejected the request.")
        if not isinstance(frame.get("result"), dict):
            raise ToolError(*unknown or ("mcp_protocol", "Fastmail MCP returned an unexpected JSON-RPC response."))
        return frame["result"], next_session

    def _parse_frame(self, raw: bytes, content_type: str, request_id) -> dict:
        try:
            text = raw.decode("utf-8")
        except UnicodeError:
            raise ToolError("mcp_protocol", "Fastmail MCP returned invalid UTF-8.") from None

        if "text/event-stream" in content_type:
            candidates = []
            data_lines: list[str] = []
            for line in text.splitlines() + [""]:
                if line.startswith("data:"):
                    data_lines.append(line[5:].lstrip())
                elif not line.strip() and data_lines:
                    chunk = "\n".join(data_lines).strip()
                    data_lines = []
                    if chunk:
                        candidates.append(chunk)
            for chunk in candidates:
                try:
                    frame = strict_json(chunk, MAX_RESPONSE_BYTES)
                except ToolError:
                    continue
                if isinstance(frame, dict) and frame.get("jsonrpc") == "2.0" and frame.get("id") == request_id:
                    return frame
            raise ToolError("mcp_protocol", "Fastmail MCP SSE stream did not contain a matching response.")

        try:
            frame = strict_json(text, MAX_RESPONSE_BYTES)
        except ToolError:
            raise ToolError("mcp_protocol", "Fastmail MCP returned invalid JSON.") from None
        if not isinstance(frame, dict) or frame.get("jsonrpc") != "2.0" or frame.get("id") != request_id:
            raise ToolError("mcp_protocol", "Fastmail MCP returned an unexpected JSON-RPC frame.")
        return frame

    def open_session(self, token: str) -> McpSession:
        """Open an MCP session and return its ID and negotiated protocol version."""
        init_result, session_id = self._post(
            {
                "jsonrpc": "2.0",
                "id": self._allocate_id(),
                "method": "initialize",
                "params": {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "Jarvis", "version": "1.0"},
                },
            },
            token,
        )
        protocol_version = init_result.get("protocolVersion")
        if not isinstance(protocol_version, str) or not protocol_version.strip():
            raise ToolError("mcp_protocol", "Fastmail MCP initialize response is missing protocolVersion.")
        protocol_version = protocol_version.strip()

        _, next_session = self._post(
            {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
            token,
            session_id,
            protocol_version=protocol_version,
            expect_result=False,
        )
        return McpSession(session_id=next_session, protocol_version=protocol_version)

    def open(self, token: str) -> str | None:
        """Open an MCP session and return its ID."""
        return self.open_session(token).session_id

    def call(
        self,
        token: str,
        session: McpSession | str | None,
        tool: str,
        arguments: dict,
        *,
        error="fastmail_failed",
        protocol_version: str | None = None,
    ) -> dict:
        if isinstance(session, McpSession):
            session_id = session.session_id
            version = protocol_version or session.protocol_version or PROTOCOL_VERSION
        else:
            session_id = session
            version = protocol_version or PROTOCOL_VERSION
        try:
            result, _ = self._post(
                {
                    "jsonrpc": "2.0",
                    "id": self._allocate_id(),
                    "method": "tools/call",
                    "params": {"name": tool, "arguments": arguments},
                },
                token,
                session_id,
                protocol_version=version,
                unknown=DRAFT_UNKNOWN if tool == "draft_email" else None,
            )
        except ToolError as exc:
            if exc.code == "fastmail_failed" and error != exc.code:
                raise ToolError(error, str(exc)) from None
            raise
        if result.get("isError"):
            raise ToolError(error, _extract_error_text(result, tool))
        return result
