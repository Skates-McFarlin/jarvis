"""Scoped Streamable HTTP MCP client for saving email drafts to Fastmail."""

from __future__ import annotations

import http.client
import json
import os
import re
import socket
import ssl
from urllib.parse import urlsplit

from .config import JarvisError
from .tool_schema import ToolError, strict_json


DEFAULT_URL = "https://api.fastmail.com/mcp"
DEFAULT_TOKEN_ENV = "FASTMAIL_MCP_TOKEN"
DEFAULT_TIMEOUT = 15.0
PROTOCOL_VERSION = "2025-11-25"
MAX_RESPONSE_BYTES = 262144
TLS_CONTEXT = ssl.create_default_context()
ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,127}$")
EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
DRAFT_ID_PATTERN = re.compile(r"\b(?:draft[_\s-]*id|email[_\s-]*id|id)\s*[:=#]\s*([A-Za-z0-9_.:-]{2,128})", re.I)


def _valid_url(url: str) -> tuple[str, str, int, str]:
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


def _extract_draft_id(result: dict) -> str | None:
    structured = result.get("structuredContent")
    if isinstance(structured, dict):
        for key in ("emailId", "draftId", "id"):
            val = structured.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    content = result.get("content")
    if isinstance(content, list):
        for item in content:
            if not isinstance(item, dict):
                continue
            text = item.get("text")
            if not isinstance(text, str) or not text.strip():
                continue
            stripped = text.strip()
            if stripped.startswith("{") and stripped.endswith("}"):
                try:
                    parsed = json.loads(stripped)
                except ValueError:
                    parsed = None
                if isinstance(parsed, dict):
                    for key in ("emailId", "draftId", "id"):
                        val = parsed.get(key)
                        if isinstance(val, str) and val.strip():
                            return val.strip()
            match = DRAFT_ID_PATTERN.search(stripped)
            if match:
                return match.group(1)
    return None


def _extract_error_text(result: dict) -> str:
    content = result.get("content")
    if isinstance(content, list):
        parts = [
            item.get("text", "").strip()
            for item in content
            if isinstance(item, dict) and isinstance(item.get("text"), str) and item.get("text", "").strip()
        ]
        if parts:
            return " ".join(parts)[:300]
    return "Fastmail MCP rejected the draft_email request."


class FastmailMcpClient:
    """Draft-only MCP client for Fastmail's Streamable HTTP endpoint."""

    ALLOWED_KEYS = {"enabled", "url", "token_env", "token", "from_address", "timeout_seconds"}

    def __init__(self, opts: dict | None = None):
        opts = opts or {}
        if not isinstance(opts, dict) or set(opts) - self.ALLOWED_KEYS:
            raise JarvisError(
                "tools.fastmail supports only enabled, url, token_env, token, from_address, and timeout_seconds."
            )
        enabled = opts.get("enabled", True)
        if type(enabled) is not bool:
            raise JarvisError("Set tools.fastmail.enabled to a TOML boolean.")
        self.enabled = enabled

        self.url = opts.get("url", DEFAULT_URL)
        self._scheme, self._host, self._port, self._path = _valid_url(self.url)

        token_env = opts.get("token_env", DEFAULT_TOKEN_ENV)
        if not isinstance(token_env, str) or not ENV_NAME.fullmatch(token_env):
            raise JarvisError("Set tools.fastmail.token_env to a valid environment variable name.")
        self.token_env = token_env

        token = opts.get("token")
        if token is not None and (not isinstance(token, str) or not token.strip()):
            raise JarvisError("Set tools.fastmail.token to a nonempty string or omit it to use token_env.")
        self._inline_token = token.strip() if token else None

        from_address = opts.get("from_address")
        if from_address is not None:
            if not isinstance(from_address, str) or not EMAIL_PATTERN.fullmatch(from_address.strip()):
                raise JarvisError("Set tools.fastmail.from_address to a valid email address.")
            self.from_address: str | None = from_address.strip()
        else:
            self.from_address = None

        timeout = opts.get("timeout_seconds", DEFAULT_TIMEOUT)
        if type(timeout) not in {int, float} or not 0 < timeout <= 60:
            raise JarvisError("Set tools.fastmail.timeout_seconds between 0 and 60.")
        self.timeout = float(timeout)

    @classmethod
    def from_tools_config(cls, tools_opts: dict) -> FastmailMcpClient | None:
        if "fastmail" in tools_opts:
            client = cls(tools_opts["fastmail"])
            return client if client.enabled else None
        if os.environ.get(DEFAULT_TOKEN_ENV, "").strip():
            return cls()
        return None

    def _resolve_token(self) -> str:
        token = self._inline_token or os.environ.get(self.token_env, "").strip()
        if not token:
            raise ToolError(
                "missing_credentials",
                f"Set {self.token_env} (or tools.fastmail.token in jarvis.local.toml) to save Fastmail drafts.",
            )
        return token

    def _post(self, payload: dict, token: str, session_id: str | None = None, *, expect_result: bool = True):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "User-Agent": "Jarvis-MCP/1.0",
        }
        if session_id:
            headers["Mcp-Session-Id"] = session_id

        conn = (
            http.client.HTTPSConnection(self._host, self._port, timeout=self.timeout, context=TLS_CONTEXT)
            if self._scheme == "https"
            else http.client.HTTPConnection(self._host, self._port, timeout=self.timeout)
        )
        try:
            conn.request("POST", self._path, body=body, headers=headers)
            resp = conn.getresponse()
            raw = resp.read(MAX_RESPONSE_BYTES + 1)
            status = resp.status
            content_type = (resp.getheader("Content-Type") or "").lower()
            next_session = resp.getheader("Mcp-Session-Id") or session_id
        except (TimeoutError, socket.timeout):
            raise ToolError("timeout", "Fastmail MCP request exceeded its deadline.") from None
        except OSError:
            raise ToolError("mcp_unavailable", "Could not connect to the Fastmail MCP server.") from None
        finally:
            conn.close()

        if status in {401, 403}:
            raise ToolError("fastmail_auth", "Fastmail rejected the MCP API token or its scopes.")
        if not 200 <= status < 300:
            raise ToolError("mcp_unavailable", f"Fastmail MCP returned HTTP {status}.")
        if len(raw) > MAX_RESPONSE_BYTES:
            raise ToolError("mcp_protocol", "Fastmail MCP returned an oversized response.")
        if not expect_result:
            return None, next_session

        request_id = payload.get("id")
        frame = self._parse_frame(raw, content_type, request_id)
        if "error" in frame:
            err = frame["error"]
            detail = err.get("message") if isinstance(err, dict) and isinstance(err.get("message"), str) else None
            raise ToolError("fastmail_draft_failed", detail or "Fastmail MCP rejected the request.")
        if not isinstance(frame.get("result"), dict):
            raise ToolError("mcp_protocol", "Fastmail MCP returned an unexpected JSON-RPC response.")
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
                    frame = strict_json(chunk)
                except ToolError:
                    continue
                if isinstance(frame, dict) and frame.get("jsonrpc") == "2.0" and frame.get("id") == request_id:
                    return frame
            raise ToolError("mcp_protocol", "Fastmail MCP SSE stream did not contain a matching response.")

        try:
            frame = strict_json(text)
        except ToolError:
            raise ToolError("mcp_protocol", "Fastmail MCP returned invalid JSON.") from None
        if not isinstance(frame, dict) or frame.get("jsonrpc") != "2.0" or frame.get("id") != request_id:
            raise ToolError("mcp_protocol", "Fastmail MCP returned an unexpected JSON-RPC frame.")
        return frame

    def create_draft(
        self,
        *,
        subject: str,
        body: str,
        to: list[str] | tuple[str, ...] = (),
        cc: list[str] | tuple[str, ...] = (),
        bcc: list[str] | tuple[str, ...] = (),
        fmt: str = "markdown",
    ) -> dict:
        """Create a draft email in Fastmail's Drafts folder (never sends)."""
        token = self._resolve_token()
        init_result, session_id = self._post(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "Jarvis", "version": "1.0"},
                },
            },
            token,
        )
        if not isinstance(init_result.get("protocolVersion"), str) or not init_result["protocolVersion"]:
            raise ToolError("mcp_protocol", "Fastmail MCP initialize response is missing protocolVersion.")

        self._post(
            {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
            token,
            session_id,
            expect_result=False,
        )

        arguments: dict = {
            "mode": "new",
            "subject": subject,
            "body": body,
            "format": fmt,
        }
        if to:
            arguments["to"] = [{"email": addr} for addr in to]
        if cc:
            arguments["cc"] = [{"email": addr} for addr in cc]
        if bcc:
            arguments["bcc"] = [{"email": addr} for addr in bcc]
        if self.from_address:
            arguments["from"] = self.from_address

        call_result, _ = self._post(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "draft_email", "arguments": arguments},
            },
            token,
            session_id,
        )
        if call_result.get("isError"):
            raise ToolError("fastmail_draft_failed", _extract_error_text(call_result))
        draft_id = _extract_draft_id(call_result)
        return {"draft_id": draft_id, "subject": subject, "to": list(to)}
