"""Scoped Streamable HTTP MCP client for searching and reading Fastmail, and saving drafts."""

from __future__ import annotations

import csv
import http.client
import io
import json
import os
import re
import socket
import ssl
import tempfile
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit

from .config import JarvisError
from .lists import cell as _cell
from .tool_schema import ToolError, strict_json


DEFAULT_URL = "https://api.fastmail.com/mcp"
DEFAULT_TOKEN_ENV = "FASTMAIL_MCP_TOKEN"
DEFAULT_TIMEOUT = 15.0
PROTOCOL_VERSION = "2025-11-25"
MAX_RESPONSE_BYTES = 262144
INBOX_QUERY = "in:inbox"
PREVIEW_CHARS = 200
SENT_QUERY = "in:sent"
SENT_PAGE = 50  # Fastmail search_email page maximum
EXCLUSION_FIELDS = ("email", "name", "times_emailed", "last_emailed")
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


def _result_object(result: dict) -> dict:
    """Return the JSON object a read tool sends as structured content or as one text item."""
    structured = result.get("structuredContent")
    if isinstance(structured, dict):
        return structured
    content = result.get("content")
    for item in content if isinstance(content, list) else ():
        if isinstance(item, dict) and isinstance(item.get("text"), str):
            try:
                parsed = strict_json(item["text"], MAX_RESPONSE_BYTES)
            except ToolError:
                continue
            if isinstance(parsed, dict):
                return parsed
    raise ToolError("mcp_protocol", "Fastmail MCP returned an unexpected mail result.")


def _line(value) -> str:
    return " ".join(value.split()) if isinstance(value, str) else ""


def _people(value) -> str:
    people = []
    for person in value if isinstance(value, list) else [value]:
        if isinstance(person, dict):
            name, address = _line(person.get("name")), _line(person.get("email"))
            people.append(f"{name} <{address}>" if name and address else name or address)
        else:
            people.append(_line(person))
    return ", ".join(person for person in people if person)


def _local_time(value) -> str:
    try:
        return datetime.fromisoformat(value).astimezone().strftime("%Y-%m-%d %H:%M")
    except (TypeError, ValueError, OSError, OverflowError):
        return _line(value)


def _headers(email: dict) -> list[str]:
    rows = [
        ("Subject", _line(email.get("subject")) or "(no subject)"),
        ("From", _people(email.get("from"))),
        ("To", _people(email.get("to"))),
        ("Cc", _people(email.get("cc"))),
        ("Received", _local_time(email.get("receivedAt"))),
        ("Status", "unread" if email.get("isRead") is False else ""),
    ]
    return [f"{label}: {value}" for label, value in rows if value]


def _addresses(value) -> list[tuple[str, str]]:
    """Return (name, lowercase address) pairs for valid addresses in a from/to/cc/bcc field."""
    found = []
    for person in value if isinstance(value, list) else [value]:
        if isinstance(person, dict):
            name, address = _line(person.get("name")), _line(person.get("email")).lower()
        else:
            name, address = "", _line(person).lower()
        if EMAIL_PATTERN.fullmatch(address):
            found.append((name, address))
    return found


def save_exclusions(path: Path, recipients: dict[str, dict]) -> tuple[int, int]:
    """Merge recipients into the exclusion CSV at path and return (total, newly added).

    The list only grows: addresses already in the file are kept even if this scan did not see them.
    """
    rows: dict[str, dict] = {}
    try:
        with open(path, newline="", encoding="utf-8-sig") as existing:
            for row in csv.DictReader(existing):
                address = (row.get("email") or "").strip().lower()
                if EMAIL_PATTERN.fullmatch(address):
                    rows[address] = {key: (row.get(key) or "").strip() for key in EXCLUSION_FIELDS}
                    rows[address]["email"] = address
    except FileNotFoundError:
        pass
    added = sum(address not in rows for address in recipients)
    for address, info in recipients.items():
        previous = rows.get(address, {})
        rows[address] = {
            "email": address,
            "name": _cell(info.get("name") or "") or previous.get("name", ""),
            "times_emailed": str(info.get("count", 0)),
            "last_emailed": _local_time(info["last"])[:10] if info.get("last") else previous.get("last_emailed", ""),
        }
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=EXCLUSION_FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows[address] for address in sorted(rows))
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, stage = tempfile.mkstemp(dir=path.parent, prefix=".exclusions-", suffix=".csv")
    try:
        with os.fdopen(fd, "w", encoding="utf-8-sig", newline="") as staged:
            staged.write(buffer.getvalue())
        os.replace(stage, path)
    finally:
        Path(stage).unlink(missing_ok=True)
    return len(rows), added


class FastmailMcpClient:
    """MCP client for Fastmail's Streamable HTTP endpoint.

    Calls only search_email, read_email and draft_email. It never sends, moves or deletes mail.
    """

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
                f"Set {self.token_env} (or tools.fastmail.token in jarvis.local.toml) to use Fastmail.",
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
            raise ToolError("fastmail_failed", detail or "Fastmail MCP rejected the request.")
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

    def _connect(self) -> tuple[str, str | None]:
        """Open an MCP session and return its token and session ID."""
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
        return token, session_id

    def _call(self, session: tuple[str, str | None], tool: str, arguments: dict, *, error="fastmail_failed") -> dict:
        token, session_id = session
        try:
            result, _ = self._post(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {"name": tool, "arguments": arguments},
                },
                token,
                session_id,
            )
        except ToolError as exc:
            if exc.code == "fastmail_failed" and error != exc.code:
                raise ToolError(error, str(exc)) from None
            raise
        if result.get("isError"):
            raise ToolError(error, _extract_error_text(result, tool))
        return result

    def _search(self, session, query: str, limit: int) -> tuple[list[dict], bool]:
        found = _result_object(self._call(session, "search_email", {"query": query or INBOX_QUERY, "limit": limit}))
        results = found.get("results")
        if not isinstance(results, list) or not all(isinstance(item, dict) for item in results):
            raise ToolError("mcp_protocol", "Fastmail MCP returned an unexpected mail result.")
        return results[:limit], bool(found.get("hasMore")) or len(results) > limit

    def search(self, query: str = "", limit: int = 10) -> str:
        """List matching emails as text. An empty query lists the latest inbox email."""
        results, more = self._search(self._connect(), query, limit)
        if not results:
            return f"No emails match the search: {query or INBOX_QUERY}"
        count = f"{len(results)} emails shown" + (", and more match" if more else "")
        blocks = [f"Search: {query or INBOX_QUERY}\n{count}, newest first."]
        for number, email in enumerate(results, 1):
            rows = _headers(email)
            preview = _line(email.get("preview"))
            if preview:
                rows.append(f"Preview: {preview[:PREVIEW_CHARS]}")
            blocks.append(f"Email {number}\n" + "\n".join(rows))
        return "\n\n".join(blocks)

    def sent_recipients(self, query: str = "", max_emails: int = 1000, should_stop=None) -> tuple[dict, int, bool]:
        """Collect every To/Cc/Bcc address from Sent mail.

        Returns (recipients by address, emails scanned, whether more sent mail remained unscanned).
        Your own sending addresses are left out.
        """
        return self.people(query, "recipients", max_emails, should_stop)

    def people(self, query: str = "", side: str = "recipients", max_emails: int = 1000,
               should_stop=None) -> tuple[dict, int, bool]:
        """Collect the addresses on one side of matching mail, with a count and the newest date for each.

        side "recipients" scans Sent mail and reads To, Cc and Bcc. side "senders" scans the mail that query
        matches and reads From. Your own addresses are left out either way. Returns (people by address, emails
        scanned, whether more matching mail remained unscanned).
        """
        if side not in {"recipients", "senders"}:
            raise ToolError("invalid_arguments", "Choose senders or recipients.")
        session = self._connect()
        if side == "recipients":
            filters = " ".join(term for term in query.split() if term.lower() != SENT_QUERY)
            search = f"{SENT_QUERY} {filters}".strip()
            fields = ("to", "cc", "bcc")
        else:
            search, fields = query.strip(), ("from",)
        recipients: dict[str, dict] = {}
        senders = {self.from_address.lower()} if self.from_address else set()
        scanned, cursor, more = 0, None, False
        while scanned < max_emails:
            if should_stop is not None:
                should_stop()
            arguments = {"query": search, "limit": min(SENT_PAGE, max_emails - scanned)}
            if cursor:
                arguments["cursor"] = cursor
            found = _result_object(self._call(session, "search_email", arguments))
            results = found.get("results")
            if not isinstance(results, list) or not all(isinstance(item, dict) for item in results):
                raise ToolError("mcp_protocol", "Fastmail MCP returned an unexpected mail result.")
            for email in results:
                scanned += 1
                if side == "recipients":
                    senders.update(address for _, address in _addresses(email.get("from")))
                when = email.get("sentAt") or email.get("receivedAt")
                when = when if isinstance(when, str) else ""
                for field in fields:
                    for name, address in _addresses(email.get(field)):
                        info = recipients.setdefault(address, {"name": "", "count": 0, "last": ""})
                        info["count"] += 1
                        if when > info["last"]:
                            info["last"] = when
                            info["name"] = name or info["name"]
                        elif not info["name"]:
                            info["name"] = name
            cursor = found.get("nextCursor")
            more = bool(found.get("hasMore")) and isinstance(cursor, str) and bool(cursor)
            if not results or not more:
                break
        for address in senders:
            recipients.pop(address, None)
        return recipients, scanned, more

    def messages(self, query: str = "", limit: int = 20) -> tuple[list[dict], bool]:
        """Find emails and return their ID, subject and sender, newest first, and whether more match."""
        results, more = self._search(self._connect(), query, limit)
        found = []
        for email in results:
            name, address = next(iter(_addresses(email.get("from"))), ("", ""))
            if isinstance(email.get("id"), str) and email["id"]:
                found.append({"id": email["id"], "subject": _line(email.get("subject")) or "(no subject)",
                              "name": name, "address": address})
        return found, more

    def message(self, email_id: str) -> str:
        """Return one email as text."""
        email = _result_object(self._call(self._connect(), "read_email", {"id": email_id}))
        body = email.get("bodyText")
        return "\n".join(_headers(email)) + "\n\n" + (body.strip() if isinstance(body, str) and body.strip()
                                                     else "(no text)")

    def read(self, query: str = "") -> str:
        """Return the newest matching email as text."""
        session = self._connect()
        results, more = self._search(session, query, 1)
        if not results:
            raise ToolError("not_found", f"No emails match the search: {query or INBOX_QUERY}")
        email_id = results[0].get("id")
        if not isinstance(email_id, str) or not email_id:
            raise ToolError("mcp_protocol", "Fastmail MCP returned an email without an ID.")
        email = _result_object(self._call(session, "read_email", {"id": email_id}))
        rows = _headers(email)
        attachments = email.get("attachments")
        names = [_line(item.get("name")) or "(unnamed)" for item in attachments if isinstance(item, dict)] \
            if isinstance(attachments, list) else []
        if names:
            rows.append("Attachments (not opened): " + ", ".join(names))
        if more:
            rows.append("Note: other emails also match. This is the newest.")
        body = email.get("bodyText")
        return "\n".join(rows) + "\n\n" + (body.strip() if isinstance(body, str) and body.strip() else "(no text)")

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

        call_result = self._call(self._connect(), "draft_email", arguments, error="fastmail_draft_failed")
        draft_id = _extract_draft_id(call_result)
        return {"draft_id": draft_id, "subject": subject, "to": list(to)}
