"""Search and read Fastmail, and save drafts, through the credential process that holds the token."""

from __future__ import annotations

import csv
import io
import json
import os
import re
import tempfile
import threading
from datetime import datetime
from pathlib import Path

from .config import JarvisError
from .credentials import DEFAULT_FASTMAIL_ENV, Credentials
from .fastmail_transport import DEFAULT_TIMEOUT, DEFAULT_URL, MAX_RESPONSE_BYTES, valid_url
from .lists import cell as _cell
from .tool_schema import ToolError, strict_json


INBOX_QUERY = "in:inbox"
PREVIEW_CHARS = 200
SENT_QUERY = "in:sent"
SENT_PAGE = 50  # Fastmail search_email page maximum
EXCLUSION_FIELDS = ("email", "name", "times_emailed", "last_emailed")
ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,127}$")
EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
DRAFT_ID_PATTERN = re.compile(r"\b(?:draft[_\s-]*id|email[_\s-]*id|id)\s*[:=#]\s*([A-Za-z0-9_.:-]{2,128})", re.I)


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
    """Asks the credential process to call Fastmail's MCP endpoint.

    That process accepts only search_email, read_email and new drafts, and never returns the token. Nothing here
    can send, move or delete mail.
    """

    ALLOWED_KEYS = {"enabled", "url", "token_env", "token", "from_address", "timeout_seconds"}

    def __init__(self, opts: dict | None = None, credentials: Credentials | None = None):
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
        valid_url(self.url)

        token_env = opts.get("token_env", DEFAULT_FASTMAIL_ENV)
        if not isinstance(token_env, str) or not ENV_NAME.fullmatch(token_env):
            raise JarvisError("Set tools.fastmail.token_env to a valid environment variable name.")
        self.token_env = token_env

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
        self.credentials = credentials or Credentials({"fastmail": opts}, None)
        self._session_lock = threading.Lock()
        self._session: int | None = None
        self._session_owner = None

    @classmethod
    def from_config(cls, config) -> FastmailMcpClient | None:
        if "fastmail" in config.tools:
            client = cls(config.tools["fastmail"], config.credentials)
            return client if client.enabled else None
        return cls(None, config.credentials) if config.credentials.source("fastmail") else None

    def _ask(self, action: str, arguments: dict) -> dict:
        try:
            # The credential process applies the timeout to each network step. This longer one is a backstop.
            return self.credentials.call("fastmail", action, arguments, seconds=4 * self.timeout)
        except ToolError as exc:
            if exc.code == "missing_credentials":
                raise ToolError(exc.code, "Run jarvis credentials set fastmail, or set "
                                f"{self.token_env}, to use Fastmail.") from None
            raise

    def _connect(self) -> int:
        """Open an MCP session and return its handle."""
        return self._ask("open", {})["session"]

    def _ensure_session(self, *, failed: int | None = None) -> int:
        with self._session_lock:
            owner = getattr(self.credentials, "_process", None)
            if (self._session is None
                    or (failed is not None and self._session == failed)
                    or owner is not self._session_owner
                    or getattr(owner, "closed", False)):
                self._session = None
                self._session_owner = None
                self._session = self._connect()
                self._session_owner = getattr(self.credentials, "_process", None)
            return self._session

    def _invalidate_session(self, session: int) -> None:
        with self._session_lock:
            if self._session == session:
                self._session = None
                self._session_owner = None

    def _call(self, tool: str, arguments: dict) -> dict:
        session = self._ensure_session()
        try:
            return self._ask(tool, {"session": session, **arguments})
        except ToolError as exc:
            if exc.code == "fastmail_auth":
                self._invalidate_session(session)
                raise
            if exc.code != "mcp_session_expired":
                raise
        # Fastmail returned HTTP 404 (expired session) before executing the tool; re-open once.
        # Ambiguous write failures (outcome_unknown / DRAFT_UNKNOWN) never take this path.
        session = self._ensure_session(failed=session)
        try:
            return self._ask(tool, {"session": session, **arguments})
        except ToolError as exc:
            if exc.code in {"fastmail_auth", "mcp_session_expired"}:
                self._invalidate_session(session)
            raise

    def _search(self, query: str, limit: int) -> tuple[list[dict], bool]:
        found = _result_object(self._call("search_email", {"query": query or INBOX_QUERY, "limit": limit}))
        results = found.get("results")
        if not isinstance(results, list) or not all(isinstance(item, dict) for item in results):
            raise ToolError("mcp_protocol", "Fastmail MCP returned an unexpected mail result.")
        return results[:limit], bool(found.get("hasMore")) or len(results) > limit

    def search(self, query: str = "", limit: int = 10) -> str:
        """List matching emails as text. An empty query lists the latest inbox email."""
        results, more = self._search(query, limit)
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
            found = _result_object(self._call("search_email", arguments))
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
        results, more = self._search(query, limit)
        found = []
        for email in results:
            name, address = next(iter(_addresses(email.get("from"))), ("", ""))
            if isinstance(email.get("id"), str) and email["id"]:
                found.append({"id": email["id"], "subject": _line(email.get("subject")) or "(no subject)",
                              "name": name, "address": address})
        return found, more

    def message(self, email_id: str) -> str:
        """Return one email as text."""
        email = _result_object(self._call("read_email", {"id": email_id}))
        body = email.get("bodyText")
        return "\n".join(_headers(email)) + "\n\n" + (body.strip() if isinstance(body, str) and body.strip()
                                                     else "(no text)")

    def read_with_id(self, query: str = "") -> tuple[str, str]:
        """Return (email_id, formatted text) for the newest matching email."""
        results, more = self._search(query, 1)
        if not results:
            raise ToolError("not_found", f"No emails match the search: {query or INBOX_QUERY}")
        email_id = results[0].get("id")
        if not isinstance(email_id, str) or not email_id:
            raise ToolError("mcp_protocol", "Fastmail MCP returned an email without an ID.")
        email = _result_object(self._call("read_email", {"id": email_id}))
        rows = _headers(email)
        attachments = email.get("attachments")
        names = [_line(item.get("name")) or "(unnamed)" for item in attachments if isinstance(item, dict)] \
            if isinstance(attachments, list) else []
        if names:
            rows.append("Attachments (not opened): " + ", ".join(names))
        if more:
            rows.append("Note: other emails also match. This is the newest.")
        body = email.get("bodyText")
        text = "\n".join(rows) + "\n\n" + (body.strip() if isinstance(body, str) and body.strip() else "(no text)")
        return email_id, text

    def read(self, query: str = "") -> str:
        """Return the newest matching email as text."""
        _, text = self.read_with_id(query)
        return text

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
        call_result = self._call("draft_email", {
            "subject": subject, "body": body, "format": fmt, "to": list(to), "cc": list(cc), "bcc": list(bcc)})
        draft_id = _extract_draft_id(call_result)
        return {"draft_id": draft_id, "subject": subject, "to": list(to)}
