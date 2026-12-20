"""The credential process: the only Jarvis process that decrypts API keys.

Jarvis starts it as a private child and talks to it over its own standard input and output, one JSON object per
line. It accepts the actions in ACTIONS and nothing else. Destinations are fixed, so no request can name a URL or a
header, and no action returns a credential.
"""

from __future__ import annotations

import base64
import json
import sys
import threading
import time
from typing import Annotated, Literal

from pydantic import Field, StringConstraints, ValidationError

from .credentials import dpapi
from .fastmail_transport import FastmailTransport, McpSession
from .public_http import PublicHTTP
from .tool_schema import EmailAddress, Strict, ToolError


BRAVE_ENDPOINT = "https://api.search.brave.com/res/v1/web/search"
MAX_SESSIONS = 64
Text = Annotated[str, StringConstraints(max_length=4096)]
Addresses = Annotated[list[EmailAddress], Field(max_length=100)]


class Open(Strict):
    pass


class SearchEmail(Strict):
    session: int
    query: Text
    limit: int = Field(ge=1, le=50)
    cursor: Text | None = None


class ReadEmail(Strict):
    session: int
    id: Annotated[str, StringConstraints(min_length=1, max_length=512)]


class DraftEmail(Strict):
    session: int
    subject: Text
    body: Annotated[str, StringConstraints(max_length=65536)]
    format: Literal["markdown", "text"]
    to: Addresses
    cc: Addresses
    bcc: Addresses


class BraveQuery(Strict):
    query: Annotated[str, StringConstraints(min_length=1, max_length=4096)]
    count: int = Field(ge=1, le=20)
    seconds: float = Field(gt=0, le=60)


def scrub(value, secret):
    """Remove the credential from anything a server echoed back."""
    if isinstance(value, str):
        return value.replace(secret, "[credential removed]")
    if isinstance(value, list):
        return [scrub(item, secret) for item in value]
    if isinstance(value, dict):
        return {scrub(key, secret): scrub(item, secret) for key, item in value.items()}
    return value


class Broker:
    def __init__(self, settings, *, web=None):
        fastmail = dict(settings.get("fastmail", {}))
        self.from_address = (fastmail.pop("from_address", None) or "").strip()
        self.fastmail = FastmailTransport(**fastmail)
        self.web = web or PublicHTTP()
        self.sessions: dict[int, McpSession] = {}
        self.opened = 0
        self.lock = threading.Lock()

    def open(self, token, args):
        session = self.fastmail.open_session(token)
        with self.lock:
            self.opened += 1
            self.sessions[self.opened] = session
            while len(self.sessions) > MAX_SESSIONS:
                del self.sessions[next(iter(self.sessions))]
            return {"session": self.opened}

    def fastmail_call(self, token, handle, tool, arguments, **options):
        with self.lock:
            if handle not in self.sessions:
                raise ToolError("mcp_unavailable", "The Fastmail connection was lost. Try again.")
            session = self.sessions[handle]
        try:
            return self.fastmail.call(token, session, tool, arguments, **options)
        except ToolError as exc:
            if exc.code == "mcp_session_expired":
                with self.lock:
                    if self.sessions.get(handle) is session:
                        del self.sessions[handle]
            raise

    def search_email(self, token, args):
        return self.fastmail_call(token, args.session, "search_email",
                                  args.model_dump(exclude={"session"}, exclude_none=True))

    def read_email(self, token, args):
        return self.fastmail_call(token, args.session, "read_email", {"id": args.id})

    def draft_email(self, token, args):
        # Always a new draft, so a request can never replace or send an existing one.
        arguments = {"mode": "new", "subject": args.subject, "body": args.body, "format": args.format}
        for field in ("to", "cc", "bcc"):
            if addresses := getattr(args, field):
                arguments[field] = [{"email": address} for address in addresses]
        if self.from_address:
            arguments["from"] = self.from_address
        return self.fastmail_call(token, args.session, "draft_email", arguments, error="fastmail_draft_failed")

    def brave_search(self, token, args):
        if token in args.query:
            raise ToolError("private_query", "Use a public query without credentials.")
        response = self.web.request(
            BRAVE_ENDPOINT, deadline=time.monotonic() + args.seconds, cancel=None, limit=262144, method="POST",
            headers={"Content-Type": "application/json", "Accept": "application/json", "X-Subscription-Token": token},
            body=json.dumps({"q": args.query, "count": args.count, "safesearch": "strict", "result_filter": ["web"],
                             "text_decorations": False, "spellcheck": False}).encode(), media=("application/json",),
        )
        return {"status": response.status, "body": response.body.decode("utf-8", errors="replace")}

    ACTIONS = {
        "fastmail.open": (Open, open),
        "fastmail.search_email": (SearchEmail, search_email),
        "fastmail.read_email": (ReadEmail, read_email),
        "fastmail.draft_email": (DraftEmail, draft_email),
        "brave.search": (BraveQuery, brave_search),
    }

    def answer(self, frame):
        """Run one action and return its reply. No exception text leaves here unless Jarvis wrote it."""
        number, secret = frame.get("id"), None
        try:
            if frame.get("action") not in self.ACTIONS:
                raise ToolError("permission_denied", "The credential process does not offer that action.")
            schema, run = self.ACTIONS[frame["action"]]
            try:
                args = schema.model_validate(frame.get("arguments"))
            except ValidationError:
                raise ToolError("invalid_arguments", "The arguments do not match that action.") from None
            try:
                secret = dpapi("CryptUnprotectData", base64.b64decode(frame["credential"])).decode("utf-8")
            except (OSError, ValueError, KeyError, TypeError):
                raise ToolError("invalid_credentials", "Windows could not open this credential for your account. "
                                "Set it again.") from None
            if not secret or not all("!" <= char <= "~" for char in secret):
                raise ToolError("invalid_credentials", "The credential has spaces or characters that a key cannot "
                                "contain. Set it again.")
            return {"id": number, "result": scrub(run(self, secret, args), secret)}
        except ToolError as exc:
            return {"id": number, "error": {"code": exc.code, "message": scrub(str(exc), secret) if secret
                                            else str(exc)}}
        except Exception:  # An HTTP library error can quote the header that holds the key.
            return {"id": number, "error": {"code": "credentials_failed", "message": "The request failed."}}


def main():
    requests, replies, lock = sys.stdin.buffer, sys.stdout.buffer, threading.Lock()
    broker = Broker(json.loads(requests.readline()))

    def serve(frame):
        line = json.dumps(broker.answer(frame)).encode("utf-8") + b"\n"
        with lock:
            replies.write(line)
            replies.flush()

    # Jarvis closes the pipe when it exits, which ends this loop and the process.
    for line in requests:
        threading.Thread(target=serve, args=(json.loads(line),), daemon=True).start()
