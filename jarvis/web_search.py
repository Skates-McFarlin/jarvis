"""Read-only search providers, page extraction, and per-turn evidence collection."""

import json
import math
import re
import threading
import time
import unicodedata
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from email.message import Message
from hashlib import sha256
from html import unescape
from html.parser import HTMLParser
from typing import Literal, Protocol
from urllib.parse import urljoin, urlsplit

from pydantic import Field, ValidationError

from .config import JarvisError
from .public_http import HttpReply, PublicHTTP, check_cancel, denied, public_url
from .tool_schema import Strict, ToolError


EXA_ENDPOINT = "https://mcp.exa.ai/mcp"
PARALLEL_ENDPOINT = "https://mcp.parallel.ai/mcp"
# How long a provider that just failed is tried last, so that each search does not wait for it again.
COOLDOWN_SECONDS = 120
# A lookup is done with this many readable pages, or with three once the pages have taken this long.
ENOUGH_PAGES, SLOW_SECONDS = 4, 2.5
# Text kept of a search result's excerpt, and of a page that the search service read for Jarvis.
SNIPPET_CHARS, READER_CHARS = 1200, 20000
# With fewer pages than this, the search service is asked for its copy of results that did not open.
FEW_PAGES, READER_PAGES, READER_SECONDS = 3, 3, 6
_failed_until: dict[str, float] = {}
MEDIA = ("text/html", "application/xhtml+xml", "text/plain")
REDIRECTS = {301, 302, 303, 307, 308}
DEFAULT_PASSAGE_CHARS = 1050
MAX_PASSAGE_CHARS = 4000
STOP_WORDS = set("about after answer are can could current find for from has have how into latest look now official "
                 "please search should tell than that the their them then there these they this today verify was "
                 "were what when where which who will with would you".split())


class SearchSettings(Strict):
    provider: Literal["auto", "exa", "parallel", "brave", "fixture", "off"] = "auto"
    automatic: bool = True
    fallback: bool = True
    privacy_check: bool = True
    max_queries: int = Field(default=2, ge=1, le=4)
    max_fetches: int = Field(default=5, ge=1, le=8)
    timeout_seconds: float = Field(default=12, gt=0, le=60)
    request_seconds: float = Field(default=4, gt=0, le=20)
    page_bytes: int = Field(default=524288, ge=1024, le=2097152)
    results_per_query: int = Field(default=8, ge=1, le=20)
    passage_chars: int | None = Field(default=None, ge=500, le=MAX_PASSAGE_CHARS)
    grounded_summary: bool | None = None
    fixture_file: str = "web-search.json"


@dataclass(frozen=True)
class Hit:
    url: str
    title: str
    snippet: str = ""
    index_date: str | None = None


@dataclass(frozen=True)
class Source:
    id: str
    url: str
    title: str
    kind: Literal["page", "snippet"]
    retrieved_at: str
    passage: str
    published: str | None = None
    updated: str | None = None
    index_date: str | None = None


@dataclass(frozen=True)
class Lookup:
    status: str
    provider: str
    queries: int = 0
    fetches: int = 0
    elapsed_ms: float = 0
    sources: tuple[Source, ...] = ()
    issues: tuple[str, ...] = ()

    def as_dict(self):
        return asdict(self)


class SearchProvider(Protocol):
    def search(self, query: str, *, count: int, deadline: float, cancel) -> list[Hit]: ...


def clean(value):
    return " ".join("".join(char for char in value if not unicodedata.category(char).startswith("C")
                            or char in "\n\t\r").split())


def clean_lines(value, limit):
    """Text without control characters and Markdown marks, cut at the end of a sentence when it is too long."""
    value = re.sub(r"!?\[([^\]\n]*)\]\([^)\s]*\)", r"\1", value)
    lines = (clean(re.sub(r"^\s*(?:#{1,6}\s+|[*+-]\s+|>\s*)|\*\*|__|^\s*\|?[\s|:-]+\|?\s*$", "", line)).strip("| ")
             for line in value.splitlines())
    return _trim_passage("\n".join(line for line in lines if line), limit)


def safe_date(value):
    if isinstance(value, str) and re.match(r"^\d{4}-\d{2}-\d{2}(?:$|T)", value):
        try:
            return datetime.fromisoformat(value).date().isoformat()
        except ValueError:
            pass
    return None


def resolve_provider(name, brave=False):
    """Use Brave when a key is set, otherwise Exa's keyless endpoint."""
    return ("brave" if brave else "exa") if name == "auto" else name


class BraveSearch:
    """Brave Search, sent by the credential process that holds the key."""

    def __init__(self, credentials):
        self.credentials = credentials

    def search(self, query, *, count, deadline, cancel):
        seconds = deadline - time.monotonic()
        if seconds <= 0:
            raise ToolError("timeout", "The web request budget expired.")
        reply = self.credentials.call("brave", "search", {"query": query, "count": count, "seconds": min(seconds, 60.0)},
                                      deadline=deadline, cancel=cancel)
        if reply["status"] != 200:
            code = {401: "provider_auth", 403: "provider_auth", 422: "provider_rejected",
                    429: "provider_rate_limit"}.get(reply["status"], "provider_failed")
            raise ToolError(code, "Brave Search did not return results.")
        try:
            data = json.loads(reply["body"])
            web = data.get("web")
            rows = [] if web is None else web["results"]
            if not isinstance(rows, list):
                raise ValueError
            return [Hit(row["url"], clean(unescape(row["title"]))[:180],
                        clean(unescape(re.sub(r"</?(?:b|strong|em)>", "", row.get("description") or "")))[:SNIPPET_CHARS],
                        safe_date(row.get("page_age")))
                    for row in rows[:count] if row.get("family_friendly", True)]
        except (AttributeError, KeyError, RecursionError, ValueError, TypeError):
            raise ToolError("provider_response", "Brave Search returned an invalid response.") from None


class ExaSearch:
    """Exa's hosted MCP search tool, which accepts rate-limited requests without an account or key."""

    endpoint = EXA_ENDPOINT
    label = "Exa"
    tool = "web_search_exa"
    reader = "web_fetch_exa"

    _PROTOCOL_VERSION = "2025-03-26"
    _HEADER_LINE = re.compile(
        r"^\s*(?:(?:#{1,6}\s+|\d+\.\s+))?(?:\*\*)?"
        r"(Title|URL|Link|Published(?:\s+Date)?|Date|Author|Highlights|Text|Summary|Snippet|Excerpt|Content)"
        r"(?:\*\*)?\s*:\s*(?:\*\*\s*)?(.*)$",
        re.I,
    )
    _SNIPPET_KEYS = {"highlights", "text", "summary", "snippet", "excerpt", "content"}
    _URL_KEYS = {"url", "link"}
    _DATE_KEYS = {"published", "published date", "date"}
    _MARKDOWN_LINK = re.compile(r"^\[[^\]]*\]\(([^)\s]+)\)$")
    _SESSION_ERROR = re.compile(
        r"\bsession\b|not\s+initializ|must\s+initializ|initializ(?:e|ation)\s+(?:required|first)", re.I
    )

    def __init__(self, transport):
        self.transport = transport
        self._session_id = None

    def _headers(self, *, include_session=True):
        headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
        if include_session and self._session_id:
            headers["Mcp-Session-Id"] = self._session_id
        return headers

    @staticmethod
    def _session_header(headers):
        for key, value in (headers or {}).items():
            if key.lower() == "mcp-session-id" and isinstance(value, str) and value.strip():
                return value.strip()
        return None

    @staticmethod
    def _parse_rpc(body):
        raw = body.decode("utf-8")
        if raw.lstrip().startswith("{"):
            data = json.loads(raw)
            if isinstance(data, dict):
                return data
            raise ValueError("JSON-RPC payload must be an object.")
        normalized = raw.replace("\r\n", "\n").replace("\r", "\n")
        for event in normalized.split("\n\n"):
            data_lines = [line[6:] if line.startswith("data: ") else line[5:]
                          for line in event.splitlines() if line.startswith("data:")]
            if not data_lines:
                continue
            try:
                candidate = json.loads("\n".join(data_lines))
            except ValueError:
                continue
            if isinstance(candidate, dict) and ("result" in candidate or "error" in candidate):
                return candidate
        for line in normalized.splitlines():
            if line.startswith("data:") and ('"result"' in line or '"error"' in line):
                candidate = json.loads(line[5:].lstrip(" "))
                if isinstance(candidate, dict):
                    return candidate
        raise ValueError("No JSON-RPC frame in SSE payload.")

    @classmethod
    def _is_session_error(cls, status, data):
        if status in {400, 404}:
            return True
        if status == 200 and isinstance(data, dict):
            result = data.get("result")
            if data.get("error") or (isinstance(result, dict) and result.get("isError")):
                blob = json.dumps(data)
                if re.search(r"rate.?limit|\b429\b", blob, re.I):
                    return False
                return bool(cls._SESSION_ERROR.search(blob))
        return False

    def _initialize(self, deadline, cancel):
        self._session_id = None
        init_body = json.dumps({
            "jsonrpc": "2.0",
            "id": 0,
            "method": "initialize",
            "params": {
                "protocolVersion": self._PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "jarvis", "version": "1.0"},
            },
        }).encode()
        response = self.transport.request(
            self.endpoint, deadline=deadline, cancel=cancel, limit=65536, method="POST",
            headers=self._headers(include_session=False), body=init_body,
            media=("application/json", "text/event-stream"),
        )
        if response.status != 200:
            return False
        session_id = self._session_header(response.headers)
        try:
            data = self._parse_rpc(response.body)
        except (RecursionError, TypeError, ValueError):
            return False
        result = data.get("result")
        if data.get("error") or not isinstance(result, dict) or result.get("isError"):
            return False
        if not session_id and isinstance(result.get("sessionId"), str) and result["sessionId"].strip():
            session_id = result["sessionId"].strip()
        self._session_id = session_id
        # Notify the server that initialization completed; servers may reply 200, 202, or 204.
        try:
            self.transport.request(
                self.endpoint, deadline=deadline, cancel=cancel, limit=16384, method="POST",
                headers=self._headers(),
                body=json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}).encode(),
                media=("application/json", "text/event-stream"),
            )
        except ToolError as exc:
            if exc.code == "canceled":
                raise
        return True

    @classmethod
    def _extract_url(cls, raw_url):
        value = raw_url.strip()
        if match := cls._MARKDOWN_LINK.match(value):
            value = match.group(1)
        if value.startswith("<") and value.endswith(">"):
            value = value[1:-1].strip()
        return value

    @classmethod
    def _hits_from_structured(cls, payload, chars=SNIPPET_CHARS):
        if isinstance(payload, dict):
            rows = payload.get("results") or payload.get("items") or payload.get("data")
        elif isinstance(payload, list):
            rows = payload
        else:
            rows = None
        if not isinstance(rows, list):
            return []
        hits = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            raw_url = row.get("url") or row.get("URL") or row.get("link") or ""
            if not isinstance(raw_url, str) or not raw_url.strip():
                continue
            url = cls._extract_url(raw_url)
            title = row.get("title") or row.get("Title") or ""
            highlights = (row.get("highlights") or row.get("excerpts") or row.get("text") or row.get("snippet")
                          or row.get("summary") or "")
            if isinstance(highlights, list):
                highlights = "\n".join(str(item) for item in highlights if isinstance(item, str))
            published = (row.get("publishedDate") or row.get("published_date") or row.get("publish_date")
                         or row.get("published") or row.get("date") or "")
            hits.append(Hit(url, clean(str(title))[:180], clean_lines(str(highlights), chars),
                            safe_date(str(published).strip())))
        return hits

    @classmethod
    def _parse_text_hits(cls, text, chars=SNIPPET_CHARS):
        stripped = text.lstrip()
        if stripped.startswith("{") or stripped.startswith("["):
            try:
                structured = cls._hits_from_structured(json.loads(stripped), chars)
                if structured:
                    return structured
            except (RecursionError, TypeError, ValueError):
                pass
        hits = []
        current = None
        in_snippet = False
        saw_divider = False

        def flush():
            nonlocal current
            if not current:
                return
            lines = list(current["snippet"])
            while lines and (not lines[-1].strip() or re.fullmatch(r"-{3,}", lines[-1].strip())):
                lines.pop()
            url = cls._extract_url(current["url"])
            if url:
                hits.append(Hit(url, clean(current["title"])[:180], clean_lines("\n".join(lines), chars),
                                safe_date(current["published"].strip())))
            current = None

        normalized = text.replace("\r\n", "\n").replace("\r", "\n")
        for line in normalized.splitlines():
            if re.fullmatch(r"\s*-{3,}\s*", line):
                saw_divider = True
                if in_snippet and current is not None:
                    current["snippet"].append(line)
                continue
            match = cls._HEADER_LINE.match(line)
            if match:
                key = re.sub(r"\s+", " ", match.group(1).strip().lower())
                val = match.group(2).strip()
                if key == "title":
                    flush()
                    current = {"title": val, "url": "", "published": "", "snippet": []}
                    in_snippet = False
                    saw_divider = False
                    continue
                if key in cls._URL_KEYS and (not in_snippet or saw_divider):
                    if current is None or current["url"]:
                        flush()
                        current = {"title": "", "url": "", "published": "", "snippet": []}
                    current["url"] = val
                    in_snippet = False
                    saw_divider = False
                    continue
                if not in_snippet:
                    if current is None:
                        current = {"title": "", "url": "", "published": "", "snippet": []}
                    if key in cls._DATE_KEYS:
                        current["published"] = val
                    elif key in cls._SNIPPET_KEYS:
                        in_snippet = True
                        if val:
                            current["snippet"].append(val)
                    saw_divider = False
                    continue
            if line.strip():
                saw_divider = False
            if in_snippet and current is not None:
                current["snippet"].append(line)
        flush()
        if not hits and re.search(r"(?:^|\n)\s*(?:\*\*)?(?:URL|Link)(?:\*\*)?\s*:", normalized, re.I):
            raise ToolError("provider_response", f"{cls.label} returned an invalid response.")
        return hits

    @staticmethod
    def arguments(query, count):
        return {"query": query, "objective": query, "numResults": count}

    @staticmethod
    def read_arguments(urls, objective):
        return {"urls": urls, "maxCharacters": 12000}

    def search(self, query, *, count, deadline, cancel):
        return self._parse_result(self._call(self.tool, self.arguments(query, count), deadline, cancel))[:count]

    def read(self, urls, objective, *, deadline, cancel):
        """The service's own copy of pages it found. Returns {url: text} for those it has."""
        result = self._call(self.reader, self.read_arguments(urls, objective), deadline, cancel)
        text = "\n".join(part.get("text") or "" for part in result.get("content") or () if isinstance(part, dict))
        # Exa writes each page as Markdown under its title and address.
        pages = re.split(r"(?m)^# [^\n]*\nURL: (\S+)\n(?:Published: [^\n]*\n)?(?:Author: [^\n]*\n)?", text)
        if len(pages) > 2:
            return {url: clean_lines(body, READER_CHARS) for url, body in zip(pages[1::2], pages[2::2]) if body.strip()}
        return {hit.url: hit.snippet for hit in self._parse_result(result, chars=READER_CHARS) if hit.snippet}

    def _parse_result(self, result, chars=SNIPPET_CHARS):
        if isinstance(result.get("structuredContent"), (dict, list)):
            if structured := self._hits_from_structured(result["structuredContent"], chars):
                return structured
        try:
            text = "\n".join(part["text"] for part in result["content"] if part.get("type") == "text")
        except (AttributeError, KeyError, TypeError):
            raise ToolError("provider_response", f"{self.label} returned an invalid response.") from None
        return self._parse_text_hits(text, chars)

    def _call(self, tool, arguments, deadline, cancel):
        payload = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {
            "name": tool, "arguments": arguments}}).encode()
        response = data = None
        for attempt in range(2):
            response = self.transport.request(
                self.endpoint, deadline=deadline, cancel=cancel, limit=524288, method="POST",
                headers=self._headers(), body=payload,
                media=("application/json", "text/event-stream"),
            )
            if sid := self._session_header(response.headers):
                self._session_id = sid
            data = None
            if response.status == 200:
                try:
                    data = self._parse_rpc(response.body)
                except (RecursionError, TypeError, ValueError):
                    raise ToolError("provider_response", f"{self.label} returned an invalid response.") from None
            if attempt == 0 and self._is_session_error(response.status, data):
                if self._initialize(deadline, cancel):
                    continue
            break
        if response.status != 200:
            code = {401: "provider_auth", 403: "provider_auth", 422: "provider_rejected",
                    429: "provider_rate_limit"}.get(response.status, "provider_failed")
            raise ToolError(code, f"{self.label} did not return results.")
        try:
            result = data.get("result")
            if data.get("error") or result.get("isError"):
                limited = re.search(r"rate.?limit|\b429\b", json.dumps(data), re.I)
                raise ToolError("provider_rate_limit" if limited else "provider_failed", f"{self.label} did not return results.")
            if not result.get("content") and not result.get("structuredContent") and "content" not in result:
                raise KeyError("content")
        except (AttributeError, KeyError, RecursionError, TypeError, ValueError):
            raise ToolError("provider_response", f"{self.label} returned an invalid response.") from None
        return result


class ParallelSearch(ExaSearch):
    """Parallel's hosted MCP search tool, which is also free without an account or key."""

    endpoint = PARALLEL_ENDPOINT
    label = "Parallel"
    tool = "web_search"
    reader = "web_fetch"

    @staticmethod
    def arguments(query, count):
        return {"objective": query, "search_queries": [query]}

    @staticmethod
    def read_arguments(urls, objective):
        return {"urls": urls, "objective": objective[:200]}


class FallbackSearch:
    """Tries each provider in turn until one returns results."""

    def __init__(self, providers):
        self.providers = tuple(providers)  # (name, provider) pairs, preferred first
        self.used = self.providers[0][0]
        self.key_refused = False

    def search(self, query, *, count, deadline, cancel, until=None):
        """deadline limits the first provider. Each later one gets the same time again, up to until."""
        allowance = deadline - time.monotonic()
        now = time.monotonic()
        order = sorted(self.providers, key=lambda item: _failed_until.get(item[0], 0) > now)
        failure, empty = None, False
        for index, (name, provider) in enumerate(order):
            if index:
                deadline = time.monotonic() + allowance
                if until is not None:
                    deadline = min(deadline, until)
                if deadline <= time.monotonic():
                    break
            try:
                hits = provider.search(query, count=count, deadline=deadline, cancel=cancel)
            except ToolError as exc:
                if exc.code == "canceled":
                    raise
                _failed_until[name] = time.monotonic() + COOLDOWN_SECONDS
                self.key_refused |= name == "brave" and exc.code == "provider_auth"
                failure = failure or exc
                continue
            _failed_until.pop(name, None)
            if hits:
                self.used = name
                return hits
            if not empty:
                self.used, empty = name, True
        if empty:
            return []
        raise failure


    def read(self, urls, objective, *, deadline, cancel):
        """Copies of these pages from the service that found them, or from the next one that can read."""
        readers = [(name, provider) for name, provider in self.providers if hasattr(provider, "read")]
        for _, provider in sorted(readers, key=lambda item: item[0] != self.used):
            try:
                if found := provider.read(urls, objective, deadline=deadline, cancel=cancel):
                    return found
            except ToolError as exc:
                if exc.code == "canceled":
                    raise
            if time.monotonic() >= deadline:
                break
        return {}


class FixtureWeb:
    """Operator-selected synthetic data. Neither lookup nor page fetch uses the network."""

    def __init__(self, data):
        self.data = data

    def search(self, query, *, count, deadline, cancel):
        check_cancel(cancel)
        rows = self.data.get("queries", {}).get(query.casefold(), [])
        if isinstance(rows, str):
            raise ToolError(rows, "Synthetic provider failure.")
        return [Hit(**row) for row in rows[:count]]

    def request(self, url, *, deadline, cancel, limit, media):
        check_cancel(cancel)
        page = self.data.get("pages", {}).get(url, {})
        body = page.get("body", "").encode()
        content_type = page.get("content_type", "text/html; charset=utf-8")
        if len(body) > limit:
            raise ToolError("response_limit", "Synthetic page exceeded the response size limit.")
        return HttpReply(page.get("status", 200 if page else 404),
                         {"Content-Type": content_type, "Location": page.get("location", "")}, body)


class PageHTML(HTMLParser):
    omitted = {"script", "style", "head", "template", "noscript", "svg", "nav", "footer", "aside", "form"}
    blocks = {"article", "main", "section", "div", "p", "li", "tr", "br", "h1", "h2", "h3", "h4", "h5", "h6", "blockquote",
              "dt", "pre", "figcaption", "caption"}
    cells = {"td", "th", "dd"}  # Without a space, the name and the value of a table row become one word.
    void = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source",
            "track", "wbr"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.skip = []
        self.in_title = False
        self.title = []
        self.body = []
        self.meta = {}

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "title":
            self.in_title = True
        if tag == "meta":
            key = attrs.get("property") or attrs.get("name") or attrs.get("itemprop")
            if key and attrs.get("content"):
                self.meta.setdefault(key.lower(), attrs["content"])
        if tag == "link" and "canonical" in (attrs.get("rel") or "").lower().split() and attrs.get("href"):
            self.meta.setdefault("canonical", attrs["href"])
        if tag not in self.void and (tag in self.omitted or "hidden" in attrs or attrs.get("aria-hidden") == "true"):
            self.skip.append(tag)
        if not self.skip and tag in self.blocks:
            self.body.append("\n")
        elif not self.skip and tag in self.cells:
            self.body.append(" ")

    def handle_endtag(self, tag):
        if tag == "title":
            self.in_title = False
        if self.skip and tag == self.skip[-1]:
            self.skip.pop()
        if not self.skip and tag in self.blocks:
            self.body.append("\n")

    def handle_data(self, data):
        if self.in_title:
            self.title.append(data)
        elif not self.skip:
            self.body.append(data)


def terms(text):
    return {word for word in re.findall(r"\w{2,}", text.casefold()) if word not in STOP_WORDS}


def passage_char_limit(context: int | None, configured: int | None = None) -> int:
    """Scale extracted passage length for larger contexts without changing small-context behavior."""
    if configured is not None:
        return configured
    if not isinstance(context, int) or context <= 4096:
        return DEFAULT_PASSAGE_CHARS
    scaled = DEFAULT_PASSAGE_CHARS + ((context - 4096) * 450) // 4096
    return min(MAX_PASSAGE_CHARS, max(DEFAULT_PASSAGE_CHARS, scaled))


def _trim_passage(text, limit):
    if len(text) <= limit:
        return text
    clipped = text[:limit]
    matches = list(re.finditer(r"[.!?](?:\s|$)", clipped))
    if matches and matches[-1].start() + 1 >= limit // 2:
        return clipped[:matches[-1].start() + 1].rstrip()
    if " " in clipped:
        head = clipped.rsplit(" ", 1)[0].rstrip()
        if len(head) >= limit // 2:
            return head
    return clipped.rstrip()


def relevant_passage(text, query_terms, max_chars=DEFAULT_PASSAGE_CHARS):
    max_chars = max(120, int(max_chars))
    block_limit = min(max_chars, max(720, min(1400, max_chars // 2)))
    window_words = 90 if block_limit <= 720 else 170
    step_words = 65 if block_limit <= 720 else 120
    blocks = []
    order = 0
    rich = max_chars > DEFAULT_PASSAGE_CHARS  # With this much room, choose by how much a line says about the question.
    for line in text.splitlines():
        line = clean(line)
        # A short line is usually a menu entry, unless it holds a fact such as "Latest release: 3.15.3".
        if len(line) < 24 and not (len(line) > 7 and re.search(r"\d", line) and terms(line) & query_terms):
            continue
        if len(line) <= block_limit:
            score = len(terms(line) & query_terms)
            blocks.append((score, order, line))
            order += 1
            continue
        words = line.split()
        for index in range(0, len(words), step_words):
            passage = _trim_passage(" ".join(words[index:index + window_words]), block_limit)
            score = len(terms(passage) & query_terms)
            blocks.append((score, order, passage))
            order += 1
            if index + window_words >= len(words):
                break
    if not blocks:
        return ""
    if rich:
        # A word that most lines of the page share, such as the site's name, says little about any one of them.
        matched = [terms(part) & query_terms for _, _, part in blocks]
        weight = {term: math.log(1 + len(blocks) / sum(term in found for found in matched))
                  for term in set().union(*matched)}
        scores = [sum(weight[term] for term in found) for found in matched]
        best = max(scores)
        # The lines around the best ones often hold the rest of the fact.
        near = {index + step for index in sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:3]
                if scores[index] for step in (-1, 1)}
        blocks = [(max(score, 0.4 * best) if index in near else score, place, part)
                  for index, (score, (_, place, part)) in enumerate(zip(scores, blocks))]
    blocks.sort(key=lambda block: (-block[0], block[1]))
    first_score, first_order, first = blocks[0]
    chosen = [_trim_passage(first, max_chars)]
    places = [first_order]
    used = len(chosen[0])
    seen_words = [set(chosen[0].split())]
    if first_score > 0:
        min_extra_score = max(1, first_score - 1) if not rich else 0.35 * first_score
        for score, place, part in blocks[1:]:
            if score < min_extra_score:
                continue
            head_words = set(part.split()[:12])
            if any(part in existing or head_words.issubset(words) for existing, words in zip(chosen, seen_words)):
                continue
            remaining = max_chars - used - 1
            if remaining < 60:
                break
            snippet = part if len(part) <= remaining else _trim_passage(part, remaining)
            if len(snippet) < 60 and snippet != part:
                continue
            chosen.append(snippet)
            places.append(place)
            used += 1 + len(snippet)
            seen_words.append(set(snippet.split()))
            if max_chars - used - 1 < 60:
                break
    # In the order of the page, because a sentence often leans on the one before it.
    return "\n".join(part for _, part in sorted(zip(places, chosen)))[:max_chars]


def source_id(url):
    return "W" + sha256(url.encode()).hexdigest()[:12]


def extract_page(url, response, query_terms, *, max_chars=DEFAULT_PASSAGE_CHARS):
    header = Message()
    header["Content-Type"] = response.headers["Content-Type"]
    if header.get_content_type() not in MEDIA:
        raise ToolError("unsupported_page", "The document has no supported public page text.")
    try:
        text = response.body.decode(header.get_content_charset() or "utf-8", errors="replace")
    except (LookupError, UnicodeError):
        text = response.body.decode("utf-8", errors="replace")
    page = PageHTML()
    if header.get_content_type() != "text/plain":
        page.feed(text)
        page.close()
        text = "".join(page.body)
    passage = relevant_passage(text, query_terms, max_chars=max_chars)
    if len(passage) < 55 or (query_terms and not terms(passage) & query_terms):
        raise ToolError("thin_page", "The document lacked enough relevant readable text.")
    canonical = page.meta.get("canonical")
    if canonical:
        try:
            candidate = public_url(urljoin(url, canonical))
            if (urlsplit(candidate).scheme, urlsplit(candidate).netloc) == (urlsplit(url).scheme, urlsplit(url).netloc):
                url = candidate
        except (ToolError, ValueError):
            pass
    title = clean("".join(page.title))[:180]
    dates = {}
    for field, keys in {"published": ("article:published_time", "datepublished", "date"),
                        "updated": ("article:modified_time", "datemodified", "last-modified")}.items():
        dates[field] = next((value for key in keys if (value := safe_date(page.meta.get(key)))), None)
    return url, title, passage, dates


class _EitherSet:
    """Looks like an event that is set when any of these is."""

    def __init__(self, *events):
        self.events = [event for event in events if event is not None]

    def is_set(self):
        return any(event.is_set() for event in self.events)


class FetchBudget:
    def __init__(self, settings, deadline, *, media=MEDIA, limit=None):
        self.settings, self.deadline = settings, deadline
        self.media, self.limit = media, limit or settings.page_bytes
        self.count = 0
        self.lock = threading.Lock()

    def next_deadline(self):
        return min(self.deadline, time.monotonic() + self.settings.request_seconds)

    def fetch(self, url, transport, cancel):
        seen = set()
        for _ in range(3):
            check_cancel(cancel)
            url = public_url(url)
            if url in seen:
                break
            seen.add(url)
            with self.lock:
                if self.count >= self.settings.max_fetches:
                    raise ToolError("fetch_budget", "The public page request budget was exhausted.")
                if time.monotonic() >= self.deadline:
                    raise ToolError("timeout", "The web lookup deadline expired.")
                self.count += 1
            try:
                reply = transport.request(url, deadline=self.next_deadline(), cancel=cancel,
                                          limit=self.limit, media=self.media)
            except ToolError as exc:
                # The start of a long page usually holds what was searched for.
                if (reply := getattr(exc, "partial", None)) is None:
                    raise
            if reply.status == 200:
                return url, reply
            if reply.status not in REDIRECTS or not reply.headers.get("Location"):
                raise ToolError("page_unavailable", "The public page could not be opened.")
            try:
                next_url = public_url(urljoin(url, reply.headers["Location"]))
            except ValueError:
                raise denied() from None
            if url.startswith("https:") and not next_url.startswith("https:"):
                raise ToolError("destination_denied", "The destination attempted to downgrade HTTPS.")
            url = next_url
        raise ToolError("redirect_limit", "The destination exceeded the redirect limit.")


def primary_score(url, query_terms):
    host = urlsplit(url).hostname
    government = (host.endswith((".gov", ".gc.ca", ".go.jp", ".europa.eu"))
                  or re.search(r"\.gov\.[a-z]{2}$", host))
    return 3 * bool(government) + bool(set(host.split(".")) & query_terms)


class WebSearch:
    def __init__(self, config, *, provider=None, transport=None, clock=None):
        try:
            self.settings = SearchSettings.model_validate(config.search)
        except ValidationError:
            raise JarvisError("Check the [search] provider and budget settings in TOML.") from None
        self.context = getattr(config, "context", None) or 4096
        self.passage_chars = passage_char_limit(getattr(config, "context", None), self.settings.passage_chars)
        self.name = resolve_provider(self.settings.provider, config.credentials.source("brave") is not None)
        self.clock = clock or (lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
        self.transport = transport or PublicHTTP()
        self.provider = provider
        if provider is None and self.name == "brave":
            self.provider = BraveSearch(config.credentials)
        elif provider is None and self.name == "exa":
            self.provider = ExaSearch(self.transport)
        elif provider is None and self.name == "parallel":
            self.provider = ParallelSearch(self.transport)
        elif provider is None and self.name == "fixture":
            try:
                data = json.loads((config.fixtures_dir / self.settings.fixture_file).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                raise JarvisError("The configured web search fixture could not be read.") from None
            self.provider = self.transport = FixtureWeb(data)
            self.clock = clock or (lambda: data["retrieved_at"])
        if provider is None and self.settings.provider == "auto" and self.settings.fallback:
            keyless = [("exa", ExaSearch(self.transport)), ("parallel", ParallelSearch(self.transport))]
            self.provider = FallbackSearch(([("brave", self.provider)] if self.name == "brave" else []) + keyless)

    def read_page(self, url, part=1, cancel=None):
        """One part of the public page at this address."""
        from .web_page import part_chars, read_page

        return read_page(url, part, self.transport, chars=part_chars(self.context), cancel=cancel)

    def _repair(self, results, order, hits, queries, query_terms, budget, cancel):
        """Fill in results that did not open with the search service's own copy, when few pages were readable.

        The service only gets back addresses that it returned itself, and the same search terms.
        """
        def readable(index):
            source = results[index][0]
            return source is not None and source.kind == "page"

        if not hasattr(self.provider, "read") or sum(map(readable, results)) >= FEW_PAGES:
            return
        missing = {order[index]: index for index in sorted(results) if not readable(index)}
        missing = dict(list(missing.items())[:READER_PAGES])
        if not missing:
            return
        try:
            copies = self.provider.read(list(missing), " ".join(queries), cancel=cancel,
                                        deadline=min(budget.deadline + 2, time.monotonic() + READER_SECONDS))
        except ToolError as exc:
            if exc.code == "canceled":
                raise
            return
        for url, text in copies.items():
            try:
                index = missing.get(public_url(url))
            except ToolError:
                continue
            passage = relevant_passage(text, query_terms, self.passage_chars)
            if index is not None and len(passage) >= 55 and terms(passage) & query_terms:
                hit = hits[order[index]]
                results[index] = (Source(source_id(order[index]), order[index], hit.title, "page", self.clock(), passage,
                                         published=hit.index_date), None)

    def lookup(self, queries, cancel=None):
        check_cancel(cancel)
        if self.provider is None:
            return Lookup("unavailable", self.name, issues=("provider_disabled",))
        if len(queries) > self.settings.max_queries:
            raise ToolError("query_budget", "Supply fewer public queries for this search configuration.")
        started = time.monotonic()
        budget = FetchBudget(self.settings, started + self.settings.timeout_seconds)
        hits, issues, sources = {}, [], {}
        query_terms = terms(" ".join(queries))
        attempted = succeeded = 0
        fallback = self.provider if isinstance(self.provider, FallbackSearch) else None
        extra = {"until": budget.deadline} if fallback else {}
        for query in queries:
            if time.monotonic() >= budget.deadline:
                issues.append("timeout")
                break
            attempted += 1
            try:
                found = self.provider.search(query, count=self.settings.results_per_query,
                                             deadline=budget.next_deadline(), cancel=cancel, **extra)
                succeeded += 1
                for hit in found:
                    try:
                        hits.setdefault(public_url(hit.url), hit)
                    except ToolError as exc:
                        issues.append(exc.code)
            except ToolError as exc:
                if exc.code == "canceled":
                    raise
                issues.append(exc.code)
                if exc.code in {"missing_credentials", "private_query"}:
                    attempted -= 1
                if exc.code in {"missing_credentials", "provider_auth", "provider_rate_limit", "private_query"}:
                    break
        ranked = sorted(hits, key=lambda url: -primary_score(url, query_terms))
        # Give another publisher a chance before spending requests on the same host.
        diverse, repeated, hosts = [], [], set()
        for url in ranked:
            host = urlsplit(url).hostname.removeprefix("www.")
            (repeated if host in hosts else diverse).append(url)
            hosts.add(host)
        waiting, stop = diverse + repeated, threading.Event()

        def read(url):
            """The source for one result and the code of what went wrong, either of which may be None."""
            hit, fetched_url = hits[url], url
            try:
                fetched_url, response = budget.fetch(url, self.transport, _EitherSet(stop, cancel))
                fetched_url, title, passage, dates = extract_page(
                    fetched_url, response, query_terms, max_chars=self.passage_chars
                )
                return Source(source_id(fetched_url), fetched_url, title or hit.title, "page", self.clock(),
                              passage, **dates), None
            except ToolError as exc:
                if exc.code == "canceled":
                    check_cancel(cancel)
                    return None, None  # Jarvis itself stopped waiting for this page.
                # Retain index text only when the destination was reachable or the page returned unsupported content.
                if exc.code not in {"page_unavailable", "thin_page", "unsupported_page", "response_limit",
                                    "unsupported_encoding"} or not hit.snippet:
                    return None, exc.code
                return Source(source_id(fetched_url), fetched_url, hit.title, "snippet", self.clock(), hit.snippet,
                              index_date=hit.index_date), exc.code

        results, running, started = {}, {}, 0
        reading, read_pages = time.monotonic(), 0
        with ThreadPoolExecutor(max_workers=4, thread_name_prefix="jarvis-page") as pool:
            while True:
                if read_pages >= ENOUGH_PAGES or read_pages >= 3 and time.monotonic() - reading > SLOW_SECONDS:
                    # The answer is almost always in these. A slow site is not worth waiting for.
                    stop.set()
                    started = len(waiting)
                while started < len(waiting) and len(running) < 4:
                    used = max(started, budget.count)
                    # Keep a request for each page being read and for this one, so that each can follow a redirect.
                    if used >= self.settings.max_fetches or (
                            running and used + len(running) + 2 > self.settings.max_fetches):
                        break
                    if time.monotonic() >= budget.deadline:
                        issues.append("timeout")
                        started = len(waiting)
                        break
                    running[pool.submit(read, waiting[started])] = started
                    started += 1
                if not running:
                    break
                for done in wait(running, timeout=0.25, return_when=FIRST_COMPLETED).done:
                    results[running.pop(done)] = found = done.result()
                    read_pages += found[0] is not None and found[0].kind == "page"
        self._repair(results, waiting, hits, queries, query_terms, budget, cancel)
        for _, (source, issue) in sorted(results.items()):
            if issue:
                issues.append(issue)
            if source and (source.id not in sources or source.kind == "page"):
                sources[source.id] = source
        check_cancel(cancel)
        status = "unavailable" if not succeeded else "partial" if issues or not sources else "ok"
        if fallback and fallback.key_refused:
            issues.append("provider_auth")
        return Lookup(status, fallback.used if fallback else self.name, attempted, budget.count, round((time.monotonic() - started) * 1000, 2),
                      tuple(sources.values()), tuple(dict.fromkeys(issues)))
