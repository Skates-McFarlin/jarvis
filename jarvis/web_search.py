"""Read-only search providers, page extraction, and per-turn evidence collection."""

import json
import os
import re
import time
import unicodedata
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


BRAVE_ENDPOINT = "https://api.search.brave.com/res/v1/web/search"
EXA_ENDPOINT = "https://mcp.exa.ai/mcp"
MEDIA = ("text/html", "application/xhtml+xml", "text/plain")
REDIRECTS = {301, 302, 303, 307, 308}
STOP_WORDS = set("about after answer are can could current find for from has have how into latest look now official "
                 "please search should tell than that the their them then there these they this today verify was "
                 "were what when where which who will with would you".split())


class SearchSettings(Strict):
    provider: Literal["auto", "exa", "brave", "fixture", "off"] = "auto"
    automatic: bool = True
    max_queries: int = Field(default=2, ge=1, le=2)
    max_fetches: int = Field(default=5, ge=1, le=5)
    timeout_seconds: float = Field(default=12, gt=0, le=60)
    request_seconds: float = Field(default=4, gt=0, le=20)
    page_bytes: int = Field(default=524288, ge=1024, le=2097152)
    results_per_query: int = Field(default=8, ge=1, le=20)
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


def safe_date(value):
    if isinstance(value, str) and re.match(r"^\d{4}-\d{2}-\d{2}(?:$|T)", value):
        try:
            return datetime.fromisoformat(value).date().isoformat()
        except ValueError:
            pass
    return None


def brave_token():
    return (os.environ.get("BRAVE_SEARCH_API_KEY") or os.environ.get("BRAVE_API_KEY") or "").strip()


def resolve_provider(name):
    """Use Brave when a key is set, otherwise Exa's keyless endpoint."""
    return ("brave" if brave_token() else "exa") if name == "auto" else name


class BraveSearch:
    def __init__(self, transport):
        self.transport = transport

    def search(self, query, *, count, deadline, cancel):
        token = brave_token()
        if not token:
            raise ToolError("missing_credentials", "Set BRAVE_SEARCH_API_KEY in the environment.")
        if token in query:
            raise ToolError("private_query", "Use a public query without credentials.")
        response = self.transport.request(
            BRAVE_ENDPOINT, deadline=deadline, cancel=cancel, limit=262144, method="POST",
            headers={"Content-Type": "application/json", "Accept": "application/json", "X-Subscription-Token": token},
            body=json.dumps({"q": query, "count": count, "safesearch": "strict", "result_filter": ["web"],
                             "text_decorations": False, "spellcheck": False}).encode(), media=("application/json",),
        )
        if response.status != 200:
            code = {401: "provider_auth", 403: "provider_auth", 422: "provider_rejected",
                    429: "provider_rate_limit"}.get(response.status, "provider_failed")
            raise ToolError(code, "Brave Search did not return results.")
        try:
            data = json.loads(response.body)
            web = data.get("web")
            rows = [] if web is None else web["results"]
            if not isinstance(rows, list):
                raise ValueError
            return [Hit(row["url"], clean(unescape(row["title"]))[:180],
                        clean(unescape(re.sub(r"</?(?:b|strong|em)>", "", row.get("description") or "")))[:450],
                        safe_date(row.get("page_age")))
                    for row in rows[:count] if row.get("family_friendly", True)]
        except (AttributeError, KeyError, RecursionError, ValueError, TypeError):
            raise ToolError("provider_response", "Brave Search returned an invalid response.") from None


class ExaSearch:
    """Exa's hosted MCP search tool, which accepts rate-limited requests without an account or key."""

    def __init__(self, transport):
        self.transport = transport

    def search(self, query, *, count, deadline, cancel):
        response = self.transport.request(
            EXA_ENDPOINT, deadline=deadline, cancel=cancel, limit=524288, method="POST",
            headers={"Content-Type": "application/json", "Accept": "application/json, text/event-stream"},
            body=json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {
                "name": "web_search_exa",
                "arguments": {"query": query, "objective": query, "numResults": count}}}).encode(),
            media=("application/json", "text/event-stream"),
        )
        if response.status != 200:
            code = {401: "provider_auth", 403: "provider_auth", 422: "provider_rejected",
                    429: "provider_rate_limit"}.get(response.status, "provider_failed")
            raise ToolError(code, "Exa did not return results.")
        try:
            text = response.body.decode("utf-8")
            if not text.lstrip().startswith("{"):
                text = next(line[5:] for line in text.splitlines()
                            if line.startswith("data:") and ('"result"' in line or '"error"' in line))
            data = json.loads(text)
            result = data.get("result")
            if data.get("error") or result.get("isError"):
                limited = re.search(r"rate.?limit|\b429\b", json.dumps(data), re.I)
                raise ToolError("provider_rate_limit" if limited else "provider_failed", "Exa did not return results.")
            text = "\n".join(part["text"] for part in result["content"] if part.get("type") == "text")
        except (AttributeError, KeyError, RecursionError, StopIteration, TypeError, ValueError):
            raise ToolError("provider_response", "Exa returned an invalid response.") from None
        hits = []
        for block in re.split(r"\n---\n\s*(?=Title: )", text):
            head, _, highlights = block.partition("\nHighlights:")
            fields = dict(re.findall(r"^(Title|URL|Published): (.*)$", head, re.M))
            if fields.get("URL"):
                hits.append(Hit(fields["URL"].strip(), clean(fields.get("Title", ""))[:180], clean(highlights)[:450],
                                safe_date(fields.get("Published", "").strip())))
        if not hits and "URL: " in text:
            raise ToolError("provider_response", "Exa returned an invalid response.")
        return hits[:count]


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
    blocks = {"article", "main", "section", "div", "p", "li", "tr", "br", "h1", "h2", "h3", "h4", "blockquote"}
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


def relevant_passage(text, query_terms):
    blocks = []
    for line in text.splitlines():
        line = clean(line)
        if len(line) < 24:
            continue
        words = line.split()
        for index in range(0, len(words), 65):
            passage = " ".join(words[index:index + 90])[:720]
            score = len(terms(passage) & query_terms)
            blocks.append((score, passage))
    if not blocks:
        return ""
    blocks.sort(key=lambda block: -block[0])
    first_score, first = blocks[0]
    extra = next((part for score, part in blocks[1:] if score >= max(1, first_score - 1)
                  and not set(part.split()[:12]).issubset(first.split())), "")
    return (first + ("\n" + extra if extra else ""))[:1050]


def source_id(url):
    return "W" + sha256(url.encode()).hexdigest()[:12]


def extract_page(url, response, query_terms):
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
    passage = relevant_passage(text, query_terms)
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


class FetchBudget:
    def __init__(self, settings, deadline):
        self.settings, self.deadline = settings, deadline
        self.count = 0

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
            if self.count >= self.settings.max_fetches:
                raise ToolError("fetch_budget", "The public page request budget was exhausted.")
            if time.monotonic() >= self.deadline:
                raise ToolError("timeout", "The web lookup deadline expired.")
            self.count += 1
            reply = transport.request(url, deadline=self.next_deadline(), cancel=cancel, limit=self.settings.page_bytes,
                                      media=MEDIA)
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
    def __init__(self, config, *, provider=None, transport=None, clock=None, system_one=None):
        try:
            self.settings = SearchSettings.model_validate(config.search)
        except ValidationError:
            raise JarvisError("Check the [search] provider and budget settings in TOML.") from None
        self.name = resolve_provider(self.settings.provider)
        self.clock = clock or (lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
        self.transport = transport or PublicHTTP()
        self.provider = provider
        self.system_one = system_one
        if provider is None and self.name == "brave":
            self.provider = BraveSearch(self.transport)
        elif provider is None and self.name == "exa":
            self.provider = ExaSearch(self.transport)
        elif provider is None and self.name == "fixture":
            try:
                data = json.loads((config.fixtures_dir / self.settings.fixture_file).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                raise JarvisError("The configured web search fixture could not be read.") from None
            self.provider = self.transport = FixtureWeb(data)
            self.clock = clock or (lambda: data["retrieved_at"])

    def lookup(self, queries, cancel=None, *, system_one=None, on_event=None, task_id=None, run_id=None):
        check_cancel(cancel)
        if self.provider is None:
            return Lookup("unavailable", self.name, issues=("provider_disabled",))
        if len(queries) > self.settings.max_queries:
            raise ToolError("query_budget", "Supply fewer public queries for this search configuration.")
        active_sys1 = system_one if system_one is not None else self.system_one
        if active_sys1 is not None:
            from .system_one import screen_private_query
            for query in queries:
                screen = screen_private_query(
                    query,
                    active_sys1,
                    on_event=on_event,
                    task_id=task_id,
                    run_id=run_id,
                )
                if screen.blocked:
                    raise ToolError(
                        "private_query",
                        "System One privacy gate blocked this query as potentially private or confidential.",
                    )
        started = time.monotonic()
        budget = FetchBudget(self.settings, started + self.settings.timeout_seconds)
        hits, issues, sources = {}, [], {}
        query_terms = terms(" ".join(queries))
        attempted = succeeded = 0
        for query in queries:
            if time.monotonic() >= budget.deadline:
                issues.append("timeout")
                break
            attempted += 1
            try:
                found = self.provider.search(query, count=self.settings.results_per_query,
                                             deadline=budget.next_deadline(), cancel=cancel)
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
        for url in diverse + repeated:
            if budget.count >= self.settings.max_fetches or time.monotonic() >= budget.deadline:
                if time.monotonic() >= budget.deadline:
                    issues.append("timeout")
                break
            hit = hits[url]
            fetched_url = url
            try:
                fetched_url, response = budget.fetch(url, self.transport, cancel)
                fetched_url, title, passage, dates = extract_page(fetched_url, response, query_terms)
                source = Source(source_id(fetched_url), fetched_url, title or hit.title, "page", self.clock(),
                                passage, **dates)
            except ToolError as exc:
                if exc.code == "canceled":
                    raise
                issues.append(exc.code)
                # Retain index text only when the destination was reachable or the page returned unsupported content.
                if exc.code not in {"page_unavailable", "thin_page", "unsupported_page", "response_limit",
                                    "unsupported_encoding"} or not hit.snippet:
                    continue
                source = Source(source_id(fetched_url), fetched_url, hit.title, "snippet", self.clock(), hit.snippet,
                                index_date=hit.index_date)
            if source.id not in sources or source.kind == "page":
                sources[source.id] = source
        check_cancel(cancel)
        status = "unavailable" if not succeeded else "partial" if issues or not sources else "ok"
        return Lookup(status, self.name, attempted, budget.count, round((time.monotonic() - started) * 1000, 2),
                      tuple(sources.values()), tuple(dict.fromkeys(issues)))
