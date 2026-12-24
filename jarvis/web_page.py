"""Read one public web page as text, a part at a time.

The address is checked like every other request: only public HTTP(S) hosts, no private networks and a pinned
connection per redirect.
"""

import re
import threading
import time
from collections import OrderedDict
from email.message import Message

from .document_extract import DocumentError, extract_document
from .public_http import check_cancel, public_url
from .tool_schema import ToolError
from .web_search import FetchBudget, PageHTML, SearchSettings, clean

PAGE_MEDIA = ("text/html", "application/xhtml+xml", "text/plain", "text/markdown", "text/x-markdown", "text/csv",
              "application/json", "application/xml", "text/xml", "application/pdf")
MARKUP = ("text/html", "application/xhtml+xml")
PAGE_BYTES = 8 * 1024 * 1024
HTML_BYTES = 2 * 1024 * 1024  # More markup than this takes seconds to parse.
PAGE_SECONDS = 20
# Pages read a moment ago, so that the next part of a long page needs no new request.
CACHE_PAGES, CACHE_SECONDS = 6, 600
_cache: OrderedDict[str, tuple[float, tuple[str, str, str, bool]]] = OrderedDict()
_cache_lock = threading.Lock()


def web_address(value):
    """The address to open. People and models leave out the scheme, and only the fragment names a place on the page."""
    text = str(value or "").strip().strip("<>").partition("#")[0]
    return public_url(text if re.match(r"[a-z][a-z0-9+.-]*:", text, re.I) else f"https://{text}")


def user_named(url, text):
    """True when the user wrote this address in their message, so opening it carries nothing they did not choose."""
    for word in str(text).split():
        # A link in Markdown, brackets or a sentence.
        for piece in re.split(r"[<>()\[\]\"'`]+", word):
            piece = piece.rstrip(",;.!?")
            if "." in piece:
                try:
                    if web_address(piece) == url:
                        return True
                except ToolError:
                    continue
    return False


def part_chars(context):
    """Characters of a page that one tool result can hold in a context of this many tokens."""
    return max(2000, min(12000, int(context) * 3 // 8))


def _text_of(reply):
    """The title and text of a page, and whether its end is missing."""
    header = Message()
    header["Content-Type"] = reply.headers.get("Content-Type", "")
    media = header.get_content_type()
    if media == "application/pdf":
        try:
            passages, _ = extract_document(".pdf", reply.body)
        except DocumentError as exc:
            raise ToolError("unsupported_page", str(exc)) from None
        return "", "\n\n".join(f"[{heading}]\n{body}" for heading, _, body in passages), False
    body = reply.body[:HTML_BYTES] if media in MARKUP else reply.body
    try:
        text = body.decode(header.get_content_charset() or "utf-8", errors="replace")
    except LookupError:
        text = body.decode("utf-8", errors="replace")
    if media not in MARKUP:
        return "", text, len(body) >= PAGE_BYTES
    page = PageHTML()
    page.feed(text)
    page.close()
    lines = (clean(line) for line in "".join(page.body).splitlines())
    return clean("".join(page.title))[:180], "\n".join(line for line in lines if line), len(reply.body) > HTML_BYTES


def _load(url, transport, cancel):
    now = time.monotonic()
    with _cache_lock:
        saved = _cache.get(url)
    if saved is not None and now - saved[0] < CACHE_SECONDS:
        return saved[1]
    settings = SearchSettings(max_fetches=4, request_seconds=15)
    budget = FetchBudget(settings, now + PAGE_SECONDS, media=PAGE_MEDIA, limit=PAGE_BYTES)
    try:
        final, reply = budget.fetch(url, transport, cancel)
    except ToolError as exc:
        if exc.code == "unsupported_page":
            raise ToolError("unsupported_page", "That address is not a page of text. Jarvis reads web pages, plain "
                            "text, JSON, XML and PDF.") from None
        raise
    title, text, cut = _text_of(reply)
    if len(text.strip()) < (40 if title else 1):
        raise ToolError("thin_page", "The page opened but holds almost no text. It may need a sign-in, or build its "
                        "content with scripts, which Jarvis does not run here.")
    found = (final, title, text, cut)
    with _cache_lock:
        _cache[url] = (now, found)
        _cache.move_to_end(url)
        while len(_cache) > CACHE_PAGES:
            _cache.popitem(last=False)
    return found


def read_page(url, part, transport, *, chars, cancel=None):
    """One part of a public page: its address after redirects, title, text and the number of parts."""
    check_cancel(cancel)
    final, title, text, cut = _load(web_address(url), transport, cancel)
    starts = [0]
    while len(text) - starts[-1] > chars:
        end = starts[-1] + chars
        # End a part at a line, or else at a word, when one is near.
        near = text.rfind("\n", end - chars // 4, end)
        near = near if near > 0 else text.rfind(" ", end - chars // 20, end)
        starts.append(near + 1 if near > 0 else end)
    number = int(part or 1)
    if not 1 <= number <= len(starts):
        raise ToolError("invalid_arguments", f"This page has {len(starts)} parts. Ask for one from 1 to {len(starts)}.")
    end = starts[number] if number < len(starts) else len(text)
    result = {"url": final, "title": title, "part": number, "parts": len(starts), "text": text[starts[number - 1]:end].strip()}
    if cut and number == len(starts):
        result["note"] = "The page is longer than Jarvis reads. Its end is missing."
    return result
