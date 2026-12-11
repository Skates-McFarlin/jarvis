"""Collect organisations and their public contact addresses from web search results.

Jarvis does this without the model: it runs one public search, then opens each organisation's home page and one
contact or about page, and reads the site name and the email addresses published there. It asks each site for one
page at a time and skips pages that the site's robots.txt disallows.
"""

import re
import time
from dataclasses import dataclass, field
from datetime import date
from email.message import Message
from html.parser import HTMLParser
from urllib.parse import unquote, urljoin, urlsplit

from .lists import FREEMAIL, site_domain, valid_email
from .public_http import check_cancel, public_url
from .tool_schema import ToolError
from .web_search import MEDIA, REDIRECTS, clean

COLUMNS = ("organization", "domain", "email", "email_type", "website", "source_url", "found_on")
TOTAL_SECONDS = 120
SEARCH_RESULTS = 20
ROBOTS_BYTES = 65536
AGENT = "jarvis"
# Directories, maps, social networks and review sites list businesses but are not the businesses themselves.
DIRECTORIES = frozenset({
    "google.com", "goo.gl", "bing.com", "yahoo.com", "duckduckgo.com", "facebook.com", "instagram.com", "x.com",
    "twitter.com", "linkedin.com", "tiktok.com", "youtube.com", "pinterest.com", "reddit.com", "wikipedia.org",
    "yelp.com", "yelp.co.uk", "tripadvisor.com", "tripadvisor.co.uk", "yell.com", "yellowpages.com",
    "foursquare.com", "trustpilot.com", "thomsonlocal.com", "cylex-uk.co.uk", "ubereats.com", "deliveroo.co.uk",
    "just-eat.co.uk", "doordash.com", "grubhub.com", "opentable.com", "opentable.co.uk", "timeout.com",
    "apple.com", "medium.com", "quora.com", "glassdoor.com", "indeed.com", "companieshouse.gov.uk",
    "find-and-update.company-information.service.gov.uk", "bbb.org", "mapquest.com", "waze.com",
})
CONTACT_LINK = re.compile(r"contact|about|get[-_ ]in[-_ ]touch|find[-_ ]us|kontakt|enquir|reach[-_ ]us|team", re.I)
TEXT_EMAIL = re.compile(r"[A-Za-z0-9._%+-]{1,64}@(?:[A-Za-z0-9-]{1,63}\.)+[A-Za-z]{2,24}")
GENERAL = frozenset({
    "info", "hello", "hi", "contact", "contactus", "enquiries", "enquiry", "inquiries", "inquiry", "sales", "office",
    "admin", "team", "mail", "support", "bookings", "booking", "reservations", "orders", "shop", "studio", "help",
    "general", "reception", "events", "press", "marketing", "accounts", "service", "customerservice",
})
NOT_A_MAILBOX = re.compile(r"^(?:no-?reply|do-?not-?reply|mailer-daemon|postmaster|abuse|you|your|name|email|user|"
                           r"example|someone|username|firstname|first\.last)$|\.(?:png|jpe?g|gif|svg|webp)$", re.I)
PLACEHOLDER_DOMAINS = frozenset({"example.com", "example.org", "example.net", "domain.com", "email.com",
                                 "yourdomain.com", "sentry.io", "wixpress.com", "sentry-next.wixpress.com"})


@dataclass
class Page:
    title: str = ""
    site_name: str = ""
    links: list = field(default_factory=list)
    emails: list = field(default_factory=list)


class PageScan(HTMLParser):
    """Reads the whole page, footer included, since that is where contact details usually are."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.page = Page()
        self.text, self.title, self.link, self.skip = [], [], None, 0
        self.in_title = False

    def handle_starttag(self, tag, attrs):
        attrs = {key: value or "" for key, value in attrs}
        if tag in {"script", "style", "template", "noscript", "svg"}:
            self.skip += 1
        elif tag == "title":
            self.in_title = True
        elif tag == "meta":
            key = (attrs.get("property") or attrs.get("name") or "").lower()
            if key in {"og:site_name", "application-name"} and attrs.get("content") and not self.page.site_name:
                self.page.site_name = clean(attrs["content"])[:120]
        elif tag == "a" and attrs.get("href"):
            href = attrs["href"].strip()
            if href.lower().startswith("mailto:"):
                address = unquote(href[7:].partition("?")[0]).split(",")[0]
                self.page.emails.append(address)
            self.link = [href, []]

    def handle_endtag(self, tag):
        if tag in {"script", "style", "template", "noscript", "svg"} and self.skip:
            self.skip -= 1
        elif tag == "title":
            self.in_title = False
        elif tag == "a" and self.link is not None:
            self.page.links.append((self.link[0], clean(" ".join(self.link[1]))))
            self.link = None

    def handle_data(self, data):
        if self.skip:
            return
        if self.in_title:
            self.title.append(data)
        self.text.append(data)
        if self.link is not None:
            self.link[1].append(data)

    def result(self):
        self.page.title = clean("".join(self.title))[:180]
        self.page.emails.extend(TEXT_EMAIL.findall(" ".join(self.text)))
        return self.page


def scan_page(body, content_type):
    header = Message()
    header["Content-Type"] = content_type or "text/html"
    try:
        text = body.decode(header.get_content_charset() or "utf-8", errors="replace")
    except LookupError:
        text = body.decode("utf-8", errors="replace")
    if header.get_content_type() == "text/plain":
        return Page(emails=TEXT_EMAIL.findall(text))
    parser = PageScan()
    parser.feed(text)
    parser.close()
    return parser.result()


def robots_rules(text):
    """Disallow and allow path prefixes that apply to Jarvis, from the * group or a Jarvis group."""
    groups, agents, rules, in_rules = [], [], [], False
    for raw in text.splitlines():
        line = raw.partition("#")[0].strip()
        if ":" not in line:
            continue
        key, _, value = line.partition(":")
        key, value = key.strip().lower(), value.strip()
        if key == "user-agent":
            if in_rules:
                groups.append((agents, rules))
                agents, rules, in_rules = [], [], False
            agents.append(value.lower())
        elif key in {"allow", "disallow"}:
            in_rules = True
            rules.append((key == "allow", value))
    groups.append((agents, rules))
    named = [rules for agents, rules in groups if any(AGENT in agent for agent in agents)]
    chosen = named or [rules for agents, rules in groups if "*" in agents]
    return [rule for rules in chosen for rule in rules]


def robots_allows(rules, path):
    """Longest matching prefix wins; an empty Disallow allows everything. Wildcards are treated literally."""
    best, allowed = -1, True
    for allow, prefix in rules:
        if prefix and path.startswith(prefix.rstrip("*").rstrip("$")) and len(prefix) > best:
            best, allowed = len(prefix), allow
    return allowed


def email_type(address):
    local = address.partition("@")[0].replace(".", "").replace("-", "").replace("_", "")
    return "general" if local in GENERAL else "named"


def site_addresses(found, domain):
    """Addresses on the site's own domain. A site that shows none may use a personal mailbox, so keep those."""
    clean_list = []
    for value in found:
        address = valid_email(value)
        if not address:
            continue
        local, _, host = address.partition("@")
        if NOT_A_MAILBOX.search(local) or host in PLACEHOLDER_DOMAINS or NOT_A_MAILBOX.search(address):
            continue
        if address not in clean_list:
            clean_list.append(address)
    own = [address for address in clean_list if site_domain(address) == domain]
    return own or [address for address in clean_list if site_domain(address) in FREEMAIL]


def organisation(page, hit_title, domain):
    if page.site_name:
        return page.site_name
    for title in (page.title, hit_title):
        name = re.split(r"\s+[|–—·•:]\s+|\s+-\s+", title or "")[0].strip()
        if 2 <= len(name) <= 80 and name.lower() not in {"home", "welcome", "homepage"}:
            return name
    return domain


class Collector:
    def __init__(self, web, *, clock=time.monotonic, today=None, total_seconds=TOTAL_SECONDS):
        self.web, self.clock = web, clock
        self.today = today or date.today().isoformat()
        self.total_seconds = total_seconds
        self.robots = {}
        self.requests = 0

    def deadline(self):
        return min(self.ends, self.clock() + self.web.settings.request_seconds)

    def get(self, url, cancel, media=MEDIA, limit=None):
        """Fetch a public page, following up to three redirects. Returns (final url, reply) or None."""
        seen = set()
        for _ in range(4):
            check_cancel(cancel)
            url = public_url(url)
            if url in seen or self.clock() >= self.ends:
                return None
            seen.add(url)
            self.requests += 1
            reply = self.web.transport.request(url, deadline=self.deadline(), cancel=cancel,
                                               limit=limit or self.web.settings.page_bytes, media=media)
            if reply.status == 200:
                return url, reply
            location = reply.headers.get("Location")
            if reply.status not in REDIRECTS or not location:
                return None
            next_url = urljoin(url, location)
            if url.startswith("https:") and not next_url.startswith("https:"):
                return None
            url = next_url
        return None

    def allowed(self, url, cancel):
        parts = urlsplit(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        if origin not in self.robots:
            rules = []
            try:
                fetched = self.get(origin + "/robots.txt", cancel, media=("text/plain",), limit=ROBOTS_BYTES)
                if fetched is not None:
                    rules = robots_rules(fetched[1].body.decode("utf-8", errors="replace"))
            except ToolError as exc:
                if exc.code == "canceled":
                    raise
            self.robots[origin] = rules
        return robots_allows(self.robots[origin], parts.path or "/")

    def page(self, url, cancel):
        if not self.allowed(url, cancel):
            return None, None
        try:
            fetched = self.get(url, cancel)
        except ToolError as exc:
            if exc.code == "canceled":
                raise
            return None, None
        if fetched is None:
            return None, None
        final, reply = fetched
        return final, scan_page(reply.body, reply.headers.get("Content-Type", ""))

    def collect(self, query, limit, cancel=None):
        """Return (rows, counts) for up to limit organisations found by one public search."""
        self.ends = self.clock() + self.total_seconds
        hits = self.web.provider.search(query, count=SEARCH_RESULTS, deadline=self.deadline(), cancel=cancel)
        sites = {}
        for hit in hits:
            try:
                url = public_url(hit.url)
            except ToolError:
                continue
            domain = site_domain(url)
            if domain and domain not in DIRECTORIES and domain not in sites:
                sites[domain] = hit
        counts = {"results": len(hits), "sites": 0, "with_address": 0, "unreached": 0, "skipped_directories":
                  len({site_domain(hit.url) for hit in hits} & DIRECTORIES)}
        rows = []
        for domain, hit in list(sites.items())[:limit]:
            if self.clock() >= self.ends:
                counts["unreached"] += 1
                continue
            counts["sites"] += 1
            parts = urlsplit(public_url(hit.url))
            home_url = f"{parts.scheme}://{parts.netloc}/"
            final, home = self.page(home_url, cancel)
            if home is None and hit.url.rstrip("/") != home_url.rstrip("/"):
                final, home = self.page(hit.url, cancel)
            if home is None:
                counts["unreached"] += 1
                rows.append(self.row(organisation(Page(), hit.title, domain), domain, "", home_url, hit.url))
                continue
            found, source = list(home.emails), final
            contact = next((urljoin(final, href) for href, text in home.links
                            if CONTACT_LINK.search(href + " " + text)
                            and site_domain(urljoin(final, href)) == domain
                            and urljoin(final, href).rstrip("/") != final.rstrip("/")), None)
            if contact is not None and self.clock() < self.ends:
                contact_final, contact_page = self.page(contact, cancel)
                if contact_page is not None:
                    found.extend(contact_page.emails)
                    if site_addresses(contact_page.emails, domain):
                        source = contact_final
            name = organisation(home, hit.title, domain)
            addresses = site_addresses(found, domain)
            if addresses:
                counts["with_address"] += 1
            for address in addresses or [""]:
                rows.append(self.row(name, domain, address, home_url, source))
        return rows, counts

    def row(self, name, domain, address, website, source):
        return {"organization": name, "domain": domain, "email": address,
                "email_type": email_type(address) if address else "", "website": website,
                "source_url": source, "found_on": self.today}
