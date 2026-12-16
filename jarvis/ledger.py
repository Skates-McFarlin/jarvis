"""Relational, project-scoped contact identities and historical outreach events.

Each organization and contact links to its entity (see entities.py), found by its domain or email.
"""

import hashlib
import json
import re
import sqlite3
from dataclasses import dataclass
from datetime import date
from typing import Annotated, Literal

from pydantic import Field, StringConstraints, ValidationError, field_validator

from .config import JarvisError
from .entities import ensure_entities, link_ledger_row
from .lists import EMAIL, FREEMAIL
from .tool_schema import Strict, ToolError, strict_json


SCHEMA = """
CREATE TABLE IF NOT EXISTS organizations (
    project TEXT NOT NULL REFERENCES projects(name), domain TEXT NOT NULL, name TEXT NOT NULL,
    source TEXT NOT NULL, entity_id INTEGER REFERENCES entities(id), PRIMARY KEY(project,domain)
);
CREATE TABLE IF NOT EXISTS contacts (
    project TEXT NOT NULL, email TEXT NOT NULL, domain TEXT NOT NULL, name TEXT NOT NULL,
    role TEXT NOT NULL, source TEXT NOT NULL, entity_id INTEGER REFERENCES entities(id), PRIMARY KEY(project,email),
    FOREIGN KEY(project,domain) REFERENCES organizations(project,domain)
);
CREATE INDEX IF NOT EXISTS contacts_domain ON contacts(project,domain,email);
CREATE TABLE IF NOT EXISTS outreach_events (
    id INTEGER PRIMARY KEY, project TEXT NOT NULL, event_key TEXT NOT NULL, email TEXT NOT NULL,
    day TEXT NOT NULL, kind TEXT NOT NULL CHECK(kind IN ('contacted','replied','bounced','do_not_contact')),
    note TEXT NOT NULL, source TEXT NOT NULL, UNIQUE(project,event_key),
    FOREIGN KEY(project,email) REFERENCES contacts(project,email)
);
CREATE INDEX IF NOT EXISTS outreach_history ON outreach_events(project,email,day,id);
CREATE TABLE IF NOT EXISTS outreach_drafts (
    project TEXT NOT NULL, email TEXT NOT NULL, domain TEXT NOT NULL, draft_key TEXT NOT NULL,
    day TEXT NOT NULL, source TEXT NOT NULL, PRIMARY KEY(project,email,draft_key)
);
CREATE INDEX IF NOT EXISTS outreach_drafts_domain ON outreach_drafts(project,domain,email);
"""

LABEL = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120,
                                         pattern=r"^[^\x00-\x1f\x7f-\x9f]+$")]
NOTE = Annotated[str, StringConstraints(strip_whitespace=True, max_length=450,
                                        pattern=r"^[^\x00-\x1f\x7f-\x9f]*$")]
# Ledger results that mean the address must not get an email, and how to say so.
BLOCKED = {"opted_out": "opted out", "invalid_address": "bounced", "already_contacted": "already contacted",
           "organization_already_contacted": "organization already contacted"}
UNCHECKED = "address the ledger cannot check"
DOMAIN_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\Z", re.ASCII)
EMAIL_LOCAL = re.compile(r"[a-z0-9.!#$%&'*+/=?^_`{|}~-]{1,64}\Z", re.ASCII)


def domain_key(value):
    value = value.strip().lower().removesuffix(".")
    parts = value.split(".")
    if len(parts) < 2 or len(value) > 253 or not all(DOMAIN_LABEL.fullmatch(part) for part in parts):
        raise ValueError("Use an ASCII DNS domain.")
    return value


def email_key(value):
    local, at, domain = value.strip().lower().partition("@")
    if (not at or not EMAIL_LOCAL.fullmatch(local) or local.startswith(".") or local.endswith(".")
            or ".." in local):
        raise ValueError("Use an email address with an ASCII local part and DNS domain.")
    return f"{local}@{domain_key(domain)}"


class ContactBlocked(ToolError):
    """The ledger does not allow an email. reason is how to say why."""

    def __init__(self, reason):
        super().__init__("contact_blocked", f"The email was not saved because of the outreach ledger: {reason}.")
        self.reason = reason


@dataclass(frozen=True)
class OutreachDraft:
    """Marks an email draft as outreach, so it follows the outreach rules and is recorded under key.

    own holds the keys of earlier drafts that belong to the same piece of work and do not block this one.
    """

    key: str
    source: str
    own: frozenset = frozenset()


def outreach_key(task_id, kind, subject):
    """Identifies one piece of outreach in a chat, such as a list, whose drafts do not block each other."""
    return f"{task_id}-{kind}-" + hashlib.sha256(json.dumps(subject).encode("utf-8")).hexdigest()[:40]


class Organization(Strict):
    domain: LABEL
    name: LABEL
    source: LABEL

    _normalize = field_validator("domain")(domain_key)


class Contact(Strict):
    email: Annotated[str, StringConstraints(max_length=318)]
    domain: LABEL
    name: LABEL
    role: LABEL
    source: LABEL

    _normalize_email = field_validator("email")(email_key)
    _normalize_domain = field_validator("domain")(domain_key)


class Event(Strict):
    event_key: Annotated[str, StringConstraints(pattern=r"^[a-zA-Z0-9_-]{1,64}$")]
    email: Annotated[str, StringConstraints(max_length=318)]
    day: Annotated[str, StringConstraints(pattern=r"^\d{4}-\d{2}-\d{2}$")]
    kind: Literal["contacted", "replied", "bounced", "do_not_contact"]
    note: NOTE
    source: LABEL

    _normalize = field_validator("email")(email_key)

    @field_validator("day")
    @classmethod
    def calendar_day(cls, value):
        return date.fromisoformat(value).isoformat()


class Batch(Strict):
    organizations: list[Organization] = Field(default_factory=list)
    contacts: list[Contact] = Field(default_factory=list)
    events: list[Event] = Field(default_factory=list)


class Ledger:
    def __init__(self, state):
        self.state = state
        with state.transaction() as db:
            db.executescript(SCHEMA)
        with state.transaction("BEGIN IMMEDIATE") as db:
            ensure_entities(db)

    def import_json(self, text):
        try:
            batch = Batch.model_validate(strict_json(text))
        except ValidationError as exc:
            locations = [".".join(map(str, error["loc"])) for error in exc.errors(include_input=False)]
            raise JarvisError("Invalid ledger fields: " + ", ".join(locations[:5])) from None
        counts = {}
        project = self.state.project
        with self.state.transaction("BEGIN IMMEDIATE") as db:
            for label, table, key, fields in (
                ("organizations", "organizations", "domain", ("domain", "name", "source")),
                ("contacts", "contacts", "email", ("email", "domain", "name", "role", "source")),
                ("events", "outreach_events", "event_key", ("event_key", "email", "day", "kind", "note", "source")),
            ):
                inserted = duplicates = 0
                for item in getattr(batch, label):
                    values = tuple(getattr(item, name) for name in fields)
                    prior = db.execute(f"SELECT {','.join(fields)} FROM {table} WHERE project=? AND {key}=?",
                                       (project, getattr(item, key))).fetchone()
                    if prior is not None:
                        identity = [index for index, field in enumerate(fields) if field != "source" or label == "events"]
                        if any(prior[index] != values[index] for index in identity):
                            raise JarvisError(f"Ledger conflict for {key} {getattr(item, key)}.")
                        duplicates += 1
                        continue
                    try:
                        db.execute(f"INSERT INTO {table}(project,{','.join(fields)}) "
                                   f"VALUES({','.join('?' for _ in range(len(values) + 1))})", (project, *values))
                    except sqlite3.IntegrityError as exc:
                        if exc.sqlite_errorname == "SQLITE_CONSTRAINT_FOREIGNKEY":
                            raise JarvisError(f"Missing organization or contact for {key} {getattr(item, key)}.") from None
                        raise
                    if table in {"organizations", "contacts"}:
                        link_ledger_row(db, project, table, getattr(item, key), item.name)
                    inserted += 1
                counts[label] = {"inserted": inserted, "duplicates": duplicates}
        return counts

    def record_draft(self, db, draft_key, addresses, source):
        """Remember who a saved draft is for. It is kept apart from events, because nothing was sent."""
        rows = []
        for address in addresses:
            email = email_key(address)
            rows.append((self.state.project, email, email.partition("@")[2], draft_key, date.today().isoformat(), source))
        db.executemany("INSERT OR IGNORE INTO outreach_drafts(project,email,domain,draft_key,day,source) "
                       "VALUES(?,?,?,?,?,?)", rows)

    def check_draft(self, db, original, final, outreach=None):
        """Raise ContactBlocked when the ledger does not allow this email draft. Every draft passes through here.

        Outreach follows all the rules. Any other email is refused only when a recipient opted out or bounced, because
        earlier contact is no reason to stop everyday mail. original is the draft before the user's changes.
        """
        def people(draft):
            return [address.strip().lower() for address in (*draft.to, *draft.cc, *draft.bcc)]

        if outreach is None:
            reason = next(filter(None, (self._stopped(db, address) for address in people(final))), None)
        else:
            # A changed recipient is new to this work, so a draft the same work already saved for them counts.
            added = set(people(final)) - set(people(original))
            reason = self.refusal(db, people(final), outreach.own) or (
                BLOCKED["already_contacted"] if any(self._drafts(db, email_key(address), ()) for address in added) else None)
        if reason:
            raise ContactBlocked(reason)

    def _stopped(self, db, address):
        """Why this person must not get any email, or None."""
        try:
            email = email_key(address)
        except ValueError:
            # The ledger holds only plain addresses, so look for one inside a form such as <name@example.com>.
            found = EMAIL.search(address)
            if found is None:
                return None
            email = found.group()
        kinds = [row["kind"] for row in db.execute(
            "SELECT kind FROM outreach_events WHERE project=? AND email=? ORDER BY day DESC,id DESC",
            (self.state.project, email))]
        if "do_not_contact" in kinds:
            return BLOCKED["opted_out"]
        return BLOCKED["invalid_address"] if kinds[:1] == ["bounced"] else None

    def _organization_history(self, db, domain, email, ignore):
        """The event or draft that counts most for anyone else at this domain, or None."""
        if domain in FREEMAIL:
            return None
        project = self.state.project
        event = db.execute("""SELECT c.email,e.event_key,e.kind,e.day,e.source FROM contacts c
            JOIN outreach_events e USING(project,email) WHERE c.project=? AND c.domain=? AND c.email<>?
            ORDER BY (e.kind='do_not_contact') DESC,e.day DESC,e.id DESC LIMIT 1""",
                           (project, domain, email)).fetchone()
        if event is not None:
            return dict(event)
        return next(({"email": row["email"], "event_key": row["draft_key"], "kind": "draft_created", "day": row["day"],
                      "source": row["source"]} for row in db.execute(
                          "SELECT * FROM outreach_drafts WHERE project=? AND domain=? AND email<>? ORDER BY day DESC",
                          (project, domain, email)) if row["draft_key"] not in ignore), None)

    def _drafts(self, db, email, ignore):
        return [dict(row) for row in db.execute("""SELECT draft_key,day,source FROM outreach_drafts
            WHERE project=? AND email=? ORDER BY day DESC""", (self.state.project, email))
                if row["draft_key"] not in ignore]

    def disposition(self, db, email, ignore=frozenset()):
        """Like the disposition from lookup, but also for an address that is not a contact yet.

        ignore holds the keys of drafts that do not count, such as those of the run that is asking.
        """
        email = email_key(email)
        if db.execute("SELECT 1 FROM contacts WHERE project=? AND email=?", (self.state.project, email)).fetchone():
            return self.lookup(db, email, ignore)["disposition"]
        if self._drafts(db, email, ignore):
            return "already_contacted"
        known = self._organization_history(db, email.partition("@")[2], email, ignore)
        return "organization_already_contacted" if known else "intro"

    def refusal(self, db, addresses, ignore=frozenset()):
        """Why an email to these addresses is not allowed, from the first one that is blocked, or None."""
        for address in addresses:
            try:
                reason = BLOCKED.get(self.disposition(db, address, ignore))
            except ValueError:
                reason = UNCHECKED
            if reason:
                return reason
        return None

    def lookup(self, db, email, ignore=frozenset()):
        project = self.state.project
        email = email_key(email)
        row = db.execute("""SELECT c.email,c.name,c.role,c.domain,c.source,o.name AS organization,
            o.source AS organization_source FROM contacts c JOIN organizations o USING(project,domain)
            WHERE c.project=? AND c.email=?""", (project, email)).fetchone()
        if row is None:
            raise JarvisError(f"No contact found for {email} in project {project}.")
        contact = dict(row)
        history = [dict(event) for event in db.execute("""SELECT event_key,day,kind,note,source FROM outreach_events
            WHERE project=? AND email=? ORDER BY day DESC,id DESC""", (project, email))]
        current = next((event for event in history if event["kind"] == "do_not_contact"), history[0] if history else None)
        drafts = self._drafts(db, email, ignore)
        sibling = self._organization_history(db, contact["domain"], email, ignore)
        status = current["kind"] if current else "new"
        # A draft saved since the last reply still waits to be sent, so another one would repeat it.
        if drafts and (status == "new" or status == "replied" and drafts[0]["day"] >= current["day"]):
            disposition = "already_contacted"
        elif status == "new" and sibling:
            disposition = "organization_already_contacted"
        else:
            disposition = {"new": "intro", "replied": "reply", "contacted": "already_contacted",
                           "bounced": "invalid_address", "do_not_contact": "opted_out"}[status]
        return {"contact": contact, "status": status, "status_source": current, "history": history, "drafts": drafts,
                "organization_history_match": sibling, "disposition": disposition}
