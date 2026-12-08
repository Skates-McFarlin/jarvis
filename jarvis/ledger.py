"""Relational, project-scoped contact identities and historical outreach events."""

import re
import sqlite3
from datetime import date
from typing import Annotated, Literal

from pydantic import Field, StringConstraints, ValidationError, field_validator

from .config import JarvisError
from .tool_schema import Strict, strict_json


SCHEMA = """
CREATE TABLE IF NOT EXISTS organizations (
    project TEXT NOT NULL REFERENCES projects(name), domain TEXT NOT NULL, name TEXT NOT NULL,
    source TEXT NOT NULL, PRIMARY KEY(project,domain)
);
CREATE TABLE IF NOT EXISTS contacts (
    project TEXT NOT NULL, email TEXT NOT NULL, domain TEXT NOT NULL, name TEXT NOT NULL,
    role TEXT NOT NULL, source TEXT NOT NULL, PRIMARY KEY(project,email),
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
"""

LABEL = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120,
                                         pattern=r"^[^\x00-\x1f\x7f-\x9f]+$")]
NOTE = Annotated[str, StringConstraints(strip_whitespace=True, max_length=450,
                                        pattern=r"^[^\x00-\x1f\x7f-\x9f]*$")]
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
                    inserted += 1
                counts[label] = {"inserted": inserted, "duplicates": duplicates}
        return counts

    def lookup(self, db, email):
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
        sibling = db.execute("""SELECT c.email,e.event_key,e.kind,e.day,e.source FROM contacts c
            JOIN outreach_events e USING(project,email) WHERE c.project=? AND c.domain=? AND c.email<>?
            ORDER BY (e.kind='do_not_contact') DESC,e.day DESC,e.id DESC LIMIT 1""",
                             (project, contact["domain"], email)).fetchone()
        status = current["kind"] if current else "new"
        if status == "new" and sibling:
            disposition = "organization_already_contacted"
        else:
            disposition = {"new": "intro", "replied": "reply", "contacted": "already_contacted",
                           "bounced": "invalid_address", "do_not_contact": "opted_out"}[status]
        return {"contact": contact, "status": status, "status_source": current, "history": history,
                "organization_history_match": dict(sibling) if sibling else None, "disposition": disposition}
