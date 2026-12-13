"""Content waiting for approval, as objects the user can edit: code diffs, email drafts, CSV rows and plans.

An artifact is JSON: {"kind", "name", "items", ...}. Every item holds text fields, and FIELDS names the ones the user
may change. A "note" says what else happens on approval. The answer to an approval carries only the difference:

    {"left_out": [1], "edits": {"0": {"subject": "Hello"}}}

The run that asked applies it to its own copy with revise(), so nothing but these changes crosses over, and a run
that stops after the answer applies the same changes when it resumes.

Strict import boundary: this module must never import PySide6 or any GUI toolkit.
"""

import json
import re

from pydantic import ValidationError

from .tool_schema import EmailDraftCreate, ToolError, validate_arguments

FIELDS = {"diff": ("after",), "emails": ("to", "cc", "bcc", "subject", "body"), "plan": ("arguments",)}
MAX_CELL = 12288
NAMES = {"diff": ("file", "files"), "emails": ("email", "emails"), "table": ("row", "rows"),
         "plan": ("step", "steps")}


def emails(drafts):
    """EmailDraftCreate objects as one batch."""
    return {"kind": "emails", "name": "Fastmail Drafts", "items": [
        {"to": ", ".join(draft.to), "cc": ", ".join(draft.cc), "bcc": ", ".join(draft.bcc),
         "subject": draft.subject, "body": draft.body} for draft in drafts]}


def table(name, columns, rows, *, editable=True):
    """CSV rows. With editable=False the user can only leave rows out."""
    return {"kind": "table", "name": name, "columns": list(columns), "editable": editable,
            "items": [{column: str(row.get(column, "") or "") for column in columns} for row in rows]}


def plan(summary, steps):
    """The steps Jarvis wants to run, each with the exact arguments its tool gets."""
    return {"kind": "plan", "name": "Plan", "note": summary + "\n\nJarvis only reads until you approve this plan.",
            "items": [{"purpose": step["purpose"], "tool": step["tool"],
                       "arguments": json.dumps(step["arguments"], ensure_ascii=False, indent=2)} for step in steps]}


def editable_fields(artifact):
    if artifact["kind"] == "table":
        return tuple(artifact["columns"]) if artifact["editable"] else ()
    return FIELDS[artifact["kind"]]


def unit(artifact, count):
    return f"{count} {NAMES[artifact['kind']][count != 1]}"


def addresses(text):
    return [part for part in re.split(r"[,;\s]+", text) if part]


def email_draft(fields, fmt):
    """Build and check one draft from its text fields."""
    return EmailDraftCreate.model_validate({
        "to": addresses(fields["to"]), "cc": addresses(fields["cc"]), "bcc": addresses(fields["bcc"]),
        "subject": fields["subject"], "body": fields["body"], "format": fmt})


def revise(artifact, changes):
    """Check the user's changes and return {index: changed fields} for every item that stays."""
    items, allowed = artifact["items"], editable_fields(artifact)
    changes = changes or {}
    left_out = set(changes.get("left_out", ()))
    edits = {int(index): fields for index, fields in changes.get("edits", {}).items()}
    if not all(0 <= index < len(items) for index in left_out | set(edits)):
        raise ToolError("invalid_changes", "The changes do not match what is waiting for approval.")
    kept = {index: edits.get(index, {}) for index in range(len(items)) if index not in left_out}
    if items and not kept:
        raise ToolError("nothing_selected", "Nothing is selected. Select at least one item, or reject the request.")
    for index, fields in kept.items():
        item = items[index]
        for field, value in fields.items():
            if field not in allowed or not isinstance(value, str) or "\0" in value:
                raise ToolError("invalid_changes", "That part of the request cannot be changed.")
        if not fields:
            continue
        if artifact["kind"] == "emails":
            try:
                email_draft({**item, **fields}, "text")
            except ValidationError as exc:
                part = str(exc.errors()[0]["loc"][0])
                raise ToolError("invalid_changes", f"Email {index + 1}: check the {part} field.") from None
        elif artifact["kind"] == "diff":
            if item["change"] == "delete":
                raise ToolError("invalid_changes", f"{item['path']} is being deleted, so it has no text to change.")
            if len(fields["after"].encode("utf-8")) > 128 * 1024:
                raise ToolError("invalid_changes", f"{item['path']} is larger than 128 KiB.")
        elif artifact["kind"] == "plan":
            try:
                validate_arguments(item["tool"], fields["arguments"])
            except ToolError as exc:
                raise ToolError("invalid_changes", f"Step {index + 1}: {exc}") from None
        elif any(len(value) > MAX_CELL for value in fields.values()):
            raise ToolError("invalid_changes", f"Row {index + 1} has a value that is too long.")
    return kept


def revise_rows(artifact, rows, changes):
    """The rows that stay, with the user's edits. Columns the artifact does not show are kept."""
    return [{**rows[index], **fields} for index, fields in revise(artifact, changes).items()]


def revise_drafts(drafts, changes):
    """The drafts that stay, by their position in drafts."""
    artifact = emails(drafts)
    return {index: email_draft({**artifact["items"][index], **fields}, drafts[index].format) if fields
            else drafts[index] for index, fields in revise(artifact, changes).items()}


def change_note(artifact, changes):
    """Say what the user changed, or return an empty string."""
    left_out, edited = len((changes or {}).get("left_out", ())), len((changes or {}).get("edits", {}))
    parts = ([f"left out {unit(artifact, left_out)}"] if left_out else []) + (
        [f"changed {unit(artifact, edited)}"] if edited else [])
    return f"You {' and '.join(parts)}." if parts else ""
