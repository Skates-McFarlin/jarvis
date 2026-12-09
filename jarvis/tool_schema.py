"""Jarvis-owned contracts for proposals. All input is treated as untrusted."""

import json
from dataclasses import dataclass
from typing import Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, TypeAdapter, ValidationError


class ToolError(Exception):
    def __init__(self, code, detail):
        super().__init__(detail)
        self.code = code


class Strict(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


Location = Annotated[str, StringConstraints(min_length=1, max_length=240)]
Body = Annotated[str, StringConstraints(min_length=1, max_length=12288)]
Alias = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_-]{0,39}$")]
Intent = Annotated[str, StringConstraints(pattern=r"^[a-zA-Z0-9_-]{1,64}$")]
EmailAddress = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=3, max_length=254, pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$"),
]
intent_schema = TypeAdapter(Intent)


class FileRead(Strict):
    path: Location


class DraftCreate(Strict):
    name: Location
    content: Body


class ClipboardRead(Strict):
    pass


class ClipboardWrite(Strict):
    text: Body


class McpRead(Strict):
    source: Alias


class EmailDraftCreate(Strict):
    to: list[EmailAddress] = Field(default_factory=list, max_length=20)
    cc: list[EmailAddress] = Field(default_factory=list, max_length=20)
    bcc: list[EmailAddress] = Field(default_factory=list, max_length=20)
    subject: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=240)]
    body: Body
    format: Literal["markdown", "text"] = "markdown"


MailQuery = Annotated[str, StringConstraints(strip_whitespace=True, max_length=240, pattern=r"^[^\x00-\x1f\x7f]*$")]


class EmailSearch(Strict):
    query: MailQuery = ""
    limit: int = Field(default=10, ge=1, le=10)


class EmailRead(Strict):
    query: MailQuery = ""


class EmailExclusions(Strict):
    query: MailQuery = ""
    max_emails: int = Field(default=1000, ge=1, le=5000)


class WebLookup(Strict):
    queries: list[Annotated[str, StringConstraints(min_length=1, max_length=600)]] = Field(min_length=1, max_length=2)


class WorkspaceList(Strict):
    path: Location = "."


class WorkspaceSearch(Strict):
    query: Annotated[str, StringConstraints(min_length=1, max_length=100)]
    path: Location = "."


class WorkspaceRead(Strict):
    path: Location
    start: int = Field(default=1, ge=1, le=100000)
    count: int = Field(default=35, ge=1, le=50)


class WorkspaceDiff(Strict):
    path: Location


class WorkspaceHunk(Strict):
    path: Location
    before: Annotated[str, StringConstraints(min_length=1, max_length=1800)]
    after: Annotated[str, StringConstraints(max_length=1800)]


class WorkspaceCreate(Strict):
    path: Location
    content: Annotated[str, StringConstraints(max_length=16384)]


class WorkspacePlan(Strict):
    summary: Annotated[str, StringConstraints(min_length=1, max_length=400)]
    edits: list[WorkspaceHunk] = Field(default_factory=list, max_length=8)
    creates: list[WorkspaceCreate] = Field(default_factory=list, max_length=6)
    deletes: list[Location] = Field(default_factory=list, max_length=6)
    python_source_check: bool = False
    run_checks: list[list[Annotated[str, StringConstraints(min_length=1, max_length=180)]]] = Field(
        default_factory=list, max_length=3
    )
    manual_checks: list[list[Annotated[str, StringConstraints(min_length=1, max_length=180)]]] = Field(
        default_factory=list, max_length=3
    )


@dataclass(frozen=True)
class ToolSpec:
    schema: type[Strict]
    description: str
    writes: bool = False
    explicit: bool = False
    managed: bool = False


MAIL_QUERY_HELP = (
    "query holds only search terms and these filters: from:name to:name subject:word in:inbox in:sent is:unread "
    "has:attachment after:7d before:2026-01-31. Example: from:alice subject:invoice after:1m. "
    "Leave query empty for the latest inbox email."
)

TOOLS = {
    "file_read": ToolSpec(FileRead, "Read one UTF-8 .txt or .md file under the configured source directory."),
    "draft_create": ToolSpec(DraftCreate, "Create one local .md or .txt draft with the given filename and content.",
                             writes=True),
    "clipboard_read": ToolSpec(ClipboardRead, "Read Windows clipboard plain text.", explicit=True),
    "clipboard_write": ToolSpec(ClipboardWrite, "Replace Windows clipboard text.", writes=True, explicit=True),
    "mcp_read": ToolSpec(McpRead, "Read a configured MCP reference by its local alias.", explicit=True),
    "email_draft_create": ToolSpec(
        EmailDraftCreate,
        "Save an email draft to the user's Fastmail Drafts folder (never sends). "
        "Use only when the user explicitly asks to add or save an email to Fastmail or their drafts folder.",
        writes=True,
    ),
    "email_search": ToolSpec(
        EmailSearch,
        "List emails in the user's Fastmail mailbox, newest first. " + MAIL_QUERY_HELP,
    ),
    "email_read": ToolSpec(
        EmailRead,
        "Open the newest email in the user's Fastmail mailbox that matches. " + MAIL_QUERY_HELP,
    ),
    "email_exclusions": ToolSpec(
        EmailExclusions,
        "Scan the user's Fastmail Sent folder and save every address they have emailed to a local marketing "
        "exclusion list (CSV), so marketing is not sent to existing contacts. Never sends mail. query holds only "
        "optional extra filters such as after:1y or to:example.com; leave it empty to scan all sent mail. "
        "max_emails caps how many sent emails are scanned.",
    ),
    "web_search": ToolSpec(WebLookup, "Find and read public web evidence.", managed=True),
    "workspace_list": ToolSpec(WorkspaceList, "List direct children of a project directory.", managed=True),
    "workspace_search": ToolSpec(WorkspaceSearch, "Find a literal string in project source.", managed=True),
    "workspace_read": ToolSpec(WorkspaceRead, "Inspect a short source range, with line numbers.", managed=True),
    "workspace_status": ToolSpec(ClipboardRead, "Inspect the selected Git root's staged and working changes.", managed=True),
    "workspace_diff": ToolSpec(WorkspaceDiff, "Inspect staged and working Git diffs for one file.", managed=True),
    "workspace_plan": ToolSpec(WorkspacePlan, "Propose exact text replacements and project checks for approval.",
                               managed=True),
}


class ReadAction(Strict):
    action: Literal["file_read"]
    arguments: FileRead


class DraftAction(Strict):
    action: Literal["draft_create"]
    arguments: DraftCreate


class ClipboardReadAction(Strict):
    action: Literal["clipboard_read"]
    arguments: ClipboardRead


class ClipboardWriteAction(Strict):
    action: Literal["clipboard_write"]
    arguments: ClipboardWrite


class McpReadAction(Strict):
    action: Literal["mcp_read"]
    arguments: McpRead


class EmailDraftAction(Strict):
    action: Literal["email_draft_create"]
    arguments: EmailDraftCreate


class EmailSearchAction(Strict):
    action: Literal["email_search"]
    arguments: EmailSearch


class EmailReadAction(Strict):
    action: Literal["email_read"]
    arguments: EmailRead


class EmailExclusionsAction(Strict):
    action: Literal["email_exclusions"]
    arguments: EmailExclusions


class NoAction(Strict):
    action: Literal["none"]
    arguments: ClipboardRead


ENVELOPE = TypeAdapter(Annotated[
    Union[ReadAction, DraftAction, ClipboardReadAction, ClipboardWriteAction, McpReadAction, EmailDraftAction,
          EmailSearchAction, EmailReadAction, EmailExclusionsAction, NoAction],
    Field(discriminator="action"),
])
ENVELOPE_MODELS = {
    "file_read": ReadAction, "draft_create": DraftAction, "clipboard_read": ClipboardReadAction,
    "clipboard_write": ClipboardWriteAction, "mcp_read": McpReadAction,
    "email_draft_create": EmailDraftAction, "email_search": EmailSearchAction, "email_read": EmailReadAction,
    "email_exclusions": EmailExclusionsAction,
    "none": NoAction,
}


def native_definitions(names):
    return [{"type": "function", "function": {
        "name": name, "description": TOOLS[name].description, "parameters": TOOLS[name].schema.model_json_schema(),
    }} for name in names]


def envelope_catalog(names):
    """Describe the available envelope actions for the model, one JSON object per line."""
    return "\n".join(json.dumps({
        "action": name, "description": TOOLS[name].description,
        "arguments": TOOLS[name].schema.model_json_schema(),
    }, separators=(",", ":")) for name in names)


def envelope_schema(names):
    # Keep the server grammar portable across the local adapters. The discriminated Pydantic
    # model is the authority on complete output, including the argument/action pairing.
    branches = []
    for name in (*names, "none"):
        model = ENVELOPE_MODELS[name].model_json_schema()
        action = model["properties"]["action"]
        action["enum"] = [action.pop("const")]
        arguments = TOOLS[name].schema if name in TOOLS else ClipboardRead
        model["properties"]["arguments"] = arguments.model_json_schema()
        model.pop("$defs", None)
        branches.append(model)
    return {"anyOf": branches}


def strict_json(raw, limit=65536):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate JSON key")
            result[key] = value
        return result

    def reject_constant(_):
        raise ValueError("Non-finite JSON constant")

    try:
        if len(raw.encode("utf-8")) > limit:
            raise ValueError("JSON byte limit")
        return json.loads(raw, object_pairs_hook=unique, parse_constant=reject_constant)
    except (ValueError, RecursionError, UnicodeError):
        raise ToolError("invalid_json", "Provide one complete JSON value with unique keys.") from None


def validate_arguments(name, raw):
    try:
        return TOOLS[name].schema.model_validate(strict_json(raw))
    except ValidationError:
        raise ToolError("invalid_arguments", f"Arguments for {name} do not match its tool schema.") from None


def parse_envelope(raw):
    try:
        return ENVELOPE.validate_python(strict_json(raw))
    except ValidationError:
        raise ToolError("invalid_arguments", "The action envelope does not match a tool schema.") from None
