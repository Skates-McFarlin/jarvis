"""Jarvis-owned contracts for proposals. All input is treated as untrusted."""

import json
from dataclasses import dataclass
from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, TypeAdapter, ValidationError, field_validator


class ToolError(Exception):
    def __init__(self, code, detail):
        super().__init__(detail)
        self.code = code


class Strict(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


Location = Annotated[str, StringConstraints(min_length=1, max_length=240)]
Body = Annotated[str, StringConstraints(min_length=1, max_length=12288)]
Alias = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_-]{0,39}$")]
McpToolName = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9._:-]{1,128}$")]
Intent = Annotated[str, StringConstraints(pattern=r"^[a-zA-Z0-9_-]{1,64}$")]
EmailAddress = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=3, max_length=254, pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$"),
]
intent_schema = TypeAdapter(Intent)


class FileRead(Strict):
    path: Location


class DraftRead(Strict):
    path: Location


class DraftCreate(Strict):
    name: Location
    content: Body


class ClipboardRead(Strict):
    pass


class ClipboardWrite(Strict):
    text: Body


def _check_json_value(value: Any, depth: int = 0) -> None:
    if depth > 16:
        raise ValueError("MCP arguments exceed maximum nesting depth.")
    if isinstance(value, str):
        if "\0" in value:
            raise ValueError("MCP arguments must contain no NUL.")
    elif isinstance(value, list):
        for item in value:
            _check_json_value(item, depth + 1)
    elif isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str) or "\0" in key:
                raise ValueError("MCP argument keys must be strings without NUL.")
            _check_json_value(item, depth + 1)


class McpRead(Strict):
    source: Alias
    server: Alias | None = None


class McpListTools(Strict):
    server: Alias | None = None


class McpCall(Strict):
    server: Alias
    tool: McpToolName
    arguments: dict[str, Any] = Field(default_factory=dict)

    @field_validator("arguments")
    @classmethod
    def _validate_arguments(cls, value: dict[str, Any]) -> dict[str, Any]:
        _check_json_value(value)
        try:
            encoded = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise ValueError("MCP arguments must be finite JSON values.") from exc
        if len(encoded) > 65536:
            raise ValueError("MCP arguments exceed the 65536-byte limit.")
        return value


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


ListFile = Annotated[str, StringConstraints(strip_whitespace=True, min_length=5, max_length=160,
                                          pattern=r"^[^*?\"<>|\x00-\x1f]+\.[cC][sS][vV]$")]
ListQuery = Annotated[str, StringConstraints(strip_whitespace=True, max_length=240, pattern=r"^[^\x00-\x1f\x7f]*$")]


class ListGather(Strict):
    source: Literal["web", "mail"]
    query: ListQuery
    people: Literal["senders", "recipients"] = "senders"
    limit: int = Field(default=20, ge=1, le=20)
    max_emails: int = Field(default=1000, ge=1, le=5000)
    save_as: ListFile | None = None


class ListCompare(Strict):
    file: ListFile
    other: ListFile
    match_on: Literal["email", "domain", "name"] = "email"
    keep: Literal["matches", "non_matches", "all"]
    save_as: ListFile | None = None


class ListWriteEmails(Strict):
    file: ListFile
    limit: int = Field(default=10, ge=1, le=25)


class ListEmailDrafts(Strict):
    file: ListFile
    limit: int = Field(default=25, ge=1, le=25)


class BatchRun(Strict):
    summary: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=240)]
    script: Body


class WebLookup(Strict):
    queries: list[Annotated[str, StringConstraints(min_length=1, max_length=600)]] = Field(min_length=1, max_length=4)


class PcInfo(Strict):
    topics: list[str] = Field(default_factory=list, max_length=10)


class KnowledgeSearch(Strict):
    query: str = Field(min_length=1, max_length=600)


class FindFiles(Strict):
    folder: str = ""
    name: str = ""
    kind: str = ""
    changed_within_days: int = Field(default=0, ge=0)
    older_than_days: int = Field(default=0, ge=0)
    larger_than_mb: float = Field(default=0, ge=0)
    sort: str = "newest"
    subfolders: bool = True
    limit: int = 30


class ReadDocument(Strict):
    path: str = Field(min_length=1, max_length=1000)
    part: int = 1


class ChangeFiles(Strict):
    changes: list[dict] = Field(min_length=1, max_length=300)


class UndoFileChanges(Strict):
    pass


class ReadWebpage(Strict):
    url: str = Field(min_length=1, max_length=2048)
    part: int = Field(default=1, ge=1)


class SearchChats(Strict):
    query: str = Field(default="", max_length=600)


class ListWindows(Strict):
    pass


class ControlApp(Strict):
    action: Literal["open", "switch", "close", "minimize", "maximize", "restore"]
    app: str = Field(min_length=1, max_length=200)
    title: str = Field(default="", max_length=300)


class WorkspaceList(Strict):
    path: Location = "."


class WorkspaceSearch(Strict):
    query: Annotated[str, StringConstraints(min_length=1, max_length=200)]
    path: Location = "."
    regex: bool = False
    glob: Annotated[str, StringConstraints(min_length=1, max_length=120)] | None = None
    limit: int = Field(default=9, ge=1, le=30)


class WorkspaceFind(Strict):
    pattern: Annotated[str, StringConstraints(min_length=1, max_length=120)]
    path: Location = "."
    limit: int = Field(default=40, ge=1, le=100)


class WorkspaceRead(Strict):
    path: Location
    start: int = Field(default=1, ge=1, le=100000)
    count: int = Field(default=60, ge=1, le=200)


class WorkspaceDiff(Strict):
    path: Location


class WorkspaceCheck(Strict):
    command: list[Annotated[str, StringConstraints(min_length=1, max_length=240)]] = Field(min_length=1,
                                                                                            max_length=12)


# Estimated tokens per character of text in a JSON-encoded plan. estimate_tokens of 1,452 JSON-encoded pieces of
# 1,800 characters of this project's Python and Markdown came to 0.34 per character at the median, 0.52 at the
# 99th percentile and 0.61 at most. Text denser than this, such as long runs of digits or emoji, can still overrun.
PLAN_TOKENS_PER_CHAR = 0.55


@dataclass(frozen=True)
class PlanLimits:
    """The largest workspace_plan for one context size. reply_tokens is what a plan at every limit can need."""
    summary: int
    edits: int
    edit_chars: int  # Each of before and after.
    creates: int
    create_chars: int
    deletes: int
    checks: int  # Commands in each of run_checks and manual_checks.
    check_args: int
    arg_chars: int
    path_chars: int = 160

    def maximum(self, text=lambda size: "x" * size):
        """A plan at every limit. text(size) gives each string."""
        command = [text(self.arg_chars) for _ in range(self.check_args)]
        return {
            "summary": text(self.summary),
            "edits": [{"path": text(self.path_chars), "before": text(self.edit_chars), "after": text(self.edit_chars)}
                      for _ in range(self.edits)],
            "creates": [{"path": text(self.path_chars), "content": text(self.create_chars)}
                        for _ in range(self.creates)],
            "deletes": [text(self.path_chars) for _ in range(self.deletes)],
            "python_source_check": False,
            "run_checks": [list(command) for _ in range(self.checks)],
            "manual_checks": [list(command) for _ in range(self.checks)],
            "continues": False,
        }

    @property
    def reply_tokens(self):
        from .context_budget import estimate_tokens

        def envelope(plan):
            return json.dumps({"action": "workspace_plan", "arguments": plan}, ensure_ascii=False,
                              separators=(",", ":"))
        chars = len(envelope(self.maximum())) - len(envelope(self.maximum(lambda _: "")))
        return estimate_tokens(envelope(self.maximum(lambda _: ""))) + int(chars * PLAN_TOKENS_PER_CHAR + 0.999)

    def describe(self):
        return (f"at most {self.edits} edits with before and after of up to {self.edit_chars:,} characters each, "
                f"{self.creates} new files of up to {self.create_chars:,} characters, {self.deletes} deletes, "
                f"paths of up to {self.path_chars} characters and {self.checks} commands in each check list")

    @property
    def schema(self):
        return _plan_schema(self)


# Smallest context first. Each tier's plan, with a prompt fitted to leave room for it, fits its context.
PLAN_TIERS = (
    (0, PlanLimits(summary=160, edits=2, edit_chars=220, creates=1, create_chars=200, deletes=1,
                   checks=1, check_args=6, arg_chars=50, path_chars=120)),
    (8192, PlanLimits(summary=300, edits=3, edit_chars=500, creates=1, create_chars=1000, deletes=2,
                      checks=2, check_args=6, arg_chars=60)),
    # 24,576 tokens use this tier too. Its smaller plans leave room for over 44 KB of tool results there.
    (16384, PlanLimits(summary=400, edits=6, edit_chars=500, creates=1, create_chars=1500, deletes=4,
                       checks=3, check_args=8, arg_chars=60)),
    (32768, PlanLimits(summary=400, edits=6, edit_chars=1000, creates=2, create_chars=3000, deletes=6,
                       checks=3, check_args=8, arg_chars=60)),
    (49152, PlanLimits(summary=400, edits=8, edit_chars=1800, creates=4, create_chars=6000, deletes=6,
                       checks=3, check_args=12, arg_chars=120, path_chars=240)),
)


def plan_limits(context):
    """The workspace_plan limits for a model context of *context* tokens."""
    return next(limits for floor, limits in reversed(PLAN_TIERS) if (context or 0) >= floor)


_PLAN_SCHEMAS = {}


def _plan_schema(limits):
    if limits in _PLAN_SCHEMAS:
        return _PLAN_SCHEMAS[limits]
    place = Annotated[str, StringConstraints(min_length=1, max_length=limits.path_chars)]
    argument = Annotated[str, StringConstraints(min_length=1, max_length=limits.arg_chars)]
    command = Annotated[list[argument], Field(min_length=1, max_length=limits.check_args)]

    class WorkspaceHunk(Strict):
        path: place
        before: Annotated[str, StringConstraints(min_length=1, max_length=limits.edit_chars)]
        after: Annotated[str, StringConstraints(max_length=limits.edit_chars)]

    class WorkspaceCreate(Strict):
        path: place
        content: Annotated[str, StringConstraints(max_length=limits.create_chars)]

    class WorkspacePlan(Strict):
        summary: Annotated[str, StringConstraints(min_length=1, max_length=limits.summary)]
        edits: list[WorkspaceHunk] = Field(default_factory=list, max_length=limits.edits)
        creates: list[WorkspaceCreate] = Field(default_factory=list, max_length=limits.creates)
        deletes: list[place] = Field(default_factory=list, max_length=limits.deletes)
        python_source_check: bool = False
        run_checks: list[command] = Field(default_factory=list, max_length=limits.checks)
        manual_checks: list[command] = Field(default_factory=list, max_length=limits.checks)
        continues: bool = False

    _PLAN_SCHEMAS[limits] = WorkspacePlan
    return WorkspacePlan


# The tool schema allows the largest tier. The workspace checks a plan against the tier of its context.
WorkspacePlan = _plan_schema(PLAN_TIERS[-1][1])


@dataclass(frozen=True)
class ToolSpec:
    schema: type[Strict]
    description: str
    writes: bool = False
    explicit: bool = False
    managed: bool = False


# Tools that change nothing. Plan mode allows only these, so a new tool stays out until it is listed here.
READ_ONLY_TOOLS = frozenset({
    "file_read", "draft_read", "clipboard_read", "mcp_read", "mcp_list_tools", "email_search", "email_read", "web_search",
    "read_webpage", "search_chats", "pc_info", "knowledge_search", "find_files", "read_document", "list_windows", "workspace_list", "workspace_search", "workspace_find", "workspace_read", "workspace_status", "workspace_diff",
})

MAIL_QUERY_HELP = (
    "query holds only search terms and these filters: from:name to:name subject:word in:inbox in:sent is:unread "
    "has:attachment after:7d before:2026-01-31. Example: from:alice subject:invoice after:1m. "
    "Leave query empty for the latest inbox email."
)

TOOLS = {
    "file_read": ToolSpec(FileRead, "Read one UTF-8 .txt or .md file under the configured source directory. "
                          "path is relative to that directory or an absolute path inside it."),
    "draft_read": ToolSpec(DraftRead, "Read one .md, .txt or .csv file in Jarvis's local drafts folder, such as "
                           "marketing-exclusions.csv. path is the file name, drafts/<name>, or an absolute path "
                           "inside the drafts folder. A CSV returns its header, row count and first rows."),
    "draft_create": ToolSpec(DraftCreate, "Create one local .md or .txt draft with the given filename and content.",
                             writes=True),
    "clipboard_read": ToolSpec(ClipboardRead, "Read Windows clipboard plain text.", explicit=True),
    "clipboard_write": ToolSpec(ClipboardWrite, "Replace Windows clipboard text.", writes=True, explicit=True),
    "mcp_read": ToolSpec(McpRead, "Read a configured MCP reference by its local alias.", explicit=True),
    "mcp_list_tools": ToolSpec(McpListTools, "List allowlisted tools on configured MCP servers."),
    "mcp_call": ToolSpec(
        McpCall,
        "Call an allowlisted tool on a configured MCP server. Non-read-only MCP tools require approval.",
    ),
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
    "list_gather": ToolSpec(
        ListGather,
        "Make a new list and save it as a CSV in the drafts folder. source web: search the public web for "
        "organisations that match query, such as 'donut shops in Leeds', and save each one's name, website and "
        "public email addresses (limit is how many organisations, up to 20). source mail: save the people in the "
        "user's Fastmail mail that match query, which holds only Fastmail filters such as from:, subject:word or "
        "after:1y; people is senders (who emailed the user) or recipients (who the user emailed). save_as is an "
        "optional file name ending in .csv.",
    ),
    "list_compare": ToolSpec(
        ListCompare,
        "Compare a CSV list in the drafts folder (file) with another (other) and save the result as a new CSV. "
        "match_on is email, domain (website or email domain) or name. keep is matches (rows of file that are also "
        "in other), non_matches (rows of file that are not in other) or all (every row of file with a matched "
        "column). marketing-exclusions.csv holds everyone the user has emailed, so use it as other with "
        "non_matches to remove people already emailed. save_as is an optional file name ending in .csv.",
    ),
    "list_write_emails": ToolSpec(
        ListWriteEmails,
        "Write one outreach email for each row of a CSV list in the drafts folder, from project memory "
        "(product.name and outreach preferences), and save them to <file>-emails.csv. limit is how many to "
        "write in this message. Never sends.",
    ),
    "list_email_drafts": ToolSpec(
        ListEmailDrafts,
        "Save each email in a CSV made by list_write_emails to the user's Fastmail Drafts folder, one draft per "
        "row. Never sends.",
    ),
    "batch_run": ToolSpec(
        BatchRun,
        "Run one short Python script that repeats the same work for many rows or files, such as a mail merge. script "
        "is Python source. Modules, classes and .format() are not available, so use no import and write f-strings. It can "
        "call Python's basic functions and these, which are already defined. "
        "read_csv(name) returns every row of a drafts-folder CSV as a list of dicts with text values. "
        "save_csv(name, rows) saves a list of dicts as a new CSV. file_read(path), draft_read(path), "
        "email_search(query, limit) and email_read(query) return text. draft_create(name, content) creates a .md or "
        ".txt draft; name is a file name without a folder. email_draft_create(to, cc, bcc, subject, body) saves a Fastmail draft and never sends; to is a "
        "list of addresses, so pass to=[...], subject=... and body=... by name. print(text) shows a result to the user. "
        "Skip rows with a missing value that the work needs. The user approves everything before it is saved. "
        "summary says in one sentence what the script does. Example script:\n"
        'for row in read_csv("people.csv"):\n    if row["email"]:\n'
        '        draft_create(f"{row[\'name\']}.md", f"Hi {row[\'name\']}")',
    ),
    "web_search": ToolSpec(WebLookup, "Find and read public web evidence.", managed=True),
    "read_webpage": ToolSpec(ReadWebpage, "Read one public web page by its address.", managed=True),
    "search_chats": ToolSpec(SearchChats, "Search the user's other saved chats.", managed=True),
    "pc_info": ToolSpec(PcInfo, "Read facts about this computer.", managed=True),
    "knowledge_search": ToolSpec(KnowledgeSearch, "Search the user's indexed documents.", managed=True),
    "find_files": ToolSpec(FindFiles, "Find files in the user's folders.", managed=True),
    "read_document": ToolSpec(ReadDocument, "Read a file in the user's folders.", managed=True),
    "change_files": ToolSpec(ChangeFiles, "Move, copy, rename, delete or create files after approval.", writes=True,
                             managed=True),
    "undo_file_changes": ToolSpec(UndoFileChanges, "Take back the last file changes after approval.", writes=True,
                                  managed=True),
    "list_windows": ToolSpec(ListWindows, "List the open app windows.", managed=True),
    "control_app": ToolSpec(ControlApp, "Open, switch to, arrange or close an app.", writes=True, managed=True),
    "workspace_list": ToolSpec(WorkspaceList, "List direct children of a project directory.", managed=True),
    "workspace_search": ToolSpec(WorkspaceSearch, "Find text in project source, ignoring case. query is literal "
                                 "unless regex is true (Python re, matched per line). glob limits file names, "
                                 "such as *.py or src/**/*.ts.", managed=True),
    "workspace_find": ToolSpec(WorkspaceFind, "Find project files whose path matches a glob, such as "
                               "**/test_*.py.", managed=True),
    "workspace_read": ToolSpec(WorkspaceRead, "Inspect a short source range, with line numbers.", managed=True),
    "workspace_status": ToolSpec(ClipboardRead, "Inspect the selected Git root's staged and working changes.", managed=True),
    "workspace_diff": ToolSpec(WorkspaceDiff, "Inspect staged and working Git diffs for one file.", managed=True),
    # Not read-only: it runs the project's own code, so plan mode refuses it.
    "workspace_check": ToolSpec(WorkspaceCheck, "Run one allowed test or lint command in the project as it is now.",
                                managed=True),
    "workspace_plan": ToolSpec(WorkspacePlan, "Propose exact text replacements and project checks for approval.",
                               managed=True),
}


class ReadAction(Strict):
    action: Literal["file_read"]
    arguments: FileRead


class DraftReadAction(Strict):
    action: Literal["draft_read"]
    arguments: DraftRead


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


class McpListToolsAction(Strict):
    action: Literal["mcp_list_tools"]
    arguments: McpListTools


class McpCallAction(Strict):
    action: Literal["mcp_call"]
    arguments: McpCall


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


class ListGatherAction(Strict):
    action: Literal["list_gather"]
    arguments: ListGather


class ListCompareAction(Strict):
    action: Literal["list_compare"]
    arguments: ListCompare


class ListWriteEmailsAction(Strict):
    action: Literal["list_write_emails"]
    arguments: ListWriteEmails


class ListEmailDraftsAction(Strict):
    action: Literal["list_email_drafts"]
    arguments: ListEmailDrafts


class BatchRunAction(Strict):
    action: Literal["batch_run"]
    arguments: BatchRun


class NoAction(Strict):
    action: Literal["none"]
    arguments: ClipboardRead


ENVELOPE = TypeAdapter(Annotated[
    Union[ReadAction, DraftReadAction, DraftAction, ClipboardReadAction, ClipboardWriteAction, McpReadAction,
          McpListToolsAction, McpCallAction, EmailDraftAction,
          EmailSearchAction, EmailReadAction, EmailExclusionsAction, ListGatherAction, ListCompareAction,
          ListWriteEmailsAction, ListEmailDraftsAction, BatchRunAction, NoAction],
    Field(discriminator="action"),
])
ENVELOPE_MODELS = {
    "file_read": ReadAction, "draft_read": DraftReadAction, "draft_create": DraftAction, "clipboard_read": ClipboardReadAction,
    "clipboard_write": ClipboardWriteAction, "mcp_read": McpReadAction,
    "mcp_list_tools": McpListToolsAction, "mcp_call": McpCallAction,
    "email_draft_create": EmailDraftAction, "email_search": EmailSearchAction, "email_read": EmailReadAction,
    "email_exclusions": EmailExclusionsAction,
    "list_gather": ListGatherAction, "list_compare": ListCompareAction,
    "list_write_emails": ListWriteEmailsAction, "list_email_drafts": ListEmailDraftsAction,
    "batch_run": BatchRunAction,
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
