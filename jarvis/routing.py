"""Route only the current user turn. Source text and task history never authorize actions.

Provides:
- `lexical_route`: scoped tool-proposal routing over registered TOOLS.
- `classify_request`: fast, deterministic Step 10A adaptive request routing across
  the seven turn categories and Auto / Quick / Deep interaction modes with zero
  extra LLM calls.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Any, Callable, Collection, Literal, Mapping, Sequence

from .decisions import DEEP, DOCUMENTS, Decisions
from .tool_schema import TOOLS
from .web_route import WebRoute, route_web


TurnCategory = Literal[
    "quick_conversational",
    "complex_reasoning",
    "current_information_research",
    "knowledge_grounded_qa",
    "screenshot_document_analysis",
    "workspace_engineering",
    "multi_step_tool_workflow",
]

InteractionMode = Literal["auto", "quick", "deep"]
RuntimeMode = Literal["fast", "thinking"]

CATEGORY_LABELS: dict[str, str] = {
    "quick_conversational": "Quick conversational",
    "complex_reasoning": "Complex reasoning",
    "current_information_research": "Current-information research",
    "knowledge_grounded_qa": "Knowledge-grounded Q&A",
    "screenshot_document_analysis": "Screenshot / document analysis",
    "workspace_engineering": "Workspace engineering",
    "multi_step_tool_workflow": "Multi-step tool workflows",
}

INTERACTION_MODES: tuple[InteractionMode, ...] = ("auto", "quick", "deep")
INTERACTION_MODE_LABELS: dict[str, str] = {
    "auto": "Auto",
    "quick": "Quick",
    "deep": "Deep",
}

# Screenshot / document analysis signals (reuses the /screenshot prefix contract).
SCREENSHOT_INTENT = re.compile(r"^\s*(?:/screenshot(?=\s|:|$)|screenshot(?=\s*:|$))\s*:?\s*", re.I)
ATTACHED_FILE_MARKER = re.compile(r"\[Attached file:\s*[^\]]+\]", re.I)
DOCUMENT_ANALYSIS = re.compile(
    r"\b(?:screenshot|screen capture|analyze|analyse|review|inspect|audit|extract from|ocr)\b.{0,45}"
    r"\b(?:screen|image|screenshot|pdf|docx|document|slide|diagram|layout|attachment|attached file)\b"
    r"|\b[\w.-]+\.(?:pdf|docx|png|jpe?g|webp|bmp)\b",
    re.I,
)

# Knowledge-grounded Q&A signals.
KNOWLEDGE_QA = re.compile(
    r"\b(?:knowledge\s*base|indexed\s+(?:docs?|documents?|files?|passages?)|"
    r"(?:from|in|according\s+to)\s+(?:our|the|my)\s+(?:docs?|documents?|knowledge|notes?|policy|policies|kb|handbook|runbook|wiki)|"
    r"cite\s+the\s+(?:document|section|source|page))\b",
    re.I,
)

# Workspace engineering signals (reuses workspace_* registry prefix).
WORKSPACE_INTENT = re.compile(
    r"\b(?:refactor|debug|unit\s+tests?|pytest|unittest|stack\s*trace|traceback|"
    r"git\s+(?:diff|status|commit|branch|blame|log)|codebase|repository|repo|workspace|"
    r"workspace_(?:list|search|find|read|status|diff|check|plan)|"
    r"(?:fix|patch|implement|edit|modify|update|add\s+tests?\s+for)\s+(?:the\s+|this\s+)?(?:bug|code|function|class|module|file|test|endpoint|ui|widget))\b"
    r"|\b[\w./-]+\.(?:py|pyw|ts|tsx|js|jsx|toml|yaml|yml|json|sql|rs|go|cpp|c|h)\b",
    re.I,
)

# Multi-step tool workflow cues.
MULTI_STEP_WORKFLOW = re.compile(
    r"\b(?:first\b.{1,80}\bthen\b|step\s*1\b.{1,100}\bstep\s*2\b|"
    r"multi[- ]step|workflow|pipeline|"
    r"(?:read|inspect|check|fetch|search)\b.{1,60}\band\s+(?:then\s+)?(?:draft|write|save|export|copy|create|summarize|update))\b",
    re.I,
)

# Complex reasoning cues.
COMPLEX_REASONING = re.compile(
    r"\b(?:compare\s+and\s+contrast|trade[- ]?offs?|pros\s+and\s+cons|architect(?:ure)?|"
    r"design\s+(?:a|an|the)|step\s+by\s+step|prove\b|derive\b|evaluat(?:e|ion)|"
    r"strategy|roadmap|edge\s+cases?|root\s+cause|deep\s+dive|thorough(?:ly)?|"
    r"explain\s+in\s+detail|analyze\s+the|analyse\s+the|synthesis|synthesize|spec(?:ification)?\s+with)\b",
    re.I,
)


READ = re.compile(r"\b(?:read|open|inspect|summarize|summarise|review|quote|show|view|check|look at|look inside"
                  r"|pull up|bring me the contents|what(?:['’]s| is) in|^what .{1,35} does"
                  r"|^what does .{1,60} (?:say|says|mention|contain|cover|list)"
                  r"|tell me (?:what|which).{0,35} (?:in|from))\b", re.I)
# "Use the file_read tool on notes.md": the request names a Jarvis tool to run.
NAMED_TOOL = re.compile(r"\b(?:use|run|call|try)\s+(?:the\s+)?(?:tool\s+)?([a-z]+(?:_[a-z]+)+)\b", re.I)
DRAFTS_FOLDER = re.compile(r"\b(?:drafts?|Jarvis) folder\b", re.I)
DRAFT = re.compile(r"\b(?:create|write|save|export|make|generate|put|leave|draft|package)\b", re.I)
DRAFT_OBJECT = re.compile(r"\b(?:draft|artifact|file|markdown|txt|note)\b", re.I)
CLIPBOARD = re.compile(r"\b(?:clipboard|paste buffer|copy buffer)\b", re.I)
MCP = re.compile(r"\b(?:mcp|connected source)\b", re.I)
EMAIL_DRAFT_ACTION = re.compile(
    r"\b(?:add|save|put|push|create|store|place|move|send|draft)\b", re.I
)
EMAIL_DRAFT_DEST = re.compile(
    r"\b(?:fastmail(?:\s+drafts?(?:\s+folder)?)?|(?:my\s+|the\s+)?drafts?\s+folder|(?:my\s+|the\s+)?email\s+drafts?)\b",
    re.I,
)
EMAIL_WORD = re.compile(r"\b(?:email|e-mail|mail|message|reply|outreach|drafts?)\b", re.I)
# Requests to look in the user's own mailbox. Pasted email, writing help and general email topics stay out.
MAIL_LOOK = re.compile(
    r"\b(?:read|open|summari[sz]e|review|quote|show|view|check|look|pull up|search|find|list|get|fetch|tell me|"
    r"any|did|do I have|have I|is there|are there|what|which|who|when|where)\b", re.I,
)
MAIL_COMMAND = re.compile(
    r"^\s*(?:(?:hey |ok )?jarvis[, ]+)?(?:(?:please|can you|could you|would you|will you)\s+)*"
    r"(?:read|open|summari[sz]e|show|view|check|look|pull up|search|find|list|get|fetch|"
    r"any|did I|do I have|have I|are there any|is there an?)\b", re.I,
)
MAIL_PLACE = re.compile(
    r"\b(?:my|our)\s+(?:[\w'’-]+\s+){0,2}(?:inbox|mailbox|e-?mails)\b"
    r"|\b(?:search|check|in|on|from|through|using|via)\s+(?:(?:my|the)\s+)?fastmail\b"
    r"|\b(?:the|my)\s+inbox\b"
    r"|\bmy\s+(?:e-?mail|mail)\b(?=\s*(?:$|[?.!,]|(?:for|from|about|and|today)\b))"
    r"|\b(?:unread|new|latest|newest|last|(?:most\s+)?recent)\s+(?:e-?mails?|mail)\b"
    r"(?=\s*(?:$|[?.!,]|(?:from|about|regarding|in|that|I|say|says|said|with|to|today|and)\b))"
    r"|\b(?:did|has|have)\s+(?:[\w.'’-]+\s+){1,3}e-?mail(?:ed)?\s+(?:me|us)\b", re.I,
)
MAIL_FROM = re.compile(r"\be-?mails?\s+(?:from|sent by|about|regarding|with|mentioning)\b", re.I)
MAIL_SKIP = re.compile(
    r"^\s*(?:please\s+)?(?:write|draft|compose|rewrite|reply|how (?:do|can|should|would|to)|explain how|should I|"
    r"what if|what should|do not|don['’]t|never|avoid|no need to)\b"
    r"|\b(?:typos?|grammar|spelling|tone|wording|proofread|before I send|e-?mail address(?:es)?|"
    r"(?:an?|example|sample)\s+(?:[\w-]+\s+)?e-?mails?\s+(?:about|to))\b", re.I,
)
MAIL_READ = re.compile(
    r"\b(?:read|open|summari[sz]e|quote|view)\b|\bwhat (?:does|did|do|is in|was in)\b|\bsay(?:s|ing)?\b", re.I,
)
MAIL_MANY = re.compile(r"\b(?:e-?mails|inbox|mailbox|fastmail|any)\b", re.I)
MAIL_TOOLS = frozenset({"email_search", "email_read", "email_exclusions"})
# Requests to build a do-not-market list from the people the user has already emailed.
EXCLUSION_WORD = re.compile(
    r"\b(?:exclu(?:sion|de|ding)|suppress(?:ion)?|do[- ]not[- ](?:e-?mail|contact|send|market)|"
    r"don['’]t\s+(?:e-?mail|contact|send|market))\b", re.I,
)
EXCLUSION_SOURCE = re.compile(
    r"\b(?:sent(?:\s+(?:folder|mail|items|box))?|in:sent|marketing|e-?mailed|fastmail|mailbox)\b", re.I,
)
PATH = re.compile(r'(?:"([^"\r\n]+\.(?:md|txt))"|(?<![\w])([^\s"<>|?,;!]+\.(?:md|txt)))'
                  r'(?=$|[\s.,;!?):])', re.I)
# A path to a file in Jarvis's drafts folder: drafts/<name>, or an absolute path ending in drafts\<name>.
DRAFT_PATH = re.compile(
    r'"((?:[^"\r\n]*[\\/])?drafts[\\/][^"\\/\r\n]+\.(?:md|txt|csv))"'
    r'|(?<![\w.-])((?:[A-Za-z]:[\\/][^"<>|?*\r\n]*?[\\/])?drafts[\\/][^\s"<>|?*\\/]+\.(?:md|txt|csv))'
    r'(?=$|[\s.,;!?)\'"])', re.I)
# A bare .csv file name. Only drafts hold CSV files Jarvis can read.
CSV_NAME = re.compile(r'"([^"\\/\r\n]+\.csv)"|(?<![\w\\/.-])([^\s"<>|?*,;!\\/]+\.csv)(?=$|[\s.,;!?):])', re.I)
# "What does notes.md say" asks about a file; "What does Jarvis do" does not.
_FILE_NEXT = r'\s+(?:the\s+)?(?:(?:local\s+)?file\s+)?(?:"[^"\r\n]+\.(?:md|txt)"|[^\s"?]+\.(?:md|txt)\b)'
MENTION_ONLY = re.compile(
    r"^\s*(?:(?:thanks|thank you|ok(?:ay)?|great|cool|got it|sure)[.!,]*\s+)?"
    r"(?:how (?:do|can|should|would|to)|can (?:jarvis|this app|you (?:explain|tell me how))|"
    rf"explain how|should I|what (?:is(?!\s+in\b)|does(?!{_FILE_NEXT})|if)|"
    r"(?:please )?(?:do not|don['’]t|never|avoid|no need to))\b", re.I,
)


@dataclass(frozen=True)
class Route:
    names: tuple[str, ...] = ()
    target: str | None = None
    decision: str = "text"


# A first line that introduces pasted or drafted material: the rest of the message is that material.
BODY_INTRO = re.compile(
    r"[:—-]\s*$|\b(?:below|following|this (?:e-?mail|draft|message|text|note|letter|reply|post))\b"
    r"|^\s*(?:please\s+)?(?:write|draft|compose|rewrite|reply|respond|proofread|edit|translate|summari[sz]e|"
    r"polish|improve|fix|shorten|tidy)\b", re.I,
)
ACTION_TAIL_MAX = 240


def action_tail(text):
    """Return the closing paragraph of a long message when it can hold the user's own request, else None.

    Routing reads the first line so that drafted body text cannot trigger tools. A long message whose request
    comes last ("...context...\\n\\nSearch my inbox for X") would otherwise reach plain chat with no tools. The
    closing paragraph counts only when it is one short line set apart by a blank line, and only when the first
    line does not introduce pasted material, since the end of a pasted email or draft is not the user's request.
    """
    stripped = text.strip()
    paragraphs = [part.strip() for part in re.split(r"\n[ \t]*\n", stripped) if part.strip()]
    if len(paragraphs) < 2:
        return None
    tail = paragraphs[-1]
    if "\n" in tail or len(tail) > ACTION_TAIL_MAX or tail.startswith((">", '"', "“")):
        return None
    if BODY_INTRO.search(stripped.partition("\n")[0]):
        return None
    return tail


def mailbox_tool(text):
    """Return the mailbox tool the current request asks for, or None."""
    tool = _mailbox_request(text)
    if tool is None and (tail := action_tail(text)) is not None:
        tool = _mailbox_request(tail)
    return tool


def _mailbox_request(text):
    request, _, pasted = text.strip().partition("\n")
    if pasted.strip():
        return None
    if not MENTION_ONLY.search(request) and EXCLUSION_WORD.search(request) and EXCLUSION_SOURCE.search(request):
        return "email_exclusions"
    if MAIL_SKIP.search(request):
        return None
    head, colon, _ = request.partition(": ")
    scan = re.sub(r'"[^"]*"|“[^”]*”', "", head)
    if not ((MAIL_LOOK.search(scan) and MAIL_PLACE.search(scan))
            or (MAIL_COMMAND.search(scan) and MAIL_FROM.search(scan))):
        return None
    if MAIL_READ.search(scan) and not MAIL_MANY.search(scan):
        # Text after a colon is a pasted email, so there is nothing to open.
        return None if colon else "email_read"
    return "email_search"


# List requests: one operation per message, results saved as CSV files in the drafts folder.
# "Is it possible to ..." and "how do I ..." ask about Jarvis; they never run an operation.
LIST_QUESTION = re.compile(
    r"^\s*(?:(?:hey |ok )?jarvis[, ]+)?(?:is it possible|would it be possible|are you able|would you be able|"
    r"is there a way|do you (?:have a way|have the ability|support|know how)|does jarvis|can jarvis|could jarvis|"
    r"what (?:can|could|else can) (?:you|jarvis)|how (?:do|can|would|should) (?:I|you|we|jarvis)|explain how|"
    r"should I|what if)\b", re.I,
)
LIST_NOUN = (
    r"(?:businesses|companies|shops|stores|restaurants|caf[eé]s|bakeries|bars|pubs|hotels|clinics|practices|"
    r"dentists|physios|agencies|firms|suppliers|vendors|manufacturers|distributors|wholesalers|retailers|venues|"
    r"studios|salons|gyms|schools|colleges|universities|charities|organi[sz]ations|non-?profits|contractors|"
    r"builders|plumbers|electricians|accountants|lawyers|solicitors|architects|consultants|prospects|leads)"
)
LIST_WORD = r"(?:lists?|files?|csvs?|spreadsheets?|sheets?|rows?)"
LIST_REF = re.compile(
    rf"\.csv\b|\b(?:that|this|the|my|both|those|these|each|other|new)\s+(?:[\w'’-]+\s+){{0,2}}?{LIST_WORD}\b"
    rf"|\b(?:those|these|the)\s+(?:[\w'’-]+\s+){{0,2}}?(?:{LIST_NOUN}|ones|people|contacts|addresses)\b", re.I,
)
# Collecting verbs that always mean a list, and everyday verbs that need a list cue as well.
GATHER_STRONG = r"(?:gather|collect|compile|build|scrape|assemble)"
GATHER_WEAK = r"(?:find|get|pull|search(?:\s+the\s+web)?(?:\s+for)?|look\s+up|list|make|create)"
LIST_CUE = re.compile(r"\b(?:all|every|list|csv|spreadsheet|contacts?|e-?mail addresses|addresses|prospects|leads)\b",
                      re.I)
GATHER_WEB = re.compile(
    rf"\b(?P<verb>{GATHER_STRONG}|{GATHER_WEAK})\b(?:\s+[\w'’-]+){{0,6}}?\s+{LIST_NOUN}\b"
    r"|\b(?:build|make|create|compile|start)\b(?:\s+[\w'’-]+){0,3}?\s+(?:prospect|lead|outreach)\s+list\b", re.I,
)
MAIL_PEOPLE = re.compile(
    rf"\b(?:{GATHER_STRONG}|{GATHER_WEAK})\b(?:\s+[\w'’-]+){{0,3}}?\s+(?:every(?:one|body)|anyone|people|senders|"
    rf"recipients|contacts|addresses|who|{LIST_NOUN})\b.*?\b(?:e-?mailed|sent me|have sent|has sent|messaged me|"
    r"(?:in|from) my (?:inbox|mail|mailbox|sent(?: folder| mail)?|e-?mails?))\b", re.I,
)
COMPARE_VERB = re.compile(
    r"\b(?:remove|exclude|filter out|take out|drop|subtract|strip out|cross[- ]?reference|cross[- ]?check|compare|"
    r"match|check (?:which|whether|if)|which (?:of|ones)|keep only|leave out)\b", re.I,
)
WRITE_EMAILS = re.compile(
    r"\b(?:write|draft|compose|generate|prepare)\b(?:\s+[\w'’-]+){0,4}?\s+(?:e-?mails|messages|intros|"
    r"introductions)\b", re.I,
)
WRITE_FOR = re.compile(r"\bfor\s+(?:each|every|all|them|everyone|every(?:one|body) on)\b", re.I)
DRAFT_VERB = re.compile(r"\b(?:put|save|add|create|load|move|push|copy|upload|draft|make)\b", re.I)
DRAFT_PLURAL = re.compile(r"\b(?:those|these|them|all)\b|\be-?mails\b|\.csv\b", re.I)
LIST_CLAUSES = re.compile(r"\s*(?:,?\s*\b(?:and then|then|and also|after that|and)\b|;)\s*", re.I)


def _list_operation(clause, *, strict):
    """The list operation one clause asks for. strict also requires the cues that make it unambiguous."""
    if EMAIL_DRAFT_DEST.search(clause) and DRAFT_VERB.search(clause) and (not strict or DRAFT_PLURAL.search(clause)):
        if not (WRITE_EMAILS.search(clause) and re.search(r"\b(?:write|compose|generate|prepare)\b", clause, re.I)):
            return "list_email_drafts"
    if WRITE_EMAILS.search(clause) and (not strict or LIST_REF.search(clause) or WRITE_FOR.search(clause)):
        return "list_write_emails"
    if MAIL_PEOPLE.search(clause):
        return "list_gather"
    gather = GATHER_WEB.search(clause)
    if gather and (not strict or not gather.group("verb") or re.fullmatch(GATHER_STRONG, gather.group("verb"), re.I)
                   or LIST_CUE.search(clause)):
        return "list_gather"
    if COMPARE_VERB.search(clause) and (not strict or LIST_REF.search(clause)):
        return "list_compare"
    return None


ABOUT_JARVIS = re.compile(r"\b(?:you|jarvis|this app)\b", re.I)


def capability_question(text):
    """True when the request asks whether Jarvis can do something rather than asking it to do it.

    "Is it possible to find donut shops and check which emailed me?" is about Jarvis, so it is answered from the
    feature list and runs nothing. "Is it possible to travel to Mars?" names no Jarvis feature and is left alone.
    """
    request = text.strip().partition("\n")[0]
    match = LIST_QUESTION.search(request)
    if match is None:
        return False
    rest = request[match.end():]
    return bool(ABOUT_JARVIS.search(request) or _list_operation(rest, strict=False)
                or _mailbox_request(rest) or re.search(r"\b(?:e-?mails?|inbox|fastmail|csv|files?|clipboard)\b",
                                                       rest, re.I))


# One script over many rows or files. Asking for a script to be written is a request for code, so it is left out.
BATCH_NAMED = re.compile(
    r"\b(?:in|as|with|using|use|run|via)\s+(?:one|a|an|the)\s+(?:single\s+)?(?:batch(?:\s+script)?|(?:python\s+)?script)\b"
    r"|\bmail[- ]?merge\b|\bbatch script\b", re.I,
)
EACH_ROW = re.compile(
    r"\b(?:each|every|all(?:\s+the)?)\s+(?:of\s+the\s+)?(?:\d+\s+)?(?:rows?|lines?|contacts?|entries|entry|files?)\b", re.I)
TEMPLATE = re.compile(r"\b(?:this|the|that|my|a|following)\s+(?:[\w'’-]+\s+)?template\b", re.I)
WANTS_CODE = re.compile(r"\b(?:write|create|make|give me|show me|generate)\s+(?:me\s+)?(?:an?|the|some)\s+"
                        r"(?:[\w'’-]+\s+){0,2}?script\b", re.I)


def _batch_request(request):
    """True when the first line asks for the same work on every row of a list.

    A template or a named script always counts. Otherwise the list steps, which have the model write each email, keep
    the requests they cover.
    """
    if WANTS_CODE.search(request):
        return False
    rows, listed = EACH_ROW.search(request), CSV_NAME.search(request) or LIST_REF.search(request)
    if BATCH_NAMED.search(request) or TEMPLATE.search(request) and rows:
        return bool(rows or listed)
    return bool(rows and CSV_NAME.search(request)) and _list_operation(request, strict=True) is None


def list_tool(text):
    """Return the list operation or batch script the request asks for, "compound" for several steps, or None."""
    found = _list_request(text)
    if found is None and (tail := action_tail(text)) is not None:
        found = _list_request(tail)
    return found


def _list_request(text):
    request, _, pasted = text.strip().partition("\n")
    if LIST_QUESTION.search(request) or MENTION_ONLY.search(request):
        return None
    if _batch_request(request):
        # A template usually follows the request, so text below the first line is expected here.
        return "batch_run"
    if pasted.strip():
        return None
    if _mailbox_request(request) == "email_exclusions":
        return None
    whole = _list_operation(request, strict=True)
    if whole is None:
        return None
    # "Find all physio clinics in Leeds and remove anyone I've emailed" asks for two operations. Jarvis runs one
    # per message, so a request for several goes to plain chat, which explains that.
    steps = [step for clause in LIST_CLAUSES.split(request)
             if clause.strip() and (step := _list_operation(clause, strict=False))]
    return "compound" if len(set(steps)) > 1 else whole


def draft_targets(request, scan):
    """Drafts-folder files the request asks to read: a pasted drafts path, or read/open/show <name>.csv."""
    found = tuple(dict.fromkeys(a or b for a, b in DRAFT_PATH.findall(request)))
    bare = request.strip().strip("\"'“”").rstrip(".")
    if found and (READ.search(scan) or bare in found) and not DRAFT.search(scan.replace(found[0], "")):
        return found
    if READ.search(scan):
        if DRAFTS_FOLDER.search(scan) and not DRAFT.search(DRAFTS_FOLDER.sub("", scan)):
            # "Read the drafts folder file summary.md": a bare name inside the drafts folder.
            named = tuple(dict.fromkeys(a or b for a, b in PATH.findall(scan)))
            if named:
                return named
        return tuple(dict.fromkeys(a or b for a, b in CSV_NAME.findall(scan)))
    return ()


def lexical_route(text, allowed):
    route = _route_request(text, allowed)
    if route.decision == "text" and (tail := action_tail(text)) is not None:
        return _route_request(tail, allowed)
    return route


# Cues that a request may benefit from model-assisted tool choice in expanded mode when lexical_route missed.
EXPANDED_TOOL_HINT = re.compile(
    r"\b(?:read|open|check|inspect|look\s+(?:at|in|inside|through|up)|search|find|list|fetch|pull|get|"
    r"draft|save|write|create|export|compare|cross[- ]?check|summarize|summarise)\b.{0,80}"
    r"\b(?:files?|notes?|drafts?|folders?|documents?|memo|report|csv|lists?|e-?mails?|inbox|mail(?:box)?|"
    r"sent|fastmail|mcp|tools?|servers?|resources?|sources?|contacts?)\b",
    re.I,
)


def expanded_tool_candidates(allowed: Collection[str]) -> tuple[str, ...]:
    """Return sorted non-explicit, non-workspace tools permitted for model-assisted tool routing."""
    return tuple(
        sorted(
            name
            for name in allowed
            if name in TOOLS
            and not TOOLS[name].explicit
            and not name.startswith("workspace_")
            and name != "web_search"
        )
    )


def expanded_tool_route(text: str, allowed: Collection[str], base: Route | None = None) -> Route:
    """In expanded harness mode, allow model-assisted tool choice on no-match or multi-tool requests.

    Security invariant: never overrides denied, mail_unavailable, explicit_required, or target_required routes,
    and never exposes explicit-only or unpermitted tools.
    """
    route = base if base is not None else lexical_route(text, allowed)
    if route.decision in {"propose", "denied", "mail_unavailable", "explicit_required", "target_required"}:
        return route
    candidates = expanded_tool_candidates(allowed)
    if not candidates:
        return route
    if route.decision == "ambiguous":
        return Route(candidates, None, "model_choice")
    if route.decision == "text":
        first_line = text.strip().partition("\n")[0]
        if capability_question(text) or MENTION_ONLY.search(first_line):
            return route
        if MULTI_STEP_WORKFLOW.search(text) or EXPANDED_TOOL_HINT.search(first_line):
            return Route(candidates, None, "model_choice")
    return route


def _route_request(text, allowed):
    # Route on the request line only. Draft body text can contain file names or action words.
    request = text.partition("\n")[0]
    listed = _list_request(text)
    if listed == "compound":
        return Route()
    if listed is not None:
        if listed in allowed:
            return Route((listed,), None, "propose")
        mail_only = listed == "list_email_drafts" or (listed == "list_gather" and MAIL_PEOPLE.search(request))
        return Route(decision="mail_unavailable" if mail_only else "denied")
    mail = _mailbox_request(text)
    if mail == "email_exclusions":
        # The list is one self-contained action; words like "create" or "file" must not compete with it.
        return Route((mail,), None, "propose") if mail in allowed else Route(decision="mail_unavailable")
    if mail is None and MENTION_ONLY.search(request):
        return Route()
    # Remove quoted content and an inline body introduced by a colon-space.
    intent_text = re.split(r":\s+|\b(?:that says|saying)\b", request, maxsplit=1, flags=re.I)[0]
    targets = tuple(dict.fromkeys(a or b for a, b in PATH.findall(intent_text)))
    scan = re.sub(r'"[^"]*"|“[^”]*”', "", intent_text)
    scores = {}
    email_draft_intent = bool(
        EMAIL_DRAFT_ACTION.search(scan) and EMAIL_DRAFT_DEST.search(scan) and EMAIL_WORD.search(scan)
    )
    names_file = mail is None and re.search(r"\b(?:local file|source file|file|markdown)\b", scan, re.I)
    drafts = draft_targets(request, scan) if mail is None else ()
    if drafts:
        # A drafts path also looks like a relative .md or .txt path; it belongs to draft_read alone.
        targets = drafts
        scores["draft_read"] = 6
    elif READ.search(scan) and (targets or names_file):
        scores["file_read"] = 4 + bool(targets)
    if mail is not None:
        scores[mail] = 7
    if email_draft_intent:
        scores["email_draft_create"] = 7
    if not drafts and (not email_draft_intent or targets) and DRAFT.search(scan) and (DRAFT_OBJECT.search(scan) or targets) and (
        targets or re.search(r"\b(?:save|export|artifact|file|markdown)\b", scan, re.I)
    ):
        scores["draft_create"] = 4 + bool(targets)
    if CLIPBOARD.search(scan) and re.search(r"\b(?:read|show|paste|copy|write|set|clear|what)\b", scan, re.I):
        name = "clipboard_write" if re.search(r"\b(?:copy|write|set|clear)\b", scan, re.I) else "clipboard_read"
        scores[name] = 6
    if mail is None and MCP.search(scan) and READ.search(scan):
        scores["mcp_read"] = 6
    named_tool = NAMED_TOOL.search(scan)
    if named_tool and named_tool.group(1).lower() in TOOLS and not scores:
        # A tool named outright is the request; with other signals present, they already decide it.
        scores[named_tool.group(1).lower()] = 6
    names = tuple(sorted((name for name in scores if name in allowed), key=lambda name: (-scores[name], name)))[:3]
    if not scores:
        return Route()
    if not names:
        return Route(decision="denied" if mail is None else "mail_unavailable")
    if len(scores) > 1 or len(targets) > 1:
        return Route(names, decision="ambiguous")
    if TOOLS[names[0]].explicit:
        return Route(names, decision="explicit_required")
    if names[0] in {"email_draft_create", "mcp_call", "mcp_list_tools"} or names[0] in MAIL_TOOLS:
        return Route(names, None, "propose")
    if not targets:
        return Route(names, decision="target_required")
    return Route(names, targets[0], "propose")


@dataclass(frozen=True)
class RoutingDecision:
    """Deterministic Step 10A routing outcome for a single user turn."""

    category: TurnCategory
    interaction_mode: InteractionMode
    resolved_mode: RuntimeMode
    override_applied: bool
    reason: str
    budget_profile: str
    web_route: WebRoute | None = None
    tool_route: Route | None = None
    use_screen: bool = False
    use_web: bool = False
    use_knowledge: bool = False
    use_tools: bool = False
    use_workspace: bool = False
    confidence: float = 1.0
    main_model_used: bool = False
    knowledge_hits: tuple[dict[str, Any], ...] = ()
    knowledge_top_score: float | None = None

    @property
    def category_label(self) -> str:
        return CATEGORY_LABELS[self.category]

    @property
    def active_mode_label(self) -> str:
        resolved_label = "Deep" if self.resolved_mode == "thinking" else "Quick"
        if self.interaction_mode == "auto":
            return f"Auto → {resolved_label}"
        return f"{INTERACTION_MODE_LABELS[self.interaction_mode]} (override)"

    def as_dict(self) -> dict[str, Any]:
        return {
            "category": self.category,
            "category_label": self.category_label,
            "interaction_mode": self.interaction_mode,
            "resolved_mode": self.resolved_mode,
            "override_applied": self.override_applied,
            "reason": self.reason,
            "budget_profile": self.budget_profile,
            "use_screen": self.use_screen,
            "use_web": self.use_web,
            "use_knowledge": self.use_knowledge,
            "use_tools": self.use_tools,
            "use_workspace": self.use_workspace,
            "confidence": self.confidence,
            "main_model_used": self.main_model_used,
        }


def normalize_interaction_mode(mode: str | None) -> tuple[InteractionMode, RuntimeMode | None, bool]:
    """Normalize user interaction mode ('auto' | 'quick' | 'deep') or legacy ('fast' | 'thinking').

    Returns (interaction_mode, forced_runtime_mode, is_explicit_override).
    """
    raw = (mode or "auto").strip().lower()
    if raw == "auto":
        return "auto", None, False
    if raw == "quick":
        return "quick", "fast", True
    if raw == "deep":
        return "deep", "thinking", True
    if raw == "fast":
        return "quick", "fast", True
    if raw == "thinking":
        return "deep", "thinking", True
    raise ValueError(f"Unsupported interaction mode: {mode!r}. Expected 'auto', 'quick', 'deep', 'fast', or 'thinking'.")


def _is_complex_prompt(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    if COMPLEX_REASONING.search(stripped):
        return True
    words = stripped.split()
    if len(words) >= 45:
        return True
    question_marks = stripped.count("?")
    if question_marks >= 2 and len(words) >= 18:
        return True
    return False


CERTAIN = 0.80  # Below this confidence, the main model may settle the mode or the use of documents.


def _apply_decisions(
    decision: RoutingDecision,
    text: str,
    *,
    forced_runtime: RuntimeMode | None,
    knowledge_matches: bool,
    decisions: Decisions | None,
    parallel: int | None = None,
) -> RoutingDecision:
    """Let the main model settle a message that no rule recognised. Without an answer the rules' choice stands.

    On single-slot backends (parallel == 1), never invoke main-model probes on the hot path because
    Llama.choose() evicts the cached conversation KV prefix; fall back to deterministic knowledge-match rules.
    """
    if decision.category != "quick_conversational" or decision.confidence >= CERTAIN:
        return decision

    if parallel == 1:
        if knowledge_matches:
            return replace(
                decision,
                category="knowledge_grounded_qa",
                reason="knowledge_match",
                budget_profile="knowledge",
                use_knowledge=True,
                main_model_used=False,
            )
        return decision

    if decisions is None:
        return decision

    # Documents are used only when a stored one matches, so there is nothing to decide without a match.
    if knowledge_matches and (likely := decisions.documents(text)) is not None and likely >= DOCUMENTS:
        return replace(
            decision,
            category="knowledge_grounded_qa",
            reason="main_model_documents",
            budget_profile="knowledge",
            use_knowledge=True,
            confidence=likely,
            main_model_used=True,
        )
    if forced_runtime is None and (likely := decisions.deep(text)) is not None:
        if likely >= DEEP:
            return replace(
                decision,
                category="complex_reasoning",
                resolved_mode="thinking",
                reason="main_model_deep",
                budget_profile="deep",
                confidence=likely,
                main_model_used=True,
            )
        return replace(decision, confidence=max(decision.confidence, 1 - likely), main_model_used=True)
    return decision


def classify_request(
    text: str,
    *,
    interaction_mode: str = "auto",
    allowed_tools: Collection[str] | None = None,
    has_screenshot: bool = False,
    attachments: Sequence[Any] = (),
    evidence_query: str | None = None,
    knowledge_available: bool = False,
    online: bool | None = None,
    public_queries: Sequence[str] = (),
    local_input: bool = False,
    search_automatic: bool = True,
    tool_mode: str | None = None,
    workspace_active: bool = False,
    privacy: Any | None = None,
    knowledge_matches: bool | None = None,
    knowledge_hits: Sequence[Mapping[str, Any]] | None = None,
    knowledge_top_score: float | None = None,
    knowledge_probe: Callable[[], tuple[bool, Sequence[Mapping[str, Any]]]] | None = None,
    decisions: Decisions | None = None,
    parallel: int | None = None,
    harness_tier: str = "compact",
) -> RoutingDecision:
    """Classify a request by rules. Only a message no rule recognises is put to the main model, if *decisions* is given.

    Reuses `route_web`, `lexical_route`, `SCREENSHOT_INTENT`, and registered `TOOLS`.
    """
    norm_mode, forced_runtime, is_override = normalize_interaction_mode(interaction_mode)
    request = text.strip()
    first_line = request.partition("\n")[0]
    allowed = set(allowed_tools) if allowed_tools is not None else set(TOOLS)
    complex_cue = _is_complex_prompt(request)

    probed = False
    resolved_available = knowledge_available
    resolved_hits: tuple[dict[str, Any], ...] | None = (
        tuple(dict(hit) for hit in knowledge_hits) if knowledge_hits is not None else None
    )
    resolved_matches = (
        bool(resolved_hits) if knowledge_matches is None and resolved_hits is not None else knowledge_matches
    )
    resolved_top_score = knowledge_top_score
    if resolved_top_score is None and resolved_hits:
        top = resolved_hits[0].get("rrf_score")
        resolved_top_score = float(top) if isinstance(top, (int, float)) else None

    def _resolve_knowledge() -> tuple[bool, bool | None, tuple[dict[str, Any], ...], float | None]:
        nonlocal probed, resolved_available, resolved_hits, resolved_matches, resolved_top_score
        if not probed and knowledge_probe is not None:
            probed = True
            has_docs, hits = knowledge_probe()
            resolved_available = bool(has_docs)
            resolved_hits = tuple(dict(hit) for hit in hits)
            resolved_matches = bool(resolved_hits)
            if resolved_hits and resolved_top_score is None:
                top = resolved_hits[0].get("rrf_score")
                resolved_top_score = float(top) if isinstance(top, (int, float)) else None
        return (
            resolved_available,
            resolved_matches,
            resolved_hits or (),
            resolved_top_score,
        )

    # 1. Screenshot / document analysis
    screenshot_cmd = bool(SCREENSHOT_INTENT.match(text)) if not local_input else False
    has_attachments = bool(attachments) or bool(ATTACHED_FILE_MARKER.search(request))

    # A question about what Jarvis can do is answered in plain chat from its feature list, without a lookup.
    if not (has_screenshot or screenshot_cmd or has_attachments) and capability_question(text):
        return RoutingDecision(
            category="quick_conversational",
            interaction_mode=norm_mode,
            resolved_mode=forced_runtime or "fast",
            override_applied=is_override,
            reason="capability_question",
            budget_profile="quick",
            web_route=WebRoute(),
            tool_route=Route(),
        )

    # List requests are settled before web routing, which would answer "find all donut shops" as a question.
    listed = list_tool(text) if tool_mode != "off" and evidence_query is None and not public_queries else None
    if listed is not None and not (has_screenshot or screenshot_cmd or has_attachments):
        tool_route = lexical_route(text, allowed) if listed != "compound" else Route()
        return RoutingDecision(
            category="multi_step_tool_workflow" if listed != "compound" else "quick_conversational",
            interaction_mode=norm_mode,
            resolved_mode=forced_runtime or ("thinking" if complex_cue else "fast"),
            override_applied=is_override,
            reason=f"tool_{tool_route.decision}" if listed != "compound" else "list_compound",
            budget_profile="tool" if listed != "compound" else "quick",
            web_route=WebRoute(),
            tool_route=tool_route,
            use_tools=listed != "compound",
        )

    # Mailbox requests are private, so they are settled before any web route can turn them into a public query.
    if (tool_mode != "off" and evidence_query is None and not public_queries
            and not (has_screenshot or screenshot_cmd or has_attachments) and mailbox_tool(text) is not None):
        tool_route = lexical_route(text, allowed)
        return RoutingDecision(
            category="multi_step_tool_workflow",
            interaction_mode=norm_mode,
            resolved_mode=forced_runtime or ("thinking" if complex_cue else "fast"),
            override_applied=is_override,
            reason=f"tool_{tool_route.decision}",
            budget_profile="tool",
            web_route=WebRoute(),
            tool_route=tool_route,
            use_tools=True,
        )

    if has_screenshot or screenshot_cmd or has_attachments or DOCUMENT_ANALYSIS.search(first_line):
        default_runtime: RuntimeMode = "thinking" if (complex_cue and not screenshot_cmd) else "fast"
        resolved = forced_runtime or default_runtime
        reason = (
            "screenshot_intent"
            if (has_screenshot or screenshot_cmd)
            else "attached_document"
            if has_attachments
            else "document_analysis"
        )
        return RoutingDecision(
            category="screenshot_document_analysis",
            interaction_mode=norm_mode,
            resolved_mode=resolved,
            override_applied=is_override,
            reason=reason,
            budget_profile="screen",
            use_screen=bool(has_screenshot or screenshot_cmd),
        )

    # 2. Current-information research (reuses web_route.route_web)
    web_route = route_web(
        text,
        online=False if evidence_query is not None else online,
        supplied=public_queries,
        local_input=local_input,
        automatic=search_automatic,
        privacy=privacy,
    )
    if web_route.queries:
        default_runtime = "thinking" if complex_cue else "fast"
        resolved = forced_runtime or default_runtime
        return RoutingDecision(
            category="current_information_research",
            interaction_mode=norm_mode,
            resolved_mode=resolved,
            override_applied=is_override,
            reason=f"web_{web_route.reason}",
            budget_profile="research",
            web_route=web_route,
            use_web=True,
        )

    # 3. Knowledge-grounded Q&A
    explicit_knowledge = evidence_query is not None
    lexical_knowledge = bool(KNOWLEDGE_QA.search(first_line))
    if explicit_knowledge:
        default_runtime = "thinking" if complex_cue else "fast"
        resolved = forced_runtime or default_runtime
        return RoutingDecision(
            category="knowledge_grounded_qa",
            interaction_mode=norm_mode,
            resolved_mode=resolved,
            override_applied=is_override,
            reason="explicit_evidence_query",
            budget_profile="knowledge",
            web_route=web_route,
            use_knowledge=True,
            knowledge_hits=resolved_hits or (),
            knowledge_top_score=resolved_top_score,
        )
    if lexical_knowledge:
        has_docs, _, hits, top_score = _resolve_knowledge()
        if has_docs or not MENTION_ONLY.search(first_line):
            default_runtime = "thinking" if complex_cue else "fast"
            resolved = forced_runtime or default_runtime
            return RoutingDecision(
                category="knowledge_grounded_qa",
                interaction_mode=norm_mode,
                resolved_mode=resolved,
                override_applied=is_override,
                reason="knowledge_cue",
                budget_profile="knowledge",
                web_route=web_route,
                use_knowledge=True,
                knowledge_hits=hits,
                knowledge_top_score=top_score,
            )

    # 4. Workspace engineering
    if workspace_active or WORKSPACE_INTENT.search(first_line):
        default_runtime = "thinking"
        resolved = forced_runtime or default_runtime
        return RoutingDecision(
            category="workspace_engineering",
            interaction_mode=norm_mode,
            resolved_mode=resolved,
            override_applied=is_override,
            reason="workspace_active" if workspace_active else "workspace_cue",
            budget_profile="workspace",
            web_route=web_route,
            use_workspace=True,
        )

    # 5. Multi-step tool workflows (reuses lexical_route over TOOLS registry)
    tool_route = lexical_route(text, allowed) if tool_mode != "off" else Route()
    if tool_mode != "off" and harness_tier == "expanded":
        tool_route = expanded_tool_route(text, allowed, tool_route)
    multi_step_cue = bool(MULTI_STEP_WORKFLOW.search(request))
    if tool_mode != "off" and (tool_route.decision != "text" or multi_step_cue):
        default_runtime = (
            "thinking"
            if (multi_step_cue or complex_cue or tool_route.decision in {"ambiguous", "model_choice"})
            else "fast"
        )
        resolved = forced_runtime or default_runtime
        reason = f"tool_{tool_route.decision}" if tool_route.decision != "text" else "multi_step_cue"
        return RoutingDecision(
            category="multi_step_tool_workflow",
            interaction_mode=norm_mode,
            resolved_mode=resolved,
            override_applied=is_override,
            reason=reason,
            budget_profile="tool",
            web_route=web_route,
            tool_route=tool_route,
            use_tools=True,
        )

    # 6. Complex reasoning
    if complex_cue:
        default_runtime = "thinking"
        resolved = forced_runtime or default_runtime
        profile = "quick" if norm_mode == "quick" else "deep"
        return RoutingDecision(
            category="complex_reasoning",
            interaction_mode=norm_mode,
            resolved_mode=resolved,
            override_applied=is_override,
            reason="complex_reasoning_cue",
            budget_profile=profile,
            web_route=web_route,
            tool_route=tool_route,
        )

    # 7. Quick conversational (default)
    default_runtime = "fast"
    resolved = forced_runtime or default_runtime
    profile = "deep" if norm_mode == "deep" else "quick"
    # High confidence for short/simple conversational turns; lower confidence for longer
    # borderline turns, which the main model may settle.
    words = request.split()
    may_need_knowledge = (len(words) >= 12) or (len(words) >= 6 and "?" in request)
    if may_need_knowledge:
        has_docs, matches, hits, top_score = _resolve_knowledge()
    else:
        has_docs, matches, hits, top_score = (
            resolved_available,
            resolved_matches,
            resolved_hits or (),
            resolved_top_score,
        )
    borderline = (len(words) >= 12) or (has_docs and len(words) >= 6 and "?" in request)
    default_conf = 0.65 if borderline else 0.92
    decision = RoutingDecision(
        category="quick_conversational",
        interaction_mode=norm_mode,
        resolved_mode=resolved,
        override_applied=is_override,
        reason="quick_conversational",
        budget_profile=profile,
        web_route=web_route,
        tool_route=tool_route,
        confidence=default_conf,
    )
    effective_knowledge_matches = (
        bool(matches)
        if parallel == 1
        else (has_docs if matches is None else matches)
    )
    settled = _apply_decisions(
        decision,
        request,
        forced_runtime=forced_runtime,
        knowledge_matches=effective_knowledge_matches,
        decisions=None if parallel == 1 else decisions,
        parallel=parallel,
    )
    if settled.use_knowledge and hits:
        return replace(settled, knowledge_hits=hits, knowledge_top_score=top_score)
    return settled
