"""Route only the current user turn. Source text and task history never authorize actions.

Provides:
- `lexical_route`: scoped tool-proposal routing over registered TOOLS.
- `classify_request`: fast, deterministic Step 10A adaptive request routing across
  the seven turn categories and Auto / Quick / Deep interaction modes with zero
  extra LLM calls.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Collection, Literal, Sequence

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
    r"workspace_(?:list|search|read|status|diff|plan)|"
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
                  r"|tell me (?:what|which).{0,35} (?:in|from))\b", re.I)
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
MENTION_ONLY = re.compile(
    r"^\s*(?:how (?:do|can|should|would|to)|can (?:jarvis|this app|you (?:explain|tell me how))|"
    r"explain how|should I|what (?:is(?!\s+in\b)|does|if)|"
    r"(?:please )?(?:do not|don['’]t|never|avoid|no need to))\b", re.I,
)


@dataclass(frozen=True)
class Route:
    names: tuple[str, ...] = ()
    target: str | None = None
    decision: str = "text"


def mailbox_tool(text):
    """Return the mailbox tool the current request asks for, or None."""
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


def lexical_route(text, allowed):
    # Route on the request line only. Draft body text can contain file names or action words.
    request = text.partition("\n")[0]
    mail = mailbox_tool(text)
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
    if READ.search(scan) and (targets or names_file):
        scores["file_read"] = 4 + bool(targets)
    if mail is not None:
        scores[mail] = 7
    if email_draft_intent:
        scores["email_draft_create"] = 7
    if (not email_draft_intent or targets) and DRAFT.search(scan) and (DRAFT_OBJECT.search(scan) or targets) and (
        targets or re.search(r"\b(?:save|export|artifact|file|markdown)\b", scan, re.I)
    ):
        scores["draft_create"] = 4 + bool(targets)
    if CLIPBOARD.search(scan) and re.search(r"\b(?:read|show|paste|copy|write|set|clear|what)\b", scan, re.I):
        name = "clipboard_write" if re.search(r"\b(?:copy|write|set|clear)\b", scan, re.I) else "clipboard_read"
        scores[name] = 6
    if mail is None and MCP.search(scan) and READ.search(scan):
        scores["mcp_read"] = 6
    names = tuple(sorted((name for name in scores if name in allowed), key=lambda name: (-scores[name], name)))[:3]
    if not scores:
        return Route()
    if not names:
        return Route(decision="denied" if mail is None else "mail_unavailable")
    if len(scores) > 1 or len(targets) > 1:
        return Route(names, decision="ambiguous")
    if TOOLS[names[0]].explicit:
        return Route(names, decision="explicit_required")
    if names[0] == "email_draft_create" or names[0] in MAIL_TOOLS:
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
    system_one_used: bool = False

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
            "system_one_used": self.system_one_used,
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


def narrow_candidate_tools(
    text: str,
    allowed_tools: Collection[str],
    *,
    system_one: Any | None = None,
    max_tools: int | None = None,
    min_tools: int | None = None,
    task_id: int | None = None,
) -> tuple[str, ...]:
    """Narrow registered tool schemas to 2-4 relevant tools via System One when active."""
    candidates = tuple(sorted(name for name in allowed_tools if name in TOOLS))
    if system_one is None or len(candidates) <= 2:
        return candidates
    from .system_one import narrow_tools
    return narrow_tools(
        text,
        candidates,
        {name: TOOLS[name].description for name in candidates},
        system_one,
        max_tools=max_tools,
        min_tools=min_tools,
        task_id=task_id,
    )


def _apply_system_one_tiebreaker(
    decision: RoutingDecision,
    text: str,
    *,
    forced_runtime: RuntimeMode | None,
    knowledge_available: bool,
    system_one: Any | None,
    task_id: int | None = None,
) -> RoutingDecision:
    """Invoke System One ONLY when deterministic confidence is below threshold (0ms on high confidence)."""
    if system_one is None or not getattr(system_one, "active", False):
        return decision
    gates = getattr(system_one, "gates", None)
    if gates is not None and not getattr(gates, "routing_tiebreaker", True):
        return decision
    threshold = getattr(getattr(system_one, "thresholds", None), "routing_confidence_threshold", 0.80)
    if decision.confidence >= threshold:
        return decision

    # Only tie-break ambiguous/default turns (never override strong explicit categories).
    if decision.category == "quick_conversational":
        from dataclasses import replace as _replace
        # 1. Check knowledge retrieval vs direct reply if local knowledge base has docs.
        if knowledge_available:
            kb_choice = system_one.evaluate_choice(
                text,
                "Does answering this request require retrieving from the local knowledge base or can it be answered directly?",
                ("knowledge", "direct"),
                gate="routing_tiebreaker_knowledge",
                task_id=task_id,
            )
            if not kb_choice.fallback and kb_choice.choice == "knowledge" and kb_choice.confidence >= 0.65:
                resolved = forced_runtime or decision.resolved_mode
                return _replace(
                    decision,
                    category="knowledge_grounded_qa",
                    resolved_mode=resolved,
                    reason="system_one_knowledge_tiebreak",
                    budget_profile="knowledge",
                    use_knowledge=True,
                    confidence=kb_choice.confidence,
                    system_one_used=True,
                )

        # 2. Break Fast vs Thinking mode tie when in Auto mode.
        if forced_runtime is None:
            mode_choice = system_one.evaluate_choice(
                text,
                "Does this request require deep multi-step thinking or a fast direct response?",
                ("fast", "thinking"),
                gate="routing_tiebreaker_mode",
                task_id=task_id,
            )
            if not mode_choice.fallback and mode_choice.choice == "thinking" and mode_choice.confidence >= 0.70:
                return _replace(
                    decision,
                    category="complex_reasoning",
                    resolved_mode="thinking",
                    reason="system_one_thinking_tiebreak",
                    budget_profile="deep",
                    confidence=mode_choice.confidence,
                    system_one_used=True,
                )
            if not mode_choice.fallback:
                return _replace(
                    decision,
                    confidence=max(decision.confidence, mode_choice.confidence),
                    system_one_used=True,
                )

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
    system_one: Any | None = None,
    on_event: Any | None = None,
    task_id: int | None = None,
) -> RoutingDecision:
    """Fast, deterministic request classifier with zero LLM calls.

    Reuses `route_web`, `lexical_route`, `SCREENSHOT_INTENT`, and registered `TOOLS`.
    """
    norm_mode, forced_runtime, is_override = normalize_interaction_mode(interaction_mode)
    request = text.strip()
    first_line = request.partition("\n")[0]
    allowed = set(allowed_tools) if allowed_tools is not None else set(TOOLS)
    complex_cue = _is_complex_prompt(request)

    # 1. Screenshot / document analysis
    screenshot_cmd = bool(SCREENSHOT_INTENT.match(text)) if not local_input else False
    has_attachments = bool(attachments) or bool(ATTACHED_FILE_MARKER.search(request))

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
        system_one=system_one,
        on_event=on_event,
        task_id=task_id,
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
    if explicit_knowledge or (lexical_knowledge and (knowledge_available or not MENTION_ONLY.search(first_line))):
        default_runtime = "thinking" if complex_cue else "fast"
        resolved = forced_runtime or default_runtime
        return RoutingDecision(
            category="knowledge_grounded_qa",
            interaction_mode=norm_mode,
            resolved_mode=resolved,
            override_applied=is_override,
            reason="explicit_evidence_query" if explicit_knowledge else "knowledge_cue",
            budget_profile="knowledge",
            web_route=web_route,
            use_knowledge=True,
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
    multi_step_cue = bool(MULTI_STEP_WORKFLOW.search(request))
    if tool_mode != "off" and (tool_route.decision != "text" or multi_step_cue):
        default_runtime = "thinking" if (multi_step_cue or complex_cue or tool_route.decision == "ambiguous") else "fast"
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
    # borderline turns so System One can tie-break only when genuinely ambiguous.
    words = request.split()
    borderline = (len(words) >= 12) or (knowledge_available and len(words) >= 6 and "?" in request)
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
    return _apply_system_one_tiebreaker(
        decision,
        request,
        forced_runtime=forced_runtime,
        knowledge_available=knowledge_available,
        system_one=system_one,
        task_id=task_id,
    )

