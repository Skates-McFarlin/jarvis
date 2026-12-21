"""Route only the current user turn. Source text and task history never authorize actions.

Provides:
- `lexical_route`: scoped tool-proposal routing over registered TOOLS.
- `classify_request`: fast, deterministic Step 10A adaptive request routing across
  the seven turn categories and Auto / Quick / Deep interaction modes with zero
  extra LLM calls.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Callable, Collection, Mapping, Sequence

from .decisions import DEEP, DOCUMENTS, Decisions
from .routing_rules import (
    ABOUT_JARVIS,
    ACTION_TAIL_MAX,
    ATTACHED_FILE_MARKER,
    BATCH_NAMED,
    BODY_INTRO,
    CATEGORY_LABELS,
    CLIPBOARD,
    COMPARE_VERB,
    COMPLEX_REASONING,
    CSV_NAME,
    DOCUMENT_ANALYSIS,
    DRAFT,
    DRAFTS_FOLDER,
    DRAFT_OBJECT,
    DRAFT_PATH,
    DRAFT_PLURAL,
    DRAFT_VERB,
    EACH_ROW,
    EMAIL_DRAFT_ACTION,
    EMAIL_DRAFT_DEST,
    EMAIL_WORD,
    EXCLUSION_SOURCE,
    EXCLUSION_WORD,
    EXPANDED_TOOL_HINT,
    GATHER_STRONG,
    GATHER_WEAK,
    GATHER_WEB,
    INTERACTION_MODES,
    INTERACTION_MODE_LABELS,
    InteractionMode,
    KNOWLEDGE_QA,
    LIST_CLAUSES,
    LIST_CUE,
    LIST_NOUN,
    LIST_QUESTION,
    LIST_REF,
    LIST_WORD,
    MAIL_COMMAND,
    MAIL_FROM,
    MAIL_LOOK,
    MAIL_MANY,
    MAIL_PEOPLE,
    MAIL_PLACE,
    MAIL_READ,
    MAIL_SKIP,
    MAIL_TOOLS,
    MCP,
    MENTION_ONLY,
    MULTI_STEP_WORKFLOW,
    NAMED_TOOL,
    PATH,
    READ,
    Route,
    RuntimeMode,
    SCREENSHOT_INTENT,
    TEMPLATE,
    TurnCategory,
    WANTS_CODE,
    WORKSPACE_INTENT,
    WRITE_EMAILS,
    WRITE_FOR,
    _FILE_NEXT,
    _batch_request,
    _list_operation,
    _list_request,
    _mailbox_request,
    _route_request,
    action_tail,
    capability_question,
    draft_targets,
    expanded_tool_candidates,
    expanded_tool_route,
    lexical_route,
    list_tool,
    mailbox_tool,
)
from .tool_schema import TOOLS
from .web_route import WebRoute, route_web

if TYPE_CHECKING:
    from .skill_runner import SkillMatch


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
    compiled_skill_id: int | None = None
    compiled_skill_name: str | None = None
    skill_match: SkillMatch | None = None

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
        data = {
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
        if self.compiled_skill_id is not None:
            data["compiled_skill_id"] = self.compiled_skill_id
            data["compiled_skill_name"] = self.compiled_skill_name
        return data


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
    skill_state: Any | None = None,
    plan_mode: bool = False,
    skill_matcher: Callable[[str], SkillMatch | None] | None = None,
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

    # Fast deterministic compiled skill hot-path match (zero LLM calls; skips write skills in Plan Mode).
    if (
        tool_mode != "off"
        and evidence_query is None
        and not public_queries
        and not (has_screenshot or screenshot_cmd or has_attachments)
        and (skill_matcher is not None or skill_state is not None)
    ):
        if skill_matcher is not None:
            matched_skill = skill_matcher(text)
        else:
            from .skill_runner import match_compiled_skill

            matched_skill = match_compiled_skill(
                skill_state,
                text,
                plan_mode=plan_mode,
                allowed_tools=allowed,
            )
        if matched_skill is not None:
            fallback_route = lexical_route(text, allowed)
            if harness_tier == "expanded":
                fallback_route = expanded_tool_route(text, allowed, fallback_route)
            return RoutingDecision(
                category="multi_step_tool_workflow",
                interaction_mode=norm_mode,
                resolved_mode=forced_runtime or "fast",
                override_applied=is_override,
                reason=f"compiled_skill:{matched_skill.skill['name']}",
                budget_profile="tool",
                web_route=WebRoute(),
                tool_route=fallback_route,
                use_tools=True,
                confidence=1.0,
                compiled_skill_id=int(matched_skill.skill["id"]),
                compiled_skill_name=str(matched_skill.skill["name"]),
                skill_match=matched_skill,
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
