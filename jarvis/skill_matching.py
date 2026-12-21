"""Deterministic hot-path skill matching, input extraction, and error sanitization.

Strict import boundary: this module must never import PySide6 or any GUI toolkit.
"""

from __future__ import annotations

import ast
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
import json
import re
from typing import Any

from .prompt_boundary import sanitize_untrusted_text
from .secret_redaction import (
    EMAIL_RE as _EMAIL_RE,
    KV_SECRET_RE as _KV_SECRET_RE,
    PEM_BLOCK_RE as _PEM_BLOCK_RE,
    SECRET_VALUE_RE as _SECRET_VALUE_RE,
    UNIX_PATH_RE as _UNIX_PATH_RE,
    URL_RE as _URL_RE,
    WIN_PATH_RE as _WIN_PATH_RE,
    scrub_sensitive_text,
)
from .skill_bank import SkillBank
from .skill_traces import normalize_intent_signature
from .skill_verify import validate_value_against_schema
from .tool_schema import READ_ONLY_TOOLS, TOOLS


MAX_ERROR_CHARS = 400

_RESERVED_SANDBOX_TOOLS = frozenset({"get_inputs", "emit_output", "fuzzy_step"})
_BATCH_READ_TOOLS = frozenset({"read_csv", "file_read", "draft_read", "email_search", "email_read", "mcp_list_tools"})
_BATCH_WRITE_TOOLS = frozenset({"save_csv", "draft_create", "email_draft_create"})
_SKILL_WRITE_TOOLS = frozenset({
    "save_csv",
    *(name for name, spec in TOOLS.items() if spec.writes or name not in READ_ONLY_TOOLS),
})
_TOOL_PARAMETERS: dict[str, tuple[str, ...]] = {
    "read_csv": ("name",),
    "save_csv": ("name", "rows"),
    **{
        name: tuple(TOOLS[name].schema.model_fields)
        for name in ("file_read", "draft_read", "email_search", "email_read", "draft_create", "email_draft_create",
                     "mcp_list_tools")
        if name in TOOLS
    },
}

# Policy/user-gate ToolError codes that must NEVER trigger silent fallback or mark a skill needs_repair.
_NON_FALLBACK_ERROR_CODES = frozenset({
    "canceled",
    "plan_mode",
    "permission_denied",
    "explicit_required",
    "confirmation_required",
    "confirmation_denied",
    "approval_pending",
    "task_changed",
})

_SANDBOX_PROPAGATE_CODES = _NON_FALLBACK_ERROR_CODES | frozenset({
    "limit",
    "fuzzy_limit",
    "fuzzy_failed",
    "schema_violation",
    "invalid_arguments",
    "output_missing",
    "assertion_failed",
})

# Lightweight mention-only / capability-question guard (keeps module acyclic with routing.py).
_QUESTION_OR_REFUSAL_RE = re.compile(
    r"^\s*(?:(?:hey |ok )?jarvis[, ]+)?"
    r"(?:(?:thanks|thank you|ok(?:ay)?|great|cool|got it|sure)[.!,]*\s+)?"
    r"(?:how (?:do|can|should|would|to)|explain how|is it possible|would it be possible|"
    r"are you able|would you be able|is there a way|do you (?:have a way|have the ability|support|know how)|"
    r"does jarvis|can jarvis|could jarvis|what (?:can|could|else can) (?:you|jarvis)|"
    r"should I|what if|(?:please )?(?:do not|don['’]t|never|avoid|no need to))\b",
    re.I,
)

_STOPWORDS = frozenset({
    "a", "an", "the", "to", "from", "into", "for", "of", "in", "on", "at", "by", "with",
    "and", "or", "my", "our", "your", "this", "that", "these", "those", "please", "using",
    "via", "as", "out", "all", "me", "us", "file", "files", "list",
})

_PLACEHOLDER_RE = re.compile(r"^<[^>]+>$")
_FILE_TOKEN_RE = re.compile(
    r'"([^"\r\n]+\.[A-Za-z0-9]{1,8})"'
    r"|'([^'\r\n]+\.[A-Za-z0-9]{1,8})'"
    r"|(?<![\w@])((?:[A-Za-z]:[\\/])?(?:[\w.-]+[\\/])*[\w.-]+\.[A-Za-z0-9]{1,8})(?=$|[\s.,;!?):'\"])",
    re.I,
)
_EMAIL_RE = re.compile(r"(?<!\w)[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b")
_QUOTED_STR_RE = re.compile(r'"([^"\r\n]+)"|\'([^\'\r\n]+)\'')
_NUMBER_RE = re.compile(r"(?<![\w.-])(-?\d+(?:\.\d+)?)(?![\w.-])")


_SOURCE_PROP_HINTS = ("source", "src", "input", "in_", "from", "read", "origin", "file", "path", "doc", "note")
_TARGET_PROP_HINTS = ("target", "dst", "dest", "output", "out_", "into", "save", "write", "draft", "export")
_EMAIL_PROP_HINTS = ("email", "recipient", "sender", "to", "cc", "bcc", "address")
_QUERY_PROP_HINTS = ("query", "search", "subject", "topic", "filter", "keyword", "term")


@dataclass(frozen=True)
class SkillMatch:
    """Deterministic hot-path match of a user request against an active compiled skill."""

    skill: dict[str, Any]
    inputs: dict[str, Any]
    score: float
    match_reason: str
    performs_writes: bool



def sanitize_skill_error(error: Any, *, max_chars: int = MAX_ERROR_CHARS) -> str:
    """Scrub secrets, emails, URLs, local paths, and control tokens from skill error notes."""
    raw = str(error or "").strip()
    if not raw:
        return "Skill execution failed."
    cleaned = " ".join(raw.split())
    cleaned = scrub_sensitive_text(cleaned, include_pii_and_paths=True)
    cleaned = sanitize_untrusted_text(cleaned)
    if len(cleaned) > max_chars:
        cleaned = cleaned[: max_chars - 3].rstrip() + "..."
    return cleaned or "Skill execution failed."


def skill_referenced_tools(skill: Mapping[str, Any]) -> set[str]:
    """Return known Jarvis/batch tool names referenced by the skill's code or assertions."""
    code = str(skill.get("deterministic_code") or "")
    referenced: set[str] = set()
    known = set(TOOLS) | {"read_csv", "save_csv"}
    if code.strip():
        try:
            tree = ast.parse(code, "skill")
        except SyntaxError:
            return set(_SKILL_WRITE_TOOLS)
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in known:
                referenced.add(node.id)
    assertions = skill.get("assertions")
    if isinstance(assertions, list):
        for item in assertions:
            if isinstance(item, Mapping):
                for tool_name in item.get("expected_tool_calls") or ():
                    if isinstance(tool_name, str) and tool_name in known:
                        referenced.add(tool_name)
    return referenced


def skill_performs_writes(skill: Mapping[str, Any]) -> bool:
    """Return True if the compiled skill references any write-capable tool or cannot be parsed."""
    code = str(skill.get("deterministic_code") or "")
    if not code.strip():
        return True
    try:
        ast.parse(code, "skill")
    except SyntaxError:
        return True
    return bool(skill_referenced_tools(skill) & _SKILL_WRITE_TOOLS)


def skill_tools_permitted(skill: Mapping[str, Any], allowed_tools: Collection[str] | None) -> bool:
    """Return True when every Jarvis tool referenced by the skill is permitted in allowed_tools."""
    if allowed_tools is None:
        return True
    allowed = set(allowed_tools)
    for name in skill_referenced_tools(skill):
        if name == "read_csv":
            if "draft_read" not in allowed and "batch_run" not in allowed:
                return False
        elif name == "save_csv":
            if "draft_create" not in allowed and "batch_run" not in allowed:
                return False
        elif name in TOOLS and name not in allowed:
            return False
    return True


def _stem_token(token: str) -> str:
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 4 and token.endswith("es") and token[-3] in "sxz":
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def _split_signature_tokens(signature: str) -> tuple[set[str], Counter[str]]:
    words: set[str] = set()
    placeholders: Counter[str] = Counter()
    for token in signature.split():
        if _PLACEHOLDER_RE.fullmatch(token):
            placeholders[token] += 1
        elif token not in _STOPWORDS and len(token) >= 2:
            words.add(_stem_token(token))
    return words, placeholders


def _explicit_regex_match(pattern: str, text: str) -> tuple[bool, dict[str, Any]]:
    stripped = pattern.strip()
    raw_regex: str | None = None
    if stripped.lower().startswith("regex:"):
        raw_regex = stripped[6:].strip()
    elif len(stripped) >= 2 and stripped.startswith("/") and stripped.endswith("/"):
        raw_regex = stripped[1:-1]
    if not raw_regex:
        return False, {}
    try:
        match = re.search(raw_regex, text, re.IGNORECASE)
    except re.error:
        return False, {}
    if match is None:
        return False, {}
    groups = {k: v for k, v in match.groupdict().items() if v is not None}
    return True, groups


def _score_pattern_match(text: str, norm_text: str, skill: Mapping[str, Any]) -> tuple[float, str, dict[str, Any]]:
    intent_pattern = str(skill.get("intent_pattern") or "").strip()
    if not intent_pattern:
        return 0.0, "", {}

    # 1. Explicit regex pattern.
    matched, groups = _explicit_regex_match(intent_pattern, text)
    if matched:
        return 0.98, "regex", groups

    # 2. Exact normalized intent signature match.
    norm_pattern = normalize_intent_signature(intent_pattern)
    if norm_text == intent_pattern.casefold() or norm_text == norm_pattern:
        return 1.0, "exact_intent", {}

    examples = [str(ex).strip() for ex in (skill.get("trigger_examples") or ()) if str(ex).strip()]
    for ex in examples:
        matched_ex, groups_ex = _explicit_regex_match(ex, text)
        if matched_ex:
            return 0.96, "trigger_regex", groups_ex
        if norm_text == normalize_intent_signature(ex):
            return 0.95, "exact_trigger", {}

    # 3. Deterministic content-keyword + placeholder coverage match.
    text_words, text_placeholders = _split_signature_tokens(norm_text)
    best_score = 0.0
    best_reason = ""
    candidates = [("intent_keywords", norm_pattern)] + [
        ("trigger_keywords", normalize_intent_signature(ex)) for ex in examples
    ]
    for reason, cand_sig in candidates:
        cand_words, cand_placeholders = _split_signature_tokens(cand_sig)
        if not cand_words:
            continue
        if len(cand_words) < 2 and not cand_placeholders:
            continue
        # Every placeholder type in the candidate pattern must be satisfied by the request.
        if any(text_placeholders[ph] < cnt for ph, cnt in cand_placeholders.items()):
            continue
        if not cand_words.issubset(text_words):
            continue
        coverage = len(cand_words) / max(1, len(text_words))
        if coverage < 0.35:
            continue
        score = round(0.75 + 0.15 * coverage, 4)
        if score > best_score:
            best_score = score
            best_reason = reason
    return best_score, best_reason, {}


def _extract_files_by_extension(text: str) -> list[tuple[str, str, int]]:
    """Return ordered (filename, lower_ext, start_pos) tuples found in text, deduplicated by filename."""
    found: list[tuple[str, str, int]] = []
    seen: set[str] = set()
    for match in _FILE_TOKEN_RE.finditer(text):
        raw = match.group(1) or match.group(2) or match.group(3) or ""
        cleaned = raw.strip()
        if not cleaned or _EMAIL_RE.fullmatch(cleaned):
            continue
        if cleaned.startswith(("http://", "https://", "www.")):
            continue
        ext = "." + cleaned.rsplit(".", 1)[-1].lower()
        key = cleaned.casefold()
        if key not in seen:
            seen.add(key)
            found.append((cleaned, ext, match.start()))
    return found


def _prepositional_file_role(text: str, start_pos: int) -> str | None:
    prefix = text[max(0, start_pos - 28):start_pos].casefold()
    if re.search(r"\b(?:into|to|as|save(?:\s+as)?|write(?:\s+to)?|output(?:\s+to)?|export(?:\s+to)?)\s*$", prefix):
        return "target"
    if re.search(r"\b(?:from|in|of|read|open|inspect|load|source)\s*$", prefix):
        return "source"
    return None


def _coerce_typed_value(raw: Any, prop_schema: Mapping[str, Any]) -> Any:
    expected = prop_schema.get("type")
    if isinstance(expected, list):
        expected = next((t for t in expected if t != "null"), None)
    if expected == "integer":
        if isinstance(raw, int) and not isinstance(raw, bool):
            return raw
        if isinstance(raw, str) and re.fullmatch(r"-?\d+", raw.strip()):
            return int(raw.strip())
    elif expected == "number":
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            return raw
        if isinstance(raw, str):
            try:
                val = float(raw.strip())
                return int(val) if val.is_integer() and "." not in raw else val
            except ValueError:
                pass
    elif expected == "boolean":
        if isinstance(raw, bool):
            return raw
        if isinstance(raw, str):
            low = raw.strip().casefold()
            if low in {"true", "yes", "1", "on"}:
                return True
            if low in {"false", "no", "0", "off"}:
                return False
    elif expected == "string":
        if isinstance(raw, str):
            return raw
    return raw


def _assertion_example_for(skill: Mapping[str, Any], prop_name: str) -> Any:
    assertions = skill.get("assertions")
    if not isinstance(assertions, list):
        return None
    for item in assertions:
        if isinstance(item, Mapping):
            inputs = item.get("inputs")
            if isinstance(inputs, Mapping) and prop_name in inputs:
                return inputs[prop_name]
    return None


def _expected_file_ext(prop_name: str, prop_schema: Mapping[str, Any], example: Any) -> str | None:
    low = prop_name.casefold()
    if "csv" in low:
        return ".csv"
    if low.endswith("_md") or low == "md" or "markdown" in low:
        return ".md"
    if low.endswith("_txt") or low == "txt":
        return ".txt"
    pattern = str(prop_schema.get("pattern") or "")
    if ".csv" in pattern.casefold() or r"\.csv" in pattern.casefold():
        return ".csv"
    if isinstance(example, str) and "." in example and not _EMAIL_RE.fullmatch(example):
        ext = "." + example.rsplit(".", 1)[-1].lower()
        if re.fullmatch(r"\.[a-z0-9]{1,8}", ext):
            return ext
    if any(hint in low for hint in ("file", "path", "draft", "doc", "note", "table", "list")):
        return "*"
    return None


def extract_skill_inputs(
    text: str,
    skill: Mapping[str, Any],
    *,
    regex_groups: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministically extract structured inputs matching skill['input_schema'] from user text."""
    input_schema = skill.get("input_schema") if isinstance(skill.get("input_schema"), Mapping) else {}
    properties = input_schema.get("properties") if isinstance(input_schema.get("properties"), Mapping) else {}
    if not properties:
        return dict(regex_groups) if regex_groups else {}

    extracted: dict[str, Any] = {}
    if regex_groups:
        for key, val in regex_groups.items():
            if key in properties and val is not None:
                extracted[key] = _coerce_typed_value(val, properties[key])

    # Pass 1: Explicit key=value or key: value tokens in text.
    for prop_name, prop_schema in properties.items():
        if prop_name in extracted or not isinstance(prop_schema, Mapping):
            continue
        label_pat = re.escape(prop_name).replace("_", r"[_ ]")
        kv_match = re.search(
            rf"(?<!\w){label_pat}\s*[:=]\s*(?:\"([^\"]+)\"|'([^']+)'|([^\s,;]+))",
            text,
            re.IGNORECASE,
        )
        if kv_match:
            val = kv_match.group(1) or kv_match.group(2) or kv_match.group(3)
            extracted[prop_name] = _coerce_typed_value(val, prop_schema)

    # Pass 2: File path extraction by extension and prepositional/positional role.
    files = _extract_files_by_extension(text)
    used_file_indices: set[int] = set()
    file_props: list[tuple[str, Mapping[str, Any], str, str]] = []
    for prop_name, prop_schema in properties.items():
        if prop_name in extracted or not isinstance(prop_schema, Mapping):
            continue
        prop_type = prop_schema.get("type")
        if prop_type not in (None, "string") and not (isinstance(prop_type, list) and "string" in prop_type):
            continue
        example = _assertion_example_for(skill, prop_name)
        want_ext = _expected_file_ext(prop_name, prop_schema, example)
        if want_ext is None:
            continue
        low = prop_name.casefold()
        if any(hint in low for hint in _TARGET_PROP_HINTS):
            role = "target"
        elif any(hint in low for hint in _SOURCE_PROP_HINTS):
            role = "source"
        else:
            role = "any"
        file_props.append((prop_name, prop_schema, want_ext, role))

    # Assign role-matched files first, then positional fallback.
    for pass_strict in (True, False):
        for prop_name, _prop_schema, want_ext, role in file_props:
            if prop_name in extracted:
                continue
            for idx, (fname, fext, start_pos) in enumerate(files):
                if idx in used_file_indices:
                    continue
                if want_ext != "*" and fext != want_ext:
                    continue
                prep_role = _prepositional_file_role(text, start_pos)
                if pass_strict:
                    if role == "any" or prep_role != role:
                        continue
                extracted[prop_name] = fname
                used_file_indices.add(idx)
                break

    # Pass 3: Emails, enums, numbers, booleans, quoted strings, queries, and defaults.
    emails = _EMAIL_RE.findall(text)
    used_emails = 0
    quoted = [a or b for a, b in _QUOTED_STR_RE.findall(text) if (a or b).strip()]
    used_quoted = 0
    numbers = _NUMBER_RE.findall(text)
    used_numbers = 0

    for prop_name, prop_schema in properties.items():
        if prop_name in extracted or not isinstance(prop_schema, Mapping):
            continue
        low = prop_name.casefold()
        prop_type = prop_schema.get("type")
        if isinstance(prop_type, list):
            prop_type = next((t for t in prop_type if t != "null"), None)
        enum_vals = prop_schema.get("enum")

        # Enum match in text.
        if isinstance(enum_vals, list):
            for option in enum_vals:
                if isinstance(option, str) and re.search(rf"\b{re.escape(option)}\b", text, re.IGNORECASE):
                    extracted[prop_name] = option
                    break
            if prop_name in extracted:
                continue

        # Email address match.
        example = _assertion_example_for(skill, prop_name)
        wants_email = any(h in low for h in _EMAIL_PROP_HINTS) or (
            isinstance(example, str) and bool(_EMAIL_RE.fullmatch(example))
        )
        if wants_email and emails:
            if prop_type == "array":
                extracted[prop_name] = list(emails)
            elif used_emails < len(emails):
                extracted[prop_name] = emails[used_emails]
                used_emails += 1
            continue

        # Numeric types.
        if prop_type in {"integer", "number"}:
            ctx_match = re.search(
                rf"\b(?:{re.escape(low).replace('_', r'[_ ]')}|limit|top|max|first|count)\s+(\d+(?:\.\d+)?)\b",
                text,
                re.IGNORECASE,
            )
            if ctx_match:
                extracted[prop_name] = _coerce_typed_value(ctx_match.group(1), prop_schema)
            elif used_numbers < len(numbers):
                extracted[prop_name] = _coerce_typed_value(numbers[used_numbers], prop_schema)
                used_numbers += 1
            elif "default" in prop_schema:
                extracted[prop_name] = prop_schema["default"]
            continue

        # Boolean types.
        if prop_type == "boolean":
            if "default" in prop_schema:
                extracted[prop_name] = prop_schema["default"]
            continue

        # General string extraction (queries, subjects, filters, prompts).
        if prop_type in (None, "string"):
            if low in {"request", "prompt", "user_text", "input_text"}:
                extracted[prop_name] = text.strip()
                continue
            if any(h in low for h in _QUERY_PROP_HINTS):
                q_match = re.search(
                    r"\b(?:for|about|regarding|matching|with\s+subject)\s+(?:\"([^\"]+)\"|'([^']+)'|([^.,;?!\n]+))",
                    text,
                    re.IGNORECASE,
                )
                if q_match:
                    candidate_q = (q_match.group(1) or q_match.group(2) or q_match.group(3) or "").strip()
                    candidate_q = re.sub(r"\s+\b(?:limit|top|max)\s+\d+\s*$", "", candidate_q, flags=re.I).strip()
                    if candidate_q:
                        extracted[prop_name] = candidate_q
                        continue
            if used_quoted < len(quoted):
                extracted[prop_name] = quoted[used_quoted]
                used_quoted += 1
                continue
            if "default" in prop_schema:
                extracted[prop_name] = prop_schema["default"]
                continue

    return extracted


def match_compiled_skill(
    state: Any,
    text: str,
    *,
    plan_mode: bool = False,
    allowed_tools: Collection[str] | None = None,
    skills: Sequence[Mapping[str, Any]] | None = None,
) -> SkillMatch | None:
    """Deterministically match text against status='active' compiled skills (zero LLM calls).

    Skips any skill that performs writes when plan_mode=True.
    """
    raw = str(text or "").strip()
    if not raw:
        return None
    first_line = raw.partition("\n")[0]
    if _QUESTION_OR_REFUSAL_RE.search(first_line):
        return None

    if skills is None:
        if state is None:
            return None
        active_skills = SkillBank(state).list(status="active", limit=100)
    else:
        active_skills = [dict(s) for s in skills if str(s.get("status", "")).lower() == "active"]

    if not active_skills:
        return None

    norm_text = normalize_intent_signature(raw)
    candidates: list[tuple[tuple[float, int, int, int], SkillMatch]] = []

    for skill in active_skills:
        if str(skill.get("status", "")).lower() != "active":
            continue
        writes = skill_performs_writes(skill)
        if plan_mode and writes:
            continue
        if not skill_tools_permitted(skill, allowed_tools):
            continue

        score, reason, regex_groups = _score_pattern_match(raw, norm_text, skill)
        if score <= 0.0:
            continue

        inputs = extract_skill_inputs(raw, skill, regex_groups=regex_groups)
        input_schema = skill.get("input_schema") if isinstance(skill.get("input_schema"), Mapping) else {}
        if validate_value_against_schema(inputs, dict(input_schema), path="inputs"):
            continue

        rank = (
            score,
            int(skill.get("pass_count", 0)),
            int(skill.get("version", 1)),
            int(skill.get("id", 0)),
        )
        candidates.append((
            rank,
            SkillMatch(
                skill=dict(skill),
                inputs=inputs,
                score=score,
                match_reason=reason,
                performs_writes=writes,
            ),
        ))

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


