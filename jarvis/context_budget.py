"""Deterministic token-budget allocation and truncation/summarization priority.

Respects the active model's context limit without extra LLM calls.
Preserves unresolved constraints, source citations, and user preferences under overflow.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence


BUCKET_NAMES: tuple[str, ...] = ("system", "history", "knowledge", "tool_outputs", "attachments")
REDISTRIBUTION_PRIORITY: tuple[str, ...] = ("system", "knowledge", "tool_outputs", "attachments", "history")

MESSAGE_FRAMING_TOKENS = 6
REPLY_PRIMING_TOKENS = 12
VISION_IMAGE_TOKENS = 512
DEFAULT_EXTENDED_KNOWLEDGE_CAP_RATIO = 0.30
# Size of the note that carries constraints and preferences from turns dropped from the prompt.
HISTORY_SUMMARY_TOKENS = 192

# Token estimate, fitted to llama-tokenize counts from MiniCPM5 and Ornith 1.0 (which uses the Qwen 3.5 tokenizer)
# on prose, code, prompts, JSON, CSV, logs, URLs, hashes, base64, emoji and non-English text. It takes the larger of:
# - a byte count: a quarter token per byte, half a token per ASCII punctuation mark; and
# - a floor of one token per word, punctuation mark and line break, and two per emoji or other symbol.
# Both count a word that contains a digit at one token per character, with the space before it: the Qwen 3.5
# tokenizer splits numbers into single digits and gives the separators in numbers, dates and hashes a token each.
# Across 40 samples it never came out below the real count for either model. It overcounts English prose by about
# 5 to 20 per cent and number-heavy text by up to 2.5 times on MiniCPM5, which keeps several digits in one token.
# The lookbehind only lets a match start where a word starts. Without it, a long word with no digit, such as minified
# code, is scanned again from each of its characters.
_NUMERIC_RUN_RE = re.compile(
    r"""(?:\s|(?<![^\s"'\[\]{}()<>]))[^\s"'\[\]{}()<>]*\d[^\s"'\[\]{}()<>]*""")
_PUNCT_RE = re.compile(r"""[!-/:-@\[-`{-~]""")
_WORD_RE_TOKENS = re.compile(r"[^\W\d_]+")
_LINE_BREAK_RE = re.compile(r"\n[ \t]*")
_REST_BYTES_PER_TOKEN = 4
# The most UTF-8 bytes one estimated token can stand for. Converts token budgets to byte budgets.
PROMPT_BYTES_PER_TOKEN = 4

_VOLATILE_PREFIX_PATTERNS: tuple[re.Pattern[str], ...] = (
    # ISO-8601 timestamps (e.g. 2026-12-06T15:35:05Z or 2026-12-06 15:35:05-05:00)
    re.compile(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b"),
    # Explicit volatile key=value / key: value tokens (timestamps, turn counters, random IDs)
    re.compile(
        r"\b(?:timestamp(?:_utc|_ms)?|current_time|now_utc|turn_id|run_id|request_id|session_id|trace_id|nonce|turn_counter|turn_number)\s*[:=]\s*[^\s,;\]\)\"']+",
        re.IGNORECASE,
    ),
    # Inline turn counters like "Turn #42"
    re.compile(r"\bturn\s*#\s*\d+\b", re.IGNORECASE),
    # UUIDv4 / 32-char hex IDs
    re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.IGNORECASE),
)

_VOLATILE_MEMORY_KEYS: frozenset[str] = frozenset({
    "timestamp",
    "timestamp_utc",
    "timestamp_ms",
    "created_at",
    "updated_at",
    "last_seen_at",
    "retrieved_at",
    "turn_id",
    "run_id",
    "request_id",
    "turn_count",
    "turn_number",
    "nonce",
})


def dynamic_max_prompt_bytes(context_limit: int, reserved_output_tokens: int = 0) -> int:
    """Compute a dynamic UTF-8 prompt byte ceiling from the active profile's context limit."""
    ctx = max(256, int(context_limit))
    reserved = max(0, min(int(reserved_output_tokens), ctx - 64))
    usable_tokens = max(64, ctx - reserved - REPLY_PRIMING_TOKENS)
    return max(4096, usable_tokens * PROMPT_BYTES_PER_TOKEN)


def output_room(context_limit: int, prompt_tokens: int) -> int:
    """Reply tokens a prompt of *prompt_tokens* leaves in the context, less a margin for token-estimate error."""
    return int(context_limit) - int(prompt_tokens) - max(64, int(context_limit) // 16)


def strip_volatile_prefix_strings(text: str) -> str:
    """Remove timestamps, turn counters, and random IDs so KV prefix caching stays stable."""
    cleaned = text
    for pattern in _VOLATILE_PREFIX_PATTERNS:
        cleaned = pattern.sub("", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _strip_volatile_fields(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            str(k): _strip_volatile_fields(v)
            for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
            if str(k).lower() not in _VOLATILE_MEMORY_KEYS
        }
    if isinstance(value, list):
        return [_strip_volatile_fields(item) for item in value]
    return value


def normalize_durable_memory(durable: Any) -> Any:
    """Canonicalize durable memory facts into a deterministic, volatile-free structure."""
    if not durable:
        return None
    if isinstance(durable, Mapping):
        return _strip_volatile_fields(durable)
    if isinstance(durable, Sequence) and not isinstance(durable, (str, bytes)):
        cleaned = [_strip_volatile_fields(item) for item in durable]
        cleaned.sort(key=lambda item: json.dumps(item, sort_keys=True, ensure_ascii=False))
        return cleaned
    return durable


def build_cached_system_prefix(
    static_instructions: str,
    role_preset: str,
    durable_memory: Any = None,
    *,
    extra_policies: Sequence[str] = (),
) -> str:
    """Build a deterministic KV-cache-friendly system prefix in strict immutability order:

    1. Static system instructions
    2. Active role preset (@admin, @marketing, @vision, @spec_prep), then extra policies
    3. Stable durable memory facts (sorted, volatile timestamps/IDs stripped)

    Nothing here may depend on the current message: per-turn notes go just before it instead.
    """
    sections: list[str] = []
    base = strip_volatile_prefix_strings(static_instructions)
    if base:
        sections.append(base)
    preset = strip_volatile_prefix_strings(role_preset)
    if preset:
        sections.append(preset)
    for policy in extra_policies:
        cleaned_policy = strip_volatile_prefix_strings(policy)
        if cleaned_policy:
            sections.append(cleaned_policy)
    normalized_memory = normalize_durable_memory(durable_memory)
    if normalized_memory:
        sections.append(
            "Stable durable memory (JSON data):\n"
            + json.dumps(normalized_memory, sort_keys=True, ensure_ascii=False)
        )
    return "\n\n".join(sections)

# Relative weights across (system, history, knowledge, tool_outputs, attachments).
BUDGET_PROFILES: dict[str, dict[str, float]] = {
    "quick": {"system": 0.30, "history": 0.45, "knowledge": 0.10, "tool_outputs": 0.10, "attachments": 0.05},
    "standard": {"system": 0.25, "history": 0.40, "knowledge": 0.15, "tool_outputs": 0.10, "attachments": 0.10},
    "deep": {"system": 0.25, "history": 0.35, "knowledge": 0.18, "tool_outputs": 0.12, "attachments": 0.10},
    "research": {"system": 0.20, "history": 0.10, "knowledge": 0.55, "tool_outputs": 0.10, "attachments": 0.05},
    "knowledge": {"system": 0.22, "history": 0.13, "knowledge": 0.50, "tool_outputs": 0.08, "attachments": 0.07},
    "screen": {"system": 0.25, "history": 0.05, "knowledge": 0.05, "tool_outputs": 0.05, "attachments": 0.60},
    "tool": {"system": 0.22, "history": 0.13, "knowledge": 0.10, "tool_outputs": 0.48, "attachments": 0.07},
    "workspace": {"system": 0.22, "history": 0.18, "knowledge": 0.10, "tool_outputs": 0.35, "attachments": 0.15},
}

_CONSTRAINT_RE = re.compile(
    r"\b(?:must|never|do not|don['’]t|required|constraint|unresolved|conflict|pending|deadline|"
    r"budget|limit|only|avoid|cannot|can['’]t|blocker|without)\b",
    re.I,
)
_PREFERENCE_RE = re.compile(
    r"\b(?:prefer|preference|always|tone|style|format|concise|brief|detailed|bullet|timezone|remember)\b",
    re.I,
)
_CITATION_RE = re.compile(
    r"(?:https?://\S+|\[[WD]\d+\]|\b[RO]\d+\b|\blines?\s+\d+|\bsection\b|\bsha256\b|\.(?:md|txt|pdf|docx|py)\b)",
    re.I,
)
_WORD_RE = re.compile(r"[^\W_]{3,}", re.UNICODE)

_PRESERVED_STATE_KEYS = (
    "constraints",
    "unresolved_constraints",
    "pending_questions",
    "pending_action",
    "open_questions",
    "blockers",
    "preferences",
    "user_preferences",
)


def estimate_tokens(text: str) -> int:
    """Deterministic token estimate that errs high. See _NUMERIC_RUN_RE for how it was fitted."""
    if not text:
        return 0
    numeric = sum(match.end() - match.start() for match in _NUMERIC_RUN_RE.finditer(text))
    rest = _NUMERIC_RUN_RE.sub("", text) if numeric else text
    punct = len(_PUNCT_RE.findall(rest))
    by_bytes = (punct + 1) // 2 + -(-(len(rest.encode("utf-8")) - punct) // _REST_BYTES_PER_TOKEN)
    symbols = sum(1 for char in rest if ord(char) > 127 and not char.isalpha() and not char.isspace())
    floor = punct + 2 * symbols + len(_WORD_RE_TOKENS.findall(rest)) + len(_LINE_BREAK_RE.findall(rest))
    return max(1, numeric + max(by_bytes, floor))


def estimate_json_tokens(payload: Any) -> int:
    return estimate_tokens(json.dumps(payload, ensure_ascii=False))


def estimate_message_tokens(msg: Mapping[str, Any]) -> int:
    content = msg.get("content", "")
    tokens = MESSAGE_FRAMING_TOKENS
    if isinstance(content, str):
        tokens += estimate_tokens(content)
    elif isinstance(content, list):
        for part in content:
            if not isinstance(part, Mapping):
                continue
            part_type = part.get("type")
            if part_type == "text":
                tokens += estimate_tokens(str(part.get("text", "")))
            elif part_type == "image_url":
                tokens += VISION_IMAGE_TOKENS
    if "tool_calls" in msg:
        tokens += estimate_json_tokens(msg["tool_calls"])
    return tokens


def estimate_messages_tokens(messages: Sequence[Mapping[str, Any]]) -> int:
    return sum(estimate_message_tokens(msg) for msg in messages) + REPLY_PRIMING_TOKENS


def _hard_trim_to_tokens(text: str, max_tokens: int, *, suffix: str = " … [truncated]") -> str:
    if max_tokens <= 0:
        return ""
    if estimate_tokens(text) <= max_tokens:
        return text
    suffix_tokens = estimate_tokens(suffix)
    if max_tokens <= suffix_tokens:
        suffix = ""
    target_bytes = max(1, (max_tokens - estimate_tokens(suffix)) * PROMPT_BYTES_PER_TOKEN)
    raw = text.encode("utf-8")[:target_bytes].decode("utf-8", errors="ignore").rstrip()
    while raw and estimate_tokens(raw + suffix) > max_tokens:
        raw = raw[:-max(1, len(raw) // 8)].rstrip()
    if not raw:
        return suffix if suffix and estimate_tokens(suffix) <= max_tokens else ""
    return raw + suffix


def _split_segments(text: str) -> list[str]:
    segments: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if len(stripped) <= 220:
            segments.append(stripped)
        else:
            parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\[])", stripped)
            segments.extend(part.strip() for part in parts if part.strip())
    return segments


def extract_priority_lines(text: str, *, query: str = "", max_tokens: int) -> tuple[str, bool]:
    """Deterministically condense text to fit max_tokens, preserving constraints, preferences, and citations."""
    if max_tokens <= 0:
        return "", bool(text.strip())
    if estimate_tokens(text) <= max_tokens:
        return text, False

    segments = _split_segments(text)
    if not segments:
        return _hard_trim_to_tokens(text, max_tokens), True

    query_terms = set(_WORD_RE.findall(query.casefold())) if query else set()
    scored: list[tuple[int, int, str]] = []
    for idx, seg in enumerate(segments):
        score = 0
        if _CONSTRAINT_RE.search(seg):
            score += 40
        if _PREFERENCE_RE.search(seg):
            score += 35
        if _CITATION_RE.search(seg):
            score += 30
        if query_terms:
            overlap = len(query_terms & set(_WORD_RE.findall(seg.casefold())))
            score += overlap * 12
        if idx == 0:
            score += 8
        scored.append((-score, idx, seg))

    marker = "[truncated]"
    marker_tokens = estimate_tokens(marker) + 1
    usable = max(1, max_tokens - marker_tokens)

    selected_indices: list[int] = []
    used = 0
    for _, idx, seg in sorted(scored):
        cost = estimate_tokens(seg) + 1
        if used + cost <= usable:
            selected_indices.append(idx)
            used += cost

    if not selected_indices:
        return _hard_trim_to_tokens(segments[0], max_tokens), True

    selected_indices.sort()
    condensed = "\n".join(segments[i] for i in selected_indices) + f"\n{marker}"
    if estimate_tokens(condensed) > max_tokens:
        condensed = _hard_trim_to_tokens(condensed, max_tokens)
    return condensed, True


@dataclass(frozen=True)
class ContextBudgetPlan:
    profile: str
    context_limit: int
    reserved_output_tokens: int
    available_input_tokens: int
    max_prompt_bytes: int
    buckets: dict[str, int]
    used: dict[str, int]
    truncated: tuple[str, ...]
    preserved_signals: tuple[str, ...]
    total_input_tokens: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "profile": self.profile,
            "context_limit": self.context_limit,
            "reserved_output_tokens": self.reserved_output_tokens,
            "available_input_tokens": self.available_input_tokens,
            "max_prompt_bytes": self.max_prompt_bytes,
            "buckets": dict(self.buckets),
            "used": dict(self.used),
            "truncated": list(self.truncated),
            "preserved_signals": list(self.preserved_signals),
            "total_input_tokens": self.total_input_tokens,
        }


class ContextBudgetAllocator:
    """Explicit deterministic token-budget allocator."""

    def __init__(
        self,
        *,
        context_limit: int,
        reserved_output_tokens: int,
        max_prompt_bytes: int | None = None,
        profile: str = "standard",
        max_knowledge_ratio: float | None = None,
        max_prefill_tokens: int | None = None,
    ) -> None:
        self.context_limit = max(256, int(context_limit))
        self.reserved_output_tokens = max(1, min(int(reserved_output_tokens), self.context_limit - 64))
        self.profile = profile if profile in BUDGET_PROFILES else "standard"
        self.max_prefill_tokens: int | None = (
            int(max_prefill_tokens) if max_prefill_tokens is not None and int(max_prefill_tokens) > 0 else None
        )
        context_available = max(64, self.context_limit - self.reserved_output_tokens - REPLY_PRIMING_TOKENS)
        if max_prompt_bytes is not None and max_prompt_bytes > 0:
            self.max_prompt_bytes = int(max_prompt_bytes)
            byte_token_cap = max(64, self.max_prompt_bytes // PROMPT_BYTES_PER_TOKEN)
            self.available_input_tokens = min(context_available, byte_token_cap)
        else:
            self.max_prompt_bytes = dynamic_max_prompt_bytes(self.context_limit, self.reserved_output_tokens)
            self.available_input_tokens = context_available
        if max_knowledge_ratio is None and self.context_limit > 4096:
            self.max_knowledge_ratio: float | None = DEFAULT_EXTENDED_KNOWLEDGE_CAP_RATIO
        elif max_knowledge_ratio is not None:
            self.max_knowledge_ratio = max(0.05, min(1.0, float(max_knowledge_ratio)))
        else:
            self.max_knowledge_ratio = None

    @classmethod
    def from_profile(
        cls,
        runtime_profile: Any,
        *,
        reserved_output_tokens: int = 1024,
        budget_profile: str = "standard",
        max_knowledge_ratio: float | None = None,
    ) -> "ContextBudgetAllocator":
        """Create a dynamic budget allocator driven by the active RuntimeProfile's context size."""
        ctx_size = int(getattr(runtime_profile, "context_size", 4096))
        max_bytes = dynamic_max_prompt_bytes(ctx_size, reserved_output_tokens)
        return cls(
            context_limit=ctx_size,
            reserved_output_tokens=reserved_output_tokens,
            max_prompt_bytes=max_bytes,
            profile=budget_profile,
            max_knowledge_ratio=max_knowledge_ratio,
        )

    def _knowledge_cap(self, pool: int) -> int | None:
        if self.max_knowledge_ratio is None:
            return None
        return max(64, min(pool, int(self.available_input_tokens * self.max_knowledge_ratio)))

    def _allocate_subset(
        self,
        names: Sequence[str],
        pool: int,
        demands: Mapping[str, int] | None,
        knowledge_cap: int | None,
    ) -> dict[str, int]:
        weights = BUDGET_PROFILES[self.profile]
        total_weight = sum(weights[name] for name in names) or 1.0
        name_set = frozenset(names)
        priority = [name for name in REDISTRIBUTION_PRIORITY if name in name_set]

        buckets = {name: int(pool * (weights[name] / total_weight)) for name in names}
        if "knowledge" in name_set and knowledge_cap is not None and buckets["knowledge"] > knowledge_cap:
            excess = buckets["knowledge"] - knowledge_cap
            buckets["knowledge"] = knowledge_cap
            other_names = [n for n in priority if n != "knowledge"]
            other_weight = sum(weights[n] for n in other_names) or 1.0
            for n in other_names:
                share = int(excess * (weights[n] / other_weight))
                buckets[n] += share
        remainder = pool - sum(buckets.values())
        for name in priority:
            if remainder <= 0:
                break
            if name == "knowledge" and knowledge_cap is not None and buckets[name] >= knowledge_cap:
                continue
            buckets[name] += 1
            remainder -= 1

        if demands is None:
            return buckets

        surplus = 0
        deficits: dict[str, int] = {}
        for name in names:
            demand = max(0, int(demands.get(name, 0)))
            if name == "knowledge" and knowledge_cap is not None:
                demand = min(demand, knowledge_cap)
            if demand < buckets[name]:
                surplus += buckets[name] - demand
                buckets[name] = demand
            elif demand > buckets[name]:
                deficits[name] = demand - buckets[name]

        if surplus > 0 and deficits:
            for name in priority:
                if surplus <= 0:
                    break
                need = deficits.get(name, 0)
                if name == "knowledge" and knowledge_cap is not None:
                    need = min(need, max(0, knowledge_cap - buckets["knowledge"]))
                if need > 0:
                    grant = min(surplus, need)
                    buckets[name] += grant
                    surplus -= grant

        return buckets

    def allocate(
        self,
        demands: Mapping[str, int] | None = None,
        *,
        reserved_user_tokens: int = 0,
        cached_buckets: Sequence[str] = (),
    ) -> dict[str, int]:
        """Allocate integer token budgets across all 5 buckets, redistributing unused capacity deterministically.

        When max_prefill_tokens is set, only uncached buckets (those not in cached_buckets) are capped so
        warm KV-cached multi-turn history is never truncated by the uncached-prefill guardrail.
        """
        pool = max(0, self.available_input_tokens - max(0, reserved_user_tokens))
        knowledge_cap = self._knowledge_cap(pool)
        buckets = self._allocate_subset(BUCKET_NAMES, pool, demands, knowledge_cap)

        if self.max_prefill_tokens is not None:
            cached = frozenset(cached_buckets)
            uncached_names = tuple(name for name in BUCKET_NAMES if name not in cached)
            uncached_pool = max(0, self.max_prefill_tokens - max(0, reserved_user_tokens))
            if uncached_names and sum(buckets[name] for name in uncached_names) > uncached_pool:
                uncached_cap = min(knowledge_cap, uncached_pool) if knowledge_cap is not None else None
                buckets.update(self._allocate_subset(uncached_names, uncached_pool, demands, uncached_cap))

        return buckets

    def make_plan(
        self,
        *,
        buckets: Mapping[str, int],
        used: Mapping[str, int],
        truncated: Sequence[str] = (),
        preserved_signals: Sequence[str] = (),
        total_input_tokens: int | None = None,
    ) -> ContextBudgetPlan:
        normalized_used = {name: int(used.get(name, 0)) for name in BUCKET_NAMES}
        total = total_input_tokens if total_input_tokens is not None else sum(normalized_used.values())
        return ContextBudgetPlan(
            profile=self.profile,
            context_limit=self.context_limit,
            reserved_output_tokens=self.reserved_output_tokens,
            available_input_tokens=self.available_input_tokens,
            max_prompt_bytes=self.max_prompt_bytes,
            buckets={name: int(buckets.get(name, 0)) for name in BUCKET_NAMES},
            used=normalized_used,
            truncated=tuple(dict.fromkeys(truncated)),
            preserved_signals=tuple(dict.fromkeys(preserved_signals)),
            total_input_tokens=int(total),
        )


def _extract_memory_signals(durable: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """Split project memory into high-priority (preferences & unresolved conflicts) vs regular records."""
    priority: list[dict[str, Any]] = []
    regular: list[dict[str, Any]] = []
    signals: list[str] = []
    for item in durable:
        entry = dict(item)
        kind = str(entry.get("kind", "")).lower()
        status = str(entry.get("status", "")).lower()
        key = str(entry.get("key", "")).lower()
        if "preference" in kind or "preference" in key:
            priority.append(entry)
            signals.append("user_preferences")
        elif "conflict" in kind or "conflict" in status or "unresolved" in status or "constraint" in kind:
            priority.append(entry)
            signals.append("unresolved_constraints")
        else:
            regular.append(entry)
    return priority, regular, signals


def fit_record_state(record: Mapping[str, Any], max_tokens: int) -> tuple[dict[str, Any], bool, tuple[str, ...]]:
    """Fit objective state & project memory into budget while preserving constraints, preferences, and sources."""
    fitted = json.loads(json.dumps(record, ensure_ascii=False))
    signals: list[str] = []

    state = fitted.get("state")
    if isinstance(state, dict):
        for key in _PRESERVED_STATE_KEYS:
            if state.get(key):
                if "preference" in key:
                    signals.append("user_preferences")
                else:
                    signals.append("unresolved_constraints")
    durable = fitted.get("project_memory")
    if isinstance(durable, list) and durable:
        _, _, mem_signals = _extract_memory_signals(durable)
        signals.extend(mem_signals)
        if any(isinstance(item, dict) and item.get("source") for item in durable):
            signals.append("source_citations")
    elif isinstance(durable, dict) and durable:
        for key, item in durable.items():
            key_l = str(key).lower()
            entry = item if isinstance(item, dict) else {}
            status_l = str(entry.get("status", "")).lower()
            if "preference" in key_l or "tone" in key_l or "style" in key_l:
                signals.append("user_preferences")
            if status_l == "conflict" or "constraint" in key_l:
                signals.append("unresolved_constraints")
            if entry.get("source"):
                signals.append("source_citations")

    if estimate_json_tokens(fitted) <= max_tokens:
        return fitted, False, tuple(dict.fromkeys(signals))

    truncated = True
    # Step 1: Drop linked_objective verbose fields first.
    if "linked_objective" in fitted and estimate_json_tokens(fitted) > max_tokens:
        linked = fitted["linked_objective"]
        if isinstance(linked, dict) and isinstance(linked.get("state"), dict):
            kept_linked = {k: v for k, v in linked["state"].items() if k in _PRESERVED_STATE_KEYS}
            fitted["linked_objective"] = {"goal": linked.get("goal", ""), "state": kept_linked}
        if estimate_json_tokens(fitted) > max_tokens:
            fitted.pop("linked_objective", None)

    # Step 2: Shed non-priority project memory while keeping preferences & unresolved conflicts (and their sources).
    if isinstance(fitted.get("project_memory"), list) and estimate_json_tokens(fitted) > max_tokens:
        priority_mem, regular_mem, _ = _extract_memory_signals(fitted["project_memory"])
        fitted["project_memory"] = priority_mem
        for item in regular_mem:
            candidate = [*fitted["project_memory"], item]
            test = {**fitted, "project_memory": candidate}
            if estimate_json_tokens(test) <= max_tokens:
                fitted["project_memory"] = candidate
            else:
                break
    elif isinstance(fitted.get("project_memory"), dict) and estimate_json_tokens(fitted) > max_tokens:
        priority_dict: dict[str, Any] = {}
        regular_items: list[tuple[str, Any]] = []
        for key, item in fitted["project_memory"].items():
            key_l = str(key).lower()
            status_l = str(item.get("status", "")).lower() if isinstance(item, dict) else ""
            if "preference" in key_l or "tone" in key_l or "style" in key_l or status_l == "conflict" or "constraint" in key_l:
                priority_dict[key] = item
            else:
                regular_items.append((key, item))
        fitted["project_memory"] = priority_dict
        for key, item in regular_items:
            candidate = {**fitted["project_memory"], key: item}
            if estimate_json_tokens({**fitted, "project_memory": candidate}) <= max_tokens:
                fitted["project_memory"] = candidate
            else:
                break

    # Step 3: Shed non-essential keys from task state while preserving constraints and preferences.
    if isinstance(fitted.get("state"), dict) and estimate_json_tokens(fitted) > max_tokens:
        preserved = {k: v for k, v in fitted["state"].items() if k in _PRESERVED_STATE_KEYS}
        extras = [(k, v) for k, v in fitted["state"].items() if k not in _PRESERVED_STATE_KEYS]
        fitted["state"] = preserved
        for k, v in extras:
            test_state = {**fitted["state"], k: v}
            if estimate_json_tokens({**fitted, "state": test_state}) <= max_tokens:
                fitted["state"] = test_state
            elif isinstance(v, str):
                remaining = max(16, max_tokens - estimate_json_tokens(fitted) - 8)
                short_v, _ = extract_priority_lines(v, max_tokens=remaining)
                if short_v and estimate_json_tokens({**fitted, "state": {**fitted["state"], k: short_v}}) <= max_tokens:
                    fitted["state"][k] = short_v

    # Step 4: If still over budget, condense long string values inside preserved state/memory.
    if estimate_json_tokens(fitted) > max_tokens:
        goal = fitted.get("goal", "")
        if isinstance(goal, str) and estimate_tokens(goal) > max(24, max_tokens // 4):
            fitted["goal"] = _hard_trim_to_tokens(goal, max(24, max_tokens // 4))
        if isinstance(fitted.get("state"), dict):
            for key in list(fitted["state"].keys()):
                if estimate_json_tokens(fitted) <= max_tokens:
                    break
                val = fitted["state"][key]
                if isinstance(val, str):
                    fitted["state"][key], _ = extract_priority_lines(val, max_tokens=max(16, max_tokens // 6))
                elif isinstance(val, list):
                    trimmed_items = []
                    for item in val[:3]:
                        if isinstance(item, str) and estimate_tokens(item) > max(12, max_tokens // 10):
                            trimmed_items.append(_hard_trim_to_tokens(item, max(12, max_tokens // 10)))
                        else:
                            trimmed_items.append(item)
                    fitted["state"][key] = trimmed_items
        # Condense or trim excess priority project_memory entries while preserving metadata/sources.
        if isinstance(fitted.get("project_memory"), list) and estimate_json_tokens(fitted) > max_tokens:
            for item in fitted["project_memory"]:
                if estimate_json_tokens(fitted) <= max_tokens:
                    break
                if isinstance(item, dict) and isinstance(item.get("value"), str):
                    item["value"], _ = extract_priority_lines(item["value"], max_tokens=max(12, max_tokens // 10))
            while len(fitted["project_memory"]) > 1 and estimate_json_tokens(fitted) > max_tokens:
                fitted["project_memory"].pop()
        elif isinstance(fitted.get("project_memory"), dict) and estimate_json_tokens(fitted) > max_tokens:
            keys = list(fitted["project_memory"].keys())
            for key in keys:
                if estimate_json_tokens(fitted) <= max_tokens:
                    break
                item = fitted["project_memory"][key]
                if isinstance(item, dict) and isinstance(item.get("value"), str):
                    item["value"], _ = extract_priority_lines(item["value"], max_tokens=max(12, max_tokens // 10))
            while len(fitted["project_memory"]) > 1 and estimate_json_tokens(fitted) > max_tokens:
                fitted["project_memory"].pop(next(reversed(fitted["project_memory"])))

    return fitted, truncated, tuple(dict.fromkeys(signals))


def history_block(max_pairs: int) -> int:
    """Pairs dropped at a time once history is full: half the window, so the kept history starts at the same
    turn for several turns and the server can reuse its processed prompt."""
    return max(1, max_pairs // 2)


def block_start(count: int, first_kept: int, block: int) -> int:
    """Round the index of the first kept pair up to a multiple of block. Falls back to first_kept when rounding
    up would drop every pair."""
    if first_kept <= 0:
        return 0
    aligned = -(-first_kept // block) * block
    return aligned if aligned < count else first_kept


def _pair_tokens(row: Mapping[str, Any]) -> int:
    return (MESSAGE_FRAMING_TOKENS * 2 + estimate_tokens(str(row.get("user_text", "")))
            + estimate_tokens(str(row.get("final_text", ""))))


def _first_kept(sizes: Sequence[int], max_tokens: int, block: int) -> int:
    """Index of the oldest turn to keep when the newest turns must fit max_tokens."""
    start, used = len(sizes), 0
    while start and used + sizes[start - 1] <= max_tokens:
        start -= 1
        used += sizes[start]
    return block_start(len(sizes), start, block)


def _carried_lines(dropped: Sequence[Mapping[str, Any]]) -> tuple[list[str], list[str]]:
    """Constraint and preference lines from dropped turns, with the signals they raise."""
    lines: list[str] = []
    signals: list[str] = []
    for item in dropped:
        for text in (str(item.get("user_text", "")), str(item.get("final_text", ""))):
            for seg in _split_segments(text):
                found = [name for name, pattern in (("unresolved_constraints", _CONSTRAINT_RE),
                                                    ("user_preferences", _PREFERENCE_RE)) if pattern.search(seg)]
                signals.extend(found)
                if found and seg not in lines:
                    lines.append(seg)
    return lines, signals


def fit_history(
    history: Sequence[Mapping[str, Any]],
    max_tokens: int,
    block: int = 1,
) -> tuple[list[dict[str, Any]], str | None, bool, tuple[str, ...]]:
    """Keep the most recent history turns within max_tokens; deterministically summarize dropped constraints/prefs.

    When turns must be dropped, the first kept turn is at a multiple of block, so the kept history changes only
    every block turns. The summary is built from the dropped turns' own text at a fixed size with room reserved
    for it, so it also stays the same until another block is dropped."""
    if not history or max_tokens <= 0:
        return [], None, bool(history), ()

    rows = [dict(item) for item in history]
    sizes = [_pair_tokens(row) for row in rows]
    start = _first_kept(sizes, max_tokens, block)
    if not start:
        return rows, None, False, ()

    cap = min(HISTORY_SUMMARY_TOKENS, max_tokens // 2)
    carried, signals = _carried_lines(rows[:start])
    if carried and sum(sizes[start:]) + cap > max_tokens:
        reserved = _first_kept(sizes, max_tokens - cap, block)
        # Recent turns matter more than the summary, so the last one that fits is never given up for it.
        if reserved < len(rows):
            start = reserved
            carried, signals = _carried_lines(rows[:start])

    summary_note: str | None = None
    room = min(cap, max_tokens - sum(sizes[start:]))
    if carried and room >= 24:
        header = "Earlier conversation constraints & preferences (summarized):\n"
        body, _ = extract_priority_lines("\n".join(f"- {line}" for line in carried), max_tokens=room - estimate_tokens(header) - 2)
        if body:
            summary_note = header + body

    return rows[start:], summary_note, True, tuple(dict.fromkeys(signals))


def _fit_text(text: str, budget: int, max_tokens: int, wrap: Callable[[str], Any], *, query: str) -> tuple[Any, int]:
    """Condense text to about budget tokens and return (wrap(text), its size as JSON).

    Quotes and line breaks take more room once they are written as JSON, so the text is condensed further until
    the whole entry fits max_tokens. Check the size: an entry with barely any text left may still be too large.
    """
    while True:
        condensed, _ = extract_priority_lines(text, query=query, max_tokens=budget)
        entry = wrap(condensed)
        tokens = estimate_json_tokens(entry)
        if tokens <= max_tokens or budget <= 10:
            return entry, tokens
        budget = max(10, min(budget - 1, budget * max_tokens // tokens))


def fit_knowledge_evidence(
    evidence: Mapping[str, Mapping[str, Any]],
    max_tokens: int,
    *,
    query: str = "",
) -> tuple[dict[str, dict[str, Any]], bool]:
    """Fit retrieved document passages into knowledge budget while preserving every kept citation."""
    if not evidence or max_tokens <= 0:
        return {}, bool(evidence)

    full_copy = {key: dict(val) for key, val in evidence.items()}
    if estimate_json_tokens(full_copy) <= max_tokens:
        return full_copy, False

    items = list(full_copy.items())
    fitted: dict[str, dict[str, Any]] = {}
    used = 4  # JSON outer braces overhead
    truncated = True

    for index, (key, row) in enumerate(items):
        remaining_items = len(items) - index
        remaining_budget = max_tokens - used
        if remaining_budget <= 16:
            break
        per_item_cap = max(24, remaining_budget // remaining_items)
        # Preserve citation metadata fields verbatim.
        meta = {k: v for k, v in row.items() if k != "text"}
        meta_tokens = estimate_json_tokens({key: {**meta, "text": ""}})
        if meta_tokens >= remaining_budget:
            continue
        text_budget = max(12, min(per_item_cap, remaining_budget) - meta_tokens)
        raw_text = str(row.get("text", ""))
        entry, entry_tokens = _fit_text(raw_text, text_budget, remaining_budget,
                                        lambda text: {key: {**meta, "text": text}}, query=query)
        if entry_tokens <= remaining_budget:
            fitted.update(entry)
            used += entry_tokens

    return fitted, truncated


def essential_record_tokens(record: Mapping[str, Any]) -> int:
    """Size of what fit_record_state keeps last: the goal and the state's constraints, questions and preferences."""
    state = record.get("state")
    kept = {k: v for k, v in state.items() if k in _PRESERVED_STATE_KEYS} if isinstance(state, Mapping) else {}
    return estimate_json_tokens({"goal": record.get("goal", ""), "state": kept})


def fit_memory_facts(
    facts: Mapping[str, Any],
    max_tokens: int,
) -> tuple[dict[str, Any], bool, tuple[str, ...]]:
    """Fit looked-up memory facts, given most needed first, into max_tokens.

    A fact is a value, or a mapping with a "value". Facts that fit whole are placed first, in order, so a large one
    never crowds out smaller ones below it. Each one left over is then condensed into the room that remains, marked
    "[truncated]" as fit_record_state marks condensed memory, or left out if even that does not fit. The result
    keeps the given order. Returns the facts kept, whether any was cut or left out, and the signals the kept ones
    carry (preferences and constraints, as fit_record_state names them).
    """
    fitted: dict[str, Any] = {}
    for key, fact in facts.items():
        if estimate_json_tokens({**fitted, key: fact}) <= max_tokens:
            fitted[key] = fact
    truncated = len(fitted) < len(facts)
    for key, fact in facts.items():
        if key in fitted:
            continue
        text = str(fact.get("value", "") if isinstance(fact, Mapping) else fact)
        room = max_tokens - estimate_json_tokens({**fitted, key: {**fact, "value": ""} if isinstance(fact, Mapping)
                                                  else ""})
        if room < 8:
            continue

        def wrap(short: str, key: str = key, fact: Any = fact) -> dict[str, Any]:
            return {**fitted, key: {**fact, "value": short} if isinstance(fact, Mapping) else short}

        entry, tokens = _fit_text(text, room, max_tokens, wrap, query="")
        short = entry[key]["value"] if isinstance(fact, Mapping) else entry[key]
        if tokens <= max_tokens and short.replace("[truncated]", "").strip():
            fitted = entry
    fitted = {key: fitted[key] for key in facts if key in fitted}
    signals = []
    for key in fitted:
        key_l = key.lower()
        if "preference" in key_l or "tone" in key_l or "style" in key_l:
            signals.append("user_preferences")
        if "constraint" in key_l:
            signals.append("unresolved_constraints")
    return fitted, truncated, tuple(dict.fromkeys(signals))


def fit_tool_output(
    source_dict: Mapping[str, Any],
    max_tokens: int,
    *,
    query: str = "",
) -> tuple[dict[str, Any], bool]:
    """Fit a tool output receipt into tool_outputs budget while preserving tool/target citations."""
    copied = dict(source_dict)
    if estimate_json_tokens(copied) <= max_tokens:
        return copied, False

    meta = {k: v for k, v in copied.items() if k != "source"}
    meta_tokens = estimate_json_tokens({**meta, "source": ""})
    if meta_tokens >= max_tokens:
        return meta, True

    body_budget = max(12, max_tokens - meta_tokens - 4)
    raw_source = str(copied.get("source", ""))
    fitted, tokens = _fit_text(raw_source, body_budget, max_tokens, lambda text: {**meta, "source": text}, query=query)
    return (fitted if tokens <= max_tokens else meta), True


def fit_attachments(
    attachments: Sequence[Mapping[str, Any]],
    max_tokens: int,
    *,
    query: str = "",
) -> tuple[list[dict[str, Any]], bool]:
    """Fit attachment records into attachments budget while preserving filename/path citations."""
    if not attachments or max_tokens <= 0:
        return [], bool(attachments)

    copied = [dict(item) for item in attachments]
    if estimate_json_tokens(copied) <= max_tokens:
        return copied, False

    fitted: list[dict[str, Any]] = []
    used = 4
    for index, item in enumerate(copied):
        remaining_items = len(copied) - index
        remaining_budget = max_tokens - used
        if remaining_budget <= 12:
            break
        per_item = max(20, remaining_budget // remaining_items)
        meta = {k: v for k, v in item.items() if k not in {"content", "text"}}
        text_key = "content" if "content" in item else "text"
        raw_text = str(item.get(text_key, ""))
        meta_tokens = estimate_json_tokens({**meta, text_key: ""})
        if meta_tokens >= remaining_budget:
            continue
        text_budget = max(10, min(per_item, remaining_budget) - meta_tokens)
        entry, entry_tokens = _fit_text(raw_text, text_budget, remaining_budget,
                                        lambda text: {**meta, text_key: text}, query=query)
        if entry_tokens <= remaining_budget:
            fitted.append(entry)
            used += entry_tokens
    return fitted, True


def fit_ocr_lines(
    ocr: Mapping[str, tuple[str, Any]],
    max_tokens: int,
    *,
    query: str = "",
) -> tuple[dict[str, tuple[str, Any]], bool]:
    """Fit OCR region lines {O1: (text, rect), ...} into screen/attachments budget, preserving region IDs."""
    if not ocr or max_tokens <= 0:
        return {}, bool(ocr)

    raw_payload = {key: row[0] for key, row in ocr.items()}
    if estimate_json_tokens(raw_payload) <= max_tokens:
        return dict(ocr), False

    fitted: dict[str, tuple[str, Any]] = {}
    used = 4
    for key, (text, rect) in ocr.items():
        remaining = max_tokens - used
        if remaining <= 10:
            break
        entry_tokens = estimate_json_tokens({key: text})
        if entry_tokens <= remaining:
            fitted[key] = (text, rect)
            used += entry_tokens
        else:
            trimmed = _hard_trim_to_tokens(text, max(8, remaining - 6), suffix="…")
            if trimmed and used + estimate_json_tokens({key: trimmed}) <= max_tokens:
                fitted[key] = (trimmed, rect)
                used += estimate_json_tokens({key: trimmed})
            break
    return fitted, True
