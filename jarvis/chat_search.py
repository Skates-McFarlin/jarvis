"""Find what was said in the project's saved chats."""

from __future__ import annotations

import math
import re
from typing import Any

from .web_route import distinct_words

SNIPPET_CHARS = 700
# Words about the search itself, which would match every chat that mentions one.
FILLER = frozenset("chat chats conversation conversations earlier before previous previously talked talk discussed discuss "
                   "said told mentioned remember recall last time ago week month day yesterday something thing things".split())


def _stem(word: str) -> str:
    """The part of a word that its other forms share: invoices and invoice, booking and booked."""
    for ending in ("ing", "ies", "ed", "es", "s", "e", "y"):
        if word.endswith(ending) and len(word) - len(ending) >= 4:
            return word[:-len(ending)]
    return word


def _snippet(text: str, stems: list[str]) -> str:
    text = " ".join(text.split())
    if len(text) <= SNIPPET_CHARS:
        return text
    low = text.casefold()
    places = [low.find(stem) for stem in stems if stem in low]
    start = max(0, min(places) - 150) if places else 0
    start = 0 if start < 40 else text.find(" ", start) + 1
    return ("… " if start else "") + text[start:start + SNIPPET_CHARS].rstrip() + (" …" if start + SNIPPET_CHARS < len(text) else "")


def has_other_chats(state: Any, task_id: int) -> bool:
    with state.transaction("BEGIN") as db:
        return db.execute("SELECT 1 FROM turns JOIN tasks ON tasks.id=turns.task_id "
                          "WHERE tasks.project=? AND turns.task_id<>? LIMIT 1", (state.project, task_id)).fetchone() is not None


def search_chats(state: Any, query: str, *, task_id: int, limit: int = 5) -> tuple[list[dict[str, Any]], set[str]]:
    """The exchanges of other chats that fit the query best, and the outside sources their text came from.

    Without a word to look for, returns the latest ones. A message the user has replaced by editing it is left out.
    """
    stems = sorted({_stem(word) for word in distinct_words(query) - FILLER})
    hits, found_in = [], dict.fromkeys(stems, 0)
    with state.transaction("BEGIN") as db:
        rows = db.execute(
            "SELECT turns.id, turns.task_id, tasks.goal, turns.user_text, "
            "coalesce(tool_turns.shown, turns.final_text) AS reply, turns.created_at FROM turns "
            "JOIN tasks ON tasks.id=turns.task_id LEFT JOIN tool_turns ON tool_turns.turn_id=turns.id "
            "LEFT JOIN turn_branches ON turn_branches.turn_id=turns.id "
            "WHERE tasks.project=? AND turns.task_id<>? AND coalesce(turn_branches.is_active, 1)=1 "
            "ORDER BY turns.id DESC", (state.project, task_id))
        total = 0
        for row in rows:
            total += 1
            text = f"{row['goal']}\n{row['user_text']}\n{row['reply']}".casefold()
            matched = [stem for stem in stems if re.search(rf"(?<!\w){re.escape(stem)}", text)]
            for stem in matched:
                found_in[stem] += 1
            if matched or not stems:
                hits.append((matched, dict(row)))
            if not stems and len(hits) >= limit:
                break
        # A word that few exchanges hold says more. Of equals, the newest comes first.
        weight = {stem: math.log(1 + total / count) for stem, count in found_in.items() if count}
        hits.sort(key=lambda hit: (-sum(weight[stem] for stem in hit[0]), -hit[1]["id"]))
        chosen = hits[:limit]
        sources = set().union(*(state._turn_taint(db, row["id"]) for _, row in chosen)) if chosen else set()
    return [{"chat": " ".join(row["goal"].split())[:100], "date": str(row["created_at"])[:10],
             "user": _snippet(row["user_text"], stems), "jarvis": _snippet(row["reply"], stems)}
            for _, row in chosen], sources
