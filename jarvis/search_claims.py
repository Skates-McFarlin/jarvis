"""Notice when a plain reply says it searched, or is about to. Plain replies have no tools, so that is never true.

Core corrects such a reply, or Turns runs the search the model wanted.
"""

from __future__ import annotations

import re

_I_WILL = r"(?:let me|I['’]ll|I will|I['’]m (?:now )?going to|I am (?:now )?going to|I['’]m|I am)"
_SOON = r"(?:\s+(?:just|quickly|now|first|also|go ahead and|do a quick|run a quick|do a|run a|perform a))*"
_CLAIM = re.compile(
    rf"\b{_I_WILL}{_SOON}\s+(?:(?:web |online |internet )?search(?:ing)?\b(?! (?:your|the) (?:file|draft|mail|inbox))"
    r"|look(?:ing)? up\b|look(?:ing)? (?:that|this|it|them) up\b|google\b|googling\b"
    r"|check(?:ing)? (?:online|the web|the internet)\b|brows(?:e|ing) (?:the web|the internet|online)\b)"
    r"|\bI(?:['’]ve| have)?(?: just| also| already)? (?:searched\b|looked up\b|looked (?:that|this|it|them) up\b|googled\b"
    r"|checked (?:online|the web|the internet)\b|browsed (?:the web|the internet|online)\b"
    r"|(?:ran|did|performed) (?:a|an|some) (?:quick )?(?:web |online |internet )?search)"
    r"|\b(?:through|from|via|in|with|based on|according to) (?:a|an|my|the|these|this) (?:quick |live |recent )?"
    r"(?:(?:web|online|internet) search|search results)\b"
    r"|\b(?:my|the|these) (?:web |online |internet )?search(?:es)? (?:results? )?"
    r"(?:show|shows|showed|say|says|indicate|indicates|suggest|suggests|return|returned|returns|found|turned up)\b"
    r"|^\W*(?:web search|searching (?:the web|online|for)|search results)\b", re.I)
# An offer, a condition, a refusal or advice to the user claims nothing.
_NOT_A_CLAIM = re.compile(
    r"\b(?:would you like|do you want|want me to|shall I|should I|if you|you (?:can|could|may|might|should)|"
    r"can['’]?t|cannot|could not|couldn['’]t|haven['’]t|have not|didn['’]t|did not|won['’]t|unable to search|"
    r"no (?:web )?search)\b", re.I)
_QUOTED = re.compile(r"```.*?(?:```|\Z)|`[^`\n]*`|\"[^\"\n]*\"|“[^”\n]*”", re.S)

# What the model is told to reply when it needs a search. It must count as a claim, so the search then runs.
ASK_TO_SEARCH = "Let me search the web."
NO_SEARCH_RAN = "No web search ran for this reply, so nothing here was checked online."
# Sent as a hidden final user message. Never saved to history.
CLAIM_CORRECTION = (
    "No web search ran, and none can run in this reply. Answer again without saying or implying that you searched, "
    "looked something up or are about to. If the answer needs current information, say that you have not checked it."
)


class SearchWanted(Exception):
    """The model wrote that it searches the web, and the caller can run that search."""


_ON_THE_WEB = re.compile(r"\b(?:web|online|internet|google[d]?|googling)\b", re.I)


def claims_search(text: str, *, searched_elsewhere: bool = False) -> bool:
    """True when the reply says that a web search ran or is running.

    searched_elsewhere is set when mail, files or documents really were searched. Then "I searched" is true, and only a
    sentence that names the web counts.
    """
    prose = _QUOTED.sub(" ", text or "")
    return any(_CLAIM.search(sentence) and not _NOT_A_CLAIM.search(sentence)
               and (not searched_elsewhere or _ON_THE_WEB.search(sentence))
               for sentence in re.split(r"(?<=[.!?])\s+|\n+", prose))


def corrected(text: str) -> str:
    """A reply that kept claiming a search, with Jarvis's own correction in front."""
    return f"{NO_SEARCH_RAN}\n\n{text}"
