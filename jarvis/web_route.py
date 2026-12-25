"""Classify the current user turn. No model, local sources, or history authorizes a query."""

import re
from dataclasses import dataclass

from .query_privacy import PRIVATE_FROM
from .tool_schema import ToolError


EXPLICIT = re.compile(r"^\s*(?:(?:please|can you|could you|would you|will you|I need you to)\s+)*"
                      r"(?:search(?: the (?:web|internet))?(?:\s+for)?|look\s+up|verify|fact[- ]check|"
                      r"(?:check|find)\s+(?:online|on the web)(?:\s+for)?)(?=\b|:)[\s:]*", re.I)
NO_WEB = re.compile(r"\b(?:offline(?: only)?|(?:do not|don['’]t|never|no need to)\s+(?:use the (?:web|internet)|"
                    r"search|browse|look up)|without\s+(?:web|the internet|searching|browsing)|"
                    r"no\s+(?:web|internet|browsing|search))\b", re.I)
CURRENT = re.compile(r"\b(?:today|tonight|tomorrow|this week|right now|as of now|currently|current|latest|recent|"
                     r"upcoming|live)\b", re.I)
TOPIC = re.compile(r"\b(?:weather|forecast|news|price|cost|fare|rate|exchange|stock|version|release|schedule|"
                   r"opening hours|open|closed|election|results?|score|standings|officeholder|president|prime minister|"
                   r"mayor|premier|ceo|leader|policy|rules?|deadline|availability|status|population)\b", re.I)
TIME_SENSITIVE = re.compile(r"\b(?:what(?:'s| is) the weather|weather in|who (?:is|runs|leads) (?:the |"
                            r"[\w-]+(?:['’]s) )?(?:president|prime minister|mayor|premier|ceo|leader)|"
                            r"(?:stock|exchange) (?:price|rate)|(?:opening|store) hours)\b", re.I)
LOCAL_INTENT = re.compile(r"^\s*(?:write|draft|rewrite|edit|translate|summarize|summarise|brainstorm|imagine|"
                          r"tell (?:a|me a) story|calculate|solve|explain (?:the concept|how))\b", re.I)
PRIVATE = re.compile(
    r"\b(?:clipboard|screenshot|screen capture|conversation history|chat history|retrieved memory|project memory|"
    r"attachment|attached|internal(?= (?:memos?|documents?|docs?|reports?|e-?mails?|meetings?|tools?|wiki|only|use|"
    r"roadmaps?|projects?|polic(?:y|ies)|reviews?|audits?|notes?|data|plans?|strategy|budgets?|pricing|servers?|"
    r"systems?|networks?|tickets?|files?|company|team|staff|code ?names?))|confidential|private|password|passcode|credential|api[-_ ]?key|token|secret|"
    r"(?:from|as) (?:earlier|discussed|above)|as (?:I|we) (?:said|discussed)|(?:as|in) (?:my|our) last message|"
    r"account number|social insurance number|social security number|locally stored|local (?:file|document)|"
    r"uploaded|localhost|this (?:file|text|document|message|email|conversation|address|phone number)|"
    r"(?:my|our)\s+(?:file|document|notes?|address|contact|client|customer|project|account|company|"
    r"health|symptoms|diagnosis|resume|résumé|e-?mails?|inbox|mailbox|school|name|birth|location|phone|IP|data|(?:personal|medical) records?))\b"
    r"|\b[A-Z]:[\\/]|\\\\|(?:^|\s)(?:~/|\.\.?[\\/]|/(?:home|mnt|users|etc|var|tmp|workspace)/)"
    r"|\b(?:gh[pousr]_\w{20,}|github_pat_\w{20,}|AKIA[0-9A-Z]{16}|sk-[\w-]{16,}|xox[abprs]-[\w-]{10,})"
    r"|(?<!\w)[\w.+-]+@[\w.-]+\.[A-Z]{2,}|\b\d{1,3}(?:\.\d{1,3}){3}\b"
    r"|(?<!\w)(?:\+?\d[ .()\-]*){9,}\b|\b[\w.-]+\.(?:pdf|docx?|xlsx?|md|txt|png|jpe?g|sqlite3?)\b"
    r"|https?://[^\s]*[?@#]|\b(?:https?://)?[\w.]+\.(?:local|internal|localhost)(?:\b|/)", re.I,
)


PRIVACY_CHECK_UNAVAILABLE = (
    "No search was sent. The check that keeps private details out of web searches could not run, because its model "
    "could not be downloaded or loaded. Check your connection and try again. To turn the check off, see \"Search "
    "privacy check\" in docs/Reference.md.")


@dataclass(frozen=True)
class WebRoute:
    reason: str = "local"
    queries: tuple[str, ...] = ()


def distinct_words(text):
    """The words of a text that say something, for comparing search terms with what they were made from."""
    from .web_search import STOP_WORDS

    return set(re.findall(r"[^\W_]{3,}", str(text).casefold())) - STOP_WORDS


def public_queries(queries):
    result = []
    for candidate in queries:
        query = " ".join(candidate.split())
        if (not query or len(query) > 600 or len(query.split()) > 75 or PRIVATE.search(query)
                or any(ord(char) < 32 or 127 <= ord(char) < 160 or char in "\u2028\u2029" for char in candidate)):
            raise ToolError("private_query", "Use a short, standalone public query without local or private details.")
        if query not in result:
            result.append(query)
    return result


def screen_queries(queries, privacy):
    """Refuse queries that the privacy model judges private or cannot judge."""
    for query in queries:
        try:
            private = privacy.probability(query) >= PRIVATE_FROM
        except Exception:
            raise ToolError("privacy_check_unavailable", PRIVACY_CHECK_UNAVAILABLE) from None
        if private:
            raise ToolError("private_query",
                            "The search privacy check stopped this query as potentially private or confidential.")


def route_web(text, *, online=None, supplied=(), local_input=False, automatic=True, privacy=None):
    request = text.strip()
    line = request.partition("\n")[0]
    explicit = EXPLICIT.match(line)
    current = not LOCAL_INTENT.match(line) and bool((CURRENT.search(line) and TOPIC.search(line))
                                                   or TIME_SENSITIVE.search(line))
    if online is False or (online is not True and NO_WEB.search(line)):
        return WebRoute("offline" if explicit or current or supplied else "local")
    if supplied:
        try:
            if privacy is not None:
                screen_queries(supplied, privacy)
        except ToolError as exc:
            return WebRoute(exc.code)
        return WebRoute("public_terms", tuple(supplied))
    if online is True or explicit or (automatic and current):
        if local_input or "\n" in request or "\r" in request:
            return WebRoute("private_query")
        reason = "forced" if online is True else "explicit" if explicit else "freshness"
        query = request[explicit.end():] if explicit else request
        try:
            cleaned = tuple(public_queries((query,)))
            if privacy is not None:
                screen_queries(cleaned, privacy)
        except ToolError as exc:
            return WebRoute(exc.code)
        return WebRoute(reason, cleaned)
    return WebRoute()
