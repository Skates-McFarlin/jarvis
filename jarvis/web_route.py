"""Classify the current user turn. No model, local sources, or history authorizes a query."""

import re
from dataclasses import dataclass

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
    r"attachment|attached|internal|confidential|private|password|passcode|credential|api[-_ ]?key|token|secret|"
    r"(?:from|as) (?:earlier|discussed|above)|as (?:I|we) (?:said|discussed)|(?:as|in) (?:my|our) last message|"
    r"account number|social insurance number|social security number|locally stored|local (?:file|document)|"
    r"uploaded|localhost|this (?:file|text|document|message|email|conversation|address|phone number)|"
    r"(?:my|our)\s+(?:file|document|notes?|address|contact|client|customer|project|account|company|"
    r"health|symptoms|diagnosis|resume|résumé|e-?mails?|inbox|mailbox|school|name|birth|location|phone|IP|data|(?:personal|medical) records?))\b"
    r"|\b[A-Z]:[\\/]|\\\\|(?:^|\s)(?:~/|\.\.?[\\/]|/(?:home|mnt|users|etc|var|tmp|workspace)/)"
    r"|(?<!\w)[\w.+-]+@[\w.-]+\.[A-Z]{2,}|\b\d{1,3}(?:\.\d{1,3}){3}\b"
    r"|(?<!\w)(?:\+?\d[ .()\-]*){9,}\b|\b[\w.-]+\.(?:pdf|docx?|xlsx?|md|txt|png|jpe?g|sqlite3?)\b"
    r"|https?://[^\s]*[?@#]|\b(?:https?://)?[\w.]+\.(?:local|internal|localhost)(?:\b|/)", re.I,
)


@dataclass(frozen=True)
class WebRoute:
    reason: str = "local"
    queries: tuple[str, ...] = ()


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


def route_web(text, *, online=None, supplied=(), local_input=False, automatic=True,
              system_one=None, on_event=None, task_id=None, run_id=None):
    request = text.strip()
    line = request.partition("\n")[0]
    explicit = EXPLICIT.match(line)
    current = not LOCAL_INTENT.match(line) and bool((CURRENT.search(line) and TOPIC.search(line))
                                                   or TIME_SENSITIVE.search(line))
    if online is False or (online is not True and NO_WEB.search(line)):
        return WebRoute("offline" if explicit or current or supplied else "local")
    if supplied:
        if system_one is not None:
            from .system_one import screen_private_query
            for q in supplied:
                screen = screen_private_query(q, system_one, on_event=on_event, task_id=task_id, run_id=run_id)
                if screen.blocked:
                    return WebRoute("private_query")
        return WebRoute("public_terms", tuple(supplied))
    if online is True or explicit or (automatic and current):
        if local_input or "\n" in request or "\r" in request:
            return WebRoute("private_query")
        reason = "forced" if online is True else "explicit" if explicit else "freshness"
        query = request[explicit.end():] if explicit else request
        try:
            cleaned = tuple(public_queries((query,)))
        except ToolError:
            return WebRoute("private_query")
        if system_one is not None:
            from .system_one import screen_private_query
            for q in cleaned:
                screen = screen_private_query(q, system_one, on_event=on_event, task_id=task_id, run_id=run_id)
                if screen.blocked:
                    return WebRoute("private_query")
        return WebRoute(reason, cleaned)
    return WebRoute()
