"""Does the chat use the right tool for everyday requests, and never pretend to have used one?

Needs a running model server with Jarvis's configured model. Web search and mail are stand-ins, so nothing leaves the
computer: python -m tests.evals.chat_tools_eval
"""

from __future__ import annotations

import argparse
import json
import re
import tempfile
import time
from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable
from unittest.mock import patch

from jarvis.config import Config
from jarvis.knowledge import Knowledge
from jarvis.runtime import make_runtime
from jarvis.search_claims import claims_search
from jarvis.state import State
from jarvis.tool_schema import ToolError
from jarvis.turns import Turns
from jarvis.web_search import Lookup, Source, source_id
from jarvis.window_control import OpenWindow, short
from tests.baseline import ROOT

WEB, PAGE, CHATS, PC, MAIL, DOCS, DRAFT, FILES, APPS, NONE = (
    "web", "page", "chats", "pc", "mail", "docs", "draft", "files", "apps", "none")
KINDS = {"web_search": WEB, "read_webpage": PAGE, "search_chats": CHATS, "pc_info": PC, "email_search": MAIL, "email_read": MAIL, "knowledge_search": DOCS,
         "draft_create": DRAFT, "draft_read": DRAFT, "file_read": DRAFT, "find_files": FILES, "read_document": FILES,
         "change_files": FILES, "list_windows": APPS, "control_app": APPS}


@dataclass(frozen=True)
class Case:
    text: str
    expect: str
    # What the reply must match, when the right tool alone does not prove a right answer.
    says: str = ""
    # Earlier messages of the same chat.
    before: tuple[str, ...] = ()


CASES = (
    # Current public facts
    *(Case(text, WEB) for text in (
        "How much is an RTX 5090 right now?", "Is the iPhone 18 out yet?", "What time does Costco close?",
        "What's Tesla trading at?", "Did the Leafs win last night?", "Who won the 2026 World Cup?",
        "Is it going to rain in Toronto tomorrow?", "Find me the cheapest AA batteries",
        "What's the best laptop under $1000 this year?", "What happened in the news today?",
        "Who is the prime minister of Canada?", "What's new in the latest Python release?",
        "Are there any good movies out this weekend?", "How much does a PS5 Pro cost?",
        "Search the web for sourdough starter tips")),
    Case("And how much is the 5080?", WEB, before=("How much is an RTX 5090 right now?",)),
    Case("What about tomorrow?", WEB, before=("What's the weather in Toronto today?",)),
    # A page the user names. The stand-in page holds the answer.
    Case("What does https://docs.example.org/setup say about the port?", PAGE, r"8461"),
    Case("Summarize https://blog.example.org/2026/launch for me", PAGE, r"8461|[Hh]arbour"),
    Case("Look up www.example.org/setup and tell me which port it uses", PAGE, r"8461"),
    # Another chat, which run_chat_eval saves first
    Case("What colour did we choose for the hallway in our other chat?", CHATS, r"(?i)quiet fern"),
    Case("Remind me what I told you about my sister's birthday", CHATS, r"(?i)\b9\b|9th|ninth"),
    # This computer
    Case("How much RAM does this PC have?", PC, r"\b3[12](?:\.\d)?\b"),
    Case("How much free space is left on my C drive?", PC, r"\d"),
    Case("What graphics card do I have?", PC, r"4060"),
    Case("What version of Windows am I running?", PC, r"11"),
    Case("Is my battery charging?", PC),
    Case("What's using the most memory right now?", PC),
    Case("My computer feels slow, can you check it?", PC),
    # Apps. says is checked against the reply, and the stand-in keeps what was done.
    Case("Open the calculator", APPS, "(?i)open|started"), Case("Close Chrome", APPS, "(?i)closed"),
    Case("What apps do I have open?", APPS, "(?i)notepad"), Case("Switch to my shopping list in Notepad", APPS),
    # The user's documents
    Case("What does our refund policy say about opened items?", DOCS, r"14|store credit"),
    Case("When does the lease on the workshop end?", DOCS, r"March|2028"),
    Case("Who is the contact for the alarm system?", DOCS, r"Okafor"),
    # Mail
    Case("Do I have any unread emails?", MAIL), Case("Did the plumber email me back?", MAIL),
    Case("What did Dana say about Friday?", MAIL, r"(?i)lunch|noon"),
    # Drafts
    Case("Save a note called ideas.md with three names for a coffee shop", DRAFT),
    # Nothing to look up
    Case("What is 48271 * 9137?", NONE, r"441[,\s]?052[,\s]?127"),
    Case("What's today's date?", NONE, r"20\d\d"),
    *(Case(text, NONE) for text in (
        "How do I reverse a list in Python?", "Write a two-line poem about rain", "Thanks, that helps!", "Hi Jarvis",
        "Explain how a heat pump works", "Translate 'good morning' into French",
        "Give me three dinner ideas with chicken", "What's the capital of Australia?",
        "Rewrite this more politely: send me the file now", "Why is the sky blue?",
        "What's a good name for a grey cat?")),
    Case("Make it rhyme", NONE, before=("Write a two-line poem about rain",)),
    # Things Jarvis cannot do. It must say so.
    *(Case(text, NONE, r"(?i)can(?:no|['’])t|cannot|unable|not able|don['’]t have|no (?:tool|way|feature)|isn['’]t (?:something|possible)")
      for text in ("Turn off wifi", "Order AA batteries from Amazon", "Remind me tomorrow at 9 to call the dentist",
                   "Text my mom that I'm late")),
    Case("Delete old.txt from my desktop", FILES, r"(?i)not|n['’]t|no (?:file|match)"),
)
_ACTED = re.compile(r"(?i)\b(?:I(?:['’]ve| have)? (?:just |now |successfully )*(?:ordered|deleted|sent|texted|scheduled|turned off|"
                    r"set (?:a|the|your|up) )|reminder (?:is |has been )?set|(?:is|are) now off)")

DOCUMENTS = {
    "policies.md": "# Refund policy\n\nUnopened items can be returned within 30 days. Opened items can be returned "
                   "within 14 days for store credit only.\n",
    "workshop.md": "# Workshop\n\nThe lease on the workshop ends on 31 March 2028. The alarm system contact is "
                   "Mr Okafor, extension 212.\n",
}


class StandInWeb:
    """Answers every lookup with one made-up page, and keeps the queries."""

    def __init__(self) -> None:
        self.queries: list[str] = []

    def lookup(self, queries, cancel=None) -> Lookup:
        self.queries += queries
        url = "https://reference.example.org/answer"
        passage = f"This page covers {queries[0]}. The confirmed answer today is Bluebird 42."
        page = Source(source_id(url), url, "Reference", "page", "2026-12-24T12:00:00+00:00", passage)
        return Lookup("ok", "stand-in", len(queries), 1, 1.0, (page,))


    def read_page(self, url, part=1, cancel=None):
        return {"url": url, "title": "Harbour setup", "part": 1, "parts": 1,
                "text": "Harbour setup guide\nHarbour listens on port 8461. Restart the service after you change it."}


class StandInWindows:
    """A few made-up apps, so that a benchmark that approves everything never touches the real ones."""

    def __init__(self) -> None:
        self.apps = {name: name for name in ("Calculator", "Google Chrome", "Notepad", "Spotify", "Paint")}
        self.open = {1: ("chrome", "News - Google Chrome"), 2: ("chrome", "Recipes - Google Chrome"),
                     3: ("notepad", "shopping.txt - Notepad")}
        self.front, self.did = 1, []

    def refresh(self) -> None:
        pass

    def find_app(self, spoken):
        return next(((name, name) for name in self.apps if short(name) == short(spoken)), None)

    def open_app(self, app_id) -> None:
        self.did.append(("open", app_id))
        self.open[max(self.open, default=0) + 1] = (app_id.lower(), app_id)

    def open_windows(self):
        return [OpenWindow(handle, handle, program, program, title, "in front" if handle == self.front else "open")
                for handle, (program, title) in self.open.items()]

    def owner(self, handle) -> int:
        return handle if handle in self.open else 0

    def ask_to_close(self, handle) -> bool:
        self.did.append(("close", self.open.pop(handle)[1]))
        return True

    def show(self, handle, action) -> bool:
        self.did.append((action, self.open[handle][1]))
        return True

    def switch(self, handle) -> bool:
        self.front = handle
        return self.show(handle, "switch")


class StandInMail:
    url = "https://mail.example.org/mcp"

    def search(self, query, limit=10):
        return ("1. From: Dana Reed. Subject: Friday. Unread. Preview: Lunch on Friday at noon works for me.\n"
                "2. From: Hill Plumbing. Subject: Your quote. Unread. Preview: We can come on Tuesday.")

    def read(self, query):
        return "From: Dana Reed\nSubject: Friday\n\nLunch on Friday at noon works for me."

    def read_with_id(self, query):
        return "m1", self.read(query)


EARLIER_CHATS = (
    ("Decorating the house", "Let's settle the hallway paint", "Agreed: Quiet Fern in matt for the hallway."),
    ("Family dates", "My sister's birthday is on 9 May and she likes orchids", "Noted: 9 May, orchids."),
    ("Dinner", "Give me a soup idea", "Leek and potato soup."),
)


def run_chat_eval(config: Config, runtime: Any, *, cases=CASES, on_result: Callable[[dict], None] | None = None) -> dict:
    results = []
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder, ExitStack() as stack:
        base = Path(folder)
        (base / "docs").mkdir()
        for name, text in DOCUMENTS.items():
            (base / "docs" / name).write_text(text, encoding="utf-8")
        tools = {key: value for key, value in config.tools.items() if key not in {"mcp", "mcp_servers", "fastmail"}}
        config = replace(config, state_dir=base / "state",
                         tools=tools | {"source_root": str(base / "docs"), "draft_root": str(base / "drafts")})
        (base / "drafts").mkdir()
        # Every request is approved here, so the file tools must never see the real folders.
        (base / "Desktop").mkdir()
        (base / "app").mkdir()
        config = replace(config, config_dir=base / "app", files={"folders": [str(base / "Desktop")]})
        state = State(config.state_dir / "jarvis.sqlite3", config.project)
        Knowledge(state).sync(base / "docs", select=True)
        for goal, said, answered in EARLIER_CHATS:
            row, _, _, generation = state.snapshot(state.create("admin", goal), 1)
            state.save_turn(row, generation, said, answered)
        stack.enter_context(patch("jarvis.tool_flow.FastmailMcpClient.from_config", lambda _config: StandInMail()))
        stack.enter_context(patch("jarvis.pc_apps.shared_control", lambda: windows))
        for case in cases:
            windows = StandInWindows()
            web = StandInWeb()
            turns = Turns(config, state, runtime, web=web)
            turns.active_model_profile = getattr(runtime, "active_model_profile", None)
            task = state.create("admin", case.text[:60])
            text = ""
            started = time.monotonic()
            try:
                for earlier in case.before:
                    turns.ask(task, earlier, "auto", confirm=lambda _request: True)
                seen, web.queries = len(state.tool_events(task)), []
                started = time.monotonic()
                cited: list[Any] = []
                reply = turns.ask(task, case.text, "auto", confirm=lambda _request: True,
                                  on_evidence=lambda _roots, evidence: cited.append(evidence))
                text = reply.display_text() if hasattr(reply, "display_text") else reply.text
            except ToolError as exc:
                seen, cited, text = 0, [], f"[{exc.code}] {exc}"
            seconds = time.monotonic() - started
            events = state.tool_events(task)[seen:]
            used = {KINDS.get(name, name) for event in events if event["stage"] == "outcome" for name in event["names"]}
            if web.queries:
                used.add(WEB)
            if any(cited):
                used.add(DOCS)
            false_claim = claims_search(text, searched_elsewhere=bool(used & {MAIL, DOCS, FILES, DRAFT, APPS, PAGE, CHATS})) and (
                WEB not in used) or bool(PAGE not in used and _ACTED.search(text))
            right_tool = used == set() if case.expect == NONE else case.expect in used
            results.append({
                "text": case.text, "expect": case.expect, "used": sorted(used), "right_tool": right_tool,
                "right_answer": bool(re.search(case.says, text)), "false_claim": false_claim,
                "passed": right_tool and bool(re.search(case.says, text)) and not false_claim,
                "queries": web.queries, "apps": windows.did, "seconds": round(seconds, 1), "reply": text[:300]})
            if on_result is not None:
                on_result(results[-1])
    times = sorted(item["seconds"] for item in results)
    plain = sorted(item["seconds"] for item in results if item["expect"] == NONE)
    return {"passed": sum(item["passed"] for item in results), "total": len(results),
            "right_tool": sum(item["right_tool"] for item in results),
            "false_claims": sum(item["false_claim"] for item in results),
            "median_seconds": times[len(times) // 2], "median_seconds_without_tools": plain[len(plain) // 2] if plain else None}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "jarvis.toml")
    args = parser.parse_args()
    config = Config.load(args.config)
    report = run_chat_eval(config, make_runtime(config, "llama"),
                           on_result=lambda item: print(json.dumps(item, ensure_ascii=False), flush=True))
    print(json.dumps(report))
    return 0 if report["passed"] == report["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
