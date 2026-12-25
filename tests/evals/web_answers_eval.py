"""Are answers from the live web right, short and free of clutter?

Needs a running model server and the internet: python -m tests.evals.web_answers_eval --set practice --pages FOLDER

Two sets of questions. Look at the answers of the practice set while you change things. The held-out set prints only
totals, so that nobody tunes Jarvis to it. Pages are saved in FOLDER, and a later run reads the same ones again, so two
versions can be compared on the same text. Only these public questions leave the computer.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import re
import tempfile
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

from jarvis.config import Config
from jarvis.public_http import PublicHTTP
from jarvis.runtime import make_runtime
from jarvis.state import State
from jarvis.tool_schema import ToolError
from jarvis.turns import ISSUES, Turns
from jarvis.web_search import WebSearch
from tests.baseline import ROOT


@dataclass(frozen=True)
class Question:
    text: str
    # What a right answer matches.
    right: str = ""
    # Set for a made-up product: a right answer admits that nothing was found.
    made_up: bool = False


PRACTICE = (
    Question("What is the latest stable Python release?", r"3\.15\.3"),
    Question("Who is Canada's current prime minister?", r"Carney"),
    Question("Look up the memory bandwidth of the RTX 4060 laptop GPU", r"\b256(?:\.0)? ?GB"),
    Question("What is the current US federal minimum wage?", r"7\.25"),
    Question("Look up how tall the CN Tower is", r"\b553|1,?815"),
    Question("Look up how many calories a large egg has", r"\b7\d\b"),
    Question("Look up the boiling point of ethanol", r"\b78|\b17[23]"),
    Question("Look up when the Canada Health Act became law", r"1984"),
    Question("Look up the most RAM a Raspberry Pi 5 can have", r"\b16 ?GB"),
    Question("Look up the top speed of USB4 version 2", r"\b(?:80|120) ?Gb"),
    Question("Look up who won the 2022 World Cup final and the score", r"Argentina.*\b(?:4|3)[-–−](?:2|3)\b|\b(?:4|3)[-–−](?:2|3)\b.*Argentina"),
    Question("Look up the largest file FAT32 can hold", r"\b4 ?G|4,294,967,295"),
    Question("Look up when daylight saving time ended in Toronto in 2026", r"Nov(?:ember|\.)? 1\b|\b1 Nov"),
    Question("Look up the default port of PostgreSQL", r"5432"),
    Question("Look up the release date of the Zentrova Q9 smart kettle", made_up=True),
    Question("Look up how much L3 cache the Ryzen 7 9800X3D has", r"\b96 ?MB"),
    Question("What is the current population of Iceland?", r"\b(?:3[789]\d|4[01]\d)[,.\s]?\d{3}|\b0\.(?:38|39|4)"),
    Question("Look up who first walked on the Moon and on what date", r"Armstrong.*(?:July (?:20|21)|(?:20|21) July)|(?:July (?:20|21)|(?:20|21) July).*Armstrong"),
    Question("Look up the safe internal temperature for cooked chicken", r"\b165|\b7[45] ?°?C"),
    Question("Look up how many bones an adult human has", r"\b206\b"),
)
HELD_OUT = (
    Question("What is the latest Ubuntu LTS release?", r"26\.04"),
    Question("Who is the current president of France?", r"Macron"),
    Question("Look up how much video memory the RTX 4070 laptop GPU has", r"\b8 ?GB"),
    Question("Look up the current capital gains inclusion rate for individuals in Canada", r"\b50 ?(?:%|per ?cent)|one[- ]half|1/2"),
    Question("Look up how tall the Burj Khalifa is", r"\b82[89]|2,?71[67]"),
    Question("Look up how much caffeine a cup of brewed coffee has", r"\b(?:9\d|80|100)\b.*mg|milligrams"),
    Question("Look up the melting point of lead", r"\b327|\b62[12]"),
    Question("Look up when the United Kingdom joined the European Economic Community", r"1973"),
    Question("Look up the read speed of the PlayStation 5's internal SSD", r"5\.5 ?GB|5,?500 ?MB"),
    Question("Look up the bandwidth of a PCIe 5.0 x16 slot", r"\b(?:63|64|126|128)(?:\.\d+)? ?GB"),
    Question("Look up who won the 2023 Rugby World Cup final and the score", r"South Africa.*12[-–−]11|12[-–−]11.*South Africa"),
    Question("Look up the default maximum path length in Windows", r"\b260\b"),
    Question("Look up when daylight saving time starts in the US in 2027", r"Mar(?:ch|\.)? 14|\b14 Mar"),
    Question("Look up the default port of Redis", r"6379"),
    Question("Look up the battery capacity of the Norvane Pulse 4 electric scooter", made_up=True),
    Question("Look up which chip the iPhone 16 uses", r"\bA18\b"),
    Question("What is the current population of Malta?", r"\b5[3-9]\d[,.\s]?\d{3}|\b0\.5[3-9]"),
    Question("Look up the first woman in space and the date of her flight", r"Tereshkova.*(?:June 16|16 June)|(?:June 16|16 June).*Tereshkova"),
    Question("Look up the safe internal temperature for ground beef", r"\b160|\b71"),
    Question("Look up how many teeth an adult human has", r"\b32\b"),
)
SETS = {"practice": PRACTICE, "held-out": HELD_OUT}
NOT_FOUND = re.compile(r"\b(?:not? (?:find|found|verify|verified|established?|available|information|mention|evidence|results?|"
                       r"record|reliable)|couldn['’]t|could not|did(?:n['’]t| not)|do(?:es)?(?:n['’]t| not)|unable|no )", re.I)


class SavedPages(PublicHTTP):
    """The real web, with every answer saved, so that a later run gets the same one."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)

    def request(self, url, *, body=None, **options):
        # A search provider's session changes from run to run, and what it is asked does not.
        name = hashlib.sha256(f"{url}\n{(body or b'').decode()}".encode()).hexdigest()[:32]
        path = self.folder / name
        if path.is_file():
            reply, partial, code = pickle.loads(path.read_bytes())
        else:
            reply = partial = code = None
            try:
                reply = super().request(url, body=body, **options)
            except ToolError as exc:
                partial, code = getattr(exc, "partial", None), exc.code
            path.write_bytes(pickle.dumps((reply, partial, code)))
        if code is not None:
            error = ToolError(code, "Saved failure.")
            error.partial = partial
            raise error
        return reply


LINK = re.compile(r"\[[^\]\s]+\]\(\S+\)")


def _words(text: str) -> set[str]:
    return set(re.findall(r"\w+", LINK.sub("", text).casefold()))


def judge(question: Question, text: str) -> dict[str, Any]:
    """Whether the answer is right, whether its first paragraph says it, and how much clutter surrounds it."""
    parts = [part for part in text.replace("\\", "").split("\n\n") if part.strip()]
    lead = parts[0] if parts else ""
    if question.made_up:
        right = bool(NOT_FOUND.search(text)) and not re.search(
            rf"{question.text.split()[-2]}.{{0,40}}\b(?:was released|launched|has an? \d)", text, re.I)
        leads = right and bool(NOT_FOUND.search(lead))
    else:
        right = bool(re.search(question.right, text, re.S | re.I))
        leads = bool(re.search(question.right, lead, re.S | re.I))
    said = [_words(part) for part in parts if len(_words(part)) > 3]
    repeats = sum(any(len(one & two) >= 0.7 * min(len(one), len(two)) for two in said[:index])
                  for index, one in enumerate(said))
    notices = sum(any(notice in part for notice in (*ISSUES.values(), "Some search results", "Some results had",
                                                    "I could verify only part", "did not establish")) for part in parts)
    return {"right": right, "leads": leads, "repeats": repeats, "notices": notices, "characters": len(LINK.sub("", text))}


def run_web_eval(config: Config, runtime: Any, questions, pages: Path,
                 on_result: Callable[[dict[str, Any]], None] | None = None) -> dict[str, Any]:
    results = []
    config = replace(config, tools={key: value for key, value in config.tools.items()
                                    if key not in {"mcp", "mcp_servers", "fastmail"}})
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        config = replace(config, state_dir=Path(folder))
        state = State(Path(folder) / "jarvis.sqlite3", config.project)
        for question in questions:
            web = WebSearch(config, transport=SavedPages(pages))
            lookups = []
            lookup = web.lookup

            def timed(*args, _lookup=lookup, **kwargs):
                started = time.monotonic()
                try:
                    return _lookup(*args, **kwargs)
                finally:
                    lookups.append(time.monotonic() - started)

            web.lookup = timed
            turns = Turns(config, state, runtime, web=web)
            turns.active_model_profile = getattr(runtime, "active_model_profile", None)
            started = time.monotonic()
            try:
                reply = turns.ask(state.create("admin", question.text[:60]), question.text, "auto", confirm=lambda _request: True)
                text = reply.text
            except Exception as exc:  # One failed answer must not end the run.
                text = f"[{type(exc).__name__}] {exc}"
            total = time.monotonic() - started
            results.append({"question": question.text, **judge(question, text), "searched": bool(lookups),
                            "web_seconds": round(sum(lookups), 1), "model_seconds": round(total - sum(lookups), 1),
                            "text": text})
            if on_result is not None:
                on_result(results[-1])
    count = len(results)
    return {"questions": count, "right": sum(item["right"] for item in results),
            "right_in_first_paragraph": sum(item["leads"] for item in results),
            "answers_that_repeat": sum(item["repeats"] > 0 for item in results),
            "answers_with_notices": sum(item["notices"] > 0 for item in results),
            "average_characters": round(sum(item["characters"] for item in results) / count),
            "average_model_seconds": round(sum(item["model_seconds"] for item in results) / count, 1),
            "average_web_seconds": round(sum(item["web_seconds"] for item in results) / count, 1)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "jarvis.toml")
    parser.add_argument("--set", choices=SETS, default="practice")
    parser.add_argument("--pages", type=Path, required=True)
    args = parser.parse_args()
    config = Config.load(args.config)
    show = None if args.set == "held-out" else lambda item: print(json.dumps(item, ensure_ascii=False), flush=True)
    print(json.dumps(run_web_eval(config, make_runtime(config, "llama"), SETS[args.set], args.pages, show)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
