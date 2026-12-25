"""Answers from numbered page sentences: short, said once, with links, and honest when nothing was found."""

import json
import threading
import time
import unittest
from dataclasses import replace
from unittest.mock import Mock, patch

from jarvis.config import COMPACT_HARNESS, Config
from jarvis.decisions import Decisions
from jarvis.prompt_warmup import PromptWarmup, fixed_prompt
from jarvis.public_http import HttpReply, check_cancel
from jarvis.tool_schema import ToolError
from jarvis.turns import _SENTENCE_BREAK
from jarvis.web_answer import STATEMENT_CHARS, numbered_evidence, numbers_in, read_reply, related, repeats, says_the_same, sentences_of, whole_sentences, with_context
from jarvis.web_route import public_queries
from jarvis.web_search import Hit, Lookup, PageHTML, Source, WebSearch, relevant_passage, source_id, terms
from tests.baseline import ROOT
from tests.test_chat_loop import LoopCase
from tests.test_honesty_and_safety import say

TOWER, GUIDE = "https://www.tower.example.org/facts", "https://guide.example.net/tower"


def page(url, text, title="Facts"):
    return Source(source_id(url), url, title, "page", "2026-12-24T12:00:00+00:00", text)


def reply(*statements, kind="clear", search=""):
    """A model reply. Each statement is (text, sentence numbers)."""
    return say(json.dumps({"kind": kind, "search": search, "statements": [
        {"text": text, "from": list(numbers)} for text, *numbers in statements]}))


class AnswerTests(LoopCase):
    PAGES = (page(TOWER, "The Alder Tower is 553 metres tall. It opened in 1976.\nTickets are sold online."),
             page(GUIDE, "Alder Tower stands 553 metres tall.\nIt closes at 9 in the evening."))
    TALL = "The Alder Tower is 553 metres tall."

    def answer(self, *replies, pages=None, later=None, judge=None, text="Look up how tall the Alder Tower is",
               issues=("thin_page", "page_unavailable")):
        """judge says whether a statement is supported. None leaves it to the words."""
        turns = self.chat(*replies)
        self.enterContext(patch("jarvis.turns.Decisions.of", lambda *_, **__: Mock(supported=lambda statements, text: (
            None if judge is None else [judge(statement) for statement in statements]))))
        found = [Lookup("partial", "stand-in", 1, 5, 1.0, self.PAGES if pages is None else tuple(pages), issues)]
        if later is not None:
            found.append(Lookup("ok", "stand-in", 1, 5, 1.0, tuple(later)))
        self.searched = []

        def lookup(queries, cancel=None):
            self.searched += queries
            return found[len(self.searched) - 1]

        self.web.lookup = lookup
        return self.ask(turns, text, answer=True)

    def test_the_answer_comes_once_with_links_and_no_notes_about_other_pages(self):
        got = self.answer(reply((self.TALL, "1", "4")))
        self.assertEqual(got.text, f"{self.TALL} [tower.example.org]({TOWER}) [guide.example.net]({GUIDE})")
        self.assertEqual((got.spoken_text, got.answer_status), (self.TALL, "answer"))
        self.assertEqual([item["url"] for item in got.citations], [TOWER, GUIDE])

    def test_each_statement_stands_on_its_own_sentences(self):
        got = self.answer(reply((self.TALL, "1"), ("The Alder Tower opened in 1986.", "2"),
                                ("The Alder Tower closes at 9 in the evening.", "5")))
        self.assertEqual(got.text, f"{self.TALL} [tower.example.org]({TOWER}) "
                                   f"The Alder Tower closes at 9 in the evening. [guide.example.net]({GUIDE})")

    def test_meaning_decides_where_words_match(self):
        wrong = "Tickets for the Alder Tower are sold online to visitors who opened it."
        got = self.answer(reply((self.TALL, "1"), (wrong, "1", "2", "3")),
                          judge=lambda statement: "visitors who opened" not in statement)
        self.assertNotIn("visitors", got.text)
        said_differently = "Alder's best-known building reaches 553 metres."
        got = self.answer(reply((said_differently, "1")), judge=lambda statement: True)
        self.assertIn(said_differently, got.text)
        # No judgement overrides a wrong number.
        wrong = reply(("The Alder Tower is 611 metres tall.", "1"))
        got = self.answer(wrong, wrong, judge=lambda statement: True)
        self.assertNotIn("611", got.text)

    def test_a_misreading_gets_a_second_look_and_then_only_quotes(self):
        wrong = reply(("The Alder Tower is 611 metres tall.", "1"))
        got = self.answer(wrong, reply((self.TALL, "1")))
        self.assertEqual(got.text, f"{self.TALL} [tower.example.org]({TOWER})")
        self.assertIn("611", self.runtime.seen[1][-1]["content"])
        got = self.answer(wrong, wrong)
        self.assertIn(f"\u201c{self.TALL}\u201d [tower.example.org]", got.text)
        self.assertNotIn("611", got.text)

    def test_what_is_left_of_an_answer_without_its_main_point_is_not_shown(self):
        rest = "The Alder Tower closes at 9 in the evening."
        half = reply(("The Alder Tower is 611 metres tall.", "1"), (rest, "5"))
        self.assertIn(self.TALL, self.answer(half, reply((self.TALL, "1"))).text)
        self.assertNotIn(rest, self.answer(half, half).text)

    def test_one_statement_with_two_facts_keeps_the_true_one(self):
        got = self.answer(reply((f"{self.TALL} It was painted red in 1999.", "1")))
        self.assertEqual(got.text, f"{self.TALL} [tower.example.org]({TOWER})")

    def test_a_dispute_lists_both_sides(self):
        pages = (page(TOWER, "Critics say the Alder Tower ruins the skyline."),
                 page(GUIDE, "Residents call the Alder Tower the pride of the town."))
        got = self.answer(reply(("People disagree about the Alder Tower.", "1", "4"),
                                ("Critics say the Alder Tower ruins the skyline.", "1"),
                                ("Residents call the Alder Tower the pride of the town.", "4"), kind="disputed"),
                          pages=pages, judge=lambda statement: True, text="Look up whether people like the Alder Tower")
        self.assertEqual(got.answer_status, "conflict")
        self.assertEqual([line[:9] for line in got.text.splitlines()], ["People di", "", "- Critics", "- Residen"])

    def test_nothing_found_is_said_plainly(self):
        got = self.answer(reply(kind="none"))
        self.assertTrue(got.text.startswith("I could not find this."))
        self.assertIn("Closest pages: [tower.example.org]", got.text)
        self.assertNotIn("553", got.text)
        self.assertEqual(got.answer_status, "unavailable")

    def test_a_second_search_finds_what_the_first_missed(self):
        got = self.answer(reply(kind="none", search="Alder Tower height metres"), reply((self.TALL, "1")),
                          pages=[page(GUIDE, "The Birch Tower is in another town altogether.")], later=self.PAGES)
        self.assertEqual(self.searched, ["how tall the Alder Tower is", "Alder Tower height metres"])
        self.assertIn(self.TALL, got.text)

    def test_a_second_search_never_adds_what_the_first_left_out(self):
        for query in ("dana.reed@example.org Alder Tower", "how tall the Alder Tower is"):
            with self.subTest(query=query):
                self.answer(reply(kind="none", search=query), later=self.PAGES)
                self.assertEqual(len(self.searched), 1)

    def test_excerpts_are_used_when_no_page_opens_and_that_is_said(self):
        got = self.answer(reply((self.TALL, "1")), pages=[replace(self.PAGES[0], kind="snippet")])
        self.assertIn(f"{self.TALL} [tower.example.org]", got.text)
        self.assertIn("I could not open the pages.", got.text)

    def test_no_sources_and_a_broken_reply_end_plainly(self):
        self.assertIn("The search found nothing I could read.", self.answer(pages=[]).text)
        broken = self.answer(say("not json"))
        self.assertIn("I could not finish an answer from these pages.", broken.text)
        self.assertIn("Closest pages:", broken.text)

    def test_a_doubted_search_is_the_users_to_allow(self):
        for allowed in (True, False):
            with self.subTest(allowed=allowed):
                turns = self.chat(reply((self.TALL, "1")), search={"privacy_check": True})
                self.web.lookup = Mock(return_value=Lookup("ok", "stand-in", 1, 1, 1.0, self.PAGES))
                self.asked.clear()
                doubts = Mock(probability=Mock(return_value=0.9))
                with patch("jarvis.turns.privacy_check", lambda _: doubts), \
                        patch("jarvis.tool_flow.privacy_check", lambda _: doubts):
                    got = self.ask(turns, "Look up how tall the Alder Tower is", answer=allowed)
                    self.assertEqual([request.tool for request in self.asked], ["web_search"])
                    self.assertEqual(self.web.lookup.call_count, int(allowed))
                    self.assertIn("553" if allowed else "nothing was sent", got.text)
                    # A key or an address is never a matter of asking.
                    self.asked.clear()
                    self.ask(turns, "Look up dana.reed@example.org", answer=True)
                    self.assertEqual((self.asked, self.web.lookup.call_count), ([], int(allowed)))


class EvidenceTests(unittest.TestCase):
    def test_sentences_keep_their_dates_and_order_and_copies_are_dropped(self):
        self.assertEqual(sentences_of("It ends on Sunday, Nov. 1 at 2 a.m. Clocks go back.", _SENTENCE_BREAK),
                         ["It ends on Sunday, Nov. 1 at 2 a.m.", "Clocks go back."])
        packet, numbers = numbered_evidence([page(TOWER, "First. Second one.\nThird."), page(GUIDE, "Second one.\nNew.")],
                                            _SENTENCE_BREAK, 5000)
        self.assertEqual([row["text"] for row in packet], ["[1] First. [2] Second one.\n[3] Third.", "[4] New."])
        self.assertEqual(numbers["4"][1], "New.")

    def test_evidence_fits_its_budget(self):
        pages = [page(f"https://s{n}.example.org/", "\n".join(f"Fact {n}-{i} about boats." for i in range(200))) for n in range(4)]
        packet, numbers = numbered_evidence(pages, _SENTENCE_BREAK, 1500)
        self.assertEqual(len(packet), 1)
        self.assertEqual(len(numbers), packet[0]["text"].count("["))

    def test_a_statement_brings_the_sentences_it_forgot(self):
        numbers = {"1.1": (page(TOWER, ""), "The Alder Tower is 553 metres tall."),
                   "1.2": (page(TOWER, ""), "The Alder Tower opened in 1976."), "1.3": (page(TOWER, ""), "Room 611 is closed.")}
        both = "The Alder Tower is 553 metres tall and opened in 1976."

        def read(text, *names):
            return read_reply(json.dumps({"kind": "clear", "search": "", "statements": [{"text": text, "from": names}]}),
                              numbers, "", lambda *_: None)

        self.assertEqual(read(both, "1.1").statements[0].evidence, [numbers["1.1"], numbers["1.2"]])
        self.assertEqual(read("The Alder Tower is 611 metres tall.", "1.1").statements, [])
        with self.assertRaises(ToolError):
            read_reply("{}", numbers, "", lambda *_: None)

    def test_the_judge_sees_the_lines_around_a_sentence_on_the_same_page(self):
        one, two = page(TOWER, "", "Tower"), page(GUIDE, "", "Guide")
        numbers = {"1.1": (one, "Far away."), "1.2": (one, "Ana Reed built the tower."), "1.3": (one, "She was 30."),
                   "2.1": (two, "Another page.")}
        self.assertEqual(with_context([numbers["1.3"]], numbers),
                         "Page: Tower\nFar away.\nAna Reed built the tower.\nShe was 30.")

    def test_a_near_copy_needs_no_judge(self):
        said = "Argentina beat France 4-2 on penalties in the final."
        self.assertTrue(says_the_same("Argentina beat France 4-2 on penalties.", said))
        for changed in ("France beat Argentina 4-2 on penalties.", "Argentina beat France 5-2 on penalties.",
                        "Argentina did not beat France 4-2 on penalties.", "Argentina beat Croatia 4-2 on penalties."):
            with self.subTest(changed=changed):
                self.assertFalse(says_the_same(changed, said))

    def test_the_model_judges_all_statements_at_once(self):
        asked = []

        class Model:
            text = "[true, false]"

            def generate(self, messages, *_, envelope, **__):
                asked.append((messages[0]["content"], envelope["minItems"]))
                return Mock(text=self.text)

        judge = Decisions(Model())
        self.assertEqual(judge.supported(["One.", "Two."], "A text."), [True, False])
        self.assertIn("1. One.\n2. Two.", asked[0][0])
        self.assertEqual(asked[0][1], 2)
        for broken in ("[true]", "yes", '["a", "b"]'):
            Model.text = broken
            self.assertIsNone(judge.supported(["One.", "Two."], "A text."))

    def test_a_statement_that_was_cut_off_loses_its_last_sentence(self):
        text = "The tower is tall. " + "It has many rooms and " * 20
        self.assertEqual(whole_sentences(text[:STATEMENT_CHARS]), ["The tower is tall."])
        self.assertEqual(whole_sentences("The tower is tall"), ["The tower is tall"])

    def test_the_judge_also_sees_related_sentences_of_other_pages(self):
        numbers = {"1.1": (page(TOWER, ""), "Alder is tall."), "2.1": (page(GUIDE, ""), "Birch Tower has 12 floors."),
                   "2.2": (page(GUIDE, ""), "Lunch is at noon.")}
        self.assertEqual(related("The Birch Tower has 12 floors", numbers), [numbers["2.1"]])

    def test_numbers_match_however_they_are_written(self):
        self.assertEqual(numbers_in("1,815.5 feet at 2:00, 70\u201374"), {"1815.5", "2", "70", "74"})
        self.assertEqual(numbers_in("on 2026-12-08"), {"2026", "12", "08"})

    def test_repeats(self):
        self.assertTrue(repeats("The default port is 5432.", ["PostgreSQL uses port 5432 by default; the default port is 5432"]))
        self.assertFalse(repeats("Redis listens on 6379.", ["PostgreSQL listens on 5432."]))

    def test_a_passage_keeps_the_page_order_and_its_short_facts(self):
        filler = [f"Paragraph {n} of the harbour news talks about something else entirely." for n in range(80)]
        text = "\n".join([*filler[:40], "Opening day: 14 May", "Ferry service to the island begins that morning.", *filler[40:]])
        found = relevant_passage(text, terms("harbour ferry opening day"), 1200)
        self.assertLess(found.index("Opening day: 14 May"), found.index("Ferry service"))
        parser = PageHTML()
        parser.feed("<table><tr><th>Height</th><td>553 m</td></tr></table>")
        self.assertIn("Height 553 m", "".join(parser.body))

    def test_a_public_use_of_internal_is_not_private(self):
        self.assertTrue(public_queries(["safe internal temperature for cooked chicken"]))
        with self.assertRaises(ToolError):
            public_queries(["our internal roadmap for next year"])


class PatienceTests(unittest.TestCase):
    def test_slow_sites_are_not_waited_for_once_enough_pages_are_read(self):
        config = replace(Config.load(ROOT / "jarvis.toml"), search={"provider": "exa", "max_fetches": 8, "request_seconds": 10})

        def request(url, *, cancel, **_):
            if "slow" in url:
                while True:
                    check_cancel(cancel)
                    time.sleep(0.01)
            return HttpReply(200, {"Content-Type": "text/plain"}, f"The cedar ferry fare is $12, says {url} today.".encode())

        web = WebSearch(config, transport=Mock(request=request))
        web.provider = Mock()
        web.provider.search.return_value = [Hit(url, "Fare") for url in (
            "https://slow.example.org/", *(f"https://s{n}.example.org/" for n in range(7)))]
        started = time.monotonic()
        result = web.lookup(["cedar ferry fare"])
        self.assertLess(time.monotonic() - started, 5)
        self.assertGreaterEqual(len(result.sources), 4)
        self.assertEqual(result.issues, ())


class RepairTests(unittest.TestCase):
    def test_a_page_that_does_not_open_comes_from_the_search_service(self):
        found = json.dumps({"result": {"content": [], "structuredContent": {"results": [
            {"url": TOWER, "title": "Tower", "excerpts": ["Short."]}, {"url": GUIDE, "title": "Guide", "excerpts": ["Short."]}]}}})
        copy = (f"# Tower facts\nURL: {TOWER}\nPublished: 2026-01-02\n\n## Height\n| Tower | Height |\n| --- | --- |\n"
                "| Alder Tower | 553 metres |\nThe **Alder Tower** is the tallest [building](https://x.example.org/) in town.")
        config = replace(Config.load(ROOT / "jarvis.toml"), search={"provider": "exa"})
        sent = []

        def request(url, *, body=None, **_):
            if body is None:
                return HttpReply(403, {}, b"")
            sent.append(json.loads(body)["params"])
            text = found if sent[-1]["name"] == "web_search_exa" else json.dumps(
                {"result": {"content": [{"type": "text", "text": copy}]}})
            return HttpReply(200, {}, text.encode())

        result = WebSearch(config, transport=Mock(request=request)).lookup(["Alder Tower height"])
        self.assertEqual([call["name"] for call in sent], ["web_search_exa", "web_fetch_exa"])
        self.assertEqual(sent[1]["arguments"]["urls"], [TOWER, GUIDE])
        first = next(source for source in result.sources if source.url == TOWER)
        self.assertEqual(first.kind, "page")
        self.assertIn("Alder Tower | 553 metres", first.passage)
        self.assertIn("The Alder Tower is the tallest building in town.", first.passage)
        self.assertEqual([source.kind for source in result.sources if source.url == GUIDE], ["snippet"])


class WarmupTests(LoopCase):
    def test_the_warm_up_reads_what_a_new_chat_starts_with(self):
        turns = self.chat(say("."), say("Hello."))
        PromptWarmup().start(turns).join(5)
        warmed = self.runtime.seen[0][0]
        self.ask(turns, "Hi there")
        self.assertEqual(warmed, self.runtime.seen[1][0])
        self.assertEqual(self.tools_seen[0], self.tools_seen[1])
        self.assertEqual(self.state.snapshot(self.task, 5)[2][-1]["user_text"], "Hi there")

    def test_a_message_stops_it_and_smaller_models_skip_it(self):
        turns = self.chat()
        started, warmup = threading.Event(), PromptWarmup()

        def generate(*_, cancel, **__):
            started.set()
            self.assertTrue(cancel.wait(5))

        self.runtime.generate = generate
        thread = warmup.start(turns)
        self.assertTrue(started.wait(5))
        warmup.cancel()
        thread.join(5)
        self.assertFalse(thread.is_alive())
        turns.config = replace(turns.config, harness=COMPACT_HARNESS)
        self.assertIsNone(fixed_prompt(turns))


if __name__ == "__main__":
    unittest.main()
