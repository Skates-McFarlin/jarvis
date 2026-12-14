"""Tests for the list steps: gather from the web or mail, compare lists, write emails and save Fastmail drafts."""

import json
import tempfile
import unittest
from pathlib import Path

from jarvis.config import Config
from jarvis.ledger import Ledger
from jarvis.lists import Table, compare, read_table, site_domain, write_table
from jarvis.memory import Memory
from jarvis.routing import capability_question, classify_request, lexical_route, list_tool
from jarvis.state import State
from jarvis.tool_flow import Receipt, ToolFlow
from jarvis.tool_schema import TOOLS, ToolError
from jarvis.turns import Turns, capability_note
from jarvis.web_collect import Collector, robots_allows, robots_rules
from jarvis.web_search import FixtureWeb, WebSearch
from tests.test_fastmail_mcp import _MockFastmailState, _start_mock_mcp, _StubRuntime


def page(body, status=200, **extra):
    return {"body": body, "status": status, **extra}


WEB = {
    "retrieved_at": "2026-12-11T09:00:00+00:00",
    "queries": {"donut shops in leeds": [
        {"url": "https://www.yelp.com/search?find=donuts", "title": "Best donuts - Yelp"},
        {"url": "https://holedonuts.example/menu", "title": "Hole Donuts | Menu"},
        {"url": "https://ringbakery.example/", "title": "Ring Bakery - Home"},
        {"url": "https://closedsite.example/", "title": "Closed Site"},
        {"url": "https://holedonuts.example/about", "title": "About Hole Donuts"},
    ]},
    "pages": {
        "https://holedonuts.example/": page(
            '<html><head><title>Home | Hole Donuts</title><meta property="og:site_name" content="Hole Donuts">'
            '</head><body><nav><a href="/contact-us">Contact</a></nav><img src="logo@2x.png">'
            '<footer>Write to <a href="mailto:Hello@HoleDonuts.example?subject=Hi">us</a> or '
            'noreply@holedonuts.example. Built by studio@webagency.example</footer></body></html>'),
        "https://holedonuts.example/contact-us": page(
            "<p>Orders: orders@holedonuts.example. Example: you@example.com</p>"),
        "https://ringbakery.example/": page(
            "<title>Ring Bakery - Fresh rings daily</title><p>Email ringbakery@gmail.com</p>"
            '<a href="https://other.example/contact">Partner</a>'),
        "https://closedsite.example/robots.txt": page("User-agent: *\nDisallow: /\n",
                                                       content_type="text/plain"),
    },
}


class ListTableTests(unittest.TestCase):
    def test_site_domain_reduces_hosts_urls_and_addresses(self):
        cases = {"https://www.shop.co.uk/contact": "shop.co.uk", "mail.shop.example": "shop.example",
                 "Ann@Mail.Shop.Example": "shop.example", "shop.example/menu": "shop.example",
                 "localhost": "", "": "", "https://a.b.example.com.au/": "example.com.au"}
        for value, expected in cases.items():
            with self.subTest(value=value):
                self.assertEqual(site_domain(value), expected)

    def test_compare_by_email_domain_and_name(self):
        left = Table("left.csv", ["organization", "website", "email"], [
            {"organization": "Hole Donuts Ltd", "website": "https://holedonuts.example/", "email": "hello@holedonuts.example"},
            {"organization": "Ring Bakery", "website": "", "email": "ringbakery@gmail.com"},
            {"organization": "Glaze Co", "website": "https://glaze.example/", "email": ""},
        ])
        right = Table("right.csv", ["email", "name"], [
            {"email": "Orders@HoleDonuts.example", "name": "hole donuts"},
            {"email": "someone@gmail.com", "name": "The Ring Bakery"},
        ])
        _, rows, counts = compare(left, right, "domain", "matches")
        # A shared personal mailbox provider is not a match between organisations.
        self.assertEqual([row["organization"] for row in rows], ["Hole Donuts Ltd"])
        self.assertEqual(counts, {"matched": 1, "unmatched": 1, "no_key": 1})
        _, rows, counts = compare(left, right, "email", "non_matches")
        self.assertEqual(len(rows), 3)
        self.assertEqual(counts["no_key"], 1)
        header, rows, _ = compare(left, right, "name", "all")
        self.assertEqual(header[-1], "matched")
        self.assertEqual([row["matched"] for row in rows], ["yes", "yes", "no"])
        with self.assertRaises(ToolError) as caught:
            compare(Table("x.csv", ["notes"], []), right, "email", "all")
        self.assertEqual(caught.exception.code, "missing_column")

    def test_write_table_never_replaces_and_guards_formulas(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "drafts"
            first = write_table(root, "shops.csv", ["name"], [{"name": "=SUM(A1)"}])
            second = write_table(root, "shops.csv", ["name"], [{"name": "Plain"}])
            self.assertEqual((first, second), ("shops.csv", "shops-2.csv"))
            self.assertEqual(read_table(root, "drafts/shops.csv").rows, [{"name": "'=SUM(A1)"}])
            self.assertEqual(write_table(root, "shops.csv", ["name"], [], overwrite=True), "shops.csv")
            with self.assertRaises(ToolError):
                write_table(root, "../escape.csv", ["name"], [])
            with self.assertRaises(ToolError) as caught:
                read_table(root, "missing.csv")
            self.assertEqual(caught.exception.code, "not_found")


class WebCollectTests(unittest.TestCase):
    def collector(self):
        transport = FixtureWeb(WEB)
        config = Config.load(Path("jarvis.toml"))
        web = WebSearch(config, provider=transport, transport=transport)
        return Collector(web, today="2026-12-11")

    def test_collects_names_and_addresses_from_each_site(self):
        rows, counts = self.collector().collect("donut shops in leeds", 20)
        by_email = {row["email"]: row for row in rows}
        self.assertEqual(set(by_email), {"hello@holedonuts.example", "orders@holedonuts.example",
                                         "ringbakery@gmail.com", ""})
        hole = by_email["hello@holedonuts.example"]
        self.assertEqual((hole["organization"], hole["domain"], hole["email_type"]),
                         ("Hole Donuts", "holedonuts.example", "general"))
        self.assertEqual(by_email["orders@holedonuts.example"]["source_url"], "https://holedonuts.example/contact-us")
        # A site with no address on its own domain keeps its personal mailbox address.
        self.assertEqual(by_email["ringbakery@gmail.com"]["organization"], "Ring Bakery")
        # robots.txt disallows the closed site, so it is listed without an address.
        self.assertEqual(by_email[""]["domain"], "closedsite.example")
        self.assertEqual(counts, {"results": 5, "sites": 3, "with_address": 2, "unreached": 1,
                                  "skipped_directories": 1})

    def test_limit_caps_organisations(self):
        rows, counts = self.collector().collect("donut shops in leeds", 1)
        self.assertEqual(counts["sites"], 1)
        self.assertEqual({row["domain"] for row in rows}, {"holedonuts.example"})

    def test_robots_rules(self):
        rules = robots_rules("User-agent: other\nDisallow: /\n\nUser-agent: *\nDisallow: /private\nAllow: /private/ok\n")
        self.assertTrue(robots_allows(rules, "/"))
        self.assertFalse(robots_allows(rules, "/private/x"))
        self.assertTrue(robots_allows(rules, "/private/ok/page"))
        self.assertFalse(robots_allows(robots_rules("User-agent: Jarvis\nDisallow: /\nUser-agent: *\nAllow: /\n"), "/"))


class ListRoutingTests(unittest.TestCase):
    def test_list_requests_route_before_web_and_mail(self):
        cases = {
            "Find all the donut shops in Leeds": "list_gather",
            "Gather physio clinics in Leeds": "list_gather",
            "Build a prospect list of physio clinics in Leeds": "list_gather",
            "List everyone who has emailed me about donuts": "list_gather",
            "Remove anyone I've already emailed from that list": "list_compare",
            "Which of those shops have sent me emails?": "list_compare",
            "Compare donut-shops-leeds.csv with mail-senders-donuts.csv by domain": "list_compare",
            "Write intro emails for that list": "list_write_emails",
            "Put those in my Fastmail drafts": "list_email_drafts",
        }
        for text, tool in cases.items():
            with self.subTest(text=text):
                decision = classify_request(text, allowed_tools=set(TOOLS), online=True)
                self.assertEqual(decision.tool_route.names, (tool,))
                self.assertEqual(decision.tool_route.decision, "propose")
                self.assertEqual(decision.web_route.queries, ())

    def test_other_requests_keep_their_routes(self):
        self.assertEqual(lexical_route("Save this email to my Fastmail drafts", set(TOOLS)).names,
                         ("email_draft_create",))
        self.assertEqual(lexical_route("Search my sent folder and create a marketing exclusion list",
                                       set(TOOLS)).names, ("email_exclusions",))
        for text in ("Find donut shops in Leeds", "Compare these two approaches", "Exclude tests from the build",
                     "What's the weather in Leeds?"):
            with self.subTest(text=text):
                self.assertIsNone(list_tool(text))

    def test_several_steps_or_a_question_run_nothing(self):
        for text in ("Find all physio clinics in Leeds and remove anyone I've emailed",
                     "Write emails for that list and put them in Fastmail drafts"):
            with self.subTest(text=text):
                decision = classify_request(text, allowed_tools=set(TOOLS), online=True)
                self.assertEqual((decision.reason, decision.tool_route.decision), ("list_compound", "text"))
                self.assertEqual(decision.web_route.queries, ())
        for text in ("Is it possible to find donut shops and check which ones emailed me?",
                     "Are you able to read CSV files?", "How do I build a list of clinics?"):
            with self.subTest(text=text):
                self.assertTrue(capability_question(text))
                decision = classify_request(text, allowed_tools=set(TOOLS), online=True)
                self.assertEqual(decision.reason, "capability_question")
                self.assertEqual(decision.web_route.queries, ())
        self.assertFalse(capability_question("Is it possible to travel to Mars by 2030?"))

    def test_unavailable_steps_are_explained(self):
        self.assertEqual(lexical_route("Put those in my Fastmail drafts", {"list_compare"}).decision,
                         "mail_unavailable")
        self.assertEqual(lexical_route("Write intro emails for that list", {"file_read"}).decision, "denied")


class CapabilityNoteTests(unittest.TestCase):
    def test_capability_questions_get_every_feature_and_the_rule(self):
        every = set(TOOLS)
        note = capability_note("auto", every, "Is it possible to find donut shops and check which ones emailed me?")
        for line in ("Web search:", "Files:", "Fastmail:", "Marketing exclusion list:", "Lists:",
                     "compare two lists", "answer from the list above, which is complete"):
            self.assertIn(line, note)
        self.assertIn("Say Jarvis cannot do something only when no listed feature covers it", note)
        self.assertIn("Lists:", capability_note("off", every, "Can you write emails for a list of shops?"))
        # Without Fastmail or web search, the steps that need them are left out.
        offline = capability_note("off", {"list_compare", "list_write_emails"}, "What can you do?")
        self.assertNotIn("public web", offline)
        self.assertNotIn("Fastmail Drafts", offline)
        self.assertIn("compare two lists", offline)

    def test_passive_note_mentions_lists_only_when_relevant(self):
        every = set(TOOLS)
        self.assertNotIn("Lists:", capability_note("auto", every, "Give me three ideas for a team lunch."))
        self.assertIn("Lists:", capability_note("auto", every, "How many rows are in my prospect list?"))
        compound = capability_note("auto", every, "Find all physio clinics in Leeds and remove anyone I've emailed")
        self.assertIn("several list steps", compound)
        self.assertIn("Marketing exclusion list:", compound)


class ListTurnTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def make(self, toml="", runtime=None, web=None):
        tmp = Path(self.tmp.name)
        # The search privacy check downloads its model, so these turns run without it.
        base = Path("jarvis.toml").read_text(encoding="utf-8").replace("privacy_check = true",
                                                                                   "privacy_check = false")
        (tmp / "jarvis.toml").write_text(base + "\n" + toml, encoding="utf-8")
        config = Config.load(tmp / "jarvis.toml")
        state = State(config.state_dir / "state.db", config.project)
        task = state.create("admin", "Outreach")
        # Each list step reads web, mail or list content, so it needs an approval before it saves.
        self.asked = []
        return config, state, task, ToolFlow(config, state, runtime, web=web,
                                             confirm=lambda request: self.asked.append(request) or True)

    def serve(self, mock_state):
        server, url = _start_mock_mcp(mock_state)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return f'[tools.fastmail]\nurl = "{url}"\ntoken = "test-secret-token"\n'

    def test_gather_from_the_web_through_a_turn(self):
        transport = FixtureWeb(WEB)
        stub = _StubRuntime('{"action":"list_gather","arguments":{"source":"web","query":"donut shops in leeds"}}')
        config, state, task, _ = self.make(runtime=stub)
        web = WebSearch(config, provider=transport, transport=transport)
        turns = Turns(config, state, stub)
        from unittest.mock import patch
        with patch("jarvis.tool_flow.WebSearch", return_value=web):
            result = turns.ask(task, "Find all the donut shops in Leeds", "fast",
                               confirm=lambda request: self.asked.append(request) or True)
        self.assertEqual([(item.tool, item.sources) for item in self.asked], [("list_gather", ("web",))])
        self.assertIsInstance(result, Receipt)
        self.assertEqual(result.target, "donut-shops-in-leeds.csv")
        self.assertIn("Saved 3 organisations", result.display_text())
        self.assertIn("1 directory or social site", result.display_text())
        self.assertEqual(len(stub.seen_messages), 1)  # The model only proposed; Jarvis wrote the result.
        saved = read_table(ToolFlow(config, state).draft_root, "donut-shops-in-leeds.csv")
        self.assertEqual(saved.header[:3], ["organization", "domain", "email"])
        note = state.history(task)[-1]
        self.assertIn("Saved 3 organisations", note["final_text"])

    def test_gather_people_from_mail(self):
        mock = _MockFastmailState(results=[
            {"id": "1", "from": [{"name": "Hole Donuts", "email": "News@HoleDonuts.example"}],
             "to": [{"email": "me@example.com"}], "receivedAt": "2026-11-02T10:00:00Z"},
            {"id": "2", "from": [{"name": "Hole Donuts", "email": "news@holedonuts.example"}],
             "receivedAt": "2026-12-01T10:00:00Z"},
        ])
        config, state, task, flow = self.make(self.serve(mock))
        receipt = flow.direct(task, "list_gather", json.dumps(
            {"source": "mail", "query": "donuts", "people": "senders"}), None)
        self.assertEqual(receipt.target, "mail-senders-donuts.csv")
        table = read_table(flow.draft_root, receipt.target)
        self.assertEqual(table.rows, [{"email": "news@holedonuts.example", "name": "Hole Donuts",
                                       "domain": "holedonuts.example", "emails": "2", "last_email": "2026-12-01"}])
        search = next(c["body"]["params"]["arguments"] for c in mock.calls if c["body"]["method"] == "tools/call")
        self.assertEqual(search["query"], "donuts")

    def test_compare_removes_people_already_emailed(self):
        config, state, task, flow = self.make()
        write_table(flow.draft_root, "clinics.csv", ["organization", "email"], [
            {"organization": "Alder Physio", "email": "info@alder.example"},
            {"organization": "Birch Clinic", "email": "hello@birch.example"},
        ])
        write_table(flow.draft_root, "marketing-exclusions.csv", ["email", "name", "times_emailed", "last_emailed"],
                    [{"email": "INFO@alder.example", "name": "", "times_emailed": "1", "last_emailed": "2026-01-01"}])
        receipt = flow.direct(task, "list_compare", json.dumps(
            {"file": "clinics.csv", "other": "marketing-exclusions.csv", "keep": "non_matches"}), None)
        self.assertEqual(receipt.target, "clinics-not-in-marketing-exclusions.csv")
        self.assertEqual([row["organization"] for row in read_table(flow.draft_root, receipt.target).rows],
                         ["Birch Clinic"])
        self.assertIn("1 matched, 1 did not", receipt.display_text())
        with self.assertRaises(ToolError):
            flow.direct(task, "list_compare", json.dumps(
                {"file": "clinics.csv", "other": "drafts/clinics.csv", "keep": "all"}), None)

    def test_write_emails_then_save_fastmail_drafts(self):
        draft = json.dumps({"subject": "A ten-minute exercise", "body": "Examplia has a short anatomy exercise.",
                            "citations": ["C1", "C2", "M1"]})
        stub = _StubRuntime(draft)
        mock = _MockFastmailState()
        config, state, task, flow = self.make(self.serve(mock), runtime=stub)
        Memory(state).edit("product.name", "Examplia", "Test setup")
        Ledger(state).import_json(json.dumps({
            "organizations": [{"domain": "cedar.example", "name": "Cedar Clinic", "source": "synthetic"}],
            "contacts": [{"email": "info@cedar.example", "domain": "cedar.example", "name": "Cedar Clinic",
                          "role": "Office", "source": "synthetic"}],
            "events": [{"event_key": "cedar-optout", "email": "info@cedar.example", "day": "2026-10-01",
                        "kind": "do_not_contact", "note": "Asked not to be contacted.", "source": "synthetic"}],
        }))
        write_table(flow.draft_root, "clinics.csv", ["organization", "email", "source_url"], [
            {"organization": "Alder Physio", "email": "info@alder.example", "source_url": "https://alder.example/"},
            {"organization": "Birch Clinic", "email": "hello@birch.example", "source_url": ""},
            {"organization": "Cedar Clinic", "email": "info@cedar.example", "source_url": ""},
            {"organization": "No Address", "email": "", "source_url": ""},
        ])
        first = flow.direct(task, "list_write_emails", json.dumps({"file": "clinics.csv", "limit": 1}), None)
        self.assertEqual(first.target, "clinics-emails.csv")
        self.assertIn("Wrote 1 email", first.display_text())
        self.assertIn("2 rows in clinics.csv still have no email", first.display_text())
        second = flow.direct(task, "list_write_emails", json.dumps({"file": "clinics.csv"}), None)
        self.assertIn("Wrote 1 email", second.display_text())
        self.assertIn("Skipped 1 contact", second.display_text())
        emails = read_table(flow.draft_root, "clinics-emails.csv").rows
        self.assertEqual([(row["email"], row["status"]) for row in emails], [
            ("info@alder.example", "written"), ("hello@birch.example", "written"),
            ("info@cedar.example", "skipped: opted out")])
        with state.transaction() as db:
            self.assertIsNotNone(db.execute("SELECT 1 FROM contacts WHERE email='hello@birch.example'").fetchone())

        saved = flow.direct(task, "list_email_drafts", json.dumps({"file": "clinics-emails.csv"}), None)
        self.assertIn("Created 2 drafts", saved.display_text())
        # One approval covers the batch and names every draft.
        self.assertEqual([item.tool for item in self.asked],
                         ["list_write_emails", "list_write_emails", "list_email_drafts"])
        self.assertIn("info@alder.example", self.asked[-1].details)
        self.assertIn("hello@birch.example", self.asked[-1].details)
        drafts = [c["body"]["params"]["arguments"] for c in mock.calls
                  if c["body"]["method"] == "tools/call" and c["body"]["params"]["name"] == "draft_email"]
        self.assertEqual(len(drafts), 2)
        self.assertIn("hello@birch.example", json.dumps(drafts))
        self.assertIn("info@alder.example", json.dumps(drafts))
        again = flow.direct(task, "list_email_drafts", json.dumps({"file": "clinics-emails.csv"}), None)
        self.assertIn("Created 0 drafts", again.display_text())
        self.assertEqual(len(self.asked), 3)
        self.assertIn("2 emails were already saved as drafts", again.display_text())
        self.assertEqual(len([c for c in mock.calls if c["body"]["method"] == "tools/call"
                              and c["body"]["params"]["name"] == "draft_email"]), 2)

    def test_a_draft_with_no_answer_is_never_repeated_and_the_rest_can_be_saved(self):
        mock = _MockFastmailState()
        _, _, task, flow = self.make(self.serve(mock))
        write_table(flow.draft_root, "clinics-emails.csv", ["email", "subject", "body"], [
            {"email": address, "subject": "Hello", "body": "Text"}
            for address in ("info@alder.example", "hello@birch.example")])
        asked = json.dumps({"file": "clinics-emails.csv"})
        mock.reply = lambda handler: None  # Fastmail took the draft, then the connection dropped.
        with self.assertRaises(ToolError) as caught:
            flow.direct(task, "list_email_drafts", asked, None)
        self.assertEqual(caught.exception.code, "outcome_unknown")
        self.assertIn("Check Fastmail Drafts", str(caught.exception))

        mock.reply = None
        again = flow.direct(task, "list_email_drafts", asked, None).display_text()
        self.assertIn("Created 1 draft in", again)
        self.assertIn("check Fastmail Drafts for it", again)
        sent = [call["body"]["params"]["arguments"]["to"][0]["email"] for call in mock.calls
                if call["body"]["method"] == "tools/call"]
        self.assertEqual(sent, ["info@alder.example", "hello@birch.example"])

    def test_write_emails_needs_product_memory(self):
        stub = _StubRuntime("{}")
        config, state, task, flow = self.make(runtime=stub)
        write_table(flow.draft_root, "clinics.csv", ["email"], [{"email": "info@alder.example"}])
        with self.assertRaises(ToolError) as caught:
            flow.direct(task, "list_write_emails", json.dumps({"file": "clinics.csv"}), None)
        self.assertEqual(caught.exception.code, "outreach_setup")
        self.assertIn("product.name", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
