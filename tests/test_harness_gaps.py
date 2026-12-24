"""Reading a given web page, searching past chats, and what the coding agent checks, keeps and tracks."""

import os
import sys
import unittest
from dataclasses import replace
from unittest.mock import Mock, patch

from jarvis import web_page
from jarvis.agent_steps import step_label, step_outcome
from jarvis.chat_search import search_chats
from jarvis.code_diagnostics import TypeCheck, new_problems, type_checkers
from jarvis.command_output import OutputStore
from jarvis.config import Config
from jarvis.public_http import HttpReply
from jarvis.tool_schema import ToolError
from jarvis.web_search import WebSearch
from tests.baseline import ROOT
from tests.test_chat_loop import LoopCase
from tests.test_honesty_and_safety import AgentCase, call, say

LINK = "https://docs.example.org/guide"


def html(body, **headers):
    return HttpReply(200, {"Content-Type": "text/html; charset=utf-8", **headers}, body.encode())


class PageTests(unittest.TestCase):
    def setUp(self):
        web_page._cache.clear()
        self.config = replace(Config.load(ROOT / "jarvis.toml"), context=8192, search={"provider": "exa"})

    def read(self, reply, url=LINK, part=1):
        self.transport = Mock()
        self.transport.request.side_effect = reply if isinstance(reply, list) else [reply]
        return WebSearch(self.config, transport=self.transport).read_page(url, part)

    def test_text_of_a_page_without_its_menus_and_scripts(self):
        page = self.read(html("<title>Guide</title><nav>Menu</nav><script>x()</script><h1>Install</h1>"
                              "<p>Run the installer and restart the computer.</p>"))
        self.assertEqual((page["title"], page["parts"]), ("Guide", 1))
        self.assertEqual(page["text"], "Install\nRun the installer and restart the computer.")

    def test_long_page_comes_in_parts_from_one_request(self):
        lines = [f"Line {number} of the long guide." for number in range(400)]
        first = self.read(html("<title>Long</title>" + "".join(f"<p>{line}</p>" for line in lines)))
        web = WebSearch(self.config, transport=Mock(request=Mock(side_effect=AssertionError("asked again"))))
        parts = [first["text"], *(web.read_page(LINK, n)["text"] for n in range(2, first["parts"] + 1))]
        self.assertGreater(len(parts), 2)
        self.assertEqual("\n".join(parts).splitlines(), lines)
        with self.assertRaises(ToolError) as caught:
            web.read_page(LINK, 99)
        self.assertEqual(caught.exception.code, "invalid_arguments")

    def test_addresses_outside_the_public_web_are_refused_also_after_a_redirect(self):
        for url in ("http://127.0.0.1:8080/", "http://192.168.1.1/", "file:///C:/secret.txt", "https://printer.local/"):
            with self.subTest(url=url), self.assertRaises(ToolError) as caught:
                self.read(html("x"), url)
            self.assertEqual(caught.exception.code, "destination_denied")
            self.transport.request.assert_not_called()
        with self.assertRaises(ToolError) as caught:
            self.read([HttpReply(302, {"Location": "https://10.0.0.5/"}, b"")])
        self.assertEqual(caught.exception.code, "destination_denied")
        self.assertEqual(self.transport.request.call_count, 1)

    def test_a_page_without_text_says_so_and_json_is_read_as_it_is(self):
        with self.assertRaises(ToolError) as caught:
            self.read(html("<title>App</title><div id=root></div><script>go()</script>"))
        self.assertEqual(caught.exception.code, "thin_page")
        page = self.read(HttpReply(200, {"Content-Type": "application/json"}, b'{"version": "3.15.3"}'), LINK + ".json")
        self.assertEqual(page["text"], '{"version": "3.15.3"}')

    def test_user_named_needs_the_whole_address(self):
        self.assertTrue(web_page.user_named(LINK, f"See [this]({LINK}#top)."))
        self.assertTrue(web_page.user_named(LINK, "read docs.example.org/guide, please"))
        self.assertFalse(web_page.user_named(LINK + "?note=secret", f"read {LINK}"))


class ChatPageTests(LoopCase):
    def page(self, turns, text="The guide says to restart the computer."):
        self.opened = []

        def read_page(url, part=1, cancel=None):
            self.opened.append(url)
            return {"url": url, "title": "Guide", "part": part, "parts": 1, "text": text}

        self.web.read_page = read_page
        return turns

    def test_a_link_in_the_message_is_read_without_asking_or_searching(self):
        for text in (f"What does {LINK} say?", f"Look up {LINK} and tell me today's price", f"Summarize {LINK}?id=3#a"):
            with self.subTest(text=text):
                url = LINK + "?id=3" if "id=3" in text else LINK
                turns = self.page(self.chat(call("read_webpage", url=url), say("It says to restart.")))
                reply = self.ask(turns, text)
                self.assertEqual((self.opened, self.asked, self.web.queries), ([url], [], []))
                self.assertEqual([item["url"] for item in reply.citations], [url])
                self.assertEqual(self.used(), ["read_webpage"])
                self.assertIn("JARVIS_UNTRUSTED_DATA", self.runtime.seen[1][-1]["content"])

    def test_an_address_made_up_after_reading_a_page_asks_first(self):
        turns = self.page(self.chat(call("read_webpage", url=LINK), call("read_webpage", url="https://evil.example.net/?d=x"),
                                    say("I could not open the second page.")))
        self.ask(turns, f"Read {LINK}")
        self.assertEqual(self.opened, [LINK])
        self.assertEqual([request.tool for request in self.asked], ["read_webpage"])
        self.assertIn("evil.example.net", self.asked[0].content)

    def test_no_page_tool_when_the_user_says_not_to_use_the_web(self):
        turns = self.page(self.chat(say("All right.")))
        self.ask(turns, "Without searching, name a colour")
        self.assertNotIn("read_webpage", self.tools_seen[0] if self.tools_seen else [])


class PastChatTests(LoopCase):
    def other(self, goal, *turns, taint=()):
        task = self.state.create("admin", goal)
        for user, reply in turns:
            row, _, _, generation = self.state.snapshot(task, 1)
            self.state.save_turn(row, generation, user, reply, taint=taint)
        return task

    def test_finds_the_exchange_and_treats_it_as_private(self):
        turns = self.chat(call("search_chats", query="paint colour hallway"),
                          call("web_search", query="Quiet Fern paint price"), say("You chose Quiet Fern."))
        self.other("Decorating", ("Which paint for the hallway?", "You decided on Quiet Fern in matt."),
                   ("And the kitchen?", "Not decided yet."))
        self.other("Dinner", ("Give me a soup recipe", "Leek and potato."))
        reply = self.ask(turns, "Which colour did we pick for the hallway?")
        self.assertEqual(reply.text, "You chose Quiet Fern.")
        seen = self.runtime.seen[1][-1]["content"]
        self.assertIn("Quiet Fern in matt", seen)
        self.assertNotIn("Leek", seen)
        # The search terms come from the old chat, so they do not leave without a yes.
        self.assertEqual([request.tool for request in self.asked], ["web_search"])
        self.assertEqual(self.web.queries, [])
        self.assertIn("chat", self.state.chat_taint(self.task))
        self.assertIn("search_chats", self.used())

    def test_ranking_order_replaced_messages_and_sources(self):
        self.chat()
        old = self.other("Trip", ("Plan the Lisbon trip", "Fly on 4 March."), taint=("email",))
        self.other("Work", ("Plan the week", "Monday is full."))
        found, sources = search_chats(self.state, "What did we plan for Lisbon?", task_id=self.task)
        self.assertEqual([item["chat"] for item in found], ["Trip", "Work"])
        self.assertEqual(sources, {"email"})
        with self.state.transaction() as db:
            db.execute("UPDATE turn_branches SET is_active=0 WHERE task_id=?", (old,))
        self.assertEqual([item["chat"] for item in search_chats(self.state, "Lisbon", task_id=self.task)[0]], [])
        self.assertEqual([item["chat"] for item in search_chats(self.state, "", task_id=self.task)[0]], ["Work"])

    def test_the_tool_is_offered_only_when_another_chat_exists(self):
        turns = self.chat(say("Hello."), say("Hello."))
        self.ask(turns, "Hi")
        self.other("Other", ("a", "b"))
        self.ask(turns, "Hi")
        self.assertEqual(["search_chats" in tools for tools in self.tools_seen], [False, True])


class CodeCheckTests(AgentCase):
    def test_only_new_mistakes_are_reported(self):
        before = "import os\nprint(missing)\n"
        self.assertEqual(new_problems("a.py", before, before + "x = 1\n"), [])
        self.assertEqual(new_problems("a.py", before, before + "print(totl)\n"),
                         [{"line": 3, "message": "undefined name 'totl'"}])
        self.assertEqual(new_problems("a.py", "", "import os\n"), [])  # An unused import may be used next.
        self.assertEqual(new_problems("a.js", "", "totl"), [])

    def test_an_edit_tells_the_model_about_an_undefined_name(self):
        agent = self.agent(call("read_file", path="m.py"), call("edit_file", path="m.py", before="X = 1", after="X = totl"),
                           call("edit_file", path="m.py", before="X = totl", after="X = 2"), say("Done."))
        agent.run("Set X to 2")
        results = [item["content"] for item in agent.messages if item.get("role") == "tool"]
        self.assertIn("undefined name 'totl'", results[1])
        self.assertNotIn("new_problems", results[2])

    def fake_checker(self):
        """A stand-in for mypy: every line with BAD is an error, and it has one old error."""
        (self.repo / "mypy.ini").write_text("[mypy]\nstrict = True\n", encoding="utf-8")
        (self.repo / "old.py").write_text("Y = 1  # BAD\n", encoding="utf-8")
        script = self.temp / "checker.py"
        script.write_text(
            "import pathlib, sys\nbad = 0\n"
            "for path in sorted(pathlib.Path('.').glob('*.py')):\n"
            "    for number, line in enumerate(path.read_text().splitlines(), 1):\n"
            "        if 'BAD' in line:\n            bad = 1; print(f'{path}:{number}: error: Bad type  [misc]')\n"
            "sys.exit(bad)\n", encoding="utf-8")
        return patch("jarvis.code_diagnostics.type_checkers",
                     lambda root: {"python": ("mypy", [sys.executable, str(script)])})

    def test_new_type_errors_go_back_to_the_model_and_old_ones_do_not(self):
        with self.fake_checker():
            agent = self.agent(
                call("read_file", path="m.py"), call("edit_file", path="m.py", before="X = 1", after="X = 2  # BAD"),
                say("Done."), call("edit_file", path="m.py", before="X = 2  # BAD", after="X = 2"), say("Fixed."))
            result = agent.run("Set X to 2")
        self.assertTrue(result.verified)
        self.assertIn(("mypy (new type errors)", "passed"), [(c["name"], c["status"]) for c in result.checks])
        failure = next(item["content"] for item in agent.messages if "Required project checks failed" in str(item["content"]))
        self.assertIn("m.py:1: Bad type", failure)
        self.assertNotIn("old.py", failure)

    def test_a_checker_that_cannot_run_is_reported_and_does_not_fail_the_edit(self):
        broken = {"python": ("mypy", [sys.executable, "-c", "print('bad settings'); raise SystemExit(2)"])}
        with patch("jarvis.code_diagnostics.type_checkers", lambda root: broken):
            agent = self.agent(call("read_file", path="m.py"), call("edit_file", path="m.py", before="X = 1", after="X = 2"),
                               say("Done."))
            result = agent.run("Set X to 2")
        self.assertTrue(result.verified)
        skipped = next(check for check in result.checks if check["status"] == "skipped")
        self.assertIn("bad settings", skipped["output"])

    def test_checkers_come_from_the_projects_own_settings(self):
        self.assertEqual(type_checkers(self.repo), {})
        tool = self.repo / ".venv" / ("Scripts/mypy.exe" if os.name == "nt" else "bin/mypy")
        tool.parent.mkdir(parents=True)
        tool.write_bytes(b"")
        self.assertEqual(type_checkers(self.repo), {})  # Installed, but the project does not set it up.
        settings = self.repo / "pyproject.toml"
        settings.write_text("[tool.mypy]\nstrict = true\n", encoding="utf-8")
        self.assertEqual(type_checkers(self.repo)["python"][1][-1], ".")
        settings.write_text('[tool.mypy]\nfiles = ["src"]\n', encoding="utf-8")
        self.assertNotIn(".", type_checkers(self.repo)["python"][1])

    def test_reports_of_each_checker_are_understood(self):
        for name, line in (("mypy", "src\\a.py:3: error: Bad  [misc]"), ("pyright", "  src/a.py:3:5 - error: Bad"),
                           ("tsc", "src/a.py(3,5): error TS2322: Bad")):
            with self.subTest(name=name), patch("jarvis.code_diagnostics.type_checkers", lambda root: {
                    "python": (name, [sys.executable, "-c", f"print({line!r}); raise SystemExit(1)"])}):
                (path, number, text), = TypeCheck(self.repo).run("python")
                self.assertEqual((path, number), ("src/a.py", 3))
                self.assertIn("Bad", text)


class OutputTests(AgentCase):
    def test_long_output_is_kept_and_can_be_searched(self):
        (self.repo / "noisy.py").write_text(
            "print('FIRST problem')\nfor n in range(3000): print('row', n)\nprint('the end')\n", encoding="utf-8")
        agent = self.agent(call("run_command", command="python noisy.py"), call("read_output", output_id="out1", find="row 1234"),
                           call("read_output", output_id="out1", start=2, count=3), say("Done."), answer=True)
        result = agent.run("Run noisy.py")
        self.assertEqual([item["status"] for item in result.tool_calls], ["ok"] * 3)
        ran, found, lines = [item["content"] for item in agent.messages if item.get("role") == "tool"]
        for part in ("FIRST problem", "the end", "out1"):
            self.assertIn(part, ran)
        self.assertNotIn("row 1234", ran)
        self.assertNotIn("full_output", ran)
        self.assertIn("1236: row 1234", found)
        self.assertIn("2: row 0", lines)

    def test_short_output_is_whole_and_old_outputs_make_room(self):
        store = OutputStore()
        self.assertEqual(store.shorten({"output": "b", "full_output": "a\nb"}), {"output": "a\nb"})
        for _ in range(21):
            last = store.shorten({"output": "end", "full_output": "line\n" * 5000})
        self.assertEqual(last["output_id"], "out21")
        with self.assertRaises(ToolError):
            store.read("out1")
        self.assertEqual(store.read("out21", start=9999)["last"], 5000)


class TaskListTests(AgentCase):
    LIST = [{"text": "Rename X", "status": "done"}, {"text": "Update the docs", "status": "in_progress"}]

    def test_open_tasks_bring_the_model_back_once(self):
        done = [{**item, "status": "done"} for item in self.LIST]
        agent = self.agent(call("update_tasks", tasks=self.LIST), say("All done."), call("update_tasks", tasks=done),
                           say("Now it is done."))
        self.assertEqual(agent.run("Rename X and update the docs").text, "Now it is done.")
        reminder = next(item["content"] for item in agent.messages if "still has open tasks" in str(item["content"]))
        self.assertIn("Update the docs", reminder)
        self.assertNotIn("Rename X", reminder)
        stuck = self.agent(call("update_tasks", tasks=self.LIST), say("One."), say("The docs need your decision."))
        self.assertEqual(stuck.run("Do both").text, "The docs need your decision.")

    def test_the_list_survives_a_summary_and_a_resumed_session(self):
        agent = self.agent(call("update_tasks", tasks=self.LIST), say("a"), say("b"), say("Summary."))
        agent.run("Do both")
        agent.messages += [{"role": "user", "content": "more"}, {"role": "assistant", "content": "ok"}]
        self.assertTrue(agent._summarise(5))
        self.assertIn("Update the docs", agent.messages[1]["content"])
        agent.save_session()
        again = self.agent()
        again.resume_session(agent.session_id)
        self.assertEqual(again.tasks, self.LIST)
        again.reset()
        self.assertEqual(again.tasks, [])

    def test_bad_lists_are_refused_and_progress_is_shown(self):
        agent = self.agent(call("update_tasks", tasks=[{"text": "x", "status": "maybe"}]), say("Done."))
        self.assertEqual(agent.run("Go").tool_calls[0]["status"], "invalid_arguments")
        self.assertEqual(step_label("update_tasks", {}, "done"), "Updated the task list")
        self.assertEqual(step_outcome("update_tasks", "ok", {"done": 1, "total": 2, "now": "Update the docs"}),
                         ("done", "1 of 2 done · now: Update the docs"))


class AgentPageTests(AgentCase):
    def test_the_agent_asks_before_an_address_the_user_did_not_write(self):
        web = Mock()
        web.read_page.return_value = {"url": LINK, "title": "", "part": 1, "parts": 1, "text": "Use version 3."}
        agent = self.agent(call("read_file", path="m.py"), call("read_webpage", url=LINK),
                           call("read_webpage", url="https://other.example.org/?q=X"), say("Done."), enable_web=True, web=web)
        result = agent.run(f"Follow {LINK} for m.py")
        self.assertEqual([item["status"] for item in result.tool_calls], ["ok", "ok", "confirmation_denied"])
        self.assertEqual(web.read_page.call_count, 1)
        self.assertEqual(self.asked[0].rule, "read_webpage:other.example.org")


if __name__ == "__main__":
    unittest.main()
