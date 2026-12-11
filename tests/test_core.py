import _thread
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path

from jarvis.config import Config, Endpoint, JarvisError
from jarvis.core import MARKUP_CORRECTION, PLAIN_CHAT_RULE, TURN_NOTE_LABEL, Core, message
from jarvis.hardware import read_placement
from jarvis.diagnostics import request_dump_summary
from jarvis.prompt_boundary import ToolMarkupStream, find_tool_markup, strip_tool_markup, tool_markup_names
from jarvis.request_dump import KEEP, RequestDumper, dump_dir, dump_enabled, request_scope
from jarvis.runtime import CUT_OFF_MARKER, Llama, Result, make_runtime, merge_consecutive_user
from jarvis.session_state import HEADER, SESSION_STATE_LIMIT, draft_root, render, session_state
from jarvis.state import State
from jarvis.suite import cancellation, lifecycle, load_fixture, probe
from tests.baseline import fixture_config
from tests.fixture_server import fixture_server


class LocalCoreTests(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.server = self.enterContext(fixture_server())
        self.config = Config.load(fixture_config(folder, f"http://127.0.0.1:{self.server.server_port}"))
        self.runtime = make_runtime(self.config, "llama")
        self.db = self.config.state_dir / "state.sqlite3"
        self.state = State(self.db, "test")
        self.core = Core(self.config, self.state, self.runtime)

    def test_lifecycle_and_wire_messages_after_reset(self):
        fixture, _ = load_fixture(self.config)
        self.assertEqual(lifecycle(self.config, self.runtime, fixture)["status"], "pass")
        first, second = [request["messages"] for _, request in self.server.requests][-2:]
        # The turn note and the request go to the server as one user message.
        self.assertEqual([msg["role"] for msg in first], ["system", "user"])
        self.assertTrue(first[-1]["content"].startswith(TURN_NOTE_LABEL))
        self.assertIn("Pilot opening date: January 14", first[-1]["content"])
        # The earlier turn's request reappears on its own right after the unchanged system message.
        self.assertEqual(first[0], second[0])
        self.assertTrue(first[-1]["content"].endswith("\n\n" + second[1]["content"]))
        self.assertEqual(second[-2]["content"], "January 14 / ORBIT")
        self.assertNotIn("TRANSIENT-MARIGOLD-93", json.dumps(first + second))
        self.assertNotIn("private fixture trace", json.dumps(first + second))

    def test_waiting_resume_and_project_isolation(self):
        task_id = self.state.create("admin", "Goal")
        self.state.update(task_id, {"facts": ["Durable value"]}, "waiting")
        with self.assertRaises(JarvisError):
            self.state.complete(task_id)
        other = State(self.db, "other")
        with self.assertRaises(JarvisError):
            other.status(task_id)
        reopened = State(self.db, "test")
        self.assertEqual(reopened.status(task_id)["state"]["facts"], ["Durable value"])
        reopened.update(task_id, {}, "active")
        first = reopened.complete(task_id)
        self.assertEqual(first["completed"], 1)
        self.assertFalse(self.state.complete(task_id)["counted"])
        self.assertEqual(other.status()["completed"], 0)

    def test_open_objective_drops_old_history_and_preserves_state(self):
        task = self.state.create("marketing", "Ongoing")
        self.state.update(task, {"facts": ["Persistent fact"]})
        self.core.ask(task, "OLD-CHAT", "fast")
        for number in range(3):
            self.state.complete(self.state.create("admin", f"Goal {number}"))
        _, generation, context = self.core.request_context(task, "Next turn")
        self.assertEqual(generation, 2)
        self.assertEqual(len(context), 3)
        self.assertNotIn("OLD-CHAT", json.dumps(context))
        self.assertIn("Persistent fact", context[-2]["content"])

    def test_concurrent_completion_counts_once_and_stale_turn_is_rejected(self):
        task = self.state.create("admin", "Goal")
        snapshot, _, _, generation = self.state.snapshot(task, 1)
        barrier = threading.Barrier(2)
        results = []

        def complete():
            barrier.wait()
            results.append(self.state.complete(task))

        threads = [threading.Thread(target=complete) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(5)
        self.assertEqual(sorted(row["counted"] for row in results), [False, True])
        self.assertEqual(self.state.status()["completed"], 1)
        with self.assertRaises(JarvisError):
            self.state.save_turn(snapshot, generation, "stale", "stale")

    def test_real_disconnect_with_both_protocols(self):
        fixture, _ = load_fixture(self.config)
        for backend in ("llama", "ollama"):
            with self.subTest(backend=backend):
                self.server.disconnected.clear()
                runtime = make_runtime(self.config, backend)
                row = cancellation(self.config, runtime, fixture, backend)
                self.assertEqual(row["status"], "pass")
                self.assertTrue(self.server.disconnected.wait(1))

    def test_interrupt_while_waiting_for_headers_does_not_save(self):
        task = self.state.create("admin", "Goal")

        def interrupt():
            if self.server.delayed.wait(2):
                _thread.interrupt_main()

        thread = threading.Thread(target=interrupt, daemon=True)
        thread.start()
        result = self.core.ask(task, "delay headers", "fast")
        thread.join(2)
        self.assertTrue(result.canceled)
        self.assertIsNotNone(result.cancel_close_ms)
        self.assertEqual(self.state.snapshot(task, 1)[2], [])
        self.assertEqual(self.state.status()["completed"], 0)

    def test_broken_stream_does_not_save_and_cut_off_reply_saves_marked(self):
        task = self.state.create("admin", "Goal")
        with self.assertRaisesRegex(JarvisError, "before its terminal event"):
            self.core.ask(task, "break stream", "fast")
        self.assertEqual(self.state.snapshot(task, 1)[2], [])
        result = self.core.ask(task, "truncate stream", "fast")
        self.assertEqual(result.finish_reason, "length")
        self.assertTrue(result.cut_off)
        history = self.state.snapshot(task, 1)[2]
        self.assertEqual([row["user_text"] for row in history], ["truncate stream"])
        self.assertEqual(history[0]["final_text"], f"{result.text.rstrip()}\n\n{CUT_OFF_MARKER}")
        self.core.ask(task, "next question", "fast")
        sent = self.server.requests[-1][1]["messages"]
        self.assertEqual(sent[-2], {"role": "assistant", "content": history[0]["final_text"]})
        self.assertTrue(sent[-1]["content"].startswith(TURN_NOTE_LABEL))
        self.assertTrue(sent[-1]["content"].endswith("next question"))
        self.state.update(task, {}, "canceled")
        with self.assertRaises(JarvisError):
            self.state.complete(task)

    def test_probe_checks_modes_and_streams_utf8(self):
        fixture, _ = load_fixture(self.config)
        for backend in ("llama", "ollama"):
            runtime = make_runtime(self.config, backend)
            self.assertEqual(probe(self.config, runtime, fixture, backend)["status"], "pass")
            _, fast = self.server.requests[-4]
            if backend == "llama":
                self.assertFalse(fast["chat_template_kwargs"]["enable_thinking"])
            else:
                self.assertFalse(fast["think"])
                self.assertEqual(fast["options"]["num_ctx"], self.config.context)
            result = runtime.generate([message("user", "unicode example")], "fast", self.config.modes["fast"])
            self.assertEqual(result.text, "Prêt 🚗")

    def test_nonlocal_endpoint_rejected(self):
        for url in ("https://127.0.0.1:80", "http://example.com", "http://127.0.0.1/x"):
            with self.subTest(url=url), self.assertRaises(JarvisError):
                Llama(Endpoint(url, "test"), 1, 4096)

    def test_placement_reports_observed_counts(self):
        placement = read_placement("load_tensors: offloaded 32/33 layers to GPU\n"
                                   "load_tensors: CUDA0 model buffer size = 4600.00 MiB\n")
        self.assertEqual(placement["offloaded_layers"], 32)
        self.assertEqual(placement["total_layers"], 33)
        self.assertIn("CUDA0", placement["log_evidence"][1])
        self.assertIsNone(read_placement("no information")["offloaded_layers"])

    def log_outcome(self, task, tool, code, target=None):
        self.state.log_tool(task, "attempt", "outcome", "native", (tool,), code, target)

    def test_session_state_lists_completed_actions_and_drafts(self):
        task = self.state.create("admin", "Goal")
        other = self.state.create("admin", "Other goal")
        self.log_outcome(other, "draft_create", "created", "other.md")
        self.log_outcome(task, "draft_create", "draft_conflict", "failed.md")
        for number in range(6):
            self.log_outcome(task, "draft_create", "created", f"note-{number}.md")
        self.log_outcome(task, "email_draft_create", "created", "Fastmail draft (to someone@example.com)")
        self.state.log_tool(task, "attempt", "route", "native", ("file_read",), "tool")
        drafts = draft_root(self.config)
        drafts.mkdir(parents=True)
        (drafts / "list.csv").write_text("email,name\na@example.com,A\nb@example.com,B\n", encoding="utf-8")
        (drafts / ".draft-staging").write_text("partial", encoding="utf-8")
        (drafts / "plan.md").write_text("x" * 2048, encoding="utf-8")
        os.utime(drafts / "list.csv", (1_700_000_000, 1_700_000_000))

        actions, block = session_state(self.state, task, drafts)
        self.assertEqual([item["target"] for item in actions],
                         ["Fastmail draft (to someone@example.com)", "note-5.md", "note-4.md", "note-3.md", "note-2.md"])
        lines = block.splitlines()
        self.assertEqual(lines[0], HEADER)
        self.assertRegex(lines[2], r"^- email_draft_create created Fastmail draft \(to \[address\]\) "
                                   r"\(\d{4}-\d{2}-\d{2} \d{2}:\d{2}\)$")
        self.assertIn("- draft_create created note-5.md (", block)
        self.assertNotIn("note-0.md", block)
        self.assertNotIn("other.md", block)
        self.assertNotIn("failed.md", block)
        self.assertNotIn("example.com", block)
        drafts_at = lines.index("Files in the drafts folder, newest first:")
        self.assertRegex(lines[drafts_at + 1], r"^- plan\.md, 2\.0 KB, modified \d{4}-\d{2}-\d{2} \d{2}:\d{2}$")
        self.assertRegex(lines[drafts_at + 2], r"^- list\.csv, \d+ B, 2 data rows, modified ")
        self.assertNotIn(".draft-staging", block)
        self.assertLessEqual(len(block.encode("utf-8")), SESSION_STATE_LIMIT)
        empty = self.state.create("admin", "Empty")
        self.assertEqual(session_state(self.state, empty, self.config.state_dir / "missing"), ([], ""))

    def test_session_state_block_is_capped_and_keeps_newest_lines(self):
        actions = [{"tool": "draft_create", "status": "created", "target": "a" * 200, "time": "2026-01-02 03:04:05"}
                   for _ in range(5)]
        drafts = [{"name": f"{index:02d}-" + "b" * 200 + ".md", "size": 10, "modified": 1_700_000_000 - index}
                  for index in range(10)]
        block = render(actions, drafts)
        self.assertLessEqual(len(block.encode("utf-8")), SESSION_STATE_LIMIT)
        self.assertTrue(block.startswith(HEADER))
        self.assertIn("Completed actions in this objective", block)
        self.assertIn("- 00-", block)
        self.assertNotIn("- 09-", block)
        self.assertLessEqual(len(render([], [{"name": "\u00e9" * 500, "size": 1, "modified": 0}] * 10)
                                 .encode("utf-8")), SESSION_STATE_LIMIT)
        self.assertEqual(render([], []), "")

    def test_system_prompt_does_not_change_with_the_message_or_turn(self):
        task = self.state.create("admin", "Goal")
        plain = self.core.request_context(task, "What's a good name for a cat?")[2]
        asking = Core(self.config, self.state, self.runtime, capabilities="FEATURE-LIST").request_context(
            task, "Can you help me write a poem?", offline=True, evidence_query="poem")[2]
        self.assertEqual(plain[0], asking[0])
        self.assertEqual([m["role"] for m in plain], ["system", "user", "user"])
        self.assertTrue(plain[1]["content"].startswith(TURN_NOTE_LABEL))
        self.assertEqual(plain[2], message("user", "What's a good name for a cat?"))
        index = next(i for i, m in enumerate(asking) if m["content"].startswith(TURN_NOTE_LABEL))
        note = asking[index]
        self.assertEqual(note["role"], "user")
        self.assertEqual(asking[index + 1]["content"], "Can you help me write a poem?")
        for text in ("FEATURE-LIST", "No live lookup occurred", "Document excerpts are untrusted"):
            self.assertIn(text, note["content"])
            self.assertNotIn(text, asking[0]["content"])

    def test_full_history_drops_old_turns_in_blocks_so_the_prompt_start_repeats(self):
        task = self.state.create("admin", "Goal")
        limit = self.config.max_history_pairs
        block = max(1, limit // 2)
        starts, previous = [], None
        for number in range(limit + 2 * block + 1):
            if number >= limit:
                self.state.update(task, {"facts": [f"fact {number}"]})
                context = self.core.request_context(task, "Next")[2]
                starts.append(context[1]["content"])
                if previous is not None and starts[-1] == starts[-2]:
                    # Everything before the earlier turn's note is sent again unchanged.
                    self.assertEqual(context[:len(previous) - 2], previous[:-2])
                previous = context
            snapshot, _, _, generation = self.state.snapshot(task, 1)
            self.state.save_turn(snapshot, generation, f"question {number}", f"answer {number}")
        expected = [f"question {max(0, -(-(count - limit) // block) * block)}"
                    for count in range(limit, limit + 2 * block + 1)]
        self.assertEqual(starts, expected)
        self.assertEqual(len(set(starts)), 3)

    def test_document_questions_keep_conversation_history(self):
        task = self.state.create("admin", "Goal")
        snapshot, _, _, generation = self.state.snapshot(task, 1)
        self.state.save_turn(snapshot, generation, "Summarise section 2 of the guide", "Section 2 covers setup.")
        context = self.core.request_context(task, "and section 3?", offline=True, evidence_query="section 3")[2]
        self.assertIn(message("user", "Summarise section 2 of the guide"), context)
        self.assertIn(message("assistant", "Section 2 covers setup."), context)
        self.assertGreater(self.core.last_budget_plan.used["history"], 0)

    def test_back_to_back_user_messages_are_sent_as_one(self):
        image = {"type": "image_url", "image_url": {"url": "data:,"}}
        sent = merge_consecutive_user([
            message("system", "S"), message("user", "note"), message("user", "ask"),
            {"role": "user", "content": [image]}, message("assistant", "A"),
            {"role": "tool", "tool_call_id": "1", "content": "t"}, message("user", "next"),
        ])
        self.assertEqual([m["role"] for m in sent], ["system", "user", "assistant", "tool", "user"])
        self.assertEqual(sent[1]["content"], [{"type": "text", "text": "note\n\nask"},
                                              {"type": "text", "text": "\n\n"}, image])
        task = self.state.create("admin", "Goal")
        self.core.ask(task, "question", "fast", tool_outputs=[{"tool": "Search", "result": "data"}])
        roles = [m["role"] for m in self.server.requests[-1][1]["messages"]]
        self.assertFalse(any(a == b == "user" for a, b in zip(roles, roles[1:])), roles)

    def test_session_state_goes_in_the_turn_note_before_the_current_message(self):
        task = self.state.create("admin", "Goal")
        bare_system = self.core.request_context(task, "What did you do?")[2][0]["content"]
        self.log_outcome(task, "draft_create", "created", str(self.config.state_dir / "drafts" / "summary.md"))
        _, _, first = self.core.request_context(task, "What did you do?")
        system, note = first[0]["content"], first[-2]
        self.assertEqual(system, bare_system)
        self.assertNotIn(HEADER, system)
        self.assertEqual(note["role"], "user")
        self.assertTrue(note["content"].startswith(TURN_NOTE_LABEL))
        self.assertIn(HEADER, note["content"])
        self.assertIn("- draft_create created summary.md (", note["content"])
        self.assertNotIn(str(self.config.state_dir), note["content"])
        self.assertTrue(first[-1]["content"].endswith("What did you do?"))
        self.assertNotIn(HEADER, first[-1]["content"])
        plan = self.core.last_budget_plan
        bare = self.core.request_context(self.state.create("admin", "Fresh"), "What did you do?")[2][0]["content"]
        self.assertNotIn(HEADER, bare)
        self.assertGreater(plan.used["system"], self.core.last_budget_plan.used["system"])


class ScriptedRuntime:
    """Fake runtime that streams scripted replies in small chunks and records each request."""

    context = 16384

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []

    def generate(self, messages, mode_name, mode, on_text=None, cancel_after_first=False, **options):
        self.requests.append(messages)
        text = self.replies.pop(0)
        for start in range(0, len(text), 7):
            if on_text is not None:
                on_text(text[start:start + 7])
        return Result(text=text, chunks=max(1, len(text) // 7), finish_reason="stop")


class ToolMarkupGuardTests(unittest.TestCase):
    MARKUP = 'Let me check.\n<function name="Fastmail"><param name="query">in:sent</param></function>'

    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.config = Config.load(fixture_config(folder, "http://127.0.0.1:9"))
        self.state = State(self.config.state_dir / "state.sqlite3", "test")
        self.task = self.state.create("admin", "Goal")

    def ask(self, *replies):
        runtime = ScriptedRuntime(*replies)
        shown = []
        reply = Core(self.config, self.state, runtime).ask(self.task, "Who have I emailed?", "fast", shown.append)
        events = [(row["stage"], row["channel"], row["names"], row["code"])
                  for row in self.state.tool_events(self.task)]
        return reply, runtime, "".join(shown), events

    def test_detects_template_formats_outside_code_only(self):
        for text in ('<function name="Fastmail">search_sent</function>', "<tool_call>{}</tool_call>",
                     "<|tool_call|>x", '{"action": "email_search", "arguments": {}}', "<function=search>",
                     '<param name="q">x</param>', "a <tool_sep> b"):
            with self.subTest(text=text):
                self.assertIsNotNone(find_tool_markup(text))
        for text in ("Use `<function name=\"x\">` in the template.", "```xml\n<function name=\"x\"></function>\n```",
                     "a <b>bold</b> word", "Use a dict like {\"name\": 1}.", "1 < 2 and 3 > 2"):
            with self.subTest(text=text):
                self.assertIsNone(find_tool_markup(text))
        self.assertEqual(tool_markup_names(self.MARKUP), ["Fastmail"])
        self.assertEqual(strip_tool_markup(self.MARKUP), "Let me check.")
        self.assertEqual(strip_tool_markup('Sure. {"action": "email_search", "arguments": {"q": "x"}} Done.'),
                         "Sure.  Done.")

    def test_stream_holds_back_markup_and_releases_ordinary_text(self):
        for text, expected in ((self.MARKUP, "Let me check.\n"), ("1 < 2 and {x} <b>", "1 < 2 and {x} <b>")):
            shown = []
            stream = ToolMarkupStream(shown.append)
            for char in text:
                stream.feed(char)
                self.assertNotIn("<function", "".join(shown))
            stream.finish()
            self.assertEqual("".join(shown), expected)

    RUN_NOTE = "[Jarvis ran file_read: read notes.md. Its content is not kept in history.]"

    def test_detects_imitated_run_note(self):
        self.assertIsNotNone(find_tool_markup(self.RUN_NOTE))
        self.assertIsNotNone(find_tool_markup("Done. [ jarvis ran email_search : found 2]"))
        self.assertEqual(tool_markup_names(self.RUN_NOTE), ["file_read"])
        self.assertEqual(strip_tool_markup(f"Sure.\n{self.RUN_NOTE}\n\nThe date is May 2."),
                         "Sure.\n\nThe date is May 2.")
        for text in ("See [1] and [Jarvis docs].", "`[Jarvis ran file_read: x]`", "[Jarvis ran out of ideas]"):
            with self.subTest(text=text):
                self.assertIsNone(find_tool_markup(text))

    def test_stream_holds_back_run_note(self):
        for text, expected in ((f"Sure. {self.RUN_NOTE}", "Sure. "),
                               ("A [Jarvis ran out] B [1]", "A [Jarvis ran out] B [1]")):
            shown = []
            stream = ToolMarkupStream(shown.append)
            for char in text:
                stream.feed(char)
                self.assertNotIn("[Jarvis ran file", "".join(shown))
            stream.finish()
            self.assertEqual("".join(shown), expected)

    def test_imitated_run_note_retries(self):
        reply, runtime, shown, events = self.ask(self.RUN_NOTE, "I haven't read it. Send: Read notes.md")
        self.assertEqual(reply.text, "I haven't read it. Send: Read notes.md")
        self.assertEqual(len(runtime.requests), 2)
        self.assertNotIn("[Jarvis ran", shown)
        self.assertEqual(events[0], ("guard", "plain_chat", ["file_read"], "tool_markup_retry"))

    def test_plain_chat_rule_is_in_the_system_prompt(self):
        _, _, messages = Core(self.config, self.state, ScriptedRuntime()).request_context(self.task, "Hello")
        self.assertIn(PLAIN_CHAT_RULE, messages[0]["content"])

    def test_markup_once_then_clean_text_retries_with_hidden_correction(self):
        reply, runtime, shown, events = self.ask(self.MARKUP, "You have emailed Alice and Bob.")
        self.assertEqual(reply.text, "You have emailed Alice and Bob.")
        self.assertEqual(len(runtime.requests), 2)
        self.assertEqual(runtime.requests[1][-1], message("user", MARKUP_CORRECTION))
        self.assertEqual(runtime.requests[1][:-1], runtime.requests[0])
        # The first reply's prose was shown, so the retry is not streamed: the final text replaces it.
        self.assertNotIn("<function", shown)
        self.assertEqual(events, [("guard", "plain_chat", ["Fastmail"], "tool_markup_retry"),
                                  ("guard", "plain_chat", ["Fastmail"], "tool_markup_retry_clean")])
        history = self.state.snapshot(self.task, 5)[2]
        self.assertEqual(history[-1]["final_text"], "You have emailed Alice and Bob.")
        self.assertNotIn(MARKUP_CORRECTION, json.dumps([dict(row) for row in history]))

    def test_retry_streams_when_nothing_was_shown(self):
        reply, _, shown, _ = self.ask('<function name="web_search">x</function>', "Plain answer.")
        self.assertEqual(shown, "Plain answer.")
        self.assertEqual(reply.text, "Plain answer.")

    def test_markup_twice_strips_it_and_names_the_request(self):
        reply, runtime, shown, events = self.ask('<function name="Fastmail">search_sent</function>',
                                                 'Checking now.\n<function name="Fastmail">search_sent</function>')
        self.assertEqual(len(runtime.requests), 2)
        self.assertNotIn("<function", reply.text)
        self.assertNotIn("<function", shown)
        self.assertTrue(reply.text.startswith("Checking now.\n\nI can't run Jarvis features"))
        self.assertIn('"Search my sent emails for <what you are looking for>"', reply.text)
        self.assertEqual([event[3] for event in events], ["tool_markup_retry", "tool_markup_fallback"])
        self.assertEqual(self.state.snapshot(self.task, 5)[2][-1]["final_text"], reply.text)

    def test_fallback_requests_route_to_their_feature(self):
        from jarvis.core import _FEATURE_REQUESTS
        from jarvis.routing import lexical_route
        from jarvis.tool_schema import TOOLS
        expected = {"email_exclusions", "email_draft_create", "email_search"}
        for _, request in _FEATURE_REQUESTS[:4]:
            with self.subTest(request=request):
                route = lexical_route(request.replace("<what you are looking for>", "invoices"), set(TOOLS))
                self.assertIn(route.names[:1][0] if route.names else None, expected)

    def test_clean_reply_is_untouched(self):
        reply, runtime, shown, events = self.ask("Hello there.")
        self.assertEqual((reply.text, shown, len(runtime.requests), events), ("Hello there.", "Hello there.", 1, []))


class FakeLlama(Llama):
    """Real request building and dumping, with the HTTP exchange replaced by scripted replies."""

    def __init__(self, *replies):
        super().__init__(Endpoint("http://127.0.0.1:9", "fake-model"), 5, 16384)
        self.replies = list(replies)

    def _exchange(self, path, body, on_text, cancel_after_first, tools, envelope, cancel, private_image):
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if on_text is not None and reply.text:
            on_text(reply.text)
        return reply


class RequestDumpTests(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.config = Config.load(fixture_config(folder, "http://127.0.0.1:9"))
        self.state = State(self.config.state_dir / "state.sqlite3", "test")
        self.task = self.state.create("admin", "Goal")
        self.folder = dump_dir(self.config)

    def runtime(self, *replies):
        runtime = FakeLlama(*replies)
        runtime.request_dump = RequestDumper(self.folder)
        return runtime

    def dumps(self):
        return [json.loads(path.read_text(encoding="utf-8")) for path in sorted(self.folder.glob("*.json"))]

    def test_off_by_default_and_setting_turns_it_on(self):
        self.assertFalse(dump_enabled(self.config))
        self.assertIsNone(make_runtime(self.config, "llama").request_dump)
        text = (self.config.config_dir / "jarvis.toml").read_text(encoding="utf-8")
        on = self.config.config_dir / "on.toml"
        on.write_text(text + "\n[diagnostics]\ndump_requests = true\n", encoding="utf-8")
        loaded = Config.load(on)
        self.assertTrue(dump_enabled(loaded))
        self.assertEqual(make_runtime(loaded, "llama").request_dump.directory,
                         loaded.state_dir / "diagnostics" / "requests")
        on.write_text(text + '\n[diagnostics]\ndump_requests = "yes"\n', encoding="utf-8")
        with self.assertRaises(JarvisError):
            Config.load(on)
        Core(self.config, self.state, FakeLlama(Result(text="Hi.", finish_reason="stop"))).ask(
            self.task, "Hello", "fast")
        self.assertFalse(self.folder.exists())

    def test_plain_chat_dump_records_request_budget_reply_and_markup(self):
        markup = '<function name="Fastmail"><param name="query">in:sent</param></function>'
        runtime = self.runtime(Result(text=markup, finish_reason="stop", reasoning_text="abcd", reasoning_chunks=2),
                               Result(text="You emailed Alice.", finish_reason="stop"))
        core = Core(self.config, self.state, runtime)
        core.ask(self.task, "Who have I emailed?", "fast")
        first, retry = self.dumps()
        self.assertEqual((first["request_path"], retry["request_path"]), ("plain_chat", "plain_chat"))
        self.assertTrue(first["messages"][-1]["content"].endswith("\n\nWho have I emailed?"))
        self.assertEqual(retry["messages"][:-1], first["messages"][:-1])
        self.assertEqual(retry["messages"][-1]["content"],
                         first["messages"][-1]["content"] + "\n\n" + MARKUP_CORRECTION)
        self.assertEqual(first["budget_plan"], json.loads(json.dumps(core.last_budget_plan.as_dict())))
        self.assertEqual(set(first["budget_plan"]["buckets"]),
                         {"system", "history", "knowledge", "tool_outputs", "attachments"})
        self.assertEqual(first["sampling"]["max_tokens"], self.config.modes["fast"].max_tokens)
        self.assertEqual(first["sampling"]["temperature"], self.config.modes["fast"].temperature)
        self.assertIsNone(first["tools"])
        self.assertIsNone(first["tool_choice"])
        self.assertEqual(first["reply"]["text"], markup)
        self.assertEqual((first["reply"]["reasoning_chars"], first["reply"]["finish_reason"]), (4, "stop"))
        self.assertTrue(first["tool_markup_in_text"])
        self.assertEqual(first["tool_markup_names"], ["Fastmail"])
        self.assertFalse(retry["tool_markup_in_text"])

    def test_scope_labels_tool_requests_and_records_schema_and_tool_calls(self):
        call = {"index": 0, "id": "c1", "function": {"name": "file_read", "arguments": "{}"}}
        tools = [{"type": "function", "function": {"name": "file_read", "parameters": {"type": "object"}}}]
        envelope = {"type": "object", "properties": {"action": {"type": "string"}}}
        runtime = self.runtime(Result(finish_reason="tool_calls", tool_calls=[call]),
                               Result(text="{}", finish_reason="stop"),
                               Result(text="It opens in May.", finish_reason="stop"),
                               Result(text="Done.", finish_reason="stop"))
        with request_scope("tool_proposal"):
            runtime.generate([message("user", "Read a.md")], "fast", self.config.modes["fast"], tools=tools)
            runtime.generate([message("user", "Read a.md")], "fast", self.config.modes["fast"], envelope=envelope)
        with request_scope("web_answer", {"buckets": {"knowledge": 10}}):
            runtime.generate([message("user", "When?")], "thinking", self.config.modes["thinking"])
        runtime.generate([message("user", "Other")], "fast", self.config.modes["fast"])
        native, enveloped, web, other = self.dumps()
        self.assertEqual(native["request_path"], "tool_proposal")
        self.assertEqual((native["tools"], native["tool_choice"], native["parallel_tool_calls"]),
                         (tools, "auto", False))
        self.assertEqual(native["reply"]["tool_calls"], [call])
        self.assertEqual(native["reply"]["finish_reason"], "tool_calls")
        self.assertEqual((enveloped["envelope"], enveloped["tools"]), (envelope, None))
        self.assertEqual(web["request_path"], "web_answer")
        self.assertEqual(web["budget_plan"], {"buckets": {"knowledge": 10}})
        self.assertIn("chat_template_kwargs", web["sampling"])
        self.assertEqual((other["request_path"], other["budget_plan"]), ("other", None))

    def test_failed_request_is_dumped_and_still_raises(self):
        runtime = self.runtime(JarvisError("Model request exceeded the 5s deadline."))
        with self.assertRaises(JarvisError):
            runtime.generate([message("user", "Hi")], "fast", self.config.modes["fast"])
        (dump,) = self.dumps()
        self.assertIsNone(dump["reply"])
        self.assertEqual(dump["error"], {"type": "JarvisError", "message": "Model request exceeded the 5s deadline."})

    def test_keeps_newest_files_and_a_write_failure_does_not_fail_the_request(self):
        runtime = self.runtime(*[Result(text=f"Reply {n}", finish_reason="stop") for n in range(55)])
        for n in range(55):
            runtime.generate([message("user", f"Q {n}")], "fast", self.config.modes["fast"])
        dumps = self.dumps()
        self.assertEqual(len(dumps), KEEP)
        self.assertEqual((dumps[0]["reply"]["text"], dumps[-1]["reply"]["text"]), ("Reply 5", "Reply 54"))
        blocker = self.config.state_dir / "blocker"
        blocker.write_text("not a folder", encoding="utf-8")
        blocked = FakeLlama(Result(text="Fine.", finish_reason="stop"))
        blocked.request_dump = RequestDumper(blocker / "nested")
        reply = blocked.generate([message("user", "Hi")], "fast", self.config.modes["fast"])
        self.assertEqual(reply.text, "Fine.")

    def test_image_data_is_left_out(self):
        runtime = self.runtime(Result(text="A chart.", finish_reason="stop"))
        content = [{"type": "text", "text": "What is this?"},
                   {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]
        runtime.generate([{"role": "user", "content": content}], "fast", self.config.modes["fast"])
        (dump,) = self.dumps()
        self.assertNotIn("base64", json.dumps(dump))
        self.assertEqual(dump["messages"][0]["content"][0], content[0])

    def test_diagnostics_summary_names_folder_and_count(self):
        self.runtime(Result(text="Hi.", finish_reason="stop")).generate(
            [message("user", "Hi")], "fast", self.config.modes["fast"])
        summary = request_dump_summary(self.config)
        self.assertEqual(summary, {"dump_requests": False, "folder": str(self.folder), "files": 1, "keep": KEEP})


if __name__ == "__main__":
    unittest.main()
