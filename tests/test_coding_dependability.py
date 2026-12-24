"""The coding agent writes files of any size, survives bad tool calls and keeps long sessions going."""

import json
import unittest
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from unittest.mock import patch

from jarvis.agent_session import save_agent_session
from jarvis.agent_shell import classify_command
from jarvis.config import Endpoint
from jarvis.context_budget import estimate_messages_tokens
from jarvis.errors import make_runtime_failure_error
from jarvis.runtime import Llama, Result, request_time_limit
from jarvis.tool_schema import ToolError
from tests.test_honesty_and_safety import AgentCase, call, say


def raw_call(name, arguments, finish="tool_calls"):
    return Result(finish_reason=finish, tool_calls=[{
        "index": 0, "id": f"r_{name}", "type": "function", "function": {"name": name, "arguments": arguments}}])


def cut(text):
    return Result(text=text, finish_reason="length")


def paired(messages):
    """True when every tool call has its results right after it, which chat templates require."""
    waiting = []
    for item in messages:
        if item["role"] == "tool":
            if item["tool_call_id"] not in waiting:
                return False
            waiting.remove(item["tool_call_id"])
        elif waiting:
            return False
        waiting = waiting or [entry["id"] for entry in item.get("tool_calls") or ()]
    return not waiting


class FullSizeFileTests(AgentCase):
    def test_a_coding_reply_has_room_for_a_whole_file(self):
        agent = self.agent(say("Done."))
        seen = []
        generate = agent.runtime.generate
        agent.runtime.generate = lambda messages, name, mode, **kw: seen.append(mode.max_tokens) or generate(
            messages, name, mode, **kw)
        agent.config = replace(agent.config, context=32768)
        agent.run("Write a big file")
        self.assertGreaterEqual(seen[0], 6000)

    def test_a_reply_never_asks_for_more_than_the_context_holds(self):
        agent = self.agent(say("Summary."), say("Done."))
        agent.config = replace(agent.config, context=8192)
        agent.messages.append({"role": "user", "content": "x " * 6000})
        seen = []
        generate = agent.runtime.generate
        agent.runtime.generate = lambda messages, name, mode, **kw: seen.append(
            mode.max_tokens + estimate_messages_tokens(messages)) or generate(messages, name, mode, **kw)
        agent.run("Go on")
        self.assertTrue(all(total <= 8192 for total in seen))

    def test_a_file_can_be_written_in_parts(self):
        agent = self.agent(call("write_file", path="big.py", content="A = 1\n"),
                           call("append_file", path="big.py", content="B = 2\n"),
                           call("append_file", path="big.py", content="C = 3\n"), say("Done."))
        result = agent.run("Write big.py")
        self.assertEqual((self.repo / "big.py").read_text(encoding="utf-8"), "A = 1\nB = 2\nC = 3\n")
        self.assertEqual(result.modified_files, ["big.py"])
        agent.workspace.undo_last_checkpoint()
        self.assertEqual((self.repo / "big.py").read_text(encoding="utf-8"), "A = 1\nB = 2\n")

    def test_adding_to_a_file_asks_in_ask_mode_and_is_refused_in_plan_mode(self):
        steps = call("read_file", path="m.py"), call("append_file", path="m.py", content="Y = 2\n"), say("Done.")
        for mode, status in (("ask", "confirmation_denied"), ("plan", "plan_mode")):
            with self.subTest(mode=mode):
                result = self.agent(*steps, permission_mode=mode).run("Add Y")
                self.assertEqual(result.tool_calls[1]["status"], status)
        self.assertEqual((self.repo / "m.py").read_text(encoding="utf-8"), "X = 1\n")

    def test_a_cut_off_file_is_not_written_and_the_model_is_told_to_split_it(self):
        agent = self.agent(raw_call("write_file", '{"path":"big.py","content":"A = 1', finish="length"),
                           call("write_file", path="big.py", content="A = 1\n"), say("Done."))
        result = agent.run("Write big.py")
        self.assertEqual((self.repo / "big.py").read_text(encoding="utf-8"), "A = 1\n")
        self.assertTrue(result.verified)
        self.assertIn("append_file", json.dumps(agent.runtime.seen[1][-1]))

    def test_a_cut_off_answer_is_continued(self):
        shown = []
        agent = self.agent(cut("The first half, "), say("and the second half."))
        result = agent.run("Explain", on_text=shown.append)
        self.assertEqual(result.text, "The first half, and the second half.")
        self.assertEqual("".join(shown), result.text)
        self.assertEqual(agent.messages[-1]["content"], result.text)

    def test_replies_that_stay_unusable_stop_with_a_plain_reason(self):
        agent = self.agent(*[raw_call("write_file", '{"path":"a.py","content":"x', finish="length")] * 9)
        result = agent.run("Write a.py")
        self.assertFalse(result.verified)
        self.assertIn("Stopped", result.text)
        self.assertFalse((self.repo / "a.py").exists())
        self.assertTrue(paired(agent.messages))

    def test_a_long_streamed_call_is_measured_by_its_content(self):
        pieces = 6000

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_GET(self):
                self.reply(b'{"model_alias": "m", "total_slots": 1}', "application/json")

            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                deltas = [{"tool_calls": [{"index": 0, "id": "c", "type": "function",
                                           "function": {"name": "write_file", "arguments": ""}}]}]
                deltas += [{"tool_calls": [{"index": 0, "function": {"arguments": "abcd"}}]}] * pieces
                frames = [{"choices": [{"index": 0, "delta": delta}]} for delta in deltas]
                frames.append({"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]})
                self.reply(b"".join(b"data: " + json.dumps(frame).encode() + b"\n\n" for frame in frames)
                           + b"data: [DONE]\n\n", "text/event-stream")

            def reply(self, body, kind):
                self.send_response(200)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        runtime = Llama(Endpoint(f"http://127.0.0.1:{server.server_port}", "m"), 30.0, 32768)
        reply = runtime.generate([{"role": "user", "content": "go"}], "fast", self.config.modes["fast"], tools=[])
        self.assertEqual(sum(len(part["function"]["arguments"]) for part in reply.tool_calls), pieces * 4)

    def test_a_long_reply_gets_more_time_than_a_chat_reply(self):
        limits = []
        agent = self.agent(say("Done."))
        with patch("jarvis.agent_loop.request_time_limit", side_effect=lambda seconds: limits.append(seconds)
                   or request_time_limit(seconds)):
            agent.run("Go")
        self.assertGreater(limits[0], self.config.timeout_seconds * 2)


class BadToolCallTests(AgentCase):
    def test_a_wrong_argument_type_is_reported_to_the_model(self):
        agent = self.agent(raw_call("read_file", '{"path": "m.py", "start": [1]}'), say("Done."))
        result = agent.run("Read m.py")
        self.assertEqual(result.tool_calls[0]["status"], "invalid_arguments")
        self.assertIn("start", agent.messages[-2]["content"])
        self.assertTrue(paired(agent.messages))

    def test_a_missing_argument_is_named(self):
        agent = self.agent(call("grep_search", path="."), say("Done."))
        agent.run("Search")
        self.assertIn("query", agent.messages[-2]["content"])

    def test_simple_type_slips_still_work(self):
        agent = self.agent(call("read_file", path="m.py", start="1", count="5"), say("Done."))
        self.assertEqual(agent.run("Read m.py").tool_calls[0]["status"], "ok")

    def test_a_full_path_inside_the_project_works_and_one_outside_does_not(self):
        agent = self.agent(call("read_file", path=str(self.repo / "m.py")), call("list_dir", path=str(self.repo)),
                           call("read_file", path=str(self.temp / "secret.txt")), say("Done."))
        self.assertEqual([item["status"] for item in agent.run("Read m.py").tool_calls], ["ok", "ok", "path_denied"])

    def test_an_unexpected_error_in_a_tool_does_not_end_the_session(self):
        agent = self.agent(call("list_dir"), say("Done."))
        with patch.object(agent.workspace, "list_dir", side_effect=RuntimeError("boom")):
            result = agent.run("List")
        self.assertEqual((result.tool_calls[0]["status"], result.text), ("tool_error", "Done."))
        self.assertTrue(paired(agent.messages))

    def test_unreadable_arguments_never_go_back_to_the_server(self):
        agent = self.agent(raw_call("read_file", '{"path": '), say("Done."))
        agent.run("Read m.py")
        for item in agent.runtime.seen[-1]:
            for entry in item.get("tool_calls") or ():
                json.loads(entry["function"]["arguments"])

    def test_a_call_written_as_text_is_asked_for_again(self):
        agent = self.agent(say('<tool_call>{"name": "read_file", "arguments": {"path": "m.py"}}</tool_call>'),
                           call("read_file", path="m.py"), say("X is 1."))
        self.assertEqual(agent.run("What is X?").text, "X is 1.")

    def test_a_turn_stopped_inside_a_tool_leaves_a_usable_session(self):
        agent = self.agent(call("list_dir"), say("Back."))
        with patch.object(agent.workspace, "list_dir", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                agent.run("List")
        self.assertEqual(agent.run("Go on").text, "Back.")
        self.assertTrue(paired(agent.messages))

    def test_the_step_limit_ends_the_turn_and_says_it_is_unfinished(self):
        agent = self.agent(call("read_file", path="m.py"),
                           call("edit_file", path="m.py", before="X = 1", after="X = = 2"), max_steps=2)
        result = agent.run("Set X to 2")
        self.assertFalse(result.verified)
        self.assertIn("limit of 2 steps", result.text)
        self.assertIn("Not verified", result.text)
        self.assertEqual(result.modified_files, ["m.py"])


class CommandTests(AgentCase):
    def test_format_commands_are_not_disk_commands(self):
        for command in ("npm run format", "ruff format .", "cargo fmt", "dotnet format", "git log --format=%h",
                        "prettier --check . --format x", "pytest -k shutdown -q", "git commit -m \"Fix format: a\""):
            with self.subTest(command=command):
                self.assertNotEqual(classify_command(command)[0], "blocked")

    def test_destructive_commands_stay_blocked(self):
        for command in ("format c:", "format c:/q", "format.com D: /q", "cmd /c format c:", "echo y | format e:", "diskpart",
                        "shutdown /s /t 0", "cmd /c shutdown -r", "Restart-Computer", "rm -rf /", "rm -fr /",
                        "rm -r -f ~", "Format-Volume -DriveLetter C", "Clear-Disk -Number 0"):
            with self.subTest(command=command):
                self.assertEqual(classify_command(command)[0], "blocked")

    def test_the_model_is_told_which_shell_runs_its_commands(self):
        self.assertIn("PowerShell", self.agent().messages[0]["content"])


class LongSessionTests(AgentCase):
    def test_shortening_real_tool_output_keeps_the_session_working(self):
        (self.repo / "m.py").write_text("X = 1\n" * 400, encoding="utf-8")
        agent = self.agent(*[call("read_file", path="m.py")] * 8, say("Done."), say("Still here."))
        agent.config = replace(agent.config, context=200000)
        agent.run("Read it often")
        self.assertGreater(agent.compact(), 0)
        self.assertEqual(agent.compact(), 0)
        self.assertEqual(agent.run("Go on").text, "Still here.")

    def long_agent(self, *replies, **options):
        agent = self.agent(*replies, **options)
        agent.config = replace(agent.config, context=16384)
        for index in range(30):
            agent.messages += [
                {"role": "user", "content": f"Request {index}: " + "please change this part " * 12},
                {"role": "assistant", "content": f"Finished {index}. " + "I changed the part you named. " * 12},
                {"role": "assistant", "content": "", "tool_calls": [{
                    "id": f"t{index}", "type": "function",
                    "function": {"name": "read_file", "arguments": '{"path": "m.py"}'}}]},
                {"role": "tool", "tool_call_id": f"t{index}", "content": "line\n" * 60}]
        return agent

    def test_a_long_session_is_summarised_and_goes_on(self):
        agent = self.long_agent(say("The user wants tabs, not spaces."), say("Done."))
        before = estimate_messages_tokens(agent.messages)
        result = agent.run("Now finish")
        self.assertEqual(result.text, "Done.")
        self.assertLess(estimate_messages_tokens(agent.messages), before // 2)
        prompt = json.dumps(agent.runtime.seen[-1], ensure_ascii=False)
        self.assertIn("tabs, not spaces", prompt)
        self.assertIn("Now finish", prompt)
        self.assertEqual(agent.messages[0]["role"], "system")
        self.assertTrue(paired(agent.messages))

    def test_a_second_summary_does_not_nest_the_first(self):
        agent = self.long_agent(say("First."), say("Second."))
        agent.messages.insert(1, {"role": "user", "content": 'Use tabs.\nNot "spaces".'})
        del agent.messages[2:90]
        agent._summarise(100)
        agent.messages.append({"role": "user", "content": "And one more thing"})
        agent.messages.append({"role": "assistant", "content": "Done. " * 200})
        agent._summarise(100)
        text = agent.messages[1]["content"]
        self.assertEqual(text.count("shortened by Jarvis"), 1)
        self.assertIn(json.dumps('Use tabs.\nNot "spaces".'), text)
        self.assertIn("And one more thing", text)

    def test_a_failed_summary_still_keeps_the_requests(self):
        agent = self.long_agent(Result(text="", finish_reason="length"), say("Done."))
        self.assertEqual(agent.run("Now finish").text, "Done.")
        self.assertIn("Request 29", json.dumps(agent.runtime.seen[-1]))

    def test_a_prompt_the_server_finds_too_long_is_shortened_once(self):
        agent = self.long_agent(say("Summary."), say("Done."))
        agent.config = replace(agent.config, context=200000)
        generate, failed = agent.runtime.generate, []

        def overflow_once(messages, *args, **kwargs):
            if not failed:
                failed.append(True)
                raise make_runtime_failure_error("context_overflow", detail="too long")
            return generate(messages, *args, **kwargs)

        agent.runtime.generate = overflow_once
        self.assertEqual(agent.run("Now finish").text, "Done.")

    def test_a_shortened_saved_session_has_no_results_without_their_call(self):
        agent = self.long_agent()
        path = save_agent_session(self.config.state_dir, session_id="abcd1234", workspace_root=self.repo,
                                  permission_mode="ask", messages=agent.messages, modified_files=[], always_allow=[])
        saved = json.loads(path.read_text(encoding="utf-8"))["messages"]
        self.assertLess(len(saved), len(agent.messages))
        self.assertTrue(paired(saved))

    def test_a_failed_turn_is_saved_too(self):
        agent = self.agent(auto_save_session=True)
        agent.runtime.generate = lambda *_, **__: (_ for _ in ()).throw(ToolError("broken", "No model."))
        with self.assertRaises(ToolError):
            agent.run("Remember this request")
        self.assertIn("Remember this request", next((self.config.state_dir / "agent-sessions").glob("*.json"))
                      .read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
