"""Exercise workspace review with real Windows files, Git and check processes."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from jarvis.config import Config
from jarvis.context_budget import estimate_tokens
from jarvis.runtime import Result, make_runtime
from jarvis.state import State
from jarvis import workspace_files
from jarvis.tool_schema import PLAN_TIERS, ToolError, plan_limits, validate_arguments
from jarvis.workspace import INSPECT_REPLY_TOKENS, Workspace, _resolve_run_check
from jarvis.workspace_files import Folder, glob_matcher
from jarvis.workspace_git import GitView
from jarvis.workspace_process import capture_process, readable_output
from tests.baseline import ROOT, fixture_config
from tests.fixture_server import fixture_server


GOAL = ("Rename the default label constant to DISPLAY_LABEL, set its value to 'Maple', and update "
        "the UI module's import and reference. Preserve other changes and run the Python source check.")
BASE = {"settings.py": 'DEFAULT_LABEL = "Old"\n',
        "panel.py": "from settings import DEFAULT_LABEL\n\ndef label():\n    return DEFAULT_LABEL\n"}
EXPECTED = {name: content.replace("DEFAULT_LABEL", "DISPLAY_LABEL").replace('"Old"', '"Maple"')
            for name, content in BASE.items()}
ACTIONS = [{"action": "workspace_list", "arguments": {}},
           {"action": "workspace_search", "arguments": {"query": "DEFAULT_LABEL"}},
           {"action": "workspace_read", "arguments": {"path": "settings.py"}},
           {"action": "workspace_read", "arguments": {"path": "panel.py"}}]


def plan(*, matches=True, both=True, manual=()):
    hunks = [{"path": name, "before": BASE[name], "after": EXPECTED[name]}
             for name in list(BASE)[:2 if both else 1]]
    if not matches:
        hunks[0] = hunks[0] | {"before": "THIS LINE IS ABSENT"}
    return {"action": "workspace_plan", "arguments": {
        "summary": "Rename the setting and update its importer.", "edits": hunks,
        "python_source_check": True, "manual_checks": list(manual),
    }}


def make_project(folder):
    folder.mkdir()
    for name, content in BASE.items():
        (folder / name).write_bytes(content.encode())


def model(actions):
    queue = iter(actions)
    return lambda _messages: json.dumps(next(queue))


def source_text():
    """Pieces of this project's own source, for plans of realistic text at a given size."""
    text = "".join(path.read_text(encoding="utf-8") for path in sorted((ROOT / "jarvis").glob("workspace*.py")))
    offset = 0

    def take(size):
        nonlocal offset
        if offset + size > len(text):
            offset = 0
        offset += size
        return text[offset - size:offset]
    return take


class CutOffRuntime:
    """Returns the start of a plan, stopped at the reply limit, and records each limit it was given."""
    def __init__(self, context, text='{"action":"workspace_plan","arguments":{"summary":"Add a module","creates":[{'):
        self.context, self.text, self.limits = context, text, []

    def generate(self, messages, mode_name, mode, *, envelope=None, cancel=None):
        self.limits.append(mode.max_tokens)
        return Result(text=self.text, finish_reason="length")


@unittest.skipUnless(sys.platform == "win32", "Windows workspace file scope")
class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.project = self.folder / "project"
        make_project(self.project)
        self.config = replace(Config.load(ROOT / "jarvis.toml"), state_dir=self.folder / "state")
        self.state = State(self.config.state_dir / "jarvis.sqlite3", self.config.project)

    def agent(self, actions=None):
        server = self.enterContext(fixture_server(model(actions or [*ACTIONS, plan()])))
        endpoint = replace(self.config.endpoints["llama"], url=f"http://127.0.0.1:{server.server_port}")
        config = replace(self.config, endpoints=self.config.endpoints | {"llama": endpoint})
        return Workspace(config, self.state, make_runtime(config, "llama"), self.project, GOAL)

    def test_cli_previews_and_verifies_two_file_git_project(self):
        git = shutil.which("git")
        self.assertIsNotNone(git)
        for arguments in (["init", "-q"], ["-c", "core.autocrlf=false", "add", "--", *BASE],
                          ["-c", "user.name=Jarvis Fixture", "-c", "user.email=fixture@example.invalid",
                           "commit", "-qm", "Synthetic base"]):
            subprocess.run([git, *arguments], cwd=self.project, check=True)
        user_line = "# existing user note\n"
        (self.project / "panel.py").write_bytes((BASE["panel.py"] + user_line).encode())
        (self.project / "untracked.txt").write_text("existing untracked", encoding="utf-8")
        actions = [{"action": "workspace_status", "arguments": {}},
                   {"action": "workspace_diff", "arguments": {"path": "panel.py"}}, *ACTIONS, plan()]
        responder = model(actions)
        contexts = []

        def respond(messages):
            contexts.append(json.loads(messages[-1]["content"]))
            return responder(messages)

        server = self.enterContext(fixture_server(respond))
        config_file = fixture_config(self.folder, f"http://127.0.0.1:{server.server_port}")
        with subprocess.Popen([sys.executable, "-X", "utf8", "-m", "jarvis", "--config", str(config_file),
                               "workspace", str(self.project), GOAL], cwd=ROOT, stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                              bufsize=1) as child:
            output = []
            while True:
                char = child.stdout.read(1)
                if not char:
                    self.fail("CLI exited before approval.\n" + "".join(output))
                output.append(char)
                if "".join(output[-42:]).endswith("Type apply to approve this preview: "):
                    break
            preview = "".join(output)
            self.assertIn("+++ b/panel.py", preview)
            self.assertIn("Jarvis Python source check", preview)
            self.assertEqual((self.project / "panel.py").read_bytes(), (BASE["panel.py"] + user_line).encode())
            final, _ = child.communicate("apply\n", timeout=12)
        self.assertEqual(child.returncode, 0, preview + final)
        self.assertIn("passed (exit 0)", final)
        self.assertIn("Applied diff", final)
        self.assertEqual((self.project / "panel.py").read_bytes(), (EXPECTED["panel.py"] + user_line).encode())
        self.assertEqual((self.project / "settings.py").read_bytes(), EXPECTED["settings.py"].encode())
        git_results = contexts[2]["recent_tool_results"]
        self.assertEqual(git_results[0]["result"]["untracked"], ["untracked.txt"])
        self.assertIn(user_line, git_results[1]["result"]["working"])

    def test_decline_and_reject_unmatched_patch(self):
        agent = self.agent([*ACTIONS, plan(matches=False), plan()])
        preview = agent.propose()
        self.assertEqual(len(preview.edits), 2)
        self.assertIn("patch_rejected", [item["code"] for item in self.state.tool_events(agent.task)])
        self.assertEqual(agent.reject().status, "rejected")
        self.assertEqual(self.state.status(agent.task)["status"], "canceled")
        self.assertEqual((self.project / "settings.py").read_bytes(), BASE["settings.py"].encode())
        with self.assertRaises(ToolError):
            agent.apply()

    def test_stale_file_blocks_entire_batch(self):
        agent = self.agent()
        agent.propose()
        (self.project / "settings.py").write_bytes(b"# user edit after preview\n")
        outcome = agent.apply()
        self.assertEqual(outcome.status, "stale_file")
        self.assertEqual(outcome.landed, [])
        self.assertIn("not run", outcome.display())
        self.assertEqual((self.project / "panel.py").read_bytes(), BASE["panel.py"].encode())

    def test_failed_check_records_exit_and_landed_files(self):
        agent = self.agent([*ACTIONS, plan(both=False, manual=[["pytest", "-q"]])])
        self.assertIn("pytest -q  [manual]", agent.propose().display())
        outcome = agent.apply()
        self.assertEqual(outcome.status, "check_failed", outcome.display())
        self.assertEqual([row["status"] for row in outcome.checks], ["manual", "failed"])
        self.assertEqual(outcome.checks[-1]["exit_code"], 1)
        self.assertIn("no static binding for DEFAULT_LABEL", outcome.checks[-1]["output"])
        self.assertEqual(self.state.status(agent.task)["state"]["artifacts"], ["settings.py"])
        self.assertIn("+++ b/settings.py", outcome.diff)

    def test_stop_reports_first_edit_and_skips_check(self):
        agent = self.agent()
        agent.propose()
        write = agent._write

        def stop_after_first(handle, data):
            write(handle, data)
            agent.cancel.set()

        with patch.object(agent, "_write", side_effect=stop_after_first):
            outcome = agent.apply()
        self.assertEqual(outcome.status, "canceled")
        self.assertEqual(outcome.landed, ["panel.py"])
        self.assertEqual(outcome.checks[0]["status"], "not run")
        self.assertEqual(self.state.status(agent.task)["state"]["artifacts"], ["panel.py"])
        self.assertEqual((self.project / "settings.py").read_bytes(), BASE["settings.py"].encode())

    def test_subprocess_stop_reaps_child(self):
        cancel, spawned = threading.Event(), []
        real = subprocess.Popen

        def spawn(*args, **kwargs):
            child = real(*args, **kwargs)
            spawned.append(child)
            threading.Timer(0.15, cancel.set).start()
            return child

        with patch("jarvis.workspace_process.subprocess.Popen", side_effect=spawn):
            with self.assertRaisesRegex(ToolError, "canceled") as stopped:
                capture_process([sys.executable, "-I", "-S", "-c", "import time; time.sleep(30)"], cancel)
        self.assertIsNotNone(spawned[0].poll())
        self.assertEqual(stopped.exception.process_result.exit_code, spawned[0].poll())

    @unittest.skipUnless(sys.platform == "win32", "Job Objects are Windows-only")
    def test_subprocess_stop_ends_processes_the_child_started(self):
        # The grandchild inherits the output pipe, as a test runner behind npm.cmd or pytest.exe does.
        script = ("import subprocess, sys; print('started', flush=True); "
                  "subprocess.run([sys.executable, '-I', '-S', '-c', 'import time; time.sleep(20)'])")
        argv = [sys.executable, "-I", "-S", "-c", script]
        for escaped in (False, True):
            for code in ("timeout", "canceled"):
                with self.subTest(code=code, escaped=escaped):
                    cancel = threading.Event()
                    options = {"timeout": 2} if code == "timeout" else {"cancel": cancel}
                    timer = threading.Timer(2, cancel.set)
                    timer.start()
                    self.addCleanup(timer.cancel)
                    started = time.monotonic()
                    job = (patch("jarvis.workspace_process.KillOnCloseJob.assign", return_value=False) if escaped
                           else nullcontext())
                    with job, self.assertRaises(ToolError) as stopped:
                        capture_process(argv, **options)
                    self.assertLess(time.monotonic() - started, 8)
                    self.assertEqual(stopped.exception.code, code)
                    self.assertEqual(stopped.exception.process_result.output.split(), [b"started"])
                    self.assertNotEqual(stopped.exception.process_result.exit_code, 0)
                    readers = [row for row in threading.enumerate() if "(collect)" in row.name]
                    self.assertEqual(bool(readers), escaped)

    def test_scope_link_escape_and_uninspected_replacement(self):
        agent = self.agent()
        with self.assertRaises(ToolError):
            agent.folder.excerpt(r"..\outside.txt", 1, 5)
        outside = self.folder / "outside.py"
        outside.write_text("private", encoding="utf-8")
        (self.project / "linked.py").hardlink_to(outside)
        with self.assertRaises(ToolError):
            agent.folder.excerpt("linked.py", 1, 5)
        self.assertNotIn("linked.py", agent.folder.children(".", agent.cancel)[0])
        with self.assertRaisesRegex(ToolError, "Git"):
            GitView(agent.folder, agent.cancel).status()


    def test_create_and_delete_files_with_preview_and_guards(self):
        actions = [
            {"action": "workspace_read", "arguments": {"path": "settings.py"}},
            {"action": "workspace_plan", "arguments": {
                "summary": "Create nested helper module and remove old settings file.",
                "edits": [],
                "creates": [{"path": "utils/helper.py", "content": "def greet():\n    return 'hi'\n"}],
                "deletes": ["settings.py"],
                "python_source_check": False,
                "run_checks": [],
                "manual_checks": [],
            }},
        ]
        agent = self.agent(actions)
        preview = agent.propose()
        self.assertIn("+++ b/utils/helper.py", preview.diff)
        self.assertIn("--- a/settings.py", preview.diff)
        self.assertFalse((self.project / "utils" / "helper.py").exists())
        self.assertTrue((self.project / "settings.py").exists())
        outcome = agent.apply()
        self.assertEqual(outcome.status, "applied", outcome.display())
        self.assertEqual((self.project / "utils" / "helper.py").read_text(encoding="utf-8"),
                         "def greet():\n    return 'hi'\n")
        self.assertFalse((self.project / "settings.py").exists())
        self.assertIn("utils/helper.py", outcome.landed)
        self.assertIn("settings.py", outcome.landed)

    def test_create_rejects_existing_and_delete_requires_read(self):
        actions = [
            {"action": "workspace_plan", "arguments": {
                "summary": "Try overwriting existing file via creates.",
                "creates": [{"path": "settings.py", "content": "X = 1\n"}],
            }},
            {"action": "workspace_plan", "arguments": {
                "summary": "Try deleting uninspected file.",
                "deletes": ["panel.py"],
            }},
            {"action": "workspace_read", "arguments": {"path": "panel.py"}},
            {"action": "workspace_plan", "arguments": {
                "summary": "Delete inspected file.",
                "deletes": ["panel.py"],
            }},
        ]
        agent = self.agent(actions)
        preview = agent.propose()
        events = [item["code"] for item in self.state.tool_events(agent.task)]
        self.assertIn("file_exists", events)
        self.assertIn("uninspected", events)
        self.assertEqual(len(preview.deletes), 1)
        (self.project / "panel.py").write_text("# modified\n", encoding="utf-8")
        outcome = agent.apply()
        self.assertEqual(outcome.status, "stale_file")
        self.assertTrue((self.project / "panel.py").exists())

    def test_approved_run_checks_and_unsafe_command_demotion(self):
        (self.project / "test_panel.py").write_text(
            "import unittest\nfrom panel import label\n\n"
            "class T(unittest.TestCase):\n"
            "    def test_label(self):\n"
            "        self.assertEqual(label(), 'Maple')\n",
            encoding="utf-8",
        )
        actions = [
            *ACTIONS,
            {"action": "workspace_plan", "arguments": {
                "summary": "Update constant and run unittest.",
                "edits": [{"path": name, "before": BASE[name], "after": EXPECTED[name]} for name in BASE],
                "python_source_check": True,
                "run_checks": [
                    ["python", "-m", "unittest", "test_panel", "-v"],
                    ["powershell", "-Command", "echo nope"],
                    ["python", "-c", "print('blocked')"],
                ],
                "manual_checks": [],
            }},
        ]
        agent = self.agent(actions)
        preview = agent.propose()
        self.assertEqual(len(preview.run_checks), 1)
        self.assertEqual(len(preview.manual), 2)
        self.assertIn("[runs on approval]", preview.display())
        self.assertIn('powershell -Command "echo nope"  [manual]', preview.display())
        outcome = agent.apply()
        self.assertEqual(outcome.status, "applied", outcome.display())
        statuses = {row["name"]: row["status"] for row in outcome.checks}
        self.assertEqual(statuses["python -m unittest test_panel -v"], "passed")

    def test_run_checks_reject_renamed_programs_inline_code_and_downloads(self):
        tools = Path(tempfile.mkdtemp())
        planted = Path(tempfile.mkdtemp())
        for folder in (tools, planted):
            self.addCleanup(shutil.rmtree, folder)
        for name in ("pytest.exe", "ruff.exe", "npm.cmd", "npx.cmd", "node.exe", "go.exe"):
            (tools / name).touch()
        (planted / "mypy.exe").touch()
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(planted)
        with patch.dict(os.environ, {"PATH": str(tools)}):
            for command in (
                ["tools/pytest.exe"], [str(tools / "pytest.exe")], [r"\\server\share\pytest.exe"], ["mypy"],
                ["python", "-cprint(1)"], ["python", "-Bc", "print(1)"], ["python", "-W", "ignore", "-c", "print(1)"],
                ["python", "-"], ["python"], ["python", "-m", "pip", "install", "x"], ["python", r"\\server\x.py"],
                ["python", "../outside.py"], ["node", "--eval=1"], ["node", "-pe", "1"], ["npx", "-y", "x"],
                ["npm", "exec", "x"], ["npm", "run", "lint&calc"], ["go", "run", "example.org/x@latest"],
            ):
                with self.subTest(command=command):
                    self.assertIsNone(_resolve_run_check(tuple(command)))
            for command, program in (
                (["pytest", "-q"], str(tools / "pytest.exe")), (["ruff", "check", "."], str(tools / "ruff.exe")),
                (["npm", "run", "lint"], str(tools / "npm.cmd")), (["node", "--test"], str(tools / "node.exe")),
                (["python", "-m", "pytest", "-p", "no:cacheprovider"], sys.executable),
                (["python", "-B", "run_tests.py"], sys.executable),
            ):
                with self.subTest(command=command):
                    self.assertEqual(_resolve_run_check(tuple(command)), [program, *command[1:]])
        with patch.dict(os.environ, {"PATH": ""}):
            self.assertEqual(_resolve_run_check(("pytest", "-q")), [sys.executable, "-m", "pytest", "-q"])

    def test_multi_turn_fix_loop_repairs_failed_check(self):
        contexts = []
        queue = iter([
            *ACTIONS,
            plan(both=False),
            {"action": "workspace_read", "arguments": {"path": "panel.py"}},
            {"action": "workspace_plan", "arguments": {
                "summary": "Fix panel.py import after source check failure.",
                "edits": [{"path": "panel.py", "before": BASE["panel.py"], "after": EXPECTED["panel.py"]}],
                "python_source_check": True,
                "manual_checks": [],
            }},
        ])

        def respond(messages):
            contexts.append(json.loads(messages[-1]["content"]))
            return json.dumps(next(queue))

        server = self.enterContext(fixture_server(respond))
        endpoint = replace(self.config.endpoints["llama"], url=f"http://127.0.0.1:{server.server_port}")
        config = replace(self.config, endpoints=self.config.endpoints | {"llama": endpoint})
        agent = Workspace(config, self.state, make_runtime(config, "llama"), self.project, GOAL)

        agent.propose()
        first = agent.apply()
        self.assertEqual(first.status, "check_failed")

        fix_preview = agent.propose_fix()
        self.assertEqual(agent.fix_round, 1)
        self.assertIn("+++ b/panel.py", fix_preview.diff)
        self.assertIn("previous_check_failure", contexts[-1])
        self.assertIn("DEFAULT_LABEL", contexts[-1]["previous_check_failure"]["failed_checks"][0]["output"])

        second = agent.apply()
        self.assertEqual(second.status, "applied", second.display())
        self.assertEqual((self.project / "panel.py").read_bytes(), EXPECTED["panel.py"].encode())

    def test_syntax_slips_in_a_proposal_are_repaired_without_another_request(self):
        replies = iter([json.dumps(action) for action in ACTIONS[:3]]
                       + ["```json\n" + json.dumps(ACTIONS[3])[:-1] + ",}\n```", json.dumps(plan()) + "}"])
        server = self.enterContext(fixture_server(lambda _messages: next(replies)))
        endpoint = replace(self.config.endpoints["llama"], url=f"http://127.0.0.1:{server.server_port}")
        config = replace(self.config, endpoints=self.config.endpoints | {"llama": endpoint})
        agent = Workspace(config, self.state, make_runtime(config, "llama"), self.project, GOAL)
        self.assertIn("+++ b/panel.py", agent.propose().diff)
        self.assertEqual(len(agent.inference), 5)
        self.assertEqual((self.project / "panel.py").read_bytes(), BASE["panel.py"].encode())

    def test_a_plan_with_unclosed_brackets_is_requested_again(self):
        cut = '{"action":"workspace_plan","arguments":{"summary":"Replace the panel.","deletes":["panel.py"'
        contexts, replies = [], iter([*map(json.dumps, ACTIONS), cut, json.dumps(plan())])

        def respond(messages):
            contexts.append(messages[-1]["content"])
            return next(replies)

        server = self.enterContext(fixture_server(respond))
        endpoint = replace(self.config.endpoints["llama"], url=f"http://127.0.0.1:{server.server_port}")
        config = replace(self.config, endpoints=self.config.endpoints | {"llama": endpoint})
        agent = Workspace(config, self.state, make_runtime(config, "llama"), self.project, GOAL)
        diff = agent.propose().diff
        self.assertIn("+++ b/panel.py", diff)
        self.assertNotIn("+++ /dev/null", diff)
        self.assertEqual(len(agent.inference), len(ACTIONS) + 2)
        self.assertIn("Provide one complete JSON value", contexts[-1])

    def test_noisy_check_output_is_clipped_while_it_is_captured(self):
        script = ("import sys; print('FIRST LINE'); print('noise ' * 20000); "
                  "sys.stdout.write('\\x1b[31mred\\x1b[0m\\n10%\\r100%\\n' + 'same\\n' * 50 + 'LAST LINE\\n'); sys.exit(1)")
        argv = [sys.executable, "-I", "-S", "-c", script]
        with self.assertRaises(ToolError) as caught:
            capture_process(argv, limit=4096, allowed_exit=None)
        self.assertEqual(caught.exception.code, "output_limit")
        result = capture_process(argv, limit=4096, allowed_exit=None, clip=True)
        self.assertEqual(result.exit_code, 1)
        self.assertLess(len(result.output), 4096 + 80)
        text = readable_output(result.output)
        self.assertTrue(text.startswith("FIRST LINE"))
        self.assertIn("bytes of output dropped]", text)
        self.assertTrue(text.endswith("red\n100%\nsame\n[previous line repeated 49 more times]\nLAST LINE\n"), text[-200:])

    def test_budget_scales_with_context_window(self):
        agents = {size: Workspace(replace(self.config, context=size), self.state, None, self.project, GOAL)
                  for size in (4096, 8192, 16384, 24576)}
        self.assertEqual(agents[4096]._budgets(), (10, 4400, INSPECT_REPLY_TOKENS, 150))
        self.assertEqual(agents[8192]._budgets(), (15, 7000, INSPECT_REPLY_TOKENS, 200))
        self.assertEqual(agents[16384]._budgets(), (18, 16000, INSPECT_REPLY_TOKENS, 240))
        self.assertEqual(agents[24576]._budgets(), (18, 22000, INSPECT_REPLY_TOKENS, 240))

    def test_maximum_plan_fits_the_reply_limit_after_the_largest_prompt(self):
        take = source_text()
        goal = ("Split the settings module and add tests. " * 40)[:1200]
        for size in (4096, 8192, 16384, 24576, 49152):
            with self.subTest(context=size):
                agent = Workspace(replace(self.config, context=size), self.state, None, self.project, goal)
                limits = plan_limits(size)
                history = [{"action": "workspace_read", "arguments": {"path": f"part{index}.py"},
                            "result": {"path": f"part{index}.py", "text": take(1500)}} for index in range(40)]
                _, history_bytes, inspect_tokens, _ = agent._budgets()
                failure = {"round": 1, "landed_files": ["settings.py"],
                           "failed_checks": [{"name": "pytest", "output": take(1200)}]}
                _, room = agent._prompt(history, failure, history_bytes, limits)
                plan = limits.maximum(take)
                limits.schema.model_validate(plan)
                reply = json.dumps({"action": "workspace_plan", "arguments": plan}, ensure_ascii=False,
                                   separators=(",", ":"))
                self.assertLessEqual(estimate_tokens(reply), limits.reply_tokens)
                self.assertGreaterEqual(room, limits.reply_tokens)
                self.assertLess(inspect_tokens, room)
                # One character more than a limit is refused.
                plan["creates"][0]["content"] += "x"
                with self.assertRaises(ValueError):
                    limits.schema.model_validate(plan)
        self.assertIs(plan_limits(24576), PLAN_TIERS[3][1])
        self.assertIs(plan_limits(32768), PLAN_TIERS[3][1])

    def test_cut_off_plan_is_written_again_with_the_room_left_then_reports_the_limit(self):
        runtime = CutOffRuntime(24576)
        agent = Workspace(replace(self.config, context=24576), self.state, runtime, self.project, GOAL)
        with self.assertRaises(ToolError) as caught:
            agent.propose()
        self.assertEqual(caught.exception.code, "no_plan")
        detail = str(caught.exception)
        self.assertIn("Split the change", detail)
        self.assertIn("create smaller files", detail)
        self.assertIn("2 new files of up to 3,000 characters", detail)
        self.assertEqual(agent.history[-1]["result"]["error"], "unfinished_proposal")
        self.assertEqual(agent.history[-1]["result"]["detail"], detail)
        # Each step asks for an inspection-sized reply, then for the room its prompt leaves.
        self.assertEqual(len(runtime.limits), 2 * 18)
        self.assertEqual(runtime.limits[::2], [INSPECT_REPLY_TOKENS] * 18)
        self.assertGreaterEqual(min(runtime.limits[1::2]), plan_limits(24576).reply_tokens)
        self.assertIn(f"{runtime.limits[-1]:,}-token reply limit", detail)

    def test_cut_off_inspection_reply_is_not_written_again(self):
        runtime = CutOffRuntime(24576, '{"action":"workspace_search","arguments":{"query":"')
        agent = Workspace(replace(self.config, context=24576), self.state, runtime, self.project, GOAL)
        with self.assertRaises(ToolError) as caught:
            agent.propose()
        self.assertEqual(str(caught.exception), "Return a complete, smaller JSON action.")
        self.assertEqual(runtime.limits, [INSPECT_REPLY_TOKENS] * 18)

    def test_plan_over_the_context_limits_names_them(self):
        hunk = {"path": "settings.py", "before": "x" * 400, "after": "y"}
        reply = {"action": "workspace_plan", "arguments": {"summary": "Change", "edits": [hunk]}}
        server = self.enterContext(fixture_server(model([reply] * 10)))
        endpoint = replace(self.config.endpoints["llama"], url=f"http://127.0.0.1:{server.server_port}")
        config = replace(self.config, context=4096, endpoints=self.config.endpoints | {"llama": endpoint})
        agent = Workspace(config, self.state, make_runtime(config, "llama"), self.project, GOAL)
        with self.assertRaises(ToolError) as caught:
            agent.propose()
        self.assertEqual(agent.history[0]["result"]["error"], "plan_too_large")
        self.assertIn("before and after of up to 250 characters", str(caught.exception))


@unittest.skipUnless(sys.platform == "win32", "Windows workspace file scope")
class WorkspaceSearchTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())) / "project"
        self.cancel = threading.Event()

    def write(self, name, text="x\n"):
        target = self.root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")

    def test_search_covers_more_than_the_old_total_and_walks_breadth_first(self):
        for index in range(400):
            self.write(f"a_src/pkg{index // 50}/module{index}.py", f"value = {index}\n")
        self.write("z_docs/guide.md", "Only the guide holds this sentence.\n")
        self.write("z_fixtures/deep/er/data.json", '{"marker": "fixture-only marker"}\n')
        folder = Folder(self.root)
        for needle, path in (("guide holds this", "z_docs/guide.md"), ("fixture-only", "z_fixtures/deep/er/data.json")):
            result = folder.search(needle, ".", self.cancel)
            self.assertEqual([hit[0] for hit in result["matches"]], [path])
            self.assertFalse(result["truncated"])
            self.assertEqual(result["files_searched"], 402)
        walk = folder.walk(".", self.cancel)
        names = list(walk)
        # Each level is finished before the next: the shallow guide comes before any file two folders down.
        self.assertLess(names.index("z_docs/guide.md"), names.index("a_src/pkg0/module0.py"))
        self.assertEqual(names[-1], "z_fixtures/deep/er/data.json")

    def test_a_stopped_search_names_the_folders_it_did_not_reach(self):
        for name in ("a/one.py", "b/two.py", "c/three.py", "d/inner/four.py", "top.py"):
            self.write(name, "needle\n")
        folder = Folder(self.root)
        with patch.object(workspace_files, "FILE_LIMIT", 2):
            result = folder.search("needle", ".", self.cancel, limit=30)
        self.assertEqual(result["stopped"], "file_limit")
        self.assertTrue(result["truncated"])
        self.assertEqual([hit[0] for hit in result["matches"]], ["top.py", "a/one.py"])
        self.assertEqual(result["folders_not_reached"], ["c", "d"])
        self.assertEqual(result["partly_searched"], "b")
        with patch.object(workspace_files, "BYTE_LIMIT", 1):
            result = folder.search("needle", ".", self.cancel)
        self.assertEqual((result["stopped"], result["files_searched"]), ("byte_limit", 1))
        self.assertEqual((result["partly_searched"], result["folders_not_reached"]), ("a", ["b", "c", "d"]))
        result = folder.search("needle", ".", self.cancel, limit=3)
        # The fourth match, in c, ends the search, so only d was not reached.
        self.assertEqual((len(result["matches"]), result["stopped"]), (3, "match_limit"))
        self.assertEqual(result["folders_not_reached"], ["d"])
        complete = folder.search("needle", ".", self.cancel, limit=5)
        self.assertEqual((len(complete["matches"]), complete["truncated"]), (5, False))
        self.assertNotIn("folders_not_reached", complete)

    def test_regex_glob_and_limit(self):
        self.write("src/app.py", "def load_config():\n    return LoadConfig()\n")
        self.write("src/app.ts", "function loadConfig() {}\n")
        self.write("src/deep/more.ts", "const loadConfig = 1\n")
        self.write("slow.txt", "a" * 40 + "b\n")
        folder = Folder(self.root)
        result = folder.search(r"load_?config\(", ".", self.cancel, regex=True)
        self.assertEqual([hit[:2] for hit in result["matches"]], [["src/app.py", 1], ["src/app.py", 2],
                                                                   ["src/app.ts", 1]])
        result = folder.search("loadconfig", ".", self.cancel, glob="*.ts")
        self.assertEqual([hit[0] for hit in result["matches"]], ["src/app.ts", "src/deep/more.ts"])
        result = folder.search("loadconfig", "src", self.cancel, glob="deep/**/*.ts")
        self.assertEqual([hit[0] for hit in result["matches"]], ["src/deep/more.ts"])
        with self.assertRaisesRegex(ToolError, "compile"):
            folder.search("(", ".", self.cancel, regex=True)
        # A pattern that backtracks for minutes is stopped for that file and the search goes on.
        with patch.object(workspace_files, "REGEX_SECONDS", 0.5):
            result = folder.search(r"(a+)+$|const", ".", self.cancel, regex=True)
        self.assertEqual(result["regex_timed_out"], ["slow.txt"])
        self.assertEqual([hit[0] for hit in result["matches"]], ["src/deep/more.ts"])
        self.assertEqual(validate_arguments("workspace_search", '{"query":"x"}').limit, 9)
        self.assertEqual(validate_arguments("workspace_search", '{"query":"x","limit":30}').limit, 30)
        for raw in ('{"query":"x","limit":31}', json.dumps({"query": "x" * 201, "regex": True})):
            with self.assertRaises(ToolError):
                validate_arguments("workspace_search", raw)

    def test_globs(self):
        self.assertTrue(glob_matcher("*.PY")("tests/deep/test_a.py"))
        self.assertTrue(glob_matcher("**/test_*.py")("test_a.py"))
        self.assertTrue(glob_matcher("**/test_*.py")("tests/deep/test_a.py"))
        self.assertFalse(glob_matcher("src/*.ts")("src/deep/a.ts"))
        self.assertTrue(glob_matcher("src/**/*.ts")("src/a.ts"))
        self.assertTrue(glob_matcher("file[0-9].md")("docs/file3.md"))
        self.assertFalse(glob_matcher("file[!0-9].md")("file3.md"))
        self.assertTrue(glob_matcher(None)("anything"))

    def test_find_list_and_refused_paths(self):
        for name in ("tests/test_workspace.py", "tests/unit/test_workspace_more.py", "tests/test_other.py",
                     ".venv/Lib/test_workspace_venv.py", "node_modules/pkg/test_workspace_dep.py",
                     "app/.env", "app/secret.key", "outside/test_workspace_out.py"):
            self.write(name, "hidden needle\n")
        outside = self.root / "outside"
        shutil.move(outside, self.root.parent / "outside")
        subprocess.run(["cmd", "/c", "mklink", "/J", str(outside), str(self.root.parent / "outside")],
                       check=True, capture_output=True)
        try:
            os.symlink(self.root / "tests" / "test_other.py", self.root / "tests" / "test_workspace_link.py")
        except OSError:
            pass  # Creating a file symlink needs Developer Mode; the junction covers links here.
        folder = Folder(self.root)
        found = folder.find("**/test_workspace*.py", ".", self.cancel)
        self.assertEqual(found, {"files": ["tests/test_workspace.py", "tests/unit/test_workspace_more.py"],
                                 "truncated": False})
        self.assertEqual(folder.find("*.py", ".", self.cancel, limit=1)["stopped"], "match_limit")
        hits = folder.search("hidden needle", ".", self.cancel)["matches"]
        self.assertEqual(sorted(hit[0] for hit in hits),
                         ["tests/test_other.py", "tests/test_workspace.py", "tests/unit/test_workspace_more.py"])
        for path in (".venv/Lib/test_workspace_venv.py", "node_modules/pkg/test_workspace_dep.py", "app/.env",
                     "app/secret.key"):
            with self.assertRaises(ToolError):
                folder.excerpt(path, 1, 5)
            with self.assertRaises(ToolError):
                folder.search("needle", path, self.cancel)
        for path in ("outside/test_workspace_out.py", "tests/test_workspace_link.py"):
            with self.assertRaises((ToolError, OSError)):
                folder.excerpt(path, 1, 5)

    def test_workspace_list_reports_entries_left_out(self):
        for index in range(160):
            self.write(f"many/file{index:03}.py")
        config = replace(Config.load(ROOT / "jarvis.toml"), state_dir=self.root.parent / "state")
        state = State(config.state_dir / "jarvis.sqlite3", config.project)
        agent = Workspace(config, state, None, self.root, GOAL)
        result = agent.dispatch("workspace_list", validate_arguments("workspace_list", '{"path":"many"}'))
        self.assertEqual((len(result["entries"]), result["entries_left_out"], result["truncated"]), (150, 10, True))
        found = agent.dispatch("workspace_find", validate_arguments("workspace_find", '{"pattern":"file15*"}'))
        self.assertEqual(len(found["files"]), 10)


@unittest.skipUnless(sys.platform == "win32", "Windows workspace file scope")
class RepositorySearchTests(unittest.TestCase):
    def test_search_from_the_root_reaches_docs_and_fixtures(self):
        folder, cancel = Folder(ROOT), threading.Event()
        # Joined here so that this file does not hold the sentence too.
        for needle, path in ((" ".join(["disposable", "two-file", "fixture"]), "docs/Reference.md"),
                             (" ".join(["coordinator", "will", "confirm", "the", "room"]),
                              "fixtures/tool-inputs/pilot-notes.md")):
            result = folder.search(needle, ".", cancel)
            self.assertEqual([hit[0] for hit in result["matches"]], [path])
            self.assertFalse(result["truncated"])
        found = folder.find("**/test_workspace*.py", ".", cancel)["files"]
        self.assertIn("tests/test_workspace.py", found)
