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
from jarvis.runtime import make_runtime
from jarvis.state import State
from jarvis.tool_schema import ToolError
from jarvis.workspace import Workspace, _resolve_run_check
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
        agent_4k = Workspace(replace(self.config, context=4096), self.state, None, self.project, GOAL)
        agent_8k = Workspace(replace(self.config, context=8192), self.state, None, self.project, GOAL)
        agent_16k = Workspace(replace(self.config, context=16384), self.state, None, self.project, GOAL)
        self.assertEqual(agent_4k._budgets(), (10, 4400, 850, 150))
        self.assertEqual(agent_8k._budgets(), (15, 9000, 1400, 200))
        self.assertEqual(agent_16k._budgets(), (18, 16000, 2048, 240))
