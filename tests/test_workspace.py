"""Exercise workspace review with real Windows files, Git and check processes."""

import json
import math
import os
import re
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

from jarvis.config import Config, JarvisError
from jarvis.context_budget import estimate_tokens
from jarvis.errors import RuntimeFailureError
from jarvis.runtime import Result, make_runtime, merge_consecutive_user
from jarvis.state import State
from jarvis import workspace_files
from jarvis.tool_schema import PLAN_TIERS, ToolError, plan_limits, validate_arguments
from jarvis.workspace import (CHECK_SUMMARY, CHECK_TAIL, FAILURE_BUDGET, INSPECT_REPLY_TOKENS, NOTES_TOKENS, Preview,
                              Workspace, _observed_ranges, _resolve_run_check, _trim_diff, check_tail, failure_output)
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


class CountingRuntime:
    """Counts prompt tokens as the local models' tokenizers did, and refuses a request over its context.

    llama-tokenize gave about 3.6 bytes per token for workspace_read results of this project's source and 4.0 for the
    planner's instructions, on both local models. This counts 3.5 and 3.9, and 10 more per message for the template.
    """
    def __init__(self, context, replies, *, shrink_at=None, shrink_to=None):
        self.context, self.replies, self.requests, self.calls = context, iter(replies), [], 0
        self.shrink_at, self.shrink_to = shrink_at, shrink_to

    @staticmethod
    def count(messages):
        return sum(10 + math.ceil(len(item["content"].encode()) / (3.9 if item["role"] == "system" else 3.5))
                   for item in merge_consecutive_user(messages))

    def generate(self, messages, mode_name, mode, *, envelope=None, cancel=None):
        self.calls += 1
        if self.calls == self.shrink_at:
            self.context = self.shrink_to
            raise RuntimeFailureError("vram_oom", "The model came back with a smaller context.", recovered=True)
        tokens = self.count(messages)
        self.requests.append({"tokens": tokens, "max_tokens": mode.max_tokens, "context": self.context,
                              "payload": json.loads(messages[-1]["content"])})
        if tokens + mode.max_tokens > self.context:
            raise RuntimeFailureError("context_overflow", "The request is over the context.", recoverable=False)
        return Result(text=json.dumps(next(self.replies)), finish_reason="stop", usage={"prompt_tokens": tokens})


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

    def checking_agent(self, actions, root=None, config=None):
        """An agent whose requests are kept, so a test can see what the model was sent."""
        contexts, queue = [], iter(actions)

        def respond(messages):
            contexts.append(json.loads(messages[-1]["content"]))
            return json.dumps(next(queue))

        server = self.enterContext(fixture_server(respond))
        config = config or self.config
        endpoint = replace(config.endpoints["llama"], url=f"http://127.0.0.1:{server.server_port}")
        config = replace(config, endpoints=config.endpoints | {"llama": endpoint})
        return Workspace(config, self.state, make_runtime(config, "llama"), root or self.project, GOAL), contexts

    def test_check_shows_a_failing_test_before_the_fix_that_makes_it_pass(self):
        project = self.folder / "calc"
        project.mkdir()
        (project / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
        (project / "test_calc.py").write_text(
            "from calc import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n", encoding="utf-8")
        command = ["pytest", "-q", "-p", "no:cacheprovider"]
        agent, contexts = self.checking_agent([
            {"action": "workspace_check", "arguments": {"command": command}},
            {"action": "workspace_read", "arguments": {"path": "calc.py"}},
            {"action": "workspace_plan", "arguments": {
                "summary": "add subtracted, so test_add failed.",
                "edits": [{"path": "calc.py", "before": "return a - b", "after": "return a + b"}]}},
        ], project)
        preview = agent.propose()
        seen = contexts[1]["recent_tool_results"][0]
        self.assertEqual(seen["action"], "workspace_check")
        self.assertEqual(seen["arguments"], {"command": command})
        self.assertEqual(seen["result"]["exit_code"], 1, seen)
        self.assertIn("short test summary info", seen["result"]["output"])
        self.assertIn("FAILED test_calc.py::test_add", seen["result"]["output"])
        self.assertIn("1 failed", seen["result"]["output"])
        self.assertEqual(agent.history[0]["action"], "workspace_check")
        self.assertIn({"tool": "workspace_check", "status": "ok", "target": subprocess.list2cmdline(command)},
                      [{key: row[key] for key in ("tool", "status", "target")}
                       for row in self.state.completed_tools(agent.task, {"ok"}, 10)])
        self.assertIn("pytest -q  [runs on approval, must pass]", preview.display())
        outcome = agent.apply()
        self.assertEqual(outcome.status, "applied", outcome.display())
        self.assertEqual([(row["name"], row["status"]) for row in outcome.checks], [("pytest -q", "passed")])

    def test_check_refuses_commands_outside_the_allowlist_before_they_start(self):
        agent = self.agent()
        with patch("jarvis.workspace.capture_process") as run:
            for command in (["python", "-c", "print(1)"], ["python", "-Bc", "print(1)"],
                            [sys.executable, "-m", "pytest"], [r"C:\Windows\System32\cmd.exe", "/c", "echo"],
                            [r".\tools\pytest.exe"], ["powershell", "-Command", "echo"],
                            ["python", "-m", "pip", "install", "x"], ["npx", "-y", "x"]):
                with self.subTest(command=command):
                    with self.assertRaises(ToolError) as refused:
                        agent.dispatch("workspace_check",
                                       validate_arguments("workspace_check", json.dumps({"command": command})))
                    self.assertEqual(refused.exception.code, "invalid_check")
            run.assert_not_called()

    def test_check_runs_a_configured_required_check_given_by_path(self):
        (self.project / "tools").mkdir()
        (self.project / "tools" / "check.bat").write_text("@echo configured check\r\n@exit /b 3\r\n",
                                                          encoding="utf-8")
        arguments = validate_arguments("workspace_check", '{"command":["tools\\\\check.bat"]}')
        with self.assertRaises(ToolError):
            self.agent().dispatch("workspace_check", arguments)
        config = replace(self.config, hooks=self.config.hooks | {"code": {str(self.project): [["tools\\check.bat"]]}})
        agent, _ = self.checking_agent([], config=config)
        result = agent.dispatch("workspace_check", arguments)
        self.assertEqual(result["exit_code"], 3)
        self.assertIn("configured check", result["output"])

    def test_check_is_refused_in_plan_mode(self):
        agent = self.agent()
        self.state.set_plan_mode(agent.task, True)
        with patch("jarvis.workspace.capture_process") as run, self.assertRaises(ToolError) as refused:
            agent.dispatch("workspace_check", validate_arguments("workspace_check", '{"command":["pytest","-q"]}'))
        self.assertEqual(refused.exception.code, "plan_mode")
        run.assert_not_called()

    def write_slow_script(self):
        (self.project / "slow.py").write_text(
            "import os, pathlib, time\npathlib.Path('started').write_text(str(os.getpid()))\ntime.sleep(60)\n",
            encoding="utf-8")
        return {"action": "workspace_check", "arguments": {"command": ["python", "slow.py"]}}

    def started_pid(self):
        started = self.project / "started"
        for _ in range(400):
            if started.is_file() and started.read_text():
                return int(started.read_text())
            time.sleep(0.025)
        self.fail("The check did not start.")

    @staticmethod
    def running(pid):
        """True when the process is still running 5 seconds on. Under a virtual environment the check's python is
        a launcher, and the interpreter that wrote the pid is its child, which the job ends just after."""
        import ctypes
        kernel = ctypes.windll.kernel32
        handle = kernel.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
        if not handle:
            return False
        try:
            return kernel.WaitForSingleObject(handle, 5000) != 0
        finally:
            kernel.CloseHandle(handle)

    def test_stopping_the_run_during_a_check_ends_its_process(self):
        agent, _ = self.checking_agent([self.write_slow_script()])
        pids = []

        def stop():
            pids.append(self.started_pid())
            agent.cancel.set()

        stopper = threading.Thread(target=stop)
        stopper.start()
        started = time.monotonic()
        with self.assertRaises(ToolError) as stopped:
            agent.propose()
        stopper.join()
        self.assertEqual(stopped.exception.code, "canceled")
        self.assertLess(time.monotonic() - started, 20)
        self.assertFalse(self.running(pids[0]))

    def test_check_counts_against_the_step_and_time_budget(self):
        (self.project / "ok.py").write_text("print('fine')\n", encoding="utf-8")
        agent, _ = self.checking_agent([{"action": "workspace_check", "arguments": {"command": ["python", "ok.py"]}}])
        with patch.object(agent, "_budgets", return_value=(1, INSPECT_REPLY_TOKENS, 60)):
            with self.assertRaisesRegex(ToolError, "within 1 inspection steps"):
                agent.propose()
        self.assertEqual(agent.history[0]["result"]["exit_code"], 0)
        self.assertIn("fine", agent.history[0]["result"]["output"])

        agent, _ = self.checking_agent([self.write_slow_script()])
        started = time.monotonic()
        with patch.object(agent, "_budgets", return_value=(18, INSPECT_REPLY_TOKENS, 3)):
            with self.assertRaises(ToolError) as late:
                agent.propose()
        self.assertEqual(late.exception.code, "timeout")
        self.assertLess(time.monotonic() - started, 20)
        self.assertFalse(self.running(self.started_pid()))

        (self.project / "started").unlink()
        agent = self.agent()
        with patch("jarvis.workspace.CHECK_SECONDS", 1):
            result = agent.dispatch("workspace_check", validate_arguments(
                "workspace_check", '{"command":["python","slow.py"]}'))
        self.assertTrue(result["timed_out"])
        self.assertIsNone(result["exit_code"])
        self.assertFalse(self.running(self.started_pid()))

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

    def test_fix_round_with_long_pytest_output_keeps_failure_diff_notes_and_reads(self):
        (self.project / "test_panel.py").write_text(
            "import panel\n\n"
            "def test_render_title_uses_configured_label():\n"
            "    for index in range(120):\n"
            "        print(f'diagnostic-line-{index:03d}: ' + 'noise ' * 8)\n"
            "    assert panel.label() == 'Maple', f'got {panel.label()!r}'\n\n"
            "def test_secondary_check():\n"
            "    assert panel.label() == 'Maple'\n",
            encoding="utf-8",
        )
        notes = "Plan: rename DEFAULT_LABEL to DISPLAY_LABEL in settings.py and panel.py."
        broken_settings = 'DEFAULT_LABEL = "Cedar"\n'
        first_plan = {
            "action": "workspace_plan",
            "arguments": {
                "summary": "Set the label to Cedar first.",
                "edits": [{"path": "settings.py", "before": BASE["settings.py"], "after": broken_settings}],
                "python_source_check": False,
                "run_checks": [["pytest"]],
                "manual_checks": [],
            },
        }
        fix_plan_without_read = {
            "action": "workspace_plan",
            "arguments": {
                "summary": "Fix settings.py without reading again.",
                "edits": [{"path": "settings.py", "before": broken_settings, "after": 'DEFAULT_LABEL = "Maple"\n'}],
                "python_source_check": False,
                "run_checks": [["pytest"]],
                "manual_checks": [],
            },
        }
        contexts = []
        queue = iter([
            {**ACTIONS[2], "notes": notes},
            ACTIONS[3],
            first_plan,
            # First step of the fix round tries to edit without reading again: must be refused because observed cleared.
            fix_plan_without_read,
            {"action": "workspace_read", "arguments": {"path": "settings.py"}},
            fix_plan_without_read,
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
        self.assertEqual(first.status, "check_failed", first.display())
        raw_output = first.checks[-1]["output"]
        self.assertGreater(len(raw_output), 4000)

        fix_preview = agent.propose_fix()
        self.assertEqual(agent.fix_round, 1)
        self.assertEqual(agent.history[0]["result"]["error"], "uninspected")
        self.assertIn("+++ b/settings.py", fix_preview.diff)

        fix_context = contexts[3]
        self.assertEqual(fix_context["working_notes"]["text"], notes)
        failure = fix_context["previous_check_failure"]
        self.assertEqual(failure["previously_read"], {"panel.py": "1-4", "settings.py": "1"})
        self.assertIn("+++ b/settings.py", failure["applied_diff"])
        self.assertIn('+DEFAULT_LABEL = "Cedar"', failure["applied_diff"])
        check_out = failure["failed_checks"][0]["output"]
        self.assertIn("test_render_title_uses_configured_label", check_out)
        self.assertIn("AssertionError", check_out)
        self.assertIn("got 'Cedar'", check_out)
        self.assertIn("short test summary info", check_out)
        total_bytes = (
            len(check_out.encode("utf-8"))
            + len(failure["applied_diff"].encode("utf-8"))
            + sum(len(k.encode("utf-8")) + len(v.encode("utf-8")) for k, v in failure["previously_read"].items())
        )
        self.assertLessEqual(total_bytes, FAILURE_BUDGET)

        second = agent.apply()
        self.assertEqual(second.status, "applied", second.display())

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
                  for size in (4096, 8192, 16384, 24576, 32768, 49152)}
        self.assertEqual(agents[4096]._budgets(), (10, INSPECT_REPLY_TOKENS, 150))
        self.assertEqual(agents[8192]._budgets(), (15, INSPECT_REPLY_TOKENS, 200))
        self.assertEqual(agents[16384]._budgets(), (18, INSPECT_REPLY_TOKENS, 240))
        self.assertEqual(agents[24576]._budgets(), (18, INSPECT_REPLY_TOKENS, 240))
        self.assertEqual(agents[32768]._budgets(), (24, INSPECT_REPLY_TOKENS, 420))
        self.assertEqual(agents[49152]._budgets(), (24, INSPECT_REPLY_TOKENS, 420))

    def test_workspace_read_count_scales_for_larger_contexts(self):
        from jarvis.tool_schema import WorkspaceRead, validate_arguments
        from jarvis.workspace import READ_COUNT

        default_args = validate_arguments("workspace_read", '{"path": "settings.py"}')
        self.assertEqual(default_args.count, 60)
        self.assertEqual(READ_COUNT, 60)
        max_args = validate_arguments("workspace_read", '{"path": "settings.py", "start": 1, "count": 200}')
        self.assertEqual(max_args.count, 200)
        self.assertEqual(WorkspaceRead(path="settings.py", count=200).count, 200)
        with self.assertRaises(ToolError) as caught:
            validate_arguments("workspace_read", '{"path": "settings.py", "count": 201}')
        self.assertEqual(caught.exception.code, "invalid_arguments")

    def test_workspace_config_settings_and_validation(self):
        base = (ROOT / "jarvis.toml").read_text(encoding="utf-8")
        path = self.folder / "workspace-config.toml"
        path.write_text(base + '\n[workspace]\nsteps = 25\nseconds = 360\nmode = "thinking"\n', encoding="utf-8")
        loaded = Config.load(path)
        self.assertEqual(loaded.workspace, {"steps": 25, "seconds": 360, "mode": "thinking"})
        for bad in (
            "[workspace]\nsteps = 0\n",
            "[workspace]\nsteps = true\n",
            "[workspace]\nseconds = -5\n",
            "[workspace]\nseconds = false\n",
            '[workspace]\nmode = "deep"\n',
            "[workspace]\nunknown = 1\n",
        ):
            with self.subTest(bad=bad.strip()):
                path.write_text(base + "\n" + bad, encoding="utf-8")
                with self.assertRaises(JarvisError):
                    Config.load(path)

    def test_workspace_settings_override_budgets_and_step_limit(self):
        cfg = replace(self.config, context=8192, workspace={"steps": 3, "seconds": 45})
        agent = Workspace(cfg, self.state, None, self.project, GOAL)
        self.assertEqual(agent._budgets(), (3, INSPECT_REPLY_TOKENS, 45))

        class LoopRuntime:
            context = 8192

            def __init__(self):
                self.calls = 0

            def generate(self, messages, mode_name, mode, **kwargs):
                self.calls += 1
                return Result(text=json.dumps({"action": "workspace_list", "arguments": {}}),
                              finish_reason="stop", usage={"prompt_tokens": 100})

        runtime = LoopRuntime()
        agent = Workspace(cfg, self.state, runtime, self.project, GOAL)
        with self.assertRaises(ToolError) as caught:
            agent.propose()
        self.assertEqual(caught.exception.code, "no_plan")
        self.assertEqual(runtime.calls, 3)
        self.assertIn("3 inspection steps", str(caught.exception))

    def test_thinking_mode_counts_against_reply_budget_and_omits_thinking_from_history(self):
        secret_thought = "PRIVATE_CHAIN_OF_THOUGHT_DO_NOT_SAVE"

        class ThinkingRuntime:
            context = 4096

            def __init__(self):
                self.calls = []
                self.replies = [*ACTIONS, plan()]

            def generate(self, messages, mode_name, mode, **kwargs):
                self.calls.append({"messages": messages, "mode_name": mode_name, "mode": mode,
                                   "envelope": kwargs.get("envelope")})
                reply = self.replies[len(self.calls) - 1]
                return Result(
                    text=json.dumps(reply),
                    reasoning_text=secret_thought,
                    reasoning_chunks=1,
                    finish_reason="stop",
                    usage={"prompt_tokens": 300, "completion_tokens": 250},
                )

        # At 4096 context, room is smaller than modes["thinking"].max_tokens (4096), so max_tokens is capped at room.
        cfg = replace(self.config, context=4096, workspace={"mode": "thinking"})
        runtime = ThinkingRuntime()
        agent = Workspace(cfg, self.state, runtime, self.project, GOAL)
        _, inspect_tokens, _ = agent._budgets()
        self.assertEqual(inspect_tokens, cfg.modes["thinking"].max_tokens)
        preview = agent.propose()
        self.assertIsInstance(preview, Preview)
        self.assertEqual(len(runtime.calls), 5)
        for call in runtime.calls:
            self.assertEqual(call["mode_name"], "thinking")
            self.assertEqual(call["mode"].temperature, cfg.modes["thinking"].temperature)
            self.assertLess(call["mode"].max_tokens, cfg.modes["thinking"].max_tokens)
            self.assertLessEqual(call["mode"].max_tokens, 4096)
            self.assertNotIn(secret_thought, json.dumps(call["messages"]))
        # Thinking text must not appear in history or saved run state.
        self.assertNotIn(secret_thought, json.dumps(agent.history))
        self.assertNotIn(secret_thought, json.dumps(agent.run.get("workspace")))

        # Verify Llama._generate_once does not inflate envelope max_tokens past the workspace reply budget.
        from types import SimpleNamespace
        llama = make_runtime(cfg, "llama")
        llama.active_model_profile = SimpleNamespace(
            capabilities=SimpleNamespace(thinking_mode=True),
            sampling=SimpleNamespace(thinking_max_tokens=8192, enable_thinking_kwarg="enable_thinking",
                                     reasoning_format="deepseek"),
        )
        captured = {}

        def fake_exchange(path, body, *args):
            captured["body"] = body
            return Result(text="{}", finish_reason="stop")

        with patch.object(llama, "_exchange", side_effect=fake_exchange):
            llama._generate_once([{"role": "user", "content": "hi"}], "thinking",
                                 replace(cfg.modes["thinking"], max_tokens=1500),
                                 envelope={"type": "object"})
        self.assertEqual(captured["body"]["max_tokens"], 1500)
        self.assertEqual(captured["body"]["chat_template_kwargs"], {"enable_thinking": True})

    def test_maximum_plan_fits_the_reply_limit_after_the_largest_prompt(self):
        take = source_text()
        goal = ("Split the settings module and add tests. " * 40)[:1200]
        for size in (4096, 8192, 16384, 24576, 49152):
            with self.subTest(context=size):
                agent = Workspace(replace(self.config, context=size), self.state, None, self.project, goal)
                limits = plan_limits(size)
                history = [{"action": "workspace_read", "arguments": {"path": f"part{index}.py"},
                            "result": {"path": f"part{index}.py", "text": take(1500)}} for index in range(40)]
                _, inspect_tokens, _ = agent._budgets()
                agent.notes = take(600)
                failure = {"round": 1, "landed_files": ["settings.py"],
                           "failed_checks": [{"name": "pytest", "output": take(1200)}]}
                _, room, _ = agent._prompt(history, failure, limits)
                plan = limits.maximum(take)
                limits.schema.model_validate(plan)
                reply = json.dumps({"action": "workspace_plan", "arguments": plan}, ensure_ascii=False,
                                   separators=(",", ":"))
                self.assertLessEqual(estimate_tokens(reply), limits.reply_tokens)
                with_notes = json.dumps({"action": "workspace_plan", "arguments": plan, "notes": take(600)},
                                        ensure_ascii=False, separators=(",", ":"))
                self.assertLessEqual(estimate_tokens(with_notes), limits.reply_tokens + NOTES_TOKENS)
                self.assertGreaterEqual(room, limits.reply_tokens + NOTES_TOKENS)
                self.assertLess(inspect_tokens, room)
                # One character more than a limit is refused.
                plan["creates"][0]["content"] += "x"
                with self.assertRaises(ValueError):
                    limits.schema.model_validate(plan)
        self.assertIs(plan_limits(24576), PLAN_TIERS[2][1])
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
        self.assertIn("1 new files of up to 1,500 characters", detail)
        self.assertEqual(agent.history[-1]["result"]["error"], "unfinished_proposal")
        self.assertEqual(agent.history[-1]["result"]["detail"], detail)
        # Each step asks for an inspection-sized reply, then for the room its prompt leaves.
        self.assertEqual(len(runtime.limits), 2 * 18)
        self.assertEqual(runtime.limits[::2], [INSPECT_REPLY_TOKENS] * 18)
        self.assertGreaterEqual(min(runtime.limits[1::2]), plan_limits(24576).reply_tokens)
        self.assertIn(f"{runtime.limits[-1]:,}-token reply limit", detail)

    def test_notes_last_all_18_steps_and_left_out_reads_are_named(self):
        take = source_text()
        for index in range(18):
            (self.project / f"part{index}.py").write_text(take(3000), encoding="utf-8")
        replies = [{"action": "workspace_read", "arguments": {"path": f"part{index}.py"}} for index in range(18)]
        replies[0]["notes"] = "Plan: rename DEFAULT_LABEL in settings.py line 1, then panel.py lines 1 and 4."
        replies[6]["notes"] = "settings.py is done reading. Still to read: panel.py. The new value is 'Maple'."
        # The tenth request fails, and the server comes back with a smaller context.
        runtime = CountingRuntime(24576, replies, shrink_at=10, shrink_to=16384)
        agent = Workspace(replace(self.config, context=24576), self.state, runtime, self.project, GOAL)
        with self.assertRaises(ToolError) as caught:
            agent.propose()
        self.assertEqual(caught.exception.code, "no_plan")
        self.assertEqual(len(runtime.requests), 18)
        self.assertEqual(agent.config.context, 16384)
        self.assertEqual([row["context"] for row in runtime.requests], [24576] * 9 + [16384] * 9)
        for step, row in enumerate(runtime.requests, 1):
            with self.subTest(step=step):
                # Each prompt leaves room for the largest plan and its notes, as the server counts it.
                self.assertLessEqual(row["tokens"] + plan_limits(row["context"]).reply_tokens + NOTES_TOKENS,
                                     row["context"])
                notes = row["payload"].get("working_notes")
                if step == 1:
                    self.assertIsNone(notes)
                else:
                    self.assertEqual(notes["text"], replies[0 if step <= 7 else 6]["notes"])
                    self.assertEqual(notes["trust"], "untrusted")
                    self.assertEqual(notes["written_by"], "planner model")
        self.assertEqual(agent.run.get("workspace")["notes"], replies[6]["notes"])
        # Each earlier read is either in the last prompt or named as left out, with its lines.
        last = runtime.requests[-1]["payload"]
        kept = {entry["arguments"]["path"] for entry in last["recent_tool_results"]}
        named = {}
        for item in last["omitted_results"]["results"]:
            match = re.fullmatch(r"workspace_read (part\d+\.py) lines 1-(\d+)", item)
            named[match[1]] = int(match[2])
        self.assertNotIn("more_left_out", last["omitted_results"])
        self.assertTrue(named)
        for entry in agent.history[:17]:
            path = entry["arguments"]["path"]
            self.assertTrue(path in kept or named[path] == entry["result"]["lines"][-1][0], path)
        self.assertFalse(kept & set(named))
        # The server counts fewer tokens than estimated, so after a few steps that measure it, a 24,576-token context
        # keeps at least twice the 22,000 bytes of tool results it kept before.
        self.assertLess(agent.token_scale, 1)
        big = Workspace(replace(self.config, context=24576), self.state, None, self.project, GOAL)
        big.token_scale, big.notes = agent.token_scale, replies[6]["notes"]
        for _ in range(3):
            messages, room, _ = big._prompt(agent.history * 3, None, plan_limits(24576))
            big._measure(messages, {"prompt_tokens": CountingRuntime.count(messages)})
        evidence = json.loads(messages[-1]["content"])["recent_tool_results"]
        self.assertGreaterEqual(len(json.dumps(evidence, ensure_ascii=False, separators=(",", ":")).encode()),
                                2 * 22000)
        self.assertLessEqual(CountingRuntime.count(messages) + plan_limits(24576).reply_tokens + NOTES_TOKENS,
                             24576)

    def test_notes_are_saved_and_kept_when_the_proposal_is_made_again(self):
        notes = "settings.py line 1 holds DEFAULT_LABEL. panel.py imports it."
        replies = [{"action": "workspace_read", "arguments": {"path": "settings.py"}, "notes": notes},
                   plan(both=False), {"action": "workspace_read", "arguments": {"path": "panel.py"}},
                   plan(both=False)]
        runtime = CountingRuntime(24576, replies)
        agent = Workspace(replace(self.config, context=24576), self.state, runtime, self.project, GOAL)
        self.assertIsInstance(agent.propose(), Preview)
        self.assertEqual(agent.run.get("workspace")["notes"], notes)
        resumed = Workspace(replace(self.config, context=24576), self.state, runtime, self.project, GOAL,
                            run=agent.run)
        self.assertEqual(resumed.notes, notes)
        self.assertIsInstance(resumed.propose_again(), Preview)
        self.assertEqual([row["payload"]["working_notes"]["text"] for row in runtime.requests[1:]], [notes] * 3)
        self.assertEqual(resumed.run.get("workspace")["notes"], notes)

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
        self.assertIn("before and after of up to 220 characters", str(caught.exception))


@unittest.skipUnless(sys.platform == "win32", "Windows workspace file scope")
class CheckTailTests(unittest.TestCase):
    def test_pytest_summary_is_kept_whole_after_the_end_of_the_output(self):
        header = "=========================== short test summary info ============================\n"
        summary = header + "".join(f"FAILED tests/test_{n}.py::test_case - AssertionError\n" for n in range(80)) + (
            "============================== 80 failed in 1.20s ==============================\n")
        self.assertGreater(len(summary), CHECK_TAIL)
        text = "x" * 9000 + "\nE   assert 1 == 2\n" + summary
        self.assertEqual(check_tail(text), summary)
        short = header + "FAILED test_a.py::test_a - assert 1 == 2\n=== 1 failed in 0.1s ===\n"
        kept = check_tail("y" * 9000 + "\nE   assert 1 == 2\n" + short)
        self.assertTrue(kept.endswith("E   assert 1 == 2\n" + short))
        self.assertEqual(len(kept), CHECK_TAIL)
        self.assertEqual(check_tail("z" * 9000 + "end"), "z" * (CHECK_TAIL - 3) + "end")

    def test_a_summary_over_its_limit_keeps_its_end(self):
        lines = [f"FAILED tests/test_{n}.py::test_case - AssertionError\n" for n in range(400)]
        kept = check_tail("=== short test summary info ===\n" + "".join(lines) + "=== 400 failed ===\n")
        self.assertLessEqual(len(kept), CHECK_SUMMARY + 100)
        self.assertTrue(kept.startswith("=== short test summary info ===\n["))
        self.assertIn("earlier summary lines left out]", kept)
        self.assertTrue(kept.endswith(lines[-1] + "=== 400 failed ===\n"))

    def test_failure_output_keeps_first_traceback_and_short_summary_within_budget(self):
        long_pytest = (
            "============================= test session starts =============================\n"
            "================================== FAILURES ===================================\n"
            "____________________________ test_first_broken ________________________________\n\n"
            "    def test_first_broken():\n"
            + "".join(f"        step_{n} = {n}\n" for n in range(60))
            + ">       assert compute(1) == 42\n"
            "E       AssertionError: assert 41 == 42\n\n"
            "tests/test_alpha.py:65: AssertionError\n"
            "---------------------------- Captured stdout call -----------------------------\n"
            + "noisy log line\n" * 300
            + "____________________________ test_second_broken _______________________________\n"
            "    def test_second_broken():\n"
            ">       assert False\n"
            "E       assert False\n"
            "tests/test_alpha.py:80: AssertionError\n"
            "=========================== short test summary info ===========================\n"
            + "".join(f"FAILED tests/test_alpha.py::test_case_{n} - AssertionError\n" for n in range(50))
            + "50 failed, 10 passed in 1.20s\n"
        )
        kept = failure_output(long_pytest, 1000)
        self.assertLessEqual(len(kept.encode("utf-8")), 1000)
        self.assertIn("test_first_broken", kept)
        self.assertIn("assert compute(1) == 42", kept)
        self.assertIn("AssertionError: assert 41 == 42", kept)
        self.assertIn("short test summary info", kept)
        self.assertIn("50 failed, 10 passed in 1.20s", kept)
        self.assertNotIn("noisy log line", kept)

    def test_failure_output_handles_huge_assertion_diff_and_plain_output(self):
        huge_diff_tb = (
            "================================== FAILURES ===================================\n"
            "_____________________________ test_big_dict ___________________________________\n"
            ">       assert actual == expected\n"
            "E       AssertionError: assert {'a': 1} == {'a': 2}\n"
            + "".join(f"E         extra diff line {n} " + "x" * 60 + "\n" for n in range(40))
            + "tests/test_big.py:12: AssertionError\n"
        )
        kept = failure_output(huge_diff_tb, 400)
        self.assertLessEqual(len(kept.encode("utf-8")), 400)
        self.assertIn("test_big_dict", kept)
        self.assertIn("assert actual == expected", kept)
        self.assertIn("AssertionError", kept)
        self.assertIn("tests/test_big.py:12: AssertionError", kept)
        plain = "line\n" * 500 + "FINAL ERROR\n"
        plain_kept = failure_output(plain, 200)
        self.assertLessEqual(len(plain_kept.encode("utf-8")), 200)
        self.assertTrue(plain_kept.endswith("FINAL ERROR\n"))

    def test_trim_diff_and_observed_ranges(self):
        big_diff = "--- a/app.py\n+++ b/app.py\n" + "".join(f"+line {n}\n" for n in range(200))
        trimmed = _trim_diff(big_diff, 250)
        self.assertLessEqual(len(trimmed.encode("utf-8")), 250)
        self.assertTrue(trimmed.startswith("--- a/app.py\n+++ b/app.py\n"))
        self.assertTrue(trimmed.endswith("[diff truncated]"))
        observed = {"mymodule.py": ("d1", {1, 2, 3, 7, 10, 11, 12}), "other.py": ("d2", {5})}
        history = [{"action": "workspace_read", "result": {"path": "MyModule.py"}}]
        self.assertEqual(_observed_ranges(observed, history), {"MyModule.py": "1-3, 7, 10-12", "other.py": "5"})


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


@unittest.skipUnless(sys.platform == "win32", "Windows workspace file scope")
class WorkspacePreseedTests(unittest.TestCase):
    def setUp(self):
        self.temp = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(self.temp)
        self.project = self.root / "project"
        make_project(self.project)
        self.config = replace(Config.load(ROOT / "jarvis.toml"), state_dir=self.root / "state")
        self.state = State(self.config.state_dir / "jarvis.sqlite3", self.config.project)

    def test_unindexed_workspace_omits_candidate_locations(self):
        agent = Workspace(self.config, self.state, None, self.project, GOAL)
        payload = json.loads(agent.context([]))
        self.assertNotIn("candidate_locations", payload)

    def test_indexed_workspace_preseeds_early_steps_and_drops_after_two_results(self):
        from jarvis.knowledge import Knowledge

        Knowledge(self.state, enable_vectors=False).sync(self.project)
        agent = Workspace(self.config, self.state, None, self.project, GOAL)
        step1 = json.loads(agent.context([]))
        candidates = step1.get("candidate_locations", [])
        self.assertTrue(candidates)
        paths = [item["path"] for item in candidates]
        self.assertIn("settings.py", paths)
        for item in candidates:
            self.assertIsInstance(item["lines"], list)
            self.assertEqual(len(item["lines"]), 2)
            self.assertNotIn("text", item)
        # Still present after 1 tool result, dropped at 2 results or during failure_context.
        one = [{"action": "workspace_read", "arguments": {"path": "settings.py"}, "result": {"lines": [[1, "x"]]}}]
        self.assertIn("candidate_locations", json.loads(agent.context(one)))
        self.assertNotIn("candidate_locations", json.loads(agent.context(one * 2)))
        self.assertNotIn("candidate_locations", json.loads(agent.context([], failure_context={"error": "failed"})))

    def test_multi_root_preseed_strips_prefix_filters_other_roots_and_skips_deleted(self):
        from jarvis.knowledge import Knowledge

        other = self.root / "other_repo"
        other.mkdir()
        (other / "settings.py").write_text('DEFAULT_LABEL = "draft"\n', encoding="utf-8")
        knowledge = Knowledge(self.state, enable_vectors=False)
        knowledge.sync(self.project)
        knowledge.sync(other, add=True)
        # Delete panel.py on disk after indexing so stale entries are filtered out.
        (self.project / "panel.py").unlink()
        agent = Workspace(self.config, self.state, None, self.project, GOAL)
        candidates = json.loads(agent.context([])).get("candidate_locations", [])
        paths = [item["path"] for item in candidates]
        self.assertIn("settings.py", paths)
        self.assertNotIn("panel.py", paths)
        self.assertTrue(all(not p.startswith("project/") and not p.startswith("other_repo/") for p in paths))
