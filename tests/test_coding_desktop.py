"""The coding agent in the desktop window: tool steps, approvals, undo, sessions, connections and palette commands."""

from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QMetaObject, QObject, Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from jarvis.agent_shell import classify_command, command_rule
from jarvis.agent_steps import rule_label, step_label, step_outcome
from jarvis.app_context import ShellContext
from jarvis.bridge_api import BridgeServer, console_report
from jarvis.config import Config, JarvisError
from jarvis.guidance import skills_root
from jarvis.qml_app import create_qml_shell
from jarvis.runtime import Result
from tests.fixture_server import fixture_server
from tests.test_window_features import settle, until

SOURCE = "def add(a, b):\n    return a - b\n"
FIXED = SOURCE.replace("a - b", "a + b")


def call(name: str, **arguments) -> Result:
    function = {"name": name, "arguments": json.dumps(arguments)}
    return Result(text="", finish_reason="tool_calls",
                  tool_calls=[{"index": 0, "id": f"c-{name}", "type": "function", "function": function}])


def say(text: str) -> Result:
    return Result(text=text, finish_reason="stop")


FIX = [call("read_file", path="calc.py"),
       call("edit_file", path="calc.py", before="return a - b", after="return a + b")]


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    return QApplication.instance() or QApplication([])


@pytest.fixture()
def window(qapp, tmp_path):
    """The real window with a project folder. Put the model's scripted replies in window.replies."""
    repo = tmp_path / "demo"
    repo.mkdir()
    (repo / "calc.py").write_text(SOURCE, encoding="utf-8")
    box = SimpleNamespace(replies=[], repo=repo, prompts=[])
    with fixture_server() as server:
        config = replace(Config.load(Path("jarvis.toml")), state_dir=tmp_path / "state", backend="llama", context=24576)
        endpoint = replace(config.endpoints["llama"], url=f"http://127.0.0.1:{server.server_port}")
        config = replace(config, endpoints=config.endpoints | {"llama": endpoint})
        ctx = ShellContext.create(config, auto_connect_quit=False)
        ctx.adapter.controller.memory_suggester.schedule = lambda *_args: None

        def generate(messages, *_args, on_text=None, **_kwargs):
            box.prompts.append([dict(message) for message in messages])
            reply = box.replies.pop(0)
            if on_text is not None and reply.text:
                on_text(reply.text)
            return reply

        ctx.runtime.generate = generate
        session = create_qml_shell(ctx, enable_system_tray=False, enable_mica=False, show_window=False, app=qapp)
        box.session, box.ctx, box.coding = session, ctx, session.coding_vm
        box.chat, box.composer, box.overlay = session.chat_vm, session.composer_vm, session.overlay_vm
        box.workspace, box.state = session.workspace_vm, session.app_state
        box.workspace.setCodeFolder(str(repo))
        box.composer.setCodeMode(True)
        yield box
        assert session.warnings == []
        session.close()
        ctx.adapter.shutdown()
        qapp.processEvents()


def start(window, text="Fix add"):
    window.composer.setText(text)
    window.composer.send()


def activity(window):
    model = window.chat.transcriptModel
    return model.data(model.index(model.rowCount() - 1, 0), model.ToolActivityRole)


def pending(window):
    """The approval card that waits in the chat, as the card in the window reads it."""
    model = window.chat.transcriptModel
    card = model.data(model.index(model.rowCount() - 1, 0), model.PermissionRole)
    return card if card and card["status"] == "pending" else None


def palette(window, title):
    window.overlay.openPalette()
    items = window.overlay.paletteModel.items()
    row = next(index for index, item in enumerate(items) if item.title == title)
    window.overlay.executePaletteIndex(row)
    return items[row]


def test_steps_are_listed_in_order_and_fold_after_the_reply(window, qapp):
    window.coding.setPermissionMode("auto_edit")
    window.replies = [*FIX, say("Fixed.")]
    start(window)
    settle(window, qapp)
    shown = activity(window)
    labels = [(item["label"], item["status"]) for item in shown["items"]]
    assert labels[:2] == [("Read calc.py", "done"), ("Edited calc.py · +1 −1", "done")]
    assert all(status != "running" for _, status in labels)
    assert not shown["expanded"]
    row = window.chat.transcriptModel.rowCount() - 1
    window.chat.toggleToolActivity(row)
    assert activity(window)["expanded"]


def test_a_failed_step_is_marked(window, qapp):
    window.replies = [call("read_file", path="missing.py"), say("There is no such file.")]
    start(window)
    settle(window, qapp)
    shown = activity(window)
    assert shown["failed"] == 1 and shown["items"][0]["label"].startswith("Read missing.py")


def test_always_allow_covers_later_edits_until_it_is_cleared(window, qapp):
    other = window.repo / "other.py"
    other.write_text("x = 1\n", encoding="utf-8")
    window.coding.setPermissionMode("ask")
    window.replies = [*FIX, call("read_file", path="other.py"),
                      call("edit_file", path="other.py", before="x = 1", after="x = 2"), say("Done.")]
    start(window)
    until(qapp, lambda: pending(window))
    card = pending(window)
    assert card["alwaysLabel"] == "file edits"
    assert "+    return a + b" in card["preview"]
    assert (window.repo / "calc.py").read_text(encoding="utf-8") == SOURCE

    window.chat.approvePermissionAlways(card["requestId"])
    settle(window, qapp)
    assert other.read_text(encoding="utf-8") == "x = 2\n"
    assert [rule["label"] for rule in window.coding.rules] == ["file edits"]

    window.coding.clearRules()
    assert window.coding.rules == []
    window.replies = [call("read_file", path="other.py"),
                      call("edit_file", path="other.py", before="x = 2", after="x = 3"), say("Not changed.")]
    start(window, "Again")
    until(qapp, lambda: pending(window))
    window.chat.denyPermission(pending(window)["requestId"])
    settle(window, qapp)
    assert other.read_text(encoding="utf-8") == "x = 2\n"


def test_plain_approval_adds_no_rule(window, qapp):
    window.coding.setPermissionMode("ask")
    window.replies = [*FIX, say("Done.")]
    start(window)
    until(qapp, lambda: pending(window))
    window.chat.approvePermission(pending(window)["requestId"])
    settle(window, qapp)
    assert (window.repo / "calc.py").read_text(encoding="utf-8") == FIXED
    assert window.coding.rules == []


def test_changed_files_open_as_a_diff_and_undo_restores_them(window, qapp):
    window.coding.setPermissionMode("auto_edit")
    window.replies = [*FIX, say("Fixed.")]
    start(window)
    settle(window, qapp)
    (row,) = window.coding.changedFiles
    assert (row["path"], row["stats"]) == ("calc.py", "+1 −1")
    assert "+    return a + b" in row["diff"]
    assert palette(window, "Undo Last Edit").enabled
    assert (window.repo / "calc.py").read_text(encoding="utf-8") == SOURCE
    assert window.coding.changedFiles == [] and not window.coding.canUndo


def test_a_stopped_first_turn_can_still_be_undone(window, qapp):
    window.coding.setPermissionMode("ask")
    window.replies = [*FIX, call("run_command", command="npm install left"), say("unused")]
    start(window)
    until(qapp, lambda: pending(window))
    window.chat.approvePermission(pending(window)["requestId"])
    until(qapp, lambda: pending(window) and "npm" in str(pending(window)))
    window.composer.cancel()
    settle(window, qapp)
    assert (window.repo / "calc.py").read_text(encoding="utf-8") == FIXED
    assert all(item["status"] != "running" for item in activity(window)["items"])
    window.coding.undoLastEdit()
    assert (window.repo / "calc.py").read_text(encoding="utf-8") == SOURCE


def test_the_last_session_resumes_in_its_chat(window, qapp):
    window.coding.setPermissionMode("auto_edit")
    window.replies = [*FIX, say("Fixed the sum.")]
    start(window, "Repair the add function")
    settle(window, qapp)
    task = window.chat.activeTaskId
    window.coding.newSession()
    assert window.chat.messageCount == 0 and not window.coding.hasSession

    palette(window, "Resume Last Session")
    assert window.chat.activeTaskId == task and window.coding.hasSession
    window.replies = [say("It was the sign.")]
    start(window, "What was wrong?")
    settle(window, qapp)
    assert "Repair the add function" in str(window.prompts[-1])
    assert "Fixed the sum." in str(window.prompts[-1])


def test_palette_has_the_coding_commands(window, qapp):
    palette(window, "Permission Mode: Plan")
    assert window.coding.permissionMode == "plan"
    palette(window, "Turn Code Mode Off")
    assert not window.composer.codeMode
    window.overlay.openPalette()
    items = {item.title: item for item in window.overlay.paletteModel.items()}
    assert {"Turn Code Mode On", "Choose Project Folder", "Compact Context", "Resume Last Session"} <= set(items)
    assert not items["Undo Last Edit"].enabled and not items["Compact Context"].enabled


def test_code_mode_without_a_folder_asks_for_one(window, qapp, monkeypatch):
    asked = []
    monkeypatch.setattr(type(window.workspace), "chooseCodeFolder", lambda _self: asked.append(True))
    window.composer.setCodeMode(False)
    window.workspace.setCodeFolder(str(window.repo / "gone"))
    window.composer.setCodeMode(True)
    assert asked == [True]


def test_panel_lists_sessions_servers_and_processes(window, qapp, tmp_path):
    trace = tmp_path / "trace.txt"
    server = {"command": [sys.executable, str(Path("tests/mcp_fixture.py").resolve()), "normal", str(trace)],
              "read_only_tools": ["read_note"], "tools": ["write_note"]}
    config = window.ctx.config
    tools = {**config.tools, "mcp_servers": {"notes": server}, "timeout_seconds": 5.0}
    object.__setattr__(window.ctx, "config", replace(config, tools=tools))
    window.coding.setPermissionMode("auto_edit")
    window.replies = [*FIX, say("Fixed.")]
    start(window)
    settle(window, qapp)

    window.state.showWorkspaceTab("agent")
    until(qapp, lambda: window.coding.sessions)
    assert window.coding.sessions[0]["detail"].endswith("1 file changed")
    window.coding.checkMcpServers()
    until(qapp, lambda: not window.coding.mcpChecking)
    (row,) = window.coding.mcpServers
    assert (row["state"], row["error"]) == ("ready", "")
    assert {tool["name"]: tool["readOnly"] for tool in row["tools"]} == {"read_note": True, "write_note": False}

    manager = window.coding._agent.bg_processes
    manager.start(f'& "{sys.executable}" -c "import time; time.sleep(60)"', window.repo)
    window.coding.refresh()
    assert window.coding.processes[0]["running"]
    window.coding.stopProcess(window.coding.processes[0]["id"])
    until(qapp, lambda: not any(entry["running"] for entry in window.coding.processes))


def test_pairing_token_is_copied_and_not_shown(window, qapp):
    token = "synthetic-pairing-token"
    bridge = SimpleNamespace(auth=SimpleNamespace(ensure=lambda: {"token": token}), is_running=True, port=1, bound_port=1,
                             dev_bridge=SimpleNamespace(is_connected=lambda: False))
    before = window.ctx.bridge_server
    object.__setattr__(window.ctx, "bridge_server", bridge)
    try:
        assert window.coding.chrome["state"] == "waiting"
        assert token not in str(window.coding.chrome)
        window.coding.copyPairingToken()
        assert QGuiApplication.clipboard().text() == token
        assert token not in window.state.bannerText
    finally:
        object.__setattr__(window.ctx, "bridge_server", before)


def test_window_shows_the_strip_only_in_code_mode(window, qapp):
    root = window.session.root_window
    root.show()
    qapp.processEvents()
    strip = root.findChild(QObject, "codeStrip")
    plan = root.findChild(QObject, "planModePill")
    assert strip.property("visible") and not plan.property("visible")
    window.composer.setCodeMode(False)
    qapp.processEvents()
    assert not strip.property("visible") and plan.property("visible")


@pytest.mark.parametrize("command", ["git status (Remove-Item x)", "git status\nRemove-Item x", "ls (rm x)"])
def test_a_command_that_hides_another_needs_approval(command):
    assert classify_command(command)[0] == "mutating"
    assert command_rule(command) == f"run_command:={command}"


def test_labels():
    assert classify_command("git status")[0] == "read_only"
    assert command_rule("npm install x") == "run_command:npm"
    assert rule_label("run_command:npm") == "npm commands"
    assert step_label("run_command", {"command": "pytest -q"}, "done") == "Ran pytest -q"
    assert step_outcome("run_command", "ok", {"exit_code": 1}) == ("failed", "exit 1")
    assert step_label("mcp__notes__read_note", {}) == "notes: read note"


def slash(window, text):
    window.composer.setText(text)
    window.composer.send()


def fixed(window, qapp):
    """One finished coding turn that changed calc.py."""
    window.coding.setPermissionMode("auto_edit")
    window.replies = [*FIX, say("Fixed.")]
    start(window)
    settle(window, qapp)


def test_slash_commands_run_here_and_never_reach_the_model(window, qapp):
    fixed(window, qapp)
    asked = len(window.prompts)
    slash(window, "/diff")
    assert "+    return a + b" in window.session.artifact_vm.current["details"]
    assert window.state.activeWorkspaceTab == "artifacts"
    slash(window, "/undo")
    assert (window.repo / "calc.py").read_text(encoding="utf-8") == SOURCE
    slash(window, "/plan")
    assert window.coding.permissionMode == "plan"
    slash(window, "/ASK")
    assert window.coding.permissionMode == "ask"
    slash(window, "/chrome")
    assert window.state.activeWorkspaceTab == "agent"
    slash(window, "/compact")
    slash(window, "/reset")
    assert window.chat.messageCount == 0 and not window.coding.hasSession
    slash(window, "/resume")
    assert window.coding.hasSession
    assert len(window.prompts) == asked and window.composer.text == ""


def test_slash_commands_outside_code_mode(window, qapp):
    window.composer.setCodeMode(False)
    slash(window, "/plan")
    assert window.composer.planMode and not window.composer.codeMode
    slash(window, "/ask")
    assert not window.composer.planMode
    slash(window, "/auto")
    assert window.composer.codeMode and window.coding.permissionMode == "auto_edit"


@pytest.mark.parametrize("text", ["/plan a trip to the lake", "/undone", "/usr/bin is empty", "what does /undo do"])
def test_other_text_with_a_slash_is_a_message(window, qapp, text):
    window.replies = [say("Hello.")]
    start(window, text)
    settle(window, qapp)
    assert window.chat.transcriptModel.message_at(0).text == text


def test_slash_menu_filters_and_keeps_saved_skills(window, qapp):
    names = lambda: [row["name"] for row in window.composer.menu]
    window.composer.setText("/")
    assert {"undo", "diff", "compact", "auto", "plan", "chrome", "mcp", "reset"} <= set(names())
    window.composer.setText("/co")
    assert names() == ["compact", "code"]
    window.composer.closeMenu()
    assert names() == []
    window.composer.setText("/com")
    assert names() == ["compact"]
    window.composer.setText("/com pact")
    assert names() == []

    skills = skills_root(window.ctx.config)
    assert str(skills).startswith(str(window.repo.parent)), "the test must not write in the real skills folder"
    skills.mkdir(parents=True)
    (skills / "undo.md").write_text("---\ndescription: My own undo\n---\nSay hi.\n", encoding="utf-8")
    window.composer.setCodeMode(False)
    window.composer.setText("/und")
    assert [(row["kind"], row["hint"]) for row in window.composer.menu] == [("skill", "My own undo")]
    window.composer.chooseMenuItem(0)
    assert window.composer.text == "/undo "


def test_keys_in_the_message_box(window, qapp):
    root = window.session.root_window
    root.show()
    root.requestActivate()
    window.composer.draft("/")
    until(qapp, lambda: root.findChild(QObject, "slashMenu").property("visible"))

    def press(key):
        QTest.keyClick(root, key)
        qapp.processEvents()

    press(Qt.Key.Key_Escape)
    assert window.composer.menu == [] and window.composer.text == "/"
    window.composer.draft("/a")
    press(Qt.Key.Key_Down)
    press(Qt.Key.Key_Return)
    assert window.coding.permissionMode == "auto_edit" and window.composer.text == ""

    window.coding.setPermissionMode("ask")
    window.replies = [*FIX, say("unused")]
    start(window)
    until(qapp, lambda: pending(window))
    assert root.findChild(QObject, "runProgress").property("visible")
    window.composer._doing_since -= 72
    assert window.composer.progress.startswith("Step 2/24 · Awaiting approval · 1 min 12 s")
    press(Qt.Key.Key_Escape)
    settle(window, qapp)
    assert (window.repo / "calc.py").read_text(encoding="utf-8") == SOURCE
    assert window.composer.progress == ""


def test_progress_names_the_step_and_the_tool(window, qapp):
    seen = []
    window.composer.progressChanged.connect(lambda: seen.append(window.composer.progress))
    fixed(window, qapp)
    assert "Step 1/24 · Thinking" in seen
    assert "Step 1/24 · Reading calc.py" in seen and "Step 2/24 · Editing calc.py" in seen
    assert window.composer.progress == ""


def test_console_errors_wait_for_the_user_and_reach_the_model_as_untrusted(window, qapp):
    window.composer.setCodeMode(False)
    window.coding._consoleReported.emit({"url": "http://localhost:5173/", "errors": ["TypeError: x is undefined"]})
    qapp.processEvents()
    assert window.composer.codeMode and window.prompts == []
    assert window.coding.pageErrors["label"] == "1 console error · localhost:5173"
    window.replies = [say("It is undefined.")]
    window.composer.send()
    settle(window, qapp)
    asked = [m["content"] for m in window.prompts[0] if "TypeError: x is undefined" in str(m["content"])]
    assert len(asked) == 1 and "JARVIS_UNTRUSTED_DATA" in asked[0]
    assert "web" in window.coding._agent.taint.sources
    assert window.coding.pageErrors == {}


def test_console_report_accepts_only_localhost():
    report = console_report({"url": "http://localhost:3000/a?token=synthetic", "errors": ["boom", "boom", "", 4, "x" * 900]})
    assert report["url"] == "http://localhost:3000/a"
    assert report["errors"] == ["boom", "x" * 500]
    for body in ({"url": "https://example.com/", "errors": ["boom"]}, {"url": "http://localhost:3000/", "errors": []},
                 {"url": "javascript:alert(1)", "errors": ["boom"]}, {}):
        with pytest.raises(JarvisError):
            console_report(body)


def test_starters_on_the_empty_chat(window, qapp):
    window.composer.setCodeMode(False)
    root = window.session.root_window
    root.show()
    qapp.processEvents()
    press = lambda name: QMetaObject.invokeMethod(root.findChild(QObject, name), "click")
    press("starterCode")
    assert window.composer.codeMode
    press("starterChrome")
    assert window.state.activeWorkspaceTab == "agent"
    press("starterKnowledge")
    assert window.state.activeWorkspaceTab == "knowledge"


def test_chrome_can_post_console_errors_only_while_a_window_takes_them(window, qapp):
    server = BridgeServer(window.ctx.config, window.ctx.state, lambda: None, port=0)
    server.start()

    def post():
        body = json.dumps({"url": "http://localhost:3000/", "errors": ["boom"]}).encode()
        headers = {"Authorization": f"Bearer {server.auth.ensure()['token']}", "Content-Type": "application/json"}
        with urlopen(Request(f"{server.base_url}/v1/dev/console", body, headers), timeout=5) as response:
            return json.load(response)

    try:
        with pytest.raises(HTTPError) as refused:
            post()
        assert "Open the Jarvis window" in json.load(refused.value)["error"]
        server.on_console_report = window.coding._consoleReported.emit
        assert post() == {"accepted": 1}
        until(qapp, lambda: window.coding.pageErrors)
        assert window.composer.text == "Fix the console errors on this page."
    finally:
        server.stop(timeout=2.0)


def test_a_long_code_block_folds_and_says_when_it_is_copied(window, qapp):
    code = "\n".join(f"line {n}" for n in range(30))
    window.replies = [say(f"```text\n{code}\n```")]
    root = window.session.root_window
    root.show()
    start(window)
    settle(window, qapp)
    # Delegates belong to the view and not to the window's object tree, so walk the items.
    items = [root.contentItem()]
    for item in items:
        items.extend(item.childItems())
    find = lambda name: next(item for item in items if item.objectName() == name)
    copy, fold = find("codeCopyButton"), find("codeFoldButton")
    QMetaObject.invokeMethod(copy, "click")
    assert copy.property("copied") and QGuiApplication.clipboard().text() == code
    block = fold.parentItem()
    while block.property("folded") is None:
        block = block.parentItem()
    full = block.implicitHeight()
    QMetaObject.invokeMethod(fold, "click")
    until(qapp, lambda: block.implicitHeight() < 40 < full)
