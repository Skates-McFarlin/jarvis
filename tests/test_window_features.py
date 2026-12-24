"""Window features driven through the view-models: chat versions, code edits, capture, voice settings and more."""

from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
import unittest
import zipfile

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QMetaObject
from PySide6.QtWidgets import QApplication

from jarvis.app_context import ShellContext
from jarvis.config import Config
from jarvis.memory import Memory, capture_turn
from jarvis.qml_app import create_qml_shell
from jarvis.recovery import RunJournal
from jarvis.screen_capture import Frame, Rect
from jarvis.tool_schema import ToolError
from jarvis.ui.power_events import PBT_APMRESUMEAUTOMATIC, PBT_APMSUSPEND, PowerEventFilter
from tests.fixture_server import fixture_server
from tests.test_workspace import ACTIONS, BASE, EXPECTED, GOAL, make_project, plan


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    return QApplication.instance() or QApplication([])


@pytest.fixture()
def window(qapp, tmp_path):
    """The real window over a local fixture model. Set window.reply to a function of the request messages."""
    box = SimpleNamespace(reply=lambda messages: "Answer to: " + messages[-1]["content"][-40:])
    with fixture_server(lambda messages: box.reply(messages)) as server:
        config = replace(Config.load(Path("jarvis.toml")), state_dir=tmp_path / "state", backend="llama")
        # Lists that a test saves must not land in the real drafts folder.
        config = replace(config, tools=config.tools | {"draft_root": str(tmp_path / "drafts")})
        endpoint = replace(config.endpoints["llama"], url=f"http://127.0.0.1:{server.server_port}")
        config = replace(config, endpoints=config.endpoints | {"llama": endpoint})
        ctx = ShellContext.create(config, auto_connect_quit=False)
        # Its own model request after each reply would use up the scripted answers.
        ctx.adapter.controller.memory_suggester.schedule = lambda *_args: None
        session = create_qml_shell(ctx, enable_system_tray=False, enable_mica=False, show_window=False, app=qapp)
        box.session, box.ctx = session, ctx
        box.chat, box.composer = session.chat_vm, session.composer_vm
        box.workspace, box.overlay = session.workspace_vm, session.overlay_vm
        yield box
        assert session.warnings == []
        session.close()
        ctx.adapter.shutdown()
        qapp.processEvents()


def until(qapp, predicate, timeout=10.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        qapp.processEvents()
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("timed out")


def texts(window):
    return [m.text for m in window.chat.transcriptModel.messages()]


def send(window, qapp, text):
    window.composer.setText(text)
    window.composer.send()
    settle(window, qapp)


def settle(window, qapp):
    until(qapp, lambda: not window.session.app_state.isStreaming and not window.ctx.adapter.active_runs())
    qapp.processEvents()


def roles(window, row):
    model = window.chat.transcriptModel
    return tuple(model.data(model.index(row, 0), r) for r in (model.VersionNumberRole, model.VersionCountRole))


def test_edit_keeps_the_old_version_and_the_model_does_not_see_it(window, qapp):
    asked = []

    def reply(messages):
        asked.append([m["content"] for m in messages if m["role"] != "system"])
        return f"reply {len(asked)}"

    window.reply = reply
    send(window, qapp, "Tell me about maples")
    send(window, qapp, "And about birches")
    first = window.chat.transcriptModel.message_at(0)
    window.chat.editMessage(first.uid)
    assert window.composer.isEditing and window.composer.text == "Tell me about maples"
    send(window, qapp, "Tell me about cedars")

    assert not window.composer.isEditing
    shown = texts(window)
    assert shown[0] == "Tell me about cedars" and len(shown) == 2
    assert roles(window, 1) == (2, 2)
    assert "maples" not in str(asked[-1]) and "birches" not in str(asked[-1])

    assert window.chat.activeTitle == "Tell me about cedars"

    window.chat.switchVersion(window.chat.transcriptModel.message_at(1).uid, -1)
    assert window.chat.activeTitle == "Tell me about maples"
    assert texts(window)[0::2] == ["Tell me about maples", "And about birches"]
    assert roles(window, 1) == (1, 2)


def test_regenerate_adds_a_version_and_leaves_the_draft_alone(window, qapp):
    replies = iter(["first answer", "second answer"])
    window.reply = lambda _messages: next(replies)
    send(window, qapp, "Name a tree for me")
    window.composer.setText("half written")
    window.chat.regenerateMessage(window.chat.transcriptModel.message_at(1).uid)
    settle(window, qapp)
    assert texts(window) == ["Name a tree for me", "second answer"]
    assert roles(window, 1) == (2, 2)
    assert window.composer.text == "half written"


def test_failed_edit_brings_back_the_old_version_and_the_edited_text(window, qapp):
    send(window, qapp, "Tell me about maples")
    before = texts(window)
    window.reply = lambda _messages: ""
    window.chat.editMessage(window.chat.transcriptModel.message_at(0).uid)
    send(window, qapp, "Tell me about cedars")
    assert texts(window) == before and window.chat.activeTitle == "Tell me about maples"
    assert window.composer.text == "Tell me about cedars" and window.composer.isEditing


@pytest.mark.skipif(sys.platform != "win32", reason="Windows workspace file scope")
@pytest.mark.parametrize("approve", (True, False))
def test_code_edit_waits_for_approval(window, qapp, tmp_path, approve):
    project = tmp_path / "project"
    make_project(project)
    actions = iter([*ACTIONS, plan()])
    window.reply = lambda _messages: json.dumps(next(actions))
    workspace = window.workspace
    assert not workspace.startCodeEdit(GOAL)  # no folder chosen yet
    workspace.setCodeFolder(str(project))
    assert workspace.startCodeEdit(GOAL)
    until(qapp, lambda: workspace.pendingApprovalCount == 1)
    request = workspace.approvals[0]
    assert request["expanded"] and "+DISPLAY_LABEL" in request["details"].replace(" ", "")
    assert (project / "settings.py").read_text() == BASE["settings.py"]
    (workspace.approveRequest if approve else workspace.rejectRequest)(request["requestId"])
    until(qapp, lambda: not workspace.codeEditActive, 30)
    expected = EXPECTED if approve else BASE
    assert {name: (project / name).read_text() for name in BASE} == expected
    assert workspace.codeEditResult
    assert texts(window) == []  # the open chat is left alone
    if approve:
        window.chat.openConversation(window.ctx.state.list_tasks()[-1]["id"])
        assert texts(window)[0] == GOAL and workspace.codeEditResult.startswith(texts(window)[1])
        # The diff itself opens in the Artifacts pane.
        assert "DISPLAY_LABEL" not in texts(window)[1]
        applied = window.chat.transcriptModel.message_at(1).citations[0]
        assert applied.label == "Applied changes" and '+DISPLAY_LABEL = "Maple"' in applied.diff
    assert window.session.app_state.window_layout.get("code_folder") == str(project)


def test_memory_is_added_changed_and_forgotten_by_hand(window, qapp):
    workspace, memory = window.workspace, Memory(window.ctx.state)

    def stored():
        with window.ctx.state.transaction("BEGIN") as db:
            return {key: {"value": record["value"]} for key, record in memory.prompt_records(db).items()}

    assert not workspace.saveMemory("product.name", "  ")
    assert workspace.saveMemory("product.name", "Examplia")
    assert workspace.saveMemory("Favourite tree", "Maple")
    assert workspace.saveMemory("product.name", "Examplia Two")
    assert stored() == {"product.name": {"value": "Examplia Two"}, "note.favourite_tree": {"value": "Maple"}}
    why = workspace.explainMemory("note.favourite_tree")
    assert why["text"].startswith("You saved it yourself (Memory panel), ") and why["taskId"] == -1, why
    # The panel's Why? button shows the same text under the fact.
    window.session.app_state.openWorkspaceTab("memory")
    window.session.root_window.show()
    qapp.processEvents()

    def items(item):
        for child in item.childItems():
            yield child
            yield from items(child)

    def shown():
        return [item.property("text") for item in items(window.session.root_window.contentItem())
                if item.metaObject().className().startswith("QQuickText") and item.isVisible()
                and str(item.property("text") or "").startswith("You saved it yourself")]

    assert shown() == []
    buttons = [item for item in items(window.session.root_window.contentItem())
               if item.property("tooltipText") == "Why?" and item.isVisible()]
    assert buttons
    QMetaObject.invokeMethod(buttons[0], "click")
    until(qapp, lambda: len(shown()) == 1)
    window.session.root_window.hide()
    workspace.forgetMemory("product.name")
    assert "product.name" not in stored()
    assert workspace.explainMemory("missing.key")["text"] == "Nothing is saved under missing.key."


def test_a_suggestion_shows_its_chat_turn_and_opens_it_once_saved(window):
    state, workspace, memory = window.ctx.state, window.workspace, Memory(window.ctx.state)
    task = state.create("admin", "Chat")
    with state.transaction("BEGIN IMMEDIATE") as db:
        turn = db.execute("INSERT INTO turns(task_id,generation,user_text,final_text) VALUES(?,1,?,'Noted.')",
                          (task, "Remember that I live in Leeds.")).lastrowid
        episode = capture_turn(db, turn)
    staged = memory.propose_fact("user.city", "Lives in Leeds.", episode, quote="I live in Leeds", task_id=task)
    workspace.refreshMemory()
    assert workspace.memorySuggestions[0]["provenance"].startswith(f"chat turn {turn}, ")
    workspace.acceptMemorySuggestion(staged["id"], "")
    why = workspace.explainMemory("user.city")
    assert why["taskId"] == task and "You said: “Remember that I live in Leeds.”" in why["text"], why


def test_interrupted_work_is_listed_and_only_a_safe_sync_resumes(window, qapp, tmp_path):
    state, workspace = window.ctx.state, window.workspace
    task = state.create("admin", "Plan the garden")
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "note.md").write_text("# Maple\nMaples turn red in autumn.", encoding="utf-8")
    journal = RunJournal(state)
    journal.begin_run(run_id="a", turn_id="a", kind="turn", task_id=task, resumable=False, idempotent=False)
    journal.begin_run(run_id="b", turn_id="b", kind="knowledge_sync", resumable=True, idempotent=True,
                      checkpoint={"folder": str(docs), "add": True})
    workspace.refreshTasks()
    window.ctx.adapter.recover_on_startup()
    rows = {row["runId"]: row for row in workspace.interruptedRuns}
    assert rows["a"]["title"] == "Reply: Plan the garden" and not rows["a"]["canResume"]
    assert rows["b"]["canResume"]
    workspace.resumeInterruptedRun("b")
    until(qapp, lambda: workspace.knowledgeDocCount == 1)
    assert [row["runId"] for row in workspace.interruptedRuns] == ["a"]
    workspace.dismissInterruptedRun("a")
    assert workspace.interruptedRuns == []


def run_jarvis(window, tmp_path, *arguments):
    """Run the real command line in its own process, on the window's database and model."""
    base = Path("jarvis.toml").read_text(encoding="utf-8")
    base = base.replace('state_dir = ".jarvis"', f'state_dir = "{(tmp_path / "state").as_posix()}"')
    base = base.replace("http://127.0.0.1:8080", window.ctx.config.endpoints["llama"].url)
    (tmp_path / "jarvis.toml").write_text(base, encoding="utf-8")
    environment = {key: value for key, value in os.environ.items() if key != "FASTMAIL_MCP_TOKEN"}
    return subprocess.run([sys.executable, "-m", "jarvis", "--config", str(tmp_path / "jarvis.toml"), *arguments],
                          capture_output=True, encoding="utf-8", env=environment, timeout=120)


def test_an_edit_proposed_by_another_process_is_approved_in_the_window(window, qapp, tmp_path):
    project = tmp_path / "project"
    make_project(project)
    queue = iter([*ACTIONS, plan(), *ACTIONS, plan()])
    window.reply = lambda messages: json.dumps(next(queue))
    window.ctx.adapter.follow_events(0.05)
    workspace = window.workspace

    def waiting():
        return [item for item in workspace.approvals if item["status"] == "pending"]

    for approve in (False, True):
        done = run_jarvis(window, tmp_path, "exec", "--workspace", str(project), GOAL)
        assert done.returncode == 3, done.stderr
        until(qapp, lambda: len(waiting()) == 1)
        assert not window.session.app_state.isStreaming and texts(window) == []
        assert '+DISPLAY_LABEL = "Maple"' in waiting()[0]["details"]
        assert "approval in Artifacts" in window.session.app_state.bannerText
        (workspace.approveRequest if approve else workspace.rejectRequest)(waiting()[0]["requestId"])
        settle(window, qapp)
        assert waiting() == []
        expected = EXPECTED if approve else BASE
        assert {name: (project / name).read_text(encoding="utf-8") for name in BASE} == expected
    assert "DISPLAY_LABEL" in workspace.codeEditResult
    assert window.ctx.adapter.controller.journal.waiting_permissions() == []


def test_a_reply_cut_off_by_a_crash_is_resumed_in_its_chat(window, qapp):
    state, workspace = window.ctx.state, window.workspace
    task = state.create("admin", "Plan the garden")
    RunJournal(state).begin_run(
        run_id="a", turn_id="a", kind="turn", task_id=task, resumable=True, durable=True,
        checkpoint={"request": {"prompt": "Which tree?", "mode": "fast", "online": False, "evidence_query": None,
                                "tool_mode": None, "after": state.last_turn_id(task)}})
    window.ctx.adapter.recover_on_startup()
    assert [row["canResume"] for row in workspace.interruptedRuns] == [True]
    window.reply = lambda messages: "A maple."
    workspace.resumeInterruptedRun("a")
    settle(window, qapp)
    assert texts(window) == ["Which tree?", "A maple."]
    assert [row["final_text"] for row in state.history(task)] == ["A maple."]
    assert workspace.interruptedRuns == []


def test_diagnostics_report_leaves_out_chat_text(window, qapp, tmp_path):
    send(window, qapp, "The secret maple recipe")
    target = tmp_path / "report.zip"
    window.workspace.exportDiagnostics(str(target))
    with zipfile.ZipFile(target) as archive:
        content = b"".join(archive.read(name) for name in archive.namelist())
    assert b"secret maple recipe" not in content
    assert "Saved report.zip" in window.session.app_state.bannerText


def test_capture_takes_the_chosen_target_and_asks_the_typed_question(window, qapp, monkeypatch):
    asked = []

    class FakeDesktop:
        def grab(self, request):
            asked.append(request)
            return Frame("pixels", Rect(0, 0, 10, 10), request.target, False)

    def review(task_id, text, capture, **_kwargs):
        asked.append((text, capture.pixels))
        return SimpleNamespace(text="A blue button.", canceled=False)

    monkeypatch.setattr("jarvis.screen_capture.DesktopCapture", FakeDesktop)
    monkeypatch.setattr(window.ctx.turns, "review_screen", review)
    window.composer.setText("What does the button say?")
    window.overlay.captureScreen("monitor", 2)
    until(qapp, lambda: len(asked) == 2)
    settle(window, qapp)
    assert (asked[0].target, asked[0].monitor) == ("monitor", 2)
    assert asked[1] == ("What does the button say?", "pixels")
    assert texts(window) == ["What does the button say?", "A blue button."]
    assert window.composer.text == ""


def test_capture_reads_controls_before_jarvis_returns_and_survives_a_covered_window(window, qapp, monkeypatch):
    tree = SimpleNamespace(bounds=Rect(0, 0, 10, 10), usable=lambda: True)
    frames, polls = [], []

    class Covered:
        def grab(self, request):
            raise ToolError("occluded", "Another window covers the requested area.")

    class Pending:
        @property
        def done(self):
            polls.append(window.overlay._capture_waiting)
            return len(polls) > 2

        def wait(self):
            return tree

    def review(task_id, text, capture, **_kwargs):
        frames.append((text, capture))
        return SimpleNamespace(text="A form.", canceled=False)

    monkeypatch.setattr("jarvis.screen_capture.DesktopCapture", Covered)
    monkeypatch.setattr("jarvis.screen_uia.start_read", lambda *_args, **_kwargs: Pending())
    monkeypatch.setattr(window.ctx.turns, "review_screen", review)
    window.overlay.captureScreen("foreground", 0)
    until(qapp, lambda: texts(window)[-1:] == ["A form."])
    settle(window, qapp)
    assert polls == [True, True, True]
    text, frame = frames[0]
    assert (text, frame.pixels, frame.tree) == ("What is on the screen?", None, tree)

    # With no controls either, the reason is shown and nothing is asked.
    tree.usable = lambda: False
    window.overlay.captureScreen("foreground", 0)
    until(qapp, lambda: "covers the requested area" in window.session.app_state.bannerText)
    assert len(frames) == 1 and not window.overlay._capture_waiting

    # Jarvis hides itself first, so even a bug in the capture must bring it back.
    def broken(*_args):
        raise AttributeError("bug")

    shown = []
    hidden = SimpleNamespace(isVisible=lambda: True, setVisible=shown.append, requestActivate=lambda: None)
    monkeypatch.setattr(Covered, "grab", broken)
    monkeypatch.setattr(window.overlay, "_window", hidden)
    window.overlay.captureScreen("foreground", 0)
    until(qapp, lambda: shown == [False, True])
    assert "failed unexpectedly" in window.session.app_state.bannerText


class FakeVoice:
    """Records what the window asks the voice service to do."""

    def __init__(self):
        self.active, self.wake_task, self.muted = None, None, False
        self.microphone = SimpleNamespace(device=None, refresh_devices=lambda: None)
        self.output = SimpleNamespace(device=None)

    def set_input_device(self, device):
        self.microphone.device = device
        return True, ""

    def set_output_device(self, device):
        self.output.device = device
        return True, ""

    def set_muted(self, muted):
        self.muted = muted
        return muted

    def set_wake(self, task_id):
        self.wake_task = task_id

    def replay_last(self):
        return False

    def stop(self, **_kwargs):
        pass


def devices(kind=None):
    found = [("USB Mic", "input"), ("Headset", "output"), ("Desk Speakers", "output")]
    return [SimpleNamespace(name=name, kind=k, hostapi="Windows WASAPI") for name, k in found if kind in (None, k)]


def test_voice_settings_reach_the_service_and_devices_are_remembered(window, monkeypatch):
    monkeypatch.setattr("jarvis.voice_devices.list_audio_devices", devices)
    overlay, voice = window.overlay, window.ctx.attach_voice(FakeVoice())
    overlay.refreshVoiceSettings()
    assert [d["label"] for d in overlay.outputDevices] == ["Windows default", "Headset", "Desk Speakers"]
    overlay.selectVoiceDevice("output", "Headset, Windows WASAPI")
    assert voice.output.device == "Headset, Windows WASAPI"
    assert [d["selected"] for d in overlay.outputDevices] == [False, True, False]
    overlay.toggleMute()
    assert voice.muted and overlay.voiceMuted

    # A later session applies the saved speaker, and skips a microphone that is gone.
    layout = window.session.app_state.window_layout
    layout.update({"voice_input_device": "Old Mic, Windows WASAPI"})
    overlay._saved_devices_applied = False
    later = FakeVoice()
    window.ctx.voice = None
    window.ctx.attach_voice(later)
    overlay.refreshVoiceSettings()
    assert later.output.device == "Headset, Windows WASAPI" and later.microphone.device is None


def test_hey_jarvis_follows_the_open_chat_and_stops_when_it_is_deleted(window):
    voice, chat, overlay = window.ctx.attach_voice(FakeVoice()), window.chat, window.overlay
    overlay.setWakeEnabled(True)
    first = chat.activeTaskId
    assert voice.wake_task == first
    chat.startNewConversation()
    assert voice.wake_task == first
    second = chat.ensure_active_task("Another chat")
    assert voice.wake_task == second
    assert chat.deleteConversation(second)
    assert voice.wake_task is None and not overlay.wakeEnabled


def test_hey_jarvis_says_why_it_stopped(window, qapp):
    from jarvis.config import JarvisError
    from jarvis.voice import Voice

    class NoWake:
        def reset(self):
            raise JarvisError("Install requirements-wake.txt before enabling Hey Jarvis.")

    voice = Voice(window.ctx.turns, SimpleNamespace(device=None), None, None, SimpleNamespace(device=None), wake=NoWake())
    window.ctx.attach_voice(voice)
    try:
        window.overlay.setWakeEnabled(True)
        until(qapp, lambda: not window.overlay.wakeEnabled)
        assert "requirements-wake.txt" in window.session.app_state.bannerText
    finally:
        voice.close()


def test_sleep_and_wake_are_each_reported_once():
    seen = []
    events = PowerEventFilter(lambda: seen.append("sleep"), lambda: seen.append("wake"))
    for event in (PBT_APMRESUMEAUTOMATIC, PBT_APMSUSPEND, PBT_APMSUSPEND, PBT_APMRESUMEAUTOMATIC,
                  PBT_APMRESUMEAUTOMATIC):
        events.handle(event)
    assert seen == ["sleep", "wake"]


class WindowControlMatchingTests(unittest.TestCase):
    def _controller_with_windows(self, specs):
        """Build a WindowControl backed by fake desktop windows: [(handle, title, class_name, program), ...]."""
        from jarvis.window_control import WindowControl

        by_handle = {handle: (title, cls, program) for handle, title, cls, program in specs}

        class FakeUser:
            def IsWindowVisible(self, _handle):
                return True

            def GetClassNameW(self, handle, buf, _size):
                buf.value = by_handle[handle][1]
                return len(buf.value)

            def GetWindowLongW(self, _handle, _index):
                return 0

            def GetWindowThreadProcessId(self, handle, pid_ptr):
                pid_ptr._obj.value = handle
                return 1

        class FakeDesktop:
            user = FakeUser()

            def windows(self):
                return [handle for handle, *_ in specs]

            def dwm(self, _handle, _attr, cloaked_ptr, _size):
                cloaked_ptr._obj.value = 0
                return 0

            def title(self, handle):
                return by_handle[handle][0]

        ctrl = WindowControl(list_apps=lambda: {})
        ctrl.desktop = FakeDesktop()
        ctrl._program = lambda pid: by_handle.get(pid, ("", "", ""))[2]
        return ctrl

    def test_multi_profile_chrome_and_edge_window_matching(self):
        from jarvis.window_control import window_app_candidates

        ctrl = self._controller_with_windows([
            (10, "Docs - Google Chrome - Notepad", "Notepad", "notepad"),
            (11, "Page - Google Chrome - Work", "Chrome_WidgetWin_1", ""),
            (12, "Portal - Microsoft Edge - Work", "Chrome_WidgetWin_1", ""),
            (13, "Inbox - Personal - Microsoft\u200b Edge", "Chrome_WidgetWin_1", "msedge"),
            (14, "Spec - Google Chrome (Personal)", "Chrome_WidgetWin_1", ""),
        ])
        self.assertEqual(ctrl.find_window("Notepad"), 10)
        self.assertEqual(ctrl.find_window("Chrome"), 11)
        self.assertEqual(ctrl.find_window("Google Chrome"), 11)
        self.assertEqual(ctrl.find_window("Chrome Work"), 11)
        self.assertEqual(ctrl.find_window("Edge"), 12)
        self.assertEqual(ctrl.find_window("Microsoft Edge"), 12)
        self.assertEqual(ctrl.find_window("Edge Work"), 12)
        # Profile names and page titles must not match as standalone app names.
        self.assertIsNone(ctrl.find_window("Work"))
        self.assertIsNone(ctrl.find_window("Page"))
        self.assertIsNone(ctrl.find_window(""))
        # Notepad editing a file mentioning Google Chrome must not match Chrome.
        self.assertNotIn(("chrome",), window_app_candidates("Google Chrome - Notepad", "notepad"))
        self.assertNotIn(("chrome",), window_app_candidates("Docs - Google Chrome - Notepad", "notepad"))
        # Process stem msedge maps to Edge even with unusual title.
        self.assertIn(("edge",), window_app_candidates("Dashboard", "msedge"))


def test_a_list_of_file_changes_is_open_on_its_card(window, qapp, tmp_path):
    from jarvis.taint import ConfirmRequest

    lines = "\n".join(f"Move  Downloads/{number}.txt  →  Documents/{number}.txt" for number in range(120))
    controller, answers = window.ctx.adapter.controller, []
    task = window.ctx.state.create("admin", "Files")

    def work(handle, emitter):
        emitter.run_started(kind="turn", task_id=task, prompt="Move them")
        answers.append(controller._untrusted_write_approval(emitter, task)(
            ConfirmRequest("change_files", "Move 120 files", lines, (), handle.cancel, lines)))
        emitter.run_completed(status="completed", text="Done")

    controller._launch("turn", work)
    until(qapp, lambda: window.workspace.pendingApprovalCount)
    card = window.workspace.approvals[0]
    assert card["expanded"] and "Downloads/119.txt" in card["details"]
    window.workspace.approveRequest(card["requestId"])
    until(qapp, lambda: answers)
    assert answers == [True]
