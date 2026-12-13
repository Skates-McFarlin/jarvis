"""Editing what waits for approval, and messages sent to a run while it works."""

from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import sys
import threading
from types import SimpleNamespace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtQuick import QQuickItem
from PySide6.QtTest import QTest

from jarvis import artifacts
from jarvis.config import Config
from jarvis.lists import read_table, write_table
from jarvis.memory import Memory
from jarvis.persistence import DEFAULT_SQLITE_MIGRATIONS, migrate_sqlite
from jarvis.recovery import RunJournal
from jarvis.run_store import LocalSteps
from jarvis.state import State
from jarvis.steering import MAX_BYTES, Redirected, Steering
from jarvis.taint import Approval
from jarvis.tool_flow import ToolFlow
from jarvis.tool_schema import EmailDraftCreate, ToolError
from jarvis.turns import Turns
from jarvis.workspace import Create, Edit, Preview
from tests.test_durable_runs import DurableRunCase
from tests.test_fastmail_mcp import _MockFastmailState, _start_mock_mcp, _StubRuntime
from tests.test_window_features import qapp, settle, texts, until, window  # noqa: F401 (fixtures)
from tests.test_workspace import ACTIONS, BASE, EXPECTED, GOAL, make_project, plan

windows_only = pytest.mark.skipif(sys.platform != "win32", reason="Windows workspace file scope")


# -- The objects -------------------------------------------------------------


def test_changes_are_checked_before_anything_is_approved():
    drafts = [EmailDraftCreate(to=[f"{name}@example.com"], subject="Hello", body="Text", format="text")
              for name in ("ada", "bob")]
    batch = artifacts.emails(drafts)
    kept = artifacts.revise_drafts(drafts, {"left_out": [0], "edits": {"1": {"to": "bo@example.com; c@example.com"}}})
    assert list(kept) == [1] and kept[1].to == ["bo@example.com", "c@example.com"] and kept[1].body == "Text"
    for changes, problem in (({"left_out": [0, 1]}, "Nothing is selected"),
                             ({"edits": {"0": {"to": "not an address"}}}, "Email 1: check the to field"),
                             ({"edits": {"5": {"to": "a@example.com"}}}, "do not match"),
                             ({"edits": {"0": {"format": "html"}}}, "cannot be changed")):
        with pytest.raises(ToolError, match=problem):
            artifacts.revise(batch, changes)
    fixed = artifacts.table("contacts.csv", ["email"], [{"email": "a@example.com"}, {"email": "b@example.com"}],
                            editable=False)
    with pytest.raises(ToolError, match="cannot be changed"):
        artifacts.revise(fixed, {"edits": {"0": {"email": "c@example.com"}}})
    assert list(artifacts.revise(fixed, {"left_out": [1]})) == [0]


def test_an_edited_diff_keeps_line_endings_and_drops_what_was_left_out():
    base = "﻿one\r\ntwo\r\n".encode("utf-8")
    preview = Preview("Change it.", (
        Edit("a.py", base, base.replace(b"two", b"2")),
        Edit("b.py", b"x\n", b"y\n")), False, (), creates=(Create("c.py", b"new\n"),))
    shown = preview.artifact("folder")
    assert [item["change"] for item in shown["items"]] == ["edit", "edit", "create"]
    assert "\r" not in shown["items"][0]["after"]
    after = shown["items"][0]["after"].replace("2", "deux")
    revised = preview.revised({"left_out": [2], "edits": {"0": {"after": after}, "1": {"after": "x\n"}}})
    assert [(item.path, item.patched) for item in revised.edits] == [("a.py", base.replace(b"two", b"deux"))]
    assert revised.creates == () and preview.edits[0].patched == base.replace(b"two", b"2")


def test_an_older_database_gains_the_new_approval_columns(tmp_path):
    path = tmp_path / "old.sqlite3"

    def columns():
        with closing(sqlite3.connect(path)) as db:
            return {row[1] for row in db.execute("PRAGMA table_info(permission_records)")}

    migrate_sqlite(path, migrations=[step for step in DEFAULT_SQLITE_MIGRATIONS if step.version < 4], target_version=3)
    with closing(sqlite3.connect(path)) as db:
        db.execute("INSERT INTO permission_records(request_id, project, run_id, tool, summary, decision) "
                   "VALUES('r', 'p', 'run', 'draft_create', 'Save it', 'pending')")
        db.commit()
    assert "artifact" not in columns()
    migrate_sqlite(path)
    assert {"artifact", "changes"} <= columns()
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT summary, artifact FROM permission_records").fetchall() == [("Save it", None)]


# -- Lists and drafts through the tools ----------------------------------------


@pytest.fixture()
def flow(tmp_path):
    mailbox = _MockFastmailState()
    server, url = _start_mock_mcp(mailbox)
    base = Path("jarvis.toml").read_text(encoding="utf-8")
    (tmp_path / "jarvis.toml").write_text(
        f'{base}\n[tools.fastmail]\nurl = "{url}"\ntoken = "test-secret-token"\n', encoding="utf-8")
    config = Config.load(tmp_path / "jarvis.toml")
    state = State(config.state_dir / "state.db", config.project)
    asked, answers = [], []
    box = SimpleNamespace(config=config, state=state, mailbox=mailbox, asked=asked, answers=answers,
                          task=state.create("admin", "Outreach"))
    box.flow = ToolFlow(config, state, _StubRuntime("{}"),
                        confirm=lambda request: asked.append(request) or (answers.pop(0) if answers else True))
    yield box
    server.shutdown()
    server.server_close()


def test_rows_edited_before_approval_are_what_is_saved(flow):
    root = flow.flow.draft_root
    write_table(root, "clinics.csv", ["organization", "email"], [
        {"organization": name, "email": f"info@{name.lower()}.example"} for name in ("Alder", "Birch", "Cedar")])
    write_table(root, "seen.csv", ["email"], [{"email": "other@example.com"}])
    flow.answers.append(Approval({"left_out": [0], "edits": {"2": {"organization": "Cedar Clinic"}}}))
    receipt = flow.flow.direct(flow.task, "list_compare", json.dumps(
        {"file": "clinics.csv", "other": "seen.csv", "keep": "non_matches"}), None)
    assert [item["organization"] for item in flow.asked[0].artifact["items"]] == ["Alder", "Birch", "Cedar"]
    assert [row["organization"] for row in read_table(root, receipt.target).rows] == ["Birch", "Cedar Clinic"]
    assert "Saved 2 rows" in receipt.display_text()
    assert "You left out 1 row and changed 1 row." in receipt.display_text()


def test_edited_drafts_reach_fastmail_once_and_the_rest_can_follow(flow):
    root = flow.flow.draft_root
    write_table(root, "mail.csv", ["email", "subject", "body", "status"], [
        {"email": f"{name}@example.com", "subject": "Hello", "body": f"For {name}", "status": "written"}
        for name in ("ada", "bob")])

    def sent():
        return [call["body"]["params"]["arguments"] for call in flow.mailbox.calls
                if call["body"]["method"] == "tools/call" and call["body"]["params"]["name"] == "draft_email"]

    flow.answers.append(Approval({"left_out": [1], "edits": {"0": {"subject": "Hi Ada"}}}))
    first = flow.flow.direct(flow.task, "list_email_drafts", '{"file":"mail.csv"}', None)
    assert "Created 1 draft" in first.display_text()
    assert [item["subject"] for item in sent()] == ["Hi Ada"]
    # The edited draft counts as saved, so only the one that was left out is offered again.
    flow.flow.direct(flow.task, "list_email_drafts", '{"file":"mail.csv"}', None)
    assert [item["to"] for item in flow.asked[1].artifact["items"]] == ["bob@example.com"]
    assert [item["subject"] for item in sent()] == ["Hi Ada", "Hello"]


# -- Steering ------------------------------------------------------------------


def test_the_inbox_gives_each_message_once():
    inbox = Steering()
    assert inbox.add("a", "shorter") and inbox.add("b", "find ferries") and not inbox.add("c", "x" * (MAX_BYTES + 1))
    assert inbox.take(lambda text: "ferries" not in text) == [("a", "shorter")]
    assert not inbox.remove("a") and inbox.pending() and inbox.remove("b") and not inbox.pending()


def test_directions_change_the_emails_that_are_not_written_yet(flow):
    root, run = flow.flow.draft_root, LocalSteps()
    Memory(flow.state).edit("product.name", "Examplia", "Test setup")
    write_table(root, "clinics.csv", ["email"], [{"email": f"{name}@example.com"} for name in ("ada", "bob", "cy")])
    systems, taken = [], []
    run.steering.on_taken = taken.extend

    class Writer(_StubRuntime):
        def generate(self, messages, *args, **kwargs):
            systems.append(messages[0]["content"])
            if len(systems) == 1:
                run.steering.add("m1", "Mention the free trial")
                run.steering.add("m2", "Search the web for ferry times")
            return super().generate(messages, *args, **kwargs)

    flow.flow.runtime = Writer(json.dumps({"subject": "A short exercise", "body": "Examplia has an exercise.",
                                           "citations": ["C1", "C2", "M1"]}))
    flow.flow.run = run
    receipt = flow.flow.direct(flow.task, "list_write_emails", '{"file":"clinics.csv"}', None)
    assert ["free trial" in text for text in systems] == [False, True, True]
    assert "from email 2 on" in receipt.display_text()
    assert taken == [("m1", "Mention the free trial")]
    assert run.steering.pending()  # It asks for something else, so the window sends it afterwards.


def scripted(config, state, replies, run):
    """A chat whose model answers in order from (messages the user sends meanwhile, reply) pairs."""
    seen = []

    class Model(_StubRuntime):
        def generate(self, messages, *args, **kwargs):
            seen.append("\n".join(item["content"] for item in messages))
            added, text = replies[len(seen) - 1]
            self.replies = [text]
            for number, item in enumerate(added):
                run.steering.add(f"{len(seen)}-{number}", item)
            return super().generate(messages, *args, **kwargs)

    return Turns(config, state, Model("")), seen


def test_a_correction_changes_the_tool_call_and_the_answer(flow):
    root, run = flow.flow.draft_root, LocalSteps()
    root.mkdir(parents=True, exist_ok=True)
    (root / "spring.md").write_text("Maples are planted in April.", encoding="utf-8")
    read = '{"action":"draft_read","arguments":{"path":"spring.md"}}'
    turns, seen = scripted(flow.config, flow.state, [
        (["Only the planting month matters"], read), ([], read), ([], "April.")], run)
    turns.ask(flow.task, "Read drafts/spring.md", "fast", run=run)
    assert len(seen) == 3 and "planting month" not in seen[0]
    assert "planting month" in seen[1] and "planting month" in seen[2]
    saved = flow.state.history(flow.task)[-1]
    assert saved["user_text"] == "Read drafts/spring.md\n\nOnly the planting month matters"


def test_a_message_that_needs_its_own_tool_ends_the_turn_after_the_current_one(flow, monkeypatch):
    root, run = flow.flow.draft_root, LocalSteps()
    root.mkdir(parents=True, exist_ok=True)
    (root / "spring.md").write_text("Maples are planted in April.", encoding="utf-8")
    turns, seen = scripted(flow.config, flow.state,
                           [([], '{"action":"draft_read","arguments":{"path":"spring.md"}}')], run)
    execute = ToolFlow.execute

    def read_while_the_user_types(*args, **kwargs):
        receipt = execute(*args, **kwargs)
        run.steering.add("m", "Read drafts/autumn.md instead")
        return receipt

    monkeypatch.setattr(ToolFlow, "execute", read_while_the_user_types)
    with pytest.raises(Redirected) as stopped:
        turns.ask(flow.task, "Read drafts/spring.md", "fast", run=run)
    assert stopped.value.saved and len(seen) == 1 and run.steering.pending()
    assert "follow your next message" in flow.state.history(flow.task)[-1]["final_text"]


# -- A run that stops after the answer -------------------------------------------


@windows_only
class EditedResumeTests(DurableRunCase):
    def test_changes_survive_a_restart_before_they_are_applied(self):
        project = self.folder / "project"
        make_project(project)
        queue = iter([*ACTIONS, plan()])
        self.reply = lambda messages: json.dumps(next(queue))
        self.open()
        code, out, err = self.jarvis("exec", "--workspace", str(project), GOAL)
        self.assertEqual(code, 3, out + err)
        journal = RunJournal(self.state)
        request = journal.waiting_permissions()[0]
        shown = json.loads(request["artifact"])
        self.assertEqual([item["path"] for item in shown["items"]], ["settings.py", "panel.py"])
        after = shown["items"][0]["after"].replace("Maple", "Oak")
        journal.record_permission_resolved(request["request_id"], "approved",
                                           changes={"left_out": [], "edits": {"0": {"after": after}}})
        code, out, err = self.jarvis("runs", "resume", request["run_id"])
        self.assertEqual(code, 0, out + err)
        self.assertEqual((project / "settings.py").read_text(encoding="utf-8"), 'DISPLAY_LABEL = "Oak"\n')
        with self.state.transaction("BEGIN") as db:
            row = db.execute("SELECT artifact, changes FROM permission_records").fetchone()
            self.assertEqual(tuple(row), (None, None))  # A finished run keeps no copy of the code.


# -- The window ------------------------------------------------------------------


def start_edit(window, qapp, tmp_path, replies):
    project = tmp_path / "project"
    make_project(project)
    window.seen = []

    def reply(messages):
        window.seen.append(json.loads(messages[-1]["content"]))
        return json.dumps(next(replies))

    window.reply = reply
    window.workspace.setCodeFolder(str(project))
    assert window.workspace.startCodeEdit(GOAL)
    return project


@windows_only
def test_a_diff_is_edited_in_the_pane_and_applied_as_edited(window, qapp, tmp_path):
    project = start_edit(window, qapp, tmp_path, iter([*ACTIONS, plan()]))
    pane, app_state = window.session.artifact_vm, window.session.app_state
    until(qapp, lambda: pane.isOpen)
    assert app_state.drawerOpen and app_state.activeWorkspaceTab == "artifacts"
    assert pane.current["kind"] == "diff" and "Project checks" in pane.current["details"]
    assert pane.selectionLabel == "2 files" and not pane.hasChanges
    model = pane.items
    roles = {bytes(name).decode(): role for role, name in model.roleNames().items()}
    after = model.data(model.index(0, 0), roles["fields"])["after"]
    pane.editField(0, "after", after.replace("Maple", "Oak"))
    assert '+DISPLAY_LABEL = "Oak"' in model.data(model.index(0, 0), roles["diffText"])
    assert pane.selectionLabel == "2 files · 1 edited"
    pane.setAllIncluded(False)
    pane.approve()
    assert "Nothing is selected" in app_state.bannerText and pane.current["status"] == "pending"
    pane.setAllIncluded(True)
    # Going back to the list keeps the changes.
    request = pane.current["id"]
    pane.close()
    pane.open(request)
    assert pane.hasChanges
    pane.approve()
    until(qapp, lambda: not window.workspace.codeEditActive, 30)
    assert (project / "settings.py").read_text() == 'DISPLAY_LABEL = "Oak"\n'
    assert (project / "panel.py").read_text() == EXPECTED["panel.py"]
    assert not pane.isOpen and '+DISPLAY_LABEL = "Oak"' in window.workspace.codeEditResult


@windows_only
def test_enter_replaces_a_proposal_that_waits_for_approval(window, qapp, tmp_path):
    oak = plan()
    oak["arguments"]["edits"][0]["after"] = 'DISPLAY_LABEL = "Oak"\n'
    project = start_edit(window, qapp, tmp_path, iter([*ACTIONS, plan(), oak]))
    pane = window.session.artifact_vm
    until(qapp, lambda: pane.isOpen)
    first = pane.current["id"]
    window.composer.setText("Use Oak as the value")
    window.composer.send()
    assert [(entry["text"], entry["kind"]) for entry in window.composer.queue] == [("Use Oak as the value", "redirect")]
    until(qapp, lambda: pane.isOpen and pane.current["id"] != first and pane.current["status"] == "pending")
    assert window.composer.queue == [] and texts(window) == []
    assert window.seen[-1]["user_updates"] == ["Use Oak as the value"]
    assert "instead of approving it" in str(window.seen[-1]["recent_tool_results"])
    assert [entry["status"] for entry in window.workspace.approvals] == ["pending", "canceled"]
    assert (project / "settings.py").read_text() == BASE["settings.py"]
    pane.approve()
    until(qapp, lambda: not window.workspace.codeEditActive, 30)
    assert (project / "settings.py").read_text() == 'DISPLAY_LABEL = "Oak"\n'


@windows_only
def test_enter_reaches_the_next_step_of_a_code_edit(window, qapp, tmp_path):
    reading, go = threading.Event(), threading.Event()

    def replies():
        for number, action in enumerate([*ACTIONS, plan()]):
            if number == 1:
                reading.set()
                go.wait(10)
            yield action

    start_edit(window, qapp, tmp_path, replies())
    until(qapp, reading.is_set)
    window.composer.setText("Leave comments alone")
    window.composer.send()
    go.set()
    until(qapp, lambda: window.session.artifact_vm.isOpen)
    assert ["user_updates" in payload for payload in window.seen] == [False, False, True, True, True]
    window.session.artifact_vm.reject()
    until(qapp, lambda: not window.workspace.codeEditActive)


def held_reply(window):
    """Make the first reply wait until the test lets it go."""
    started, go, asked = threading.Event(), threading.Event(), []

    def reply(messages):
        asked.append(messages[-1]["content"])
        if len(asked) == 1:
            started.set()
            go.wait(10)
        return f"reply {len(asked)}"

    window.reply = reply
    return started, go, asked


def test_messages_sent_during_a_reply_follow_it_in_order(window, qapp):
    started, go, asked = held_reply(window)
    composer = window.composer
    composer.setText("Tell me about maples")
    composer.send()
    until(qapp, started.is_set)
    until(qapp, lambda: composer.isBusy)
    window.session.show()
    field = window.session.root_window.findChild(QQuickItem, "composerInput")
    assert "Alt+Enter" in field.property("placeholderText")
    field.forceActiveFocus()
    until(qapp, lambda: field.property("activeFocus"))
    composer.setText("And about birches")
    QTest.keyClick(window.session.root_window, Qt.Key.Key_Return, Qt.KeyboardModifier.AltModifier)
    composer.setText("Only the red ones")
    QTest.keyClick(window.session.root_window, Qt.Key.Key_Return)
    composer.setText("Never mind this")
    composer.sendAfter()
    assert [entry["kind"] for entry in composer.queue] == ["follow_up", "redirect", "follow_up"]
    composer.removeQueued(composer.queue[2]["id"])
    assert texts(window)[0] == "Tell me about maples" and composer.text == ""
    go.set()
    until(qapp, lambda: len(texts(window)) == 6 and not composer.queue)
    settle(window, qapp)
    assert texts(window) == ["Tell me about maples", "reply 1", "Only the red ones", "reply 2",
                             "And about birches", "reply 3"]


def test_stopping_gives_waiting_messages_back(window, qapp):
    started, go, asked = held_reply(window)
    composer = window.composer
    composer.setText("Tell me about maples")
    composer.send()
    until(qapp, started.is_set)
    for text in ("Only the red ones", "And about birches"):
        composer.setText(text)
        composer.send()
    composer.editQueued(composer.queue[1]["id"])
    assert composer.text == "And about birches" and len(composer.queue) == 1
    composer.cancel()
    go.set()
    settle(window, qapp)
    assert composer.queue == [] and composer.text == "Only the red ones\n\nAnd about birches"
    assert len(asked) == 1


def test_a_waiting_message_goes_to_the_chat_it_was_typed_in(window, qapp):
    started, go, _ = held_reply(window)
    composer = window.composer
    composer.setText("Tell me about maples")
    composer.send()
    until(qapp, started.is_set)
    composer.setText("And about birches")
    composer.sendAfter()
    first = window.chat.activeTaskId
    window.chat.startNewConversation()
    go.set()
    until(qapp, lambda: not composer.queue and len(window.ctx.state.history(first)) == 2)
    settle(window, qapp)
    assert [turn["user_text"] for turn in window.ctx.state.history(first)] == ["Tell me about maples",
                                                                               "And about birches"]
    assert "And about birches" not in texts(window)


def test_a_list_is_edited_before_and_after_it_is_saved(window, qapp):
    pane = window.session.artifact_vm
    flow = ToolFlow(window.ctx.config, window.ctx.state, None)
    write_table(flow.draft_root, "clinics.csv", ["organization", "email"], [
        {"organization": name, "email": f"info@{name.lower()}.example"} for name in ("Alder", "Birch", "Cedar")])
    write_table(flow.draft_root, "seen.csv", ["email"], [{"email": "other@example.com"}])
    task = window.ctx.state.create("admin", "Outreach")
    window.ctx.adapter.submit_tool_action(flow, task, "list_compare", json.dumps(
        {"file": "clinics.csv", "other": "seen.csv", "keep": "non_matches"}))
    # The risk check may ask about the tool itself before the list exists.
    until(qapp, lambda: pane.isOpen or window.workspace.pendingApprovalCount)
    if not pane.isOpen:
        window.workspace.approveRequest(window.workspace.approvals[0]["requestId"])
    until(qapp, lambda: pane.isOpen)
    assert pane.current["kind"] == "table" and pane.selectionLabel == "3 rows"
    pane.setIncluded(0, False)
    pane.editField(1, "organization", "Birch Clinic")
    assert pane.selectionLabel == "2 of 3 rows · 1 edited"
    pane.approve()
    until(qapp, lambda: pane.current.get("status") == "saved")
    name = pane.current["title"]
    assert [row["organization"] for row in read_table(flow.draft_root, name).rows] == ["Birch Clinic", "Cedar"]
    assert pane.entries[-1]["id"] == f"file:{name}"
    pane.editField(1, "email", "new@cedar.example")
    pane.saveFile()
    assert read_table(flow.draft_root, name).rows[1]["email"] == "new@cedar.example"
    # A file that changed meanwhile is never overwritten.
    pane.editField(0, "email", "lost@birch.example")
    write_table(flow.draft_root, name, ["organization", "email"], [{"organization": "X", "email": "x@example.com"}],
                overwrite=True)
    pane.saveFile()
    assert "changed since you opened it" in window.session.app_state.bannerText
    assert read_table(flow.draft_root, name).rows[0]["organization"] == "X"


def test_chat_cards_with_an_artifact_only_link_to_the_pane(window, qapp):
    controller, pane = window.ctx.adapter.controller, window.session.artifact_vm
    drafts = [EmailDraftCreate(to=["ada@example.com"], subject="Hello", body="Text", format="text")]
    decisions = []

    def work(_handle, emitter, _permissions):
        emitter.run_started(kind="turn", prompt="Draft it")
        decisions.append(controller._ask_approval(
            emitter, tool="email_draft_create", summary="Save 1 draft", details="Why.\n\nTo: ada@example.com",
            task_id=None, durable=False, cancel=_handle.cancel, artifact=artifacts.emails(drafts)))
        emitter.run_completed(text="Done.")

    window.ctx.adapter.submit_custom(work, kind="turn")
    until(qapp, lambda: pane.isOpen)
    assert pane.current["details"] == "Why."
    model = window.chat.transcriptModel
    card = model.data(model.index(0, 0), model.PermissionRole)
    assert card["hasArtifact"] and card["fileChanges"] == []
    pane.editField(0, "body", "Better text")
    pane.approve()
    until(qapp, lambda: bool(decisions))
    settle(window, qapp)
    assert decisions[0].approved and decisions[0].changes == {"left_out": [], "edits": {"0": {"body": "Better text"}}}


def test_typing_in_a_draft_and_resetting_it(window, qapp):
    controller, pane = window.ctx.adapter.controller, window.session.artifact_vm
    drafts = [EmailDraftCreate(to=["ada@example.com"], subject="Hello", body="Text", format="text")]

    def work(handle, emitter, _permissions):
        emitter.run_started(kind="turn", prompt="Draft it")
        controller._ask_approval(emitter, tool="email_draft_create", summary="Save 1 draft", details="Why.",
                                 task_id=None, durable=False, cancel=handle.cancel, artifact=artifacts.emails(drafts))
        emitter.run_completed(text="Done.")

    window.ctx.adapter.submit_custom(work, kind="turn")
    until(qapp, lambda: pane.isOpen)
    window.session.show()
    root = window.session.root_window

    def items(parent):
        for child in parent.childItems():
            yield child
            yield from items(child)

    def shown(text):
        return [child for child in items(root.contentItem())
                if child.property("readOnly") is False and child.property("text") == text]

    until(qapp, lambda: shown("Hello") and shown("Text"))
    for field, key, typed in ((shown("Hello")[0], Qt.Key.Key_1, "Hello1"), (shown("Text")[0], Qt.Key.Key_2, "Text2")):
        field.forceActiveFocus()
        until(qapp, lambda: field.property("activeFocus"))
        field.setProperty("cursorPosition", len(typed) - 1)
        QTest.keyClick(root, key)
        assert field.property("text") == typed and field.property("cursorPosition") == len(typed)
    assert pane._changes() == {"left_out": [], "edits": {"0": {"subject": "Hello1", "body": "Text2"}}}
    # Leaving the draft out and back in keeps the text; Reset brings the first version back.
    pane.setIncluded(0, False)
    pane.setIncluded(0, True)
    until(qapp, lambda: shown("Hello1") and shown("Text2"))
    pane.reset()
    until(qapp, lambda: shown("Hello") and shown("Text"))
    assert not pane.hasChanges
    pane.reject()
    settle(window, qapp)
