"""Plan mode: Jarvis only reads until the user approves a plan, and then does exactly what the plan says."""

import json
import os
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtQuick import QQuickItem

from jarvis import artifacts, runtime
from jarvis.config import Config, Endpoint, Mode
from jarvis.lists import read_table, write_table
from jarvis.memory import Memory
from jarvis.plan_mode import MAX_STEPS, PlanRun, research_schema
from jarvis.recovery import RunJournal
from jarvis.run_store import ApprovalPending, LocalSteps
from jarvis.state import State
from jarvis.taint import Approval
from jarvis.tool_flow import Receipt, ToolFlow
from jarvis.tool_schema import READ_ONLY_TOOLS, TOOLS, ToolError
from jarvis.turns import Turns
from jarvis.web_search import FixtureWeb, WebSearch
from tests.fixture_server import fixture_server
from tests.test_artifacts import flow  # noqa: F401 (fixture)
from tests.test_durable_runs import CLINICS, DurableRunCase
from tests.test_lists import WEB
from tests.test_window_features import qapp, send, settle, texts, until, window  # noqa: F401 (fixtures)

NOTE = {"purpose": "Save the note", "tool": "draft_create", "arguments": {"name": "note.md", "content": "Hello"}}
EMAIL = json.dumps({"subject": "A short exercise", "citations": ["C1", "C2", "M1"],
                    "body": "Examplia has a short exercise."})


def action(tool, /, **arguments):
    return json.dumps({"action": tool, "arguments": arguments})


def plan(*steps, summary="Do the work."):
    return action("plan", summary=summary, steps=list(steps))


def step(tool, /, **arguments):
    return {"purpose": "Do it", "tool": tool, "arguments": arguments}


class Model:
    """Answers the planner and other requests from separate scripts. The last reply repeats."""

    def __init__(self, *planner, other=EMAIL):
        self.planner, self.other, self.seen, self.others = list(planner), other, [], 0

    def generate(self, messages, *_args, on_text=None, **_options):
        from jarvis.runtime import Result
        if "Jarvis's planner" in messages[0]["content"]:
            self.seen.append(messages)
            text = self.planner.pop(0) if len(self.planner) > 1 else self.planner[0]
        else:
            self.others += 1
            text = self.other
        return Result(text=text, finish_reason="stop")


@pytest.fixture()
def planning(flow):  # noqa: F811
    """A chat in plan mode. Call ask with the model's replies."""
    flow.state.set_plan_mode(flow.task, True)
    flow.root = flow.flow.draft_root

    def confirm(request):
        flow.asked.append(request)
        answer = flow.answers.pop(0) if flow.answers else True
        return answer(request) if callable(answer) else answer

    def ask(*planner, text="Do the work", run=None, other=EMAIL, online=None):
        flow.model = Model(*planner, other=other)
        return Turns(flow.config, flow.state, flow.model).ask(
            flow.task, text, "fast", run=run or LocalSteps(), confirm=confirm, online=online)

    flow.ask = ask
    return flow


def drafts(box):
    return sorted(path.name for path in box.root.glob("*")) if box.root.exists() else []


def use_outreach(box, *rows):
    Memory(box.state).edit("product.name", "Examplia", "Test setup")
    write_table(box.root, "clinics.csv", ["email"], [{"email": address} for address in rows])


# -- Only reading ----------------------------------------------------------------


def test_no_tool_that_writes_counts_as_read_only():
    assert READ_ONLY_TOOLS <= set(TOOLS)
    assert not [name for name in READ_ONLY_TOOLS if TOOLS[name].writes]
    # These are not marked as writing, but they save files.
    assert not READ_ONLY_TOOLS & {"email_exclusions", "list_gather", "list_compare", "list_write_emails",
                                  "list_email_drafts", "workspace_plan", "workspace_check"}


def test_every_writing_tool_is_refused_in_plan_mode(planning):
    write_table(planning.root, "clinics.csv", ["email"], [{"email": CLINICS[0]}])
    before = drafts(planning)
    calls = {
        "draft_create": {"name": "note.md", "content": "Hello"}, "clipboard_write": {"text": "Hello"},
        "email_draft_create": {"to": ["a@example.com"], "subject": "Hi", "body": "Hello"}, "email_exclusions": {},
        "list_gather": {"source": "mail", "query": "donuts"},
        "list_compare": {"file": "clinics.csv", "other": "clinics.csv", "keep": "all"},
        "list_write_emails": {"file": "clinics.csv"}, "list_email_drafts": {"file": "clinics.csv"},
        "batch_run": {"summary": "Save a note.", "script": "draft_create('note.md', 'Hello')"}}
    # The workspace agent's own tools are tested in test_workspace, workspace_check's plan mode refusal too, and
    # mcp_call, which writes or only reads depending on the server's tool, in test_browser_mcp.
    # The chat's file tools have their own way in, which refuses first thing.
    file_tools = {"change_files", "undo_file_changes"}
    for name in file_tools:
        with pytest.raises(ToolError) as caught:
            planning.flow.change_files(planning.flow.attempt(planning.task, "native"), name, "{}", "")
        assert caught.value.code == "plan_mode"
    with pytest.raises(ToolError) as caught:
        planning.flow.control_app(planning.flow.attempt(planning.task, "native"), "{}", "")
    assert caught.value.code == "plan_mode"
    elsewhere = {"workspace_plan", "workspace_check", "mcp_call", "control_app"} | file_tools
    assert {name for name in TOOLS if name not in READ_ONLY_TOOLS | elsewhere} == set(calls)
    for name, arguments in calls.items():
        with pytest.raises(ToolError) as caught:
            planning.flow.direct(planning.task, name, json.dumps(arguments), None)
        assert caught.value.code in {"plan_mode", "permission_denied"}, name
    assert drafts(planning) == before and planning.mailbox.calls == [] and planning.asked == []


def test_turning_plan_mode_on_stops_a_write_that_has_started(planning):
    planning.state.set_plan_mode(planning.task, False)
    planning.flow.confirm = lambda _request: planning.state.set_plan_mode(planning.task, True) or True
    write_table(planning.root, "clinics.csv", ["email"], [{"email": CLINICS[0]}])
    write_table(planning.root, "seen.csv", ["email"], [{"email": "other@example.com"}])
    with pytest.raises(ToolError) as caught:
        planning.flow.direct(planning.task, "list_compare", json.dumps(
            {"file": "clinics.csv", "other": "seen.csv", "keep": "non_matches"}), None)
    assert caught.value.code == "plan_mode" and drafts(planning) == ["clinics.csv", "seen.csv"]


# -- Planning --------------------------------------------------------------------


def test_an_approved_plan_runs_exactly_as_shown(planning):
    seen = []

    def look(request):
        seen.append((drafts(planning), planning.state.plan_mode(planning.task)))
        return True

    planning.answers.append(look)
    receipt = planning.ask(plan(NOTE))
    assert isinstance(receipt, Receipt) and "The plan is complete (1 step)" in receipt.display_text()
    assert seen == [([], True)]  # Nothing was saved before the answer.
    request = planning.asked[0]
    assert request.tool == "plan" and request.artifact["kind"] == "plan"
    assert json.loads(request.artifact["items"][0]["arguments"]) == NOTE["arguments"]
    assert (planning.root / "note.md").read_text(encoding="utf-8").strip() == "Hello"
    assert len(planning.asked) == 1 and len(planning.model.seen) == 1 and planning.model.others == 0
    assert planning.state.plan_mode(planning.task)  # The approval was for this plan only.
    assert "The plan is complete" in planning.state.history(planning.task)[-1]["final_text"]


def test_a_rejected_plan_changes_nothing(planning):
    planning.answers.append(False)
    with pytest.raises(ToolError) as caught:
        planning.ask(plan(NOTE))
    assert caught.value.code == "confirmation_denied"
    assert drafts(planning) == [] and planning.state.plan_mode(planning.task)


def test_steps_can_be_edited_or_left_out_before_approval(planning):
    second = step("draft_create", name="second.md", content="Two")
    changed = json.dumps({"name": "note.md", "content": "Changed"})
    planning.answers.append(Approval({"left_out": [1], "edits": {"0": {"arguments": changed}}}))
    planning.ask(plan(NOTE, second))
    assert drafts(planning) == ["note.md"]
    assert (planning.root / "note.md").read_text(encoding="utf-8").strip() == "Changed"
    shown = artifacts.plan("Do it.", [NOTE])
    for bad in ('{"name":"note.md"}', "not json", '{"name":"note.md","content":"x","more":1}'):
        with pytest.raises(ToolError, match="Step 1"):
            artifacts.revise(shown, {"edits": {"0": {"arguments": bad}}})
    with pytest.raises(ToolError, match="cannot be changed"):
        artifacts.revise(shown, {"edits": {"0": {"tool": "clipboard_write"}}})


def test_new_directions_replace_the_plan(planning):
    run = LocalSteps()
    planning.answers.append(lambda _request: not run.steering.add("m", "Call it other.md"))
    other = step("draft_create", name="other.md", content="Hello")
    planning.ask(plan(NOTE), plan(other), run=run)
    assert drafts(planning) == ["other.md"] and len(planning.asked) == 2
    assert "Call it other.md" in planning.model.seen[-1][-1]["content"]


def test_the_planner_reads_first_and_cannot_write(planning):
    planning.root.mkdir(parents=True, exist_ok=True)
    (planning.root / "spring.md").write_text("Maples are planted in April.", encoding="utf-8")
    planning.ask(action("draft_read", path="spring.md"), action("draft_create", name="early.md", content="x"),
                 plan(step("clipboard_write", text="x")), plan(step("list_gather", source="mail", query="a"), NOTE),
                 plan(NOTE))
    last = planning.model.seen[-1][-1]["content"]
    assert "Maples are planted in April" in last
    assert "allows only the listed read tools" in last and "not a step tool" in last and "set save_as" in last
    assert drafts(planning) == ["note.md", "spring.md"]


def test_a_question_is_answered_without_a_plan(planning):
    planning.ask(action("answer"), text="Why do maples turn red?", other="Because of pigments.")
    assert planning.model.others >= 1 and planning.asked == [] and planning.state.plan_mode(planning.task)


def test_the_planner_gives_up_after_its_reads(planning):
    with pytest.raises(ToolError) as caught:
        planning.ask(action("draft_create", name="early.md", content="x"))
    assert caught.value.code == "no_plan" and drafts(planning) == []


class CutOffModel(Model):
    """Starts a plan and stops at the reply limit, and records each limit it was given."""

    def __init__(self):
        super().__init__('{"action":"plan","arguments":{"summary":"Write')
        self.limits = []

    def generate(self, messages, mode_name=None, mode=None, *args, **options):
        from jarvis.runtime import Result
        if "Jarvis's planner" not in messages[0]["content"]:
            return super().generate(messages, mode_name, mode, *args, **options)
        self.seen.append(messages)
        self.limits.append(mode.max_tokens)
        return Result(text=self.planner[0], finish_reason="length")


def test_a_cut_off_plan_is_written_again_with_the_room_left(planning):
    model = CutOffModel()
    with pytest.raises(ToolError) as caught:
        Turns(planning.config, planning.state, model).ask(
            planning.task, "Do the work", "fast", run=LocalSteps(), confirm=lambda _request: True)
    assert caught.value.code == "no_plan"
    short, long = model.limits[0::2], model.limits[1::2]
    assert len(set(short)) == 1 and min(long) > short[0]
    assert "Plan fewer steps" in model.seen[-1][-1]["content"]


def test_web_search_is_off_once_private_content_was_read(planning):
    transport = FixtureWeb(WEB)
    planning.root.mkdir(parents=True, exist_ok=True)
    (planning.root / "spring.md").write_text("A private note.", encoding="utf-8")
    web = WebSearch(planning.config, provider=transport, transport=transport)
    search = action("web_search", queries=["donut shops in leeds"])
    with patch("jarvis.tool_flow.WebSearch", return_value=web), patch.object(
            ToolFlow, "lookup_web", return_value=SimpleNamespace(sources=[])) as lookup:
        planning.ask(search, action("draft_read", path="spring.md"), search, plan(NOTE))
        assert lookup.call_count == 1
    assert "Web search is off after reading" in planning.model.seen[-1][-1]["content"]


# -- Carrying a plan out -----------------------------------------------------------


def test_an_outreach_plan_covers_the_whole_list(planning):
    rows = [f"info@clinic{number}.example" for number in range(12)]
    use_outreach(planning, *rows)
    receipt = planning.ask(plan(step("list_write_emails", file="clinics.csv"),
                                step("list_email_drafts", file="clinics-emails.csv")))
    assert "12 with a validated draft" in receipt.display_text()  # Ten is the most one call writes by default.
    assert [row["email"] for row in read_table(planning.root, "clinics-emails.csv").rows] == rows
    sent = [call for call in planning.mailbox.calls if call["body"]["params"].get("name") == "draft_email"]
    assert len(sent) == 12
    planning.state.complete(planning.task)


def served(planning, steps, delay, *, run, turn=180):
    """Run a plan against a model server that takes *delay* seconds for each email. Returns how many it wrote."""
    def respond(messages):
        if "Jarvis's planner" in messages[0]["content"]:
            return steps
        time.sleep(delay)
        return EMAIL

    with fixture_server(respond) as server:
        model = runtime.Llama(Endpoint(f"http://127.0.0.1:{server.server_port}", "fixture"), 30,
                              planning.config.context)
        config = replace(planning.config, timeout_seconds=turn)
        try:
            return Turns(config, planning.state, model).ask(
                planning.task, "Do the work", "fast", run=run, confirm=lambda _request: True), None
        except ToolError as exc:
            return None, exc


def written(planning):
    return [row["email"] for row in read_table(planning.root, "clinics-emails.csv").rows]


def test_emails_do_not_depend_on_what_is_left_of_the_turn(planning):
    use_outreach(planning, *CLINICS[:2])
    # Each email takes longer than the whole turn may.
    receipt, error = served(planning, plan(step("list_write_emails", file="clinics.csv")), 1.2, run=LocalSteps(),
                            turn=1)
    assert error is None and "2 with a validated draft" in receipt.display_text()


@pytest.mark.parametrize("limit, words", [({"BATCH_SECONDS": 2}, "time limit"), ({"BATCH_TOKENS": 250}, "token limit")])
def test_a_plan_stops_at_the_batch_limit_and_can_be_resumed(planning, limit, words):
    rows = [f"info@clinic{number}.example" for number in range(12)]
    use_outreach(planning, *rows)
    run, steps = LocalSteps(), plan(step("list_write_emails", file="clinics.csv"))
    with patch.multiple(runtime, create=True, **limit):
        receipt, error = served(planning, steps, 0.4, run=run)
    assert receipt is None and error.code == "batch_limit" and words in str(error)
    done = written(planning)
    assert 0 < len(done) < 12 and done == rows[:len(done)]  # What was written is saved.
    assert f"has {len(done)} email" in str(error)
    receipt, error = served(planning, steps, 0, run=run)
    assert error is None and written(planning) == rows


def test_the_batch_limit_covers_every_round_of_a_plan(planning):
    rows = [f"info@clinic{number}.example" for number in range(12)]
    use_outreach(planning, *rows)
    # A round writes ten emails. The tokens run out in the second one.
    with patch.multiple(runtime, create=True, BATCH_TOKENS=90 * 11):
        _, error = served(planning, plan(step("list_write_emails", file="clinics.csv")), 0, run=LocalSteps())
    assert error is not None and error.code == "batch_limit" and written(planning) == rows[:11]
    assert "has 11 emails" in str(error)


def test_an_outreach_plan_with_an_unmatched_row_is_not_complete(planning):
    use_outreach(planning, CLINICS[0], "ask at the desk")
    with pytest.raises(ToolError) as caught:
        planning.ask(plan(step("list_write_emails", file="clinics.csv")))
    assert caught.value.code == "stop_hook_failed" and "row 2: no valid email address" in str(caught.value)
    with pytest.raises(Exception, match="is not complete"):
        planning.state.complete(planning.task)


def test_later_steps_follow_a_file_that_got_another_name(planning):
    use_outreach(planning, *CLINICS[:2])
    write_table(planning.root, "seen.csv", ["email"], [{"email": CLINICS[0]}])
    write_table(planning.root, "new.csv", ["email"], [{"email": "old@example.com"}])  # The plan's name is taken.
    planning.ask(plan(
        step("list_compare", file="clinics.csv", other="seen.csv", keep="non_matches", save_as="new.csv"),
        step("list_write_emails", file="new.csv")))
    saved = [name for name in drafts(planning) if name.startswith("new") and name.endswith("-emails.csv")]
    assert len(saved) == 1 and saved != ["new-emails.csv"]
    assert [row["email"] for row in read_table(planning.root, saved[0]).rows] == [CLINICS[1]]
    assert planning.state.chat_taint(planning.task) == {"list"}  # The steps read lists, so later writes ask.


def test_a_stopped_plan_continues_without_repeating_steps(planning):
    second, run = step("draft_create", name="second.md", content="Two"), LocalSteps()
    call, calls = PlanRun.call, []

    def stop_at_second(self, tool, arguments, *rest):
        calls.append(arguments["name"])
        if calls == ["note.md", "second.md"]:
            raise RuntimeError("stopped")
        return call(self, tool, arguments, *rest)

    with patch.object(PlanRun, "call", stop_at_second):
        with pytest.raises(RuntimeError):
            planning.ask(plan(NOTE, second), run=run)
        assert drafts(planning) == ["note.md"]
        planning.ask(plan(NOTE, second), run=run)
    assert calls == ["note.md", "second.md", "second.md"]
    assert drafts(planning) == ["note.md", "second.md"] and len(planning.asked) == 1
    assert planning.model.seen == []


@pytest.mark.parametrize("stop", [
    ApprovalPending("request", "Write 1 email"), ToolError("canceled", "Canceled."), RuntimeError("crashed")])
def test_a_plan_that_stops_part_way_leaves_plan_mode_on(planning, stop):
    use_outreach(planning, CLINICS[0])
    run, steps = LocalSteps(), plan(NOTE, step("list_write_emails", file="clinics.csv"))

    def stopped(_request):
        raise stop

    planning.answers.extend([True, stopped])
    with pytest.raises(type(stop)):
        planning.ask(steps, run=run)
    assert drafts(planning) == ["clinics.csv", "note.md"] and planning.state.plan_mode(planning.task)
    # The approval covers the stopped plan and nothing else in the chat.
    with pytest.raises(ToolError) as caught:
        planning.flow.direct(planning.task, "draft_create", json.dumps({"name": "other.md", "content": "x"}), None)
    assert caught.value.code == "plan_mode"
    planning.ask(steps, run=run)
    assert drafts(planning) == ["clinics-emails.csv", "clinics.csv", "note.md"]
    assert planning.state.plan_mode(planning.task)


def test_the_next_request_after_a_plan_needs_its_own_approval(planning):
    planning.ask(plan(NOTE))
    planning.answers.append(False)
    with pytest.raises(ToolError) as caught:
        planning.ask(plan(step("draft_create", name="second.md", content="Two")))
    assert caught.value.code == "confirmation_denied" and drafts(planning) == ["note.md"]


class HeadlessPlanTests(DurableRunCase):
    def test_exec_waits_with_a_plan_and_runs_it_once_approved(self):
        self.reply = lambda messages: plan(NOTE) if "Jarvis's planner" in messages[0]["content"] else "Done."
        self.open()
        code, out, err = self.jarvis("exec", "--offline", "--plan", "Save a note")
        self.assertEqual(code, 3, out + err)
        self.assertIn("Waiting for your approval: Plan: Do the work.", err)
        run = self.only_run()
        self.assertTrue(self.state.plan_mode(run["task"]))
        self.assertEqual(json.loads(RunJournal(self.state).waiting_permissions()[0]["artifact"])["kind"], "plan")
        code, out, err = self.jarvis("runs", "approve", run["run"])
        self.assertEqual(code, 0, out + err)
        self.assertIn("The plan is complete", out)
        self.assertTrue(self.state.plan_mode(run["task"]))
        code, _, err = self.jarvis("exec", "--plan", "--workspace", str(self.folder), "Edit it")
        self.assertNotEqual(code, 0)
        self.assertIn("Use --plan with a request", err)

    def test_task_commands_switch_plan_mode(self):
        state = self.open()
        task = state.create("admin", "Notes")
        for mode in ("on", "off"):
            code, out, err = self.jarvis("task", "plan", str(task), mode)
            self.assertEqual(code, 0, err)
            self.assertEqual((json.loads(out)["plan_mode"], state.plan_mode(task)), (mode == "on",) * 2)


# -- The window --------------------------------------------------------------------


def test_the_window_toggles_plan_mode_and_shows_the_plan(window, qapp):  # noqa: F811
    composer, pane, state = window.composer, window.session.artifact_vm, window.ctx.state
    window.reply = lambda messages: plan(NOTE) if "Jarvis's planner" in messages[0]["content"] else "Hello."
    window.session.show()
    pill = window.session.root_window.findChild(QQuickItem, "planModePill")
    pill.clicked.emit()
    assert composer.planMode and pill.property("tone") == "accent"
    composer.setText("Save a note")
    composer.send()
    until(qapp, lambda: pane.isOpen)
    task = window.chat.activeTaskId
    assert state.plan_mode(task) and composer.planMode
    assert pane.current["kind"] == "plan" and pane.selectionLabel == "1 step"
    steps = window.session.root_window.findChild(QQuickItem, "artifactPlan")
    until(qapp, lambda: steps.property("visible") and steps.property("count") == 1)
    pane.editField(0, "arguments", '{"name":"note.md"}')
    pane.approve()
    assert "Step 1" in window.session.app_state.bannerText and pane.current["status"] == "pending"
    pane.editField(0, "arguments", '{"name":"note.md","content":"Edited"}')
    pane.approve()
    settle(window, qapp)
    root = ToolFlow(window.ctx.config, state, None).draft_root
    assert (root / "note.md").read_text(encoding="utf-8").strip() == "Edited"
    assert "The plan is complete" in texts(window)[-1]
    assert composer.planMode and state.plan_mode(task)


def test_plan_mode_belongs_to_its_chat(window, qapp):  # noqa: F811
    composer, state = window.composer, window.ctx.state
    send(window, qapp, "Tell me about maples")
    first = window.chat.activeTaskId
    composer.setPlanMode(True)
    assert state.plan_mode(first)
    window.chat.startNewConversation()
    assert not composer.planMode
    window.chat.openConversation(first)
    assert composer.planMode
    composer.setPlanMode(False)
    assert not state.plan_mode(first)


def test_other_work_keeps_plan_mode_on_for_a_new_chat(window, qapp):  # noqa: F811
    window.composer.setPlanMode(True)

    def work(_handle, emitter, _permissions):
        emitter.run_started(kind="knowledge", prompt="Sync")
        emitter.phase_changed("Working")
        emitter.run_completed(text="Done.")

    window.ctx.adapter.submit_custom(work, kind="knowledge")
    settle(window, qapp)
    assert window.composer.planMode


def test_a_batch_script_in_a_plan_is_checked_and_still_asks_before_it_saves(planning):
    write_table(planning.root, "clinics.csv", ["email"], [{"email": CLINICS[0]}])
    script = "for row in read_csv('clinics.csv'):\n    draft_create('note.md', row['email'])"
    planning.ask(plan(step("batch_run", summary="Make a note.", script="os.mkdir(1)")),
                 plan(step("batch_run", summary="Make a note.", script=script)))
    assert ".mkdir is not available" in json.dumps(planning.model.seen[1])
    assert [request.tool for request in planning.asked] == ["plan", "batch_run"]
    assert (planning.root / "note.md").read_text(encoding="utf-8") == CLINICS[0]


def _has_loose_additional_properties(node):
    if isinstance(node, dict):
        if node.get("additionalProperties") is True:
            return True
        return any(_has_loose_additional_properties(v) for v in node.values())
    if isinstance(node, list):
        return any(_has_loose_additional_properties(item) for item in node)
    return False


class PlanSchemaAndModeTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        root = Path(self._tmp.name)
        self.config = Config(
            state_dir=root / "state",
            fixtures_dir=root / "fixtures",
            backend="llama",
            project="plan-test",
            context=32768,
            timeout_seconds=30.0,
            max_history_pairs=8,
            max_prompt_bytes=21700,
            endpoints={
                "llama": Endpoint("http://127.0.0.1:8080", "jarvis"),
                "ollama": Endpoint("http://127.0.0.1:11434", "qwen3.5:9b"),
            },
            modes={
                "fast": Mode(512, 0.7, 0.8, 20, None),
                "thinking": Mode(4096, 1.0, 0.95, 20, None),
            },
            hardware={},
            tools={"source_root": str(root / "sources"), "draft_root": str(root / "drafts")},
            config_dir=root,
        )
        self.state = State(self.config.state_dir / "jarvis.sqlite3", self.config.project)
        self.task = self.state.create("admin", "Plan schema and mode tests")
        self.state.set_plan_mode(self.task, True)

    def test_research_schema_is_discriminated_without_loose_arguments(self):
        schema = research_schema(["file_read", "draft_read"], ["draft_create", "batch_run"])
        self.assertFalse(_has_loose_additional_properties(schema))
        self.assertEqual(set(schema), {"anyOf"})
        branches = {b["properties"]["action"]["enum"][0]: b for b in schema["anyOf"]}
        self.assertEqual(set(branches), {"file_read", "draft_read", "plan", "answer"})
        self.assertEqual(branches["file_read"]["properties"]["arguments"], TOOLS["file_read"].schema.model_json_schema())
        self.assertEqual(branches["draft_read"]["properties"]["arguments"], TOOLS["draft_read"].schema.model_json_schema())
        self.assertEqual(branches["answer"]["properties"]["arguments"],
                         {"type": "object", "properties": {}, "additionalProperties": False})
        plan_args = branches["plan"]["properties"]["arguments"]
        self.assertEqual(plan_args["properties"]["steps"]["maxItems"], MAX_STEPS)
        step_branches = {
            item["properties"]["tool"]["enum"][0]: item
            for item in plan_args["properties"]["steps"]["items"]["anyOf"]
        }
        self.assertEqual(set(step_branches), {"draft_create", "batch_run"})
        self.assertEqual(step_branches["draft_create"]["properties"]["arguments"],
                         TOOLS["draft_create"].schema.model_json_schema())
        self.assertEqual(step_branches["batch_run"]["properties"]["arguments"],
                         TOOLS["batch_run"].schema.model_json_schema())

        # Empty step list omits the plan branch rather than emitting an empty anyOf.
        read_only = research_schema(["file_read"], [])
        self.assertEqual({b["properties"]["action"]["enum"][0] for b in read_only["anyOf"]}, {"file_read", "answer"})

    def test_research_passes_discriminated_schema_and_drops_web_search_after_private_read(self):
        drafts_dir = Path(self.config.tools["draft_root"])
        drafts_dir.mkdir(parents=True, exist_ok=True)
        (drafts_dir / "note.md").write_text("Private note.", encoding="utf-8")
        recorded = []

        class RecordingRuntime:
            context = 32768

            def __init__(self, replies):
                self.replies = list(replies)

            def generate(self, messages, mode_name, mode, **kwargs):
                recorded.append({"messages": messages, "mode_name": mode_name, "mode": mode, "kwargs": kwargs})
                return runtime.Result(text=self.replies.pop(0), finish_reason="stop")

        rt = RecordingRuntime([
            action("draft_read", path="note.md"),
            plan(NOTE),
        ])
        tf = ToolFlow(self.config, self.state, rt, web=SimpleNamespace())
        result = PlanRun(tf, self.task, "Read note.md and save a plan", run=LocalSteps()).research()
        self.assertEqual(result["summary"], "Do the work.")
        self.assertEqual(len(recorded), 2)
        # System prompt stays identical across steps for KV prefix reuse.
        self.assertEqual(recorded[0]["messages"][0]["content"], recorded[1]["messages"][0]["content"])
        first_actions = {b["properties"]["action"]["enum"][0] for b in recorded[0]["kwargs"]["envelope"]["anyOf"]}
        second_actions = {b["properties"]["action"]["enum"][0] for b in recorded[1]["kwargs"]["envelope"]["anyOf"]}
        self.assertIn("web_search", first_actions)
        self.assertNotIn("web_search", second_actions)
        self.assertFalse(_has_loose_additional_properties(recorded[0]["kwargs"]["envelope"]))

    def test_research_respects_deep_thinking_mode_and_config_toggle(self):
        class CaptureRuntime:
            context = 32768

            def __init__(self, reply_text, reasoning=""):
                self.reply_text = reply_text
                self.reasoning = reasoning
                self.calls = []

            def generate(self, messages, mode_name, mode, **kwargs):
                self.calls.append({"mode_name": mode_name, "mode": mode, "kwargs": kwargs})
                return runtime.Result(
                    text=self.reply_text,
                    reasoning_text=self.reasoning,
                    reasoning_chunks=1 if self.reasoning else 0,
                    finish_reason="stop",
                )

        # Default fast mode remains deterministic temperature=0.
        fast_rt = CaptureRuntime(action("answer"))
        PlanRun(ToolFlow(self.config, self.state, fast_rt), self.task, "Question?", run=LocalSteps()).research()
        self.assertEqual(fast_rt.calls[0]["mode_name"], "fast")
        self.assertEqual(fast_rt.calls[0]["mode"].temperature, 0)

        # Deep mode enables thinking with thinking temperature and heals leaked <think> block.
        deep_rt = CaptureRuntime(f"<think>Step by step</think>\n{plan(NOTE)}", reasoning="SECRET_CHAIN")
        run = LocalSteps()
        proposed = PlanRun(
            ToolFlow(self.config, self.state, deep_rt), self.task, "Save note", run=run, mode="deep",
        ).research()
        self.assertEqual(proposed["summary"], "Do the work.")
        self.assertEqual(deep_rt.calls[0]["mode_name"], "thinking")
        self.assertEqual(deep_rt.calls[0]["mode"].temperature, self.config.modes["thinking"].temperature)
        self.assertNotIn("SECRET_CHAIN", json.dumps(run.get("research", [])))

        # Config toggle tools.plan_mode = "thinking" enables thinking without passing mode="deep".
        think_cfg = replace(self.config, tools={**self.config.tools, "plan_mode": "thinking"})
        cfg_rt = CaptureRuntime(action("answer"))
        PlanRun(ToolFlow(think_cfg, self.state, cfg_rt), self.task, "Question?", run=LocalSteps()).research()
        self.assertEqual(cfg_rt.calls[0]["mode_name"], "thinking")

        # Config toggle tools.plan_mode = "fast" forces fast deterministic even when mode="deep".
        fast_cfg = replace(self.config, tools={**self.config.tools, "plan_mode": "fast"})
        ff_rt = CaptureRuntime(action("answer"))
        PlanRun(ToolFlow(fast_cfg, self.state, ff_rt), self.task, "Question?", run=LocalSteps(), mode="deep").research()
        self.assertEqual(ff_rt.calls[0]["mode_name"], "fast")
        self.assertEqual(ff_rt.calls[0]["mode"].temperature, 0)
