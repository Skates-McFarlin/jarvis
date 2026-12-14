"""Checks that decide whether work is complete: project tests and linter, and a validated draft for every row."""

from dataclasses import replace
import json
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from jarvis import project_cli
from jarvis.config import Config, JarvisError
from jarvis.ledger import Ledger
from jarvis.lists import write_table
from jarvis.memory import Memory
from jarvis.state import State
from jarvis.stop_hooks import CodeChecks, check_outreach, code_checks, recheck, validate_config, waive
from jarvis.taint import Approval
from jarvis.tool_schema import ToolError
from jarvis.workspace import Workspace, recheck_code
from tests.baseline import ROOT
from tests.test_artifacts import flow  # noqa: F401 (fixture)
from tests.test_batch_scripts import contact, merge_to, recipients, run as run_script
from tests.test_durable_runs import DurableRunCase
from tests.test_fastmail_mcp import _StubRuntime
from tests.test_workspace import ACTIONS, BASE, EXPECTED, GOAL, make_project, plan

windows_only = pytest.mark.skipif(sys.platform != "win32", reason="Windows workspace file scope")
HEADER = ["email", "organization", "subject", "body", "status"]


def email(address, body="Examplia has a short exercise.", status="written", subject="A short exercise"):
    return {"email": address, "organization": "", "subject": subject, "body": body, "status": status}


# -- Outreach ------------------------------------------------------------------


@pytest.fixture()
def outreach(flow):  # noqa: F811
    Memory(flow.state).edit("product.name", "Examplia", "Test setup")
    flow.root = flow.flow.draft_root
    flow.check = lambda name="clinics.csv", **kw: check_outreach(flow.root, flow.state, flow.task, name, **kw)
    write_table(flow.root, "clinics.csv", ["email"], [{"email": "a@alder.example"}, {"email": "b@birch.example"}])
    return flow


def save_emails(outreach, *rows):
    write_table(outreach.root, "clinics-emails.csv", HEADER, list(rows), overwrite=True)


def test_every_row_needs_one_valid_draft(outreach):
    good = email("a@alder.example")
    assert "row 1 (a@alder.example): no draft" in outreach.check().detail
    for second, problem in (
            (None, "no draft"),
            (email("b@birch.example", body="A short exercise."), "row 2 (b@birch.example)"),
            (email("b@birch.example", subject=""), "the subject is not valid"),
            (email("b@birch.example", status="failed: model"), "status is failed"),
            (email("b@birch.example", status="skipped: opted out"), "the ledger allows it")):
        save_emails(outreach, good, *([second] if second else []))
        verdict = outreach.check()
        assert not verdict.passed and verdict.open == 1 and problem in verdict.detail, verdict
    save_emails(outreach, good, email("b@birch.example"), email("B@birch.example"))
    assert "more than one draft" in outreach.check().detail
    save_emails(outreach, good, email("b@birch.example"))
    assert outreach.check().passed
    # The file of emails stands for the list it was written for.
    assert outreach.check("clinics-emails.csv").passed
    assert [row["subject"] for row in outreach.state.stop_checks(outreach.task)] == ["clinics.csv"]


def test_rows_that_cannot_be_matched_fail_the_check(outreach):
    write_table(outreach.root, "clinics.csv", ["email"], [{"email": "a@alder.example"}, {"email": "ask at desk"}],
                overwrite=True)
    save_emails(outreach, email("a@alder.example"))
    assert "row 2: no valid email address" in outreach.check().detail
    write_table(outreach.root, "empty.csv", ["email"], [])
    assert not outreach.check("empty.csv").passed


def test_blocked_and_left_out_rows_are_accounted_for(outreach):
    Ledger(outreach.state).import_json(json.dumps({
        "organizations": [{"domain": "birch.example", "name": "Birch", "source": "synthetic"}],
        "contacts": [{"email": "b@birch.example", "domain": "birch.example", "name": "Birch", "role": "Office",
                      "source": "synthetic"}],
        "events": [{"event_key": "birch-optout", "email": "b@birch.example", "day": "2026-10-01",
                    "kind": "do_not_contact", "note": "Asked not to be contacted.", "source": "synthetic"}]}))
    save_emails(outreach, email("a@alder.example"), email("b@birch.example", "", "skipped: opted out", ""))
    verdict = outreach.check()
    assert verdict.passed and "1 that the outreach ledger blocks" in verdict.detail
    save_emails(outreach, email("b@birch.example", "", "skipped: opted out", ""))
    waive(outreach.root, outreach.state, outreach.task, "clinics.csv", ["a@alder.example"])
    verdict = outreach.check()
    assert verdict.passed and "1 that you left out" in verdict.detail


def test_a_task_is_complete_only_when_its_checks_pass(outreach):
    save_emails(outreach, email("a@alder.example"))
    outreach.check()
    with pytest.raises(JarvisError, match="is not complete.*b@birch.example"):
        outreach.state.complete(outreach.task)
    save_emails(outreach, email("a@alder.example"), email("b@birch.example"))
    recheck(outreach.config, outreach.state, outreach.task)
    # A later change counts too.
    (outreach.root / "clinics-emails.csv").unlink()
    recheck(outreach.config, outreach.state, outreach.task)
    with pytest.raises(JarvisError, match="is not complete"):
        outreach.state.complete(outreach.task)
    save_emails(outreach, email("a@alder.example"), email("b@birch.example"))
    recheck(outreach.config, outreach.state, outreach.task)
    outreach.state.complete(outreach.task)
    assert outreach.state.status(outreach.task)["status"] == "completed"


def test_fastmail_drafts_must_exist_for_every_row(outreach):
    save_emails(outreach, email("a@alder.example"), email("b@birch.example"))
    assert "not in Fastmail yet" in outreach.check(saved=True).detail
    receipt = outreach.flow.direct(outreach.task, "list_email_drafts", '{"file":"clinics-emails.csv","limit":1}', None)
    assert "Not complete: 1 of 2 rows" in receipt.display_text()
    receipt = outreach.flow.direct(outreach.task, "list_email_drafts", '{"file":"clinics-emails.csv"}', None)
    assert "Not complete" not in receipt.display_text() and outreach.check().passed
    # A draft whose text changed afterwards is not the one that was saved.
    save_emails(outreach, email("a@alder.example"), email("b@birch.example", "Examplia has another exercise."))
    assert not outreach.check().passed


def save_drafts(outreach, **options):
    return outreach.flow.direct(outreach.task, "list_email_drafts",
                                json.dumps({"file": "clinics-emails.csv", **options}), None).display_text()


@pytest.mark.parametrize("field", ["to", "cc", "bcc"])
@pytest.mark.parametrize("address", ["ceo@cedar.example", "info@cedar.example"])
def test_a_recipient_edited_during_approval_is_checked_in_the_ledger(outreach, field, address):
    contact(outreach, "ceo@cedar.example", "do_not_contact")
    save_emails(outreach, email("a@alder.example"), email("b@birch.example"))
    outreach.answers.append(Approval({"edits": {"0": {field: address}}}))
    text = save_drafts(outreach)
    assert recipients(outreach) == ["b@birch.example"]
    assert "1 email was left out because of the outreach ledger" in text
    # The row itself is allowed, so it still needs its draft and is offered again.
    assert "row 1 (a@alder.example): the draft is not in Fastmail yet" in text
    assert "Not complete" not in save_drafts(outreach)
    assert recipients(outreach) == ["b@birch.example", "a@alder.example"]


def test_rows_blocked_after_they_were_written_are_not_offered(outreach):
    save_emails(outreach, email("a@alder.example"), email("b@birch.example"))
    contact(outreach, "a@alder.example", "do_not_contact")
    # The blocked row does not use up the limit, and it does not keep the list open.
    text = save_drafts(outreach, limit=1)
    assert [item["to"] for item in outreach.asked[0].artifact["items"]] == ["b@birch.example"]
    assert recipients(outreach) == ["b@birch.example"]
    assert "1 email was left out because of the outreach ledger: 1 opted out." in text and "Not complete" not in text


def test_an_opt_out_recorded_while_the_list_waits_for_approval_counts(outreach):
    save_emails(outreach, email("a@alder.example"), email("b@birch.example"))
    outreach.flow.confirm = lambda request: contact(outreach, "a@alder.example", "do_not_contact") or True
    text = save_drafts(outreach)
    assert recipients(outreach) == ["b@birch.example"] and "1 opted out" in text and "Not complete" not in text


def test_saved_list_drafts_count_as_contact_outside_their_list(outreach):
    save_emails(outreach, email("a@alder.example"), email("b@birch.example"))
    save_drafts(outreach)
    # New wording for a row of the same list is the user's own change, so it is offered.
    save_emails(outreach, email("a@alder.example"), email("b@birch.example", "Examplia has another exercise."))
    assert "Created 1 draft " in save_drafts(outreach)
    assert "1 already contacted" in run_script(outreach, merge_to("a@alder.example")).display_text()
    outreach.task = outreach.state.create("admin", "Another chat")
    assert "2 already contacted" in save_drafts(outreach)
    assert recipients(outreach) == ["a@alder.example", "b@birch.example", "b@birch.example"]


def test_a_recipient_edited_to_someone_the_list_already_reached_is_blocked(outreach):
    save_emails(outreach, email("a@alder.example"), email("b@birch.example"))
    save_drafts(outreach, limit=1)
    outreach.answers.append(Approval({"edits": {"0": {"to": "a@alder.example"}}}))
    assert "1 already contacted" in save_drafts(outreach)
    assert recipients(outreach) == ["a@alder.example"]


def test_a_list_with_colleagues_can_be_saved_in_parts(outreach):
    write_table(outreach.root, "clinics.csv", ["email"], [{"email": "a@alder.example"}, {"email": "b@alder.example"}],
                overwrite=True)
    outreach.flow.runtime = _StubRuntime(json.dumps({
        "subject": "A short exercise", "body": "Examplia has a short exercise.", "citations": ["C1", "C2", "M1"]}))
    for _ in range(2):
        outreach.flow.direct(outreach.task, "list_write_emails", '{"file":"clinics.csv","limit":1}', None)
        text = save_drafts(outreach)
    assert recipients(outreach) == ["a@alder.example", "b@alder.example"] and "Not complete" not in text


# -- Single drafts ---------------------------------------------------------------


def save_one(outreach, to, **options):
    return outreach.flow.direct(outreach.task, "email_draft_create",
                                json.dumps({"to": [to], "subject": "Hello", "body": "A note."}), None, **options)


@pytest.mark.parametrize("kind", ["do_not_contact", "bounced"])
@pytest.mark.parametrize("to", ["ceo@cedar.example", "CEO@Cedar.example", "<ceo@cedar.example>"])
def test_a_single_draft_never_goes_to_someone_who_opted_out_or_bounced(outreach, kind, to):
    contact(outreach, "ceo@cedar.example", kind)
    with pytest.raises(ToolError) as caught:
        save_one(outreach, to, taint=("email",))
    assert caught.value.code == "contact_blocked" and outreach.asked == [] and recipients(outreach) == []


@pytest.mark.parametrize("field", ["to", "cc", "bcc"])
def test_a_single_draft_is_checked_again_after_an_edit(outreach, field):
    contact(outreach, "ceo@cedar.example", "do_not_contact")
    outreach.answers.append(Approval({"edits": {"0": {field: "ceo@cedar.example"}}}))
    with pytest.raises(ToolError, match="opted out"):
        save_one(outreach, "a@alder.example", taint=("email",))
    assert recipients(outreach) == []
    save_one(outreach, "a@alder.example", taint=("email",))
    assert recipients(outreach) == ["a@alder.example"]


def test_a_single_draft_can_go_to_people_already_in_touch(outreach):
    contact(outreach, "ceo@cedar.example", "contacted")
    contact(outreach, "x@dogwood.example", "do_not_contact")
    for to in ("ceo@cedar.example", "info@cedar.example", "info@dogwood.example", "jos\u00e9@dogwood.example"):
        save_one(outreach, to)
    assert len(recipients(outreach)) == 4
    # Everyday mail is not outreach, so it does not stop a later merge.
    save_one(outreach, "a@alder.example")
    run_script(outreach, merge_to("a@alder.example"))
    assert recipients(outreach)[-2:] == ["a@alder.example"] * 2


def test_outreach_drafts_from_the_command_line_follow_the_outreach_rules(outreach):
    contact(outreach, "ceo@cedar.example", "contacted")
    draft = {"to": "a@alder.example", "subject": "Hello", "body": "Examplia has a note."}
    args = SimpleNamespace(command="outreach", action="draft", id=outreach.task, email="a@alder.example", mode="fast",
                           query="visits", save_draft=True, copy=False, intent_id=None)

    def save():
        with patch.object(project_cli, "make_runtime"), patch.object(project_cli.Outreach, "draft", return_value=draft):
            project_cli.run(args, outreach.config, outreach.state, None, lambda _: None, confirm=outreach.flow.confirm)

    outreach.answers.append(Approval({"edits": {"0": {"to": "info@cedar.example"}}}))
    with pytest.raises(ToolError, match="organization already contacted"):
        save()
    save()
    assert recipients(outreach) == ["a@alder.example"]
    assert "1 already contacted" in run_script(outreach, merge_to("a@alder.example")).display_text()


def test_deleting_a_chat_removes_its_checks(outreach):
    outreach.check()
    outreach.state.set_plan_mode(outreach.task, True)
    outreach.state.delete_task(outreach.task)
    assert outreach.state.stop_checks(outreach.task) == [] and not outreach.state.plan_mode(outreach.task)


# -- Choosing code checks --------------------------------------------------------


def test_checks_come_from_the_project_files(tmp_path):
    config = Config.load(ROOT / "jarvis.toml")

    def checks(changed="app.py", created=()):
        return code_checks(config, tmp_path, [changed], created)

    assert checks().problem and not checks("README.md")
    assert checks("requirements.txt").problem  # Not documentation.
    (tmp_path / "app.py").write_text("x = 1\n")
    assert checks() == CodeChecks(source_check=True)
    assert checks(created=["tests/test_app.py"]).commands == (("pytest", "-q"),)
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "test_other.py").touch()
    assert checks().commands == ()
    (tmp_path / "test_app.py").touch()
    (tmp_path / "pyproject.toml").write_text("[tool.ruff.lint]\nselect = ['E']\n")
    (tmp_path / "package.json").write_text('{"scripts":{"test":"node --test","lint":"eslint ."}}')
    assert checks().commands == (("pytest", "-q"), ("ruff", "check", "."), ("npm", "test"), ("npm", "run", "lint"))
    config = replace(config, hooks={"code": {str(tmp_path): [["python", "check.py"]]}})
    assert checks().commands == (("python", "check.py"),) and not checks("README.md")


def test_a_bad_hooks_table_is_refused(tmp_path):
    for hooks in ({"code": {"x": "pytest"}}, {"code": {"x": [[]]}}, {"code": {"x": []}}, {"timeout_seconds": 0},
                  {"timeout_seconds": True}):
        with pytest.raises(JarvisError):
            validate_config(hooks)
    base = (ROOT / "jarvis.toml").read_text(encoding="utf-8")
    (tmp_path / "jarvis.toml").write_text(base + '\n[hooks.code]\nproject = ["pytest"]\n', encoding="utf-8")
    with pytest.raises(JarvisError, match="hooks.code"):
        Config.load(tmp_path / "jarvis.toml")


# -- Code edits ------------------------------------------------------------------


class Scripted:
    """A model that returns these actions in order."""

    def __init__(self, *actions):
        self.actions = iter(actions)

    def generate(self, *_args, **_kwargs):
        from jarvis.runtime import Result
        return Result(text=json.dumps(next(self.actions)), finish_reason="stop")


CHECK = "import settings, sys\nsys.exit(settings.DISPLAY_LABEL != 'Maple')\n"


@pytest.fixture()
def project(tmp_path):
    folder = tmp_path / "project"
    make_project(folder)
    config = replace(Config.load(ROOT / "jarvis.toml"), state_dir=tmp_path / "state",
                     hooks={"code": {str(folder): [["python", "check.py"]]}})
    (folder / "check.py").write_text(CHECK)
    return folder, config, State(config.state_dir / "jarvis.sqlite3", config.project)


def agent(project, *actions):
    folder, config, state = project
    return Workspace(config, state, Scripted(*actions), folder, GOAL)


@windows_only
def test_a_failing_check_keeps_the_task_open_until_it_passes(project):
    folder, config, state = project
    (folder / "check.py").write_text("import sys\nsys.exit(1)\n")
    work = agent(project, *ACTIONS, plan())
    preview = work.propose()
    assert "python check.py  [runs on approval, must pass]" in preview.display()
    outcome = work.apply()
    assert outcome.status == "check_failed" and not outcome.verified and outcome.landed
    with pytest.raises(JarvisError, match="is not complete"):
        state.complete(work.task)
    recheck(config, state, work.task)
    with pytest.raises(JarvisError, match=r"check\.py failed \(exit 1\)"):
        state.complete(work.task)
    (folder / "check.py").write_text(CHECK)
    recheck(config, state, work.task)
    state.complete(work.task)


@windows_only
def test_a_check_that_cannot_run_leaves_the_edit_unverified(project):
    folder, config, state = project
    project = folder, replace(config, hooks={"code": {str(folder): [["jarvis-missing-tool"]]}}), state
    work = agent(project, *ACTIONS, plan())
    work.propose()
    outcome = work.apply()
    assert outcome.status == "unverified" and not outcome.verified
    assert "jarvis-missing-tool is not installed" in outcome.display()
    assert (folder / "settings.py").read_text() == EXPECTED["settings.py"]
    with pytest.raises(JarvisError, match="is not complete"):
        state.complete(work.task)


@windows_only
def test_documentation_and_rejected_edits_need_no_check(project):
    folder, config, state = project
    (folder / "README.md").write_bytes(b"Old\n")
    work = agent(project, {"action": "workspace_read", "arguments": {"path": "README.md"}},
                 {"action": "workspace_plan", "arguments": {
                     "summary": "Update the text.", "edits": [{"path": "README.md", "before": "Old", "after": "New"}],
                     "python_source_check": False, "manual_checks": []}})
    assert not work.propose().required
    outcome = work.apply()
    assert outcome.status == "applied" and outcome.verified and state.stop_checks(work.task) == []
    work = agent(project, *ACTIONS, plan())
    work.propose()
    work.reject()
    assert state.stop_checks(work.task) == []


@windows_only
def test_a_fix_cannot_drop_the_check_that_failed(project):
    folder, config, state = project
    fix = {"action": "workspace_plan", "arguments": {
        "summary": "Explain it.", "edits": [], "creates": [{"path": "NOTES.md", "content": "Notes\n"}],
        "python_source_check": False, "manual_checks": []}}
    (folder / "check.py").write_text("import sys\nsys.exit(1)\n")
    work = agent(project, *ACTIONS, plan(), fix)
    work.propose()
    work.apply()
    assert work.propose_fix().required.commands == (("python", "check.py"),)
    assert work.apply().status == "check_failed"


@windows_only
class ResumeTests(DurableRunCase):
    def test_a_blocked_run_resumes_with_only_its_checks(self):
        folder = self.folder / "project"
        make_project(folder)
        (folder / "check.py").write_text("import sys\nsys.exit(1)\n")
        with self.config_file.open("a", encoding="utf-8") as config:
            config.write(f"\n[hooks.code]\n{json.dumps(str(folder))} = [[\"python\", \"check.py\"]]\n")
        asked = []

        def reply(messages):
            asked.append(messages)
            # After the approved edit fails, the model has no fix to offer.
            actions = [*ACTIONS, plan()]
            return json.dumps(actions[len(asked) - 1] if len(asked) <= len(actions) else {
                "action": "workspace_plan", "arguments": {"summary": "No fix.", "edits": [],
                                                          "python_source_check": False, "manual_checks": []}})

        self.reply = reply
        self.open()
        code, out, err = self.jarvis("exec", "--workspace", str(folder), GOAL)
        self.assertEqual(code, 3, out + err)
        run = self.only_run()["run"]
        code, out, err = self.jarvis("runs", "approve", run)
        self.assertEqual(code, 3, out + err)  # The check failed, so a fix waits for approval.
        code, out, err = self.jarvis("runs", "deny", run)
        self.assertNotIn(code, (0, 3), out + err)
        self.assertEqual((folder / "settings.py").read_text(), EXPECTED["settings.py"])
        stopped = self.only_run()
        self.assertEqual((stopped["status"], stopped["can_resume"]), ("failed", True))
        task = stopped["task"]
        # The user fixes the check, and edits the file by hand as well.
        (folder / "check.py").write_text(CHECK)
        (folder / "settings.py").write_text(EXPECTED["settings.py"] + "# by hand\n")
        requests = len(asked)
        code, out, err = self.jarvis("runs", "resume", run)
        self.assertEqual(code, 0, out + err)
        self.assertEqual(len(asked), requests)
        self.assertIn("# by hand", (folder / "settings.py").read_text())
        self.assertTrue(all(row["passed"] for row in self.state.stop_checks(task)))


@windows_only
def test_rechecking_reports_what_is_wrong(project):
    folder, config, _ = project
    passed, detail = recheck_code(config, folder, CodeChecks((("python", "check.py"),), source_check=True))
    assert not passed and "check.py failed" in detail  # The project still has the old constant.
    for name in BASE:
        (folder / name).write_text(EXPECTED[name])
    assert recheck_code(config, folder, CodeChecks((("python", "check.py"),), source_check=True))[0]
