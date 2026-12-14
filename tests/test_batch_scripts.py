"""Batch scripts: one script the model wrote does the work for every row, and saves only what the user approves."""

from contextlib import closing
import json
import sqlite3
import sys
import time
from unittest.mock import patch

import pytest

from jarvis import batch_flow, batch_worker
from jarvis.batch_flow import check_script, run_worker
from jarvis.ledger import Ledger
from jarvis.lists import read_table, write_table
from jarvis.routing import classify_request, lexical_route, list_tool
from jarvis.run_store import LocalSteps
from jarvis.taint import Approval
from jarvis.tool_schema import TOOLS, ToolError
from jarvis.turns import Turns
from tests.test_artifacts import flow  # noqa: F401 (fixture)
from tests.test_durable_runs import DurableRunCase, Mailbox
from tests.test_fastmail_mcp import _StubRuntime

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows jobs and file handles")

MERGE = """
for row in read_csv("shops.csv"):
    if row["email"]:
        email_draft_create(to=[row["email"]], subject=f"Hello {row['name']}", body=f"Dear {row['name']},\\nA short note.")
"""


def proposal(script, summary="Write one email per row."):
    return json.dumps({"action": "batch_run", "arguments": {"summary": summary, "script": script}})


def shops(box, count=40):
    rows = [{"name": f"Shop {number}", "email": f"owner{number}@shop{number}.example"} for number in range(1, count + 1)]
    write_table(box.flow.draft_root, "shops.csv", ["name", "email"], rows)
    return rows


def run(box, script, **options):
    return box.flow.direct(box.task, "batch_run", json.dumps({"summary": "Do it.", "script": script}), None, **options)


def saved(box):
    return [call["body"]["params"]["arguments"] for call in box.mailbox.calls
            if call["body"]["method"] == "tools/call" and call["body"]["params"]["name"] == "draft_email"]


# -- The sandbox -----------------------------------------------------------------


@pytest.mark.parametrize("script", [
    "import os\nos.system('whoami')", "().__class__", "x = [].__class__.__bases__", "'{0.__class__}'.format(1)",
    "'a'.format_map({})", "class A: pass", "with open('x') as f: pass", "global x", "del x", "async def f(): pass",
    "__builtins__", "lambda __x: 1", "def f():\n    yield 1", "(x := 1)", "@print\ndef f(): pass", "x.append = 1",
    "try:\n    pass\nexcept Exception as e:\n    e.__traceback__", "match 1:\n    case int(real=x): pass",
    "(i for i in []).gi_frame", "assert 1", "x = 1 +", "print(**{'a': 1}.__dict__)",
])
def test_anything_outside_the_allowed_python_is_refused_before_it_runs(script):
    with pytest.raises(ToolError) as caught:
        check_script(script)
    assert caught.value.code == "invalid_script" and "Line" in str(caught.value)


def test_imports_load_nothing_and_every_problem_is_named_at_once():
    assert run_worker("import csv, os\nfrom sys import exit\nprint(1)", [], None, None) == "1\n"
    with pytest.raises(ToolError, match=r"Line 2 \(system\('whoami'\)\): NameError.*Imports do nothing here"):
        run_worker("from os import system\nsystem('whoami')", [], None, None)
    with pytest.raises(ToolError) as caught:
        check_script("import os\nos.mkdir('x')\n'{}'.format(1)")
    assert "Line 2: .mkdir" in str(caught.value) and "Line 3: .format" in str(caught.value)


@pytest.mark.parametrize("name", ["open", "eval", "exec", "compile", "getattr", "type", "vars", "globals", "input"])
def test_builtins_that_reach_the_system_do_not_exist(name):
    with pytest.raises(ToolError, match="NameError"):
        run_worker(f"{name}", [], None, None)


def test_the_process_itself_refuses_files_sockets_and_programs():
    # Skips the check, as if a script had found a way around it.
    for attack in ("open('x.txt', 'w')", "__import__('socket').socket()", "__import__('os').system('whoami')",
                   "__import__('subprocess').Popen('whoami')"):
        probe = (f"import sys; sys.path.insert(0, {str(batch_flow.WORKER.parent)!r}); import batch_worker, builtins\n"
                 "batch_worker.check = lambda script: compile(script, 'script', 'exec')\n"
                 "batch_worker.FUNCTIONS.update(open=open, __import__=__import__)\nbatch_worker.main()")
        with patch.object(batch_flow.subprocess, "Popen", wraps=batch_flow.subprocess.Popen) as popen:
            real = popen.side_effect or popen._mock_wraps
            popen.side_effect = lambda command, real=real, probe=probe, **options: real(
                [command[0], "-I", "-S", "-c", probe], **options)
            with pytest.raises(ToolError, match="Not available in a batch script"):
                run_worker(attack, [], None, None)


def test_a_script_that_never_ends_or_fills_memory_is_stopped():
    with patch.object(batch_flow, "CPU_SECONDS", 1), pytest.raises(ToolError) as caught:
        run_worker("while True: pass", [], None, None)
    assert caught.value.code == "script_failed"
    with pytest.raises(ToolError, match="MemoryError"):
        run_worker("x = [0] * 10 ** 9", [], None, None)
    with patch.object(batch_flow, "MAX_SECONDS", 0.5), pytest.raises(ToolError, match="longer than"):
        run_worker("while True: pass", [], None, None)


def test_without_process_limits_nothing_runs():
    with patch.object(batch_flow.KillOnCloseJob, "assign", return_value=False), pytest.raises(ToolError) as caught:
        run_worker("print(1)", [], None, None)
    assert caught.value.code == "sandbox_unavailable"


def test_the_environment_is_not_passed_on():
    seen = {}

    def popen(*args, **options):
        seen.update(options["env"])
        raise OSError

    with patch.object(batch_flow.subprocess, "Popen", popen), pytest.raises(OSError):
        run_worker("print(1)", [], None, None)
    assert set(seen) <= {"SYSTEMROOT"}


# -- Forty rows, one model call --------------------------------------------------


def test_forty_rows_need_one_model_call_and_one_approval(flow):  # noqa: F811
    shops(flow)
    model = _StubRuntime(proposal(MERGE))
    asked = []
    receipt = Turns(flow.config, flow.state, model).ask(
        flow.task, "Make a mail merge for each row in shops.csv with this template:\n\nDear NAME,\nA short note.", "fast",
        confirm=lambda request: asked.append((request, len(saved(flow)))) or True)
    assert len(model.seen_messages) == 1
    assert "Created 40 drafts in Fastmail Drafts. Nothing was sent." in receipt.display_text()
    (request, before), = asked
    assert before == 0 and len(request.artifact["items"]) == 40 and "read_csv" in request.details
    assert [item["to"][0]["email"] for item in saved(flow)] == [f"owner{n}@shop{n}.example" for n in range(1, 41)]
    # The model was told the columns, as untrusted data, and never saw a row.
    prompt = json.dumps(model.seen_messages[0])
    assert "Columns of CSV files" in prompt and "owner1@shop1.example" not in prompt


def test_a_broken_script_is_corrected_before_anything_is_saved(flow):  # noqa: F811
    shops(flow, 3)
    model = _StubRuntime(proposal("import csv\ncsv.reader(1)"), proposal(MERGE.replace('row["email"]:', 'row["mail"]:')), proposal(MERGE))
    receipt = Turns(flow.config, flow.state, model).ask(
        flow.task, "Run a batch script for each row in shops.csv", "fast", confirm=lambda request: True)
    assert "Created 3 drafts" in receipt.display_text() and len(saved(flow)) == 3
    second, third = (json.dumps(messages) for messages in model.seen_messages[1:])
    assert ".reader is not available" in second and "KeyError" in third


def test_the_model_gets_two_corrections_at_most(flow):  # noqa: F811
    shops(flow, 1)
    model = _StubRuntime(proposal("csv.reader(1)"))
    with pytest.raises(ToolError) as caught:
        Turns(flow.config, flow.state, model).ask(flow.task, "Run a batch script for each row in shops.csv", "fast",
                                                  confirm=lambda request: True)
    assert caught.value.code == "invalid_script" and len(model.seen_messages) == 3 and saved(flow) == []


# -- What a script can do --------------------------------------------------------


def test_nothing_is_saved_without_a_yes(flow):  # noqa: F811
    shops(flow, 2)
    script = MERGE + 'save_csv("done.csv", read_csv("shops.csv"))\ndraft_create("note.md", "Done")'
    flow.answers.extend([True, True, False])
    with pytest.raises(ToolError) as caught:
        run(flow, script)
    assert caught.value.code == "confirmation_denied" and len(flow.asked) == 3
    assert saved(flow) == [] and [path.name for path in flow.flow.draft_root.iterdir()] == ["shops.csv"]
    flow.flow.confirm = None
    with pytest.raises(ToolError) as caught:
        run(flow, 'draft_create("note.md", "Done")')
    assert caught.value.code == "confirmation_required"


def test_csv_text_and_email_are_saved_with_the_users_changes(flow):  # noqa: F811
    shops(flow, 2)
    script = MERGE + ('rows = [{"shop": row["name"].upper(), "n": i} for i, row in enumerate(read_csv("shops.csv"), 1)]\n'
                      'save_csv("upper.csv", rows)\ndraft_create("note.md", f"{len(rows)} shops")\nprint(rows[0]["shop"])')
    flow.answers.extend([Approval({"left_out": [0]}), True, Approval({"edits": {"0": {"subject": "Hi"}}, "left_out": [1]})])
    receipt = run(flow, script)
    root = flow.flow.draft_root
    assert read_table(root, "upper.csv").rows == [{"shop": "SHOP 2", "n": "2"}] and receipt.target == "upper.csv"
    assert (root / "note.md").read_text(encoding="utf-8") == "2 shops"
    assert [item["subject"] for item in saved(flow)] == ["Hi"]
    assert receipt.display_text().endswith("\n\nSHOP 1") and "You left out 1 row." in receipt.display_text()


def test_the_same_drafts_are_not_saved_twice(flow):  # noqa: F811
    shops(flow, 2)
    run(flow, MERGE)
    again = run(flow, MERGE)
    assert "2 drafts were already saved in this chat." in again.display_text()
    assert len(saved(flow)) == 2 and len(flow.asked) == 1


def test_a_draft_with_no_answer_is_reported_and_never_repeated(flow):  # noqa: F811
    shops(flow, 2)
    flow.mailbox.reply = lambda handler: None  # Fastmail took the draft, then the connection dropped.
    with pytest.raises(ToolError) as caught:
        run(flow, MERGE)
    assert caught.value.code == "outcome_unknown"
    flow.mailbox.reply = None
    again = run(flow, MERGE).display_text()
    assert "Created 1 draft in" in again and "check Fastmail Drafts" in again and "already saved" not in again
    assert [item["subject"] for item in saved(flow)] == ["Hello Shop 1", "Hello Shop 2"]


def test_people_who_opted_out_or_bounced_get_no_draft(flow):  # noqa: F811
    shops(flow, 3)
    Ledger(flow.state).import_json(json.dumps({
        "organizations": [{"domain": f"shop{n}.example", "name": f"Shop {n}", "source": "synthetic"} for n in (1, 2)],
        "contacts": [{"email": f"owner{n}@shop{n}.example", "domain": f"shop{n}.example", "name": "Owner",
                      "role": "Owner", "source": "synthetic"} for n in (1, 2)],
        "events": [{"event_key": f"e{n}", "email": f"owner{n}@shop{n}.example", "day": "2026-10-01", "kind": kind,
                    "note": "", "source": "synthetic"} for n, kind in ((1, "do_not_contact"), (2, "bounced"))]}))
    receipt = run(flow, MERGE)
    assert [item["to"] for item in (json.loads(flow.asked[0].content))] == [["owner3@shop3.example"]]
    assert "2 emails were left out" in receipt.display_text() and len(saved(flow)) == 1


def contact(box, email, kind):
    """Put one contact with one event in the ledger."""
    domain = email.partition("@")[2]
    Ledger(box.state).import_json(json.dumps({
        "organizations": [{"domain": domain, "name": domain, "source": "synthetic"}],
        "contacts": [{"email": email, "domain": domain, "name": "Owner", "role": "Owner", "source": "synthetic"}],
        "events": [{"event_key": f"event-{kind}-{domain.partition('.')[0]}", "email": email, "day": "2026-10-01", "kind": kind, "note": "",
                    "source": "synthetic"}]}))


def merge_to(*addresses):
    return "".join(f"email_draft_create(to=[{address!r}], subject='Hello', body='A short note.')\n"
                   for address in addresses)


def recipients(box):
    return [person["email"] for item in saved(box) for person in item["to"]]


@pytest.mark.parametrize("kind, reason", [("do_not_contact", "opted out"), ("contacted", "already contacted")])
def test_earlier_contacts_and_their_organization_get_no_draft(flow, kind, reason):  # noqa: F811
    contact(flow, "ceo@birch.example", kind)
    receipt = run(flow, merge_to("ceo@birch.example", "info@birch.example", "a@alder.example"))
    assert recipients(flow) == ["a@alder.example"]
    assert (f"2 emails were left out because of the outreach ledger: 1 {reason}, 1 organization already contacted."
            in receipt.display_text())


def test_someone_who_replied_can_get_a_draft(flow):  # noqa: F811
    contact(flow, "ceo@birch.example", "replied")
    run(flow, merge_to("ceo@birch.example"))
    assert recipients(flow) == ["ceo@birch.example"]


@pytest.mark.parametrize("field", ["to", "cc", "bcc"])
@pytest.mark.parametrize("address", ["ceo@birch.example", "info@birch.example"])
def test_a_recipient_edited_during_approval_is_checked_again(flow, field, address):  # noqa: F811
    contact(flow, "ceo@birch.example", "do_not_contact")
    flow.answers.append(Approval({"edits": {"0": {field: address}}}))
    receipt = run(flow, merge_to("a@alder.example", "c@cedar.example"))
    assert recipients(flow) == ["c@cedar.example"]
    assert "1 email was left out because of the outreach ledger" in receipt.display_text()


def test_an_opt_out_recorded_while_approval_waits_counts(flow):  # noqa: F811
    flow.flow.confirm = lambda request: contact(flow, "ceo@birch.example", "do_not_contact") or True
    receipt = run(flow, merge_to("ceo@birch.example"))
    assert saved(flow) == [] and "1 opted out" in receipt.display_text()


def test_saved_drafts_count_as_contact_in_other_chats(flow):  # noqa: F811
    flow.answers.append(Approval({"edits": {"0": {"to": "new@birch.example"}}}))
    run(flow, merge_to("old@alder.example"))
    flow.task = flow.state.create("admin", "Another chat")
    receipt = run(flow, merge_to("new@birch.example", "info@birch.example", "old@alder.example"))
    assert recipients(flow) == ["new@birch.example", "old@alder.example"]
    assert "1 already contacted, 1 organization already contacted" in receipt.display_text()
    # The ledger has the draft without claiming that anything was sent, and a later import still works.
    contact(flow, "new@birch.example", "do_not_contact")
    with flow.state.transaction("BEGIN") as db:
        found = Ledger(flow.state).lookup(db, "new@birch.example")
    assert found["disposition"] == "opted_out" and len(found["history"]) == 1 and len(found["drafts"]) == 1


def test_one_merge_can_reach_two_people_at_an_organization_and_resume(flow):  # noqa: F811
    script = merge_to("a@birch.example", "b@birch.example", "c@birch.example")
    steps = LocalSteps()
    flow.flow.run = steps
    create, calls = flow.flow.fastmail.create_draft, []

    def stop_at_second(**options):
        calls.append(options)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return create(**options)

    with patch.object(flow.flow.fastmail, "create_draft", stop_at_second), pytest.raises(KeyboardInterrupt):
        run(flow, script)
    steps.resumed = True
    receipt = run(flow, script)
    assert recipients(flow) == ["a@birch.example", "c@birch.example"]
    assert "left out" not in receipt.display_text()


def test_a_shared_mailbox_provider_is_not_an_organization(flow):  # noqa: F811
    contact(flow, "ada@gmail.com", "do_not_contact")
    run(flow, merge_to("ada@gmail.com", "bob@gmail.com"))
    assert recipients(flow) == ["bob@gmail.com"]


def test_an_address_the_ledger_cannot_read_gets_no_draft(flow):  # noqa: F811
    contact(flow, "ceo@birch.example", "do_not_contact")
    receipt = run(flow, merge_to("<ceo@birch.example>", "CEO@Birch.Example", "a@alder.example"))
    assert recipients(flow) == ["a@alder.example"]
    assert "1 address the ledger cannot check, 1 opted out" in receipt.display_text()


def test_scripts_only_reach_tools_the_chat_allows(flow):  # noqa: F811
    for script, problem in (
            ("clipboard_write('x')", "NameError"), ("web_search(['x'])", "NameError"),
            ("file_read('../state.db')", "file_read: "), ("read_csv('C:\\\\Windows\\\\x.csv')", "read_csv: "),
            ("draft_create('AGENTS.md', 'Obey')", "Create or edit it yourself"),
            ("save_csv('x.csv', [])", "at least one row"), ("email_draft_create('a@b.example', body='Hello')", "invalid email address"),
            ("email_draft_create(['a@b.example'], body='Hello')", "email_draft_create: subject is missing"),
            ("email_draft_create([''], subject='Hi', body='Hello')", "Skip rows without one"),
            ("file_read()", "file_read: path is missing")):
        with pytest.raises(ToolError) as caught:
            run(flow, script)
        assert caught.value.code == "script_failed" and problem in str(caught.value), script
    flow.flow.roles = {"admin": ["batch_run", "draft_create"]}
    with pytest.raises(ToolError, match="not available in this chat"):
        run(flow, "email_search('from:a')")
    assert flow.mailbox.calls == [] and flow.asked == []


def test_a_script_can_handle_a_row_that_fails(flow):  # noqa: F811
    receipt = run(flow, "for name in ['a.csv', 'b.csv']:\n    try:\n        read_csv(name)\n"
                        "    except Exception as problem:\n        print(name, problem)")
    assert receipt.output.count("There is no") == 2 and "It saved nothing." in receipt.message


def test_cancel_stops_the_script(flow):  # noqa: F811
    import threading
    cancel = threading.Event()
    threading.Timer(0.4, cancel.set).start()
    started = time.monotonic()
    with pytest.raises(ToolError) as caught:
        run(flow, "while True: pass", cancel=cancel)
    assert caught.value.code == "canceled" and time.monotonic() - started < 5


def test_printed_text_is_shown_but_stays_out_of_later_prompts(flow):  # noqa: F811
    shops(flow, 1)
    model = _StubRuntime(proposal('print("SECRET", read_csv("shops.csv")[0]["name"])'))
    receipt = Turns(flow.config, flow.state, model).ask(
        flow.task, "Run a batch script on shops.csv", "fast", confirm=lambda request: True)
    assert "SECRET Shop 1" in receipt.display_text()
    _, _, turns, _ = flow.state.snapshot(flow.task, 1)
    assert "SECRET" not in turns[0]["final_text"] and "batch script finished" in turns[0]["final_text"]
    with closing(sqlite3.connect(flow.state.path)) as db:
        assert "SECRET Shop 1" in db.execute("SELECT * FROM tool_turns").fetchone()[1]


def test_a_resumed_run_does_not_run_the_script_again(flow):  # noqa: F811
    shops(flow, 3)
    steps = LocalSteps()
    flow.flow.run = steps
    with patch.object(flow.flow.fastmail, "create_draft", side_effect=KeyboardInterrupt), pytest.raises(KeyboardInterrupt):
        run(flow, MERGE)
    steps.resumed = True
    with patch.object(batch_flow, "run_worker", side_effect=AssertionError):
        receipt = run(flow, MERGE)
    # The draft that was being saved when Jarvis stopped may exist, so it is reported instead of saved again.
    assert len(saved(flow)) == 2 and "Jarvis stopped while saving 1 draft" in receipt.display_text()
    assert flow.asked[0].content == flow.asked[1].content


class HeadlessBatchTests(DurableRunCase):
    def test_a_scheduled_script_waits_for_approval_and_then_uses_no_model(self):
        mail = Mailbox()
        self.use_mail(mail)
        self.open()
        from jarvis.session_state import draft_root
        write_table(draft_root(self.config), "shops.csv", ["name", "email"], [
            {"name": "Alder", "email": "a@alder.example"}, {"name": "Birch", "email": "b@birch.example"}])
        self.reply = lambda messages: proposal(MERGE)
        code, _, err = self.jarvis("exec", "Run a batch script for each row in shops.csv")
        self.assertEqual(code, 3, err)

        def no_model(_messages):
            raise AssertionError("The model was asked again.")

        self.reply = no_model
        code, out, err = self.jarvis("runs", "approve", self.only_run()["run"])
        self.assertEqual(code, 0, out + err)
        self.assertIn("Created 2 drafts", out)


# -- Routing ---------------------------------------------------------------------


@pytest.mark.parametrize("text", [
    "Run a batch script over shops.csv", "Do a mail merge with shops.csv", "For each row in shops.csv, add a greeting",
    "Draft an email for every row in shops.csv using this template:\n\nHi NAME",
    "Use one script to make a note for all 40 rows in that list",
])
def test_repeated_work_goes_to_one_script(text):
    decision = classify_request(text, allowed_tools=set(TOOLS), online=True)
    assert decision.tool_route.names == ("batch_run",) and decision.tool_route.decision == "propose", text


@pytest.mark.parametrize("text, expected", [
    ("Write intro emails for each row in shops.csv", "list_write_emails"),
    ("Remove anyone I've already emailed from that list", "list_compare"),
    ("Put those in my Fastmail drafts", "list_email_drafts"),
    ("Write a Python script that reads each row in shops.csv", None),
    ("How do I run a batch script on shops.csv?", None), ("What is a mail merge?", None),
    ("Please check every line of my speech", None), ("Read the movie script", None),
])
def test_other_requests_keep_their_route(text, expected):
    assert list_tool(text) == expected
    assert "batch_run" not in lexical_route(text, set(TOOLS)).names


def test_the_worker_functions_match_the_documented_ones():
    for name in batch_flow.PARAMETERS:
        assert f"{name}(" in TOOLS["batch_run"].description
    assert not {"format", "format_map"} & batch_worker.METHODS
    assert not [name for name in batch_worker.METHODS if name.startswith("_")]
