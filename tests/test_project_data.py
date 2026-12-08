import json
import os
import tempfile
import unittest
from pathlib import Path

from jarvis.config import JarvisError
from jarvis.knowledge import Knowledge
from jarvis.ledger import Ledger
from jarvis.memory import Memory
from jarvis.state import State
from tests.outreach_workflow import EMAIL, FIXTURES, respond, run
from tests.fixture_server import fixture_server


class ProjectDataTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = self.folder / "state.sqlite3"
        self.state = State(self.path, "one")

    def test_index_revisions_and_scope_with_shared_database(self):
        root = self.folder / "sources"
        root.mkdir()
        original = root / "notes.md"
        original.write_text("# Section One\napple harvest\n\n# Section Two\nWater supplies.\n", encoding="utf-8")
        first = Knowledge(self.state)
        first.sync(root)
        second = Knowledge(State(self.path, "two"))
        with self.state.transaction("BEGIN") as db:
            result = first.search(db, '"harvest" NEAR(test) OR *')
            self.assertEqual([(r["heading"], r["first_line"]) for r in result], [("Section One", 2)])
            old_hash = result[0]["sha256"]
            self.assertEqual(second.search(db, "harvest"), [])
        second.sync(root)
        original.write_text("# Revised\nblueberry harvest\n", encoding="utf-8")
        first.sync(root)
        with self.state.transaction("BEGIN") as db:
            self.assertEqual(first.search(db, "apple"), [])
            self.assertNotEqual(first.search(db, "harvest")[0]["sha256"], old_hash)
            self.assertEqual(second.search(db, "apple")[0]["sha256"], old_hash)
        original.unlink()
        first.sync(root)
        with self.state.transaction("BEGIN") as db:
            self.assertFalse(first.search(db, "harvest"))
            self.assertTrue(second.search(db, "harvest"))

    def test_unreadable_and_linked_files_do_not_block_other_updates(self):
        root = self.folder / "sources"
        root.mkdir()
        source = root / "a-good.txt"
        source.write_text("known baseline", encoding="utf-8")
        knowledge = Knowledge(self.state)
        knowledge.sync(root)
        source.write_text("new revision", encoding="utf-8")
        bad = root / "z-bad.txt"
        bad.write_bytes(b"\xff")
        report = knowledge.sync(root)
        self.assertEqual([(issue["path"], issue["code"]) for issue in report["issues"]],
                         [("z-bad.txt", "unreadable")])
        with self.state.transaction("BEGIN") as db:
            self.assertFalse(knowledge.search(db, "baseline"))
            self.assertTrue(knowledge.search(db, "revision"))
        bad.unlink()
        outside = self.folder / "outside.txt"
        outside.write_text("outside knowledge scope", encoding="utf-8")
        os.link(outside, bad)
        self.assertRegex(knowledge.sync(root)["issues"][0]["detail"], "Linked paths")
        with self.state.transaction("BEGIN") as db:
            self.assertFalse(knowledge.search(db, "outside"))

    def test_ledger_atomic_batch_and_opt_out_precedence(self):
        ledger = Ledger(self.state)
        for file in ("ledger-initial.json", "ledger-revision.json"):
            ledger.import_json((FIXTURES / file).read_text(encoding="utf-8"))

        def batch(*rows):
            return json.dumps({"events": [{"email": EMAIL, "note": "Sample", "source": "Test", **row} for row in rows]})

        def event(key, day, kind):
            return {"event_key": key, "day": day, "kind": kind}

        with self.assertRaisesRegex(JarvisError, "Ledger conflict"):
            ledger.import_json(batch(event("would-be-inserted", "2026-12-04", "contacted"),
                                     event("mira-reply", "2026-12-05", "bounced")))
        with self.state.transaction("BEGIN") as db:
            self.assertEqual(len(ledger.lookup(db, EMAIL)["history"]), 2)
        ledger.import_json(batch(event("old-bounce", "2026-11-01", "bounced")))
        with self.state.transaction("BEGIN") as db:
            self.assertEqual(ledger.lookup(db, EMAIL)["status"], "replied")
        ledger.import_json(batch(event("opt-out", "2026-12-03", "do_not_contact"),
                                 event("later-import", "2026-12-04", "replied")))
        other = Ledger(State(self.path, "two"))
        with self.state.transaction("BEGIN") as db:
            self.assertEqual(ledger.lookup(db, EMAIL)["status"], "do_not_contact")
            with self.assertRaisesRegex(JarvisError, "No contact found"):
                other.lookup(db, EMAIL)

    def test_explicit_memory_edit_overrides_later_jobs_and_can_be_forgotten(self):
        memory = Memory(self.state)
        memory.edit("product.name", "Current", "founder correction")
        for index in range(3):
            task = self.state.create("admin", f"Objective {index}")
            self.state.update(task, {"memory": {"product.name": "Old"}, "facts": ["Transient explicit fact"]})
            self.state.complete(task)
        self.assertEqual(memory.run(), [{"generation": 1, "assertions": 3}])
        with self.state.transaction("BEGIN") as db:
            resolved = memory.prompt_records(db)
            self.assertEqual(set(resolved), {"product.name"})
            self.assertEqual(resolved["product.name"]["value"], "Current")
        memory.edit("product.name", None, "founder removed preference")
        with self.state.transaction("BEGIN") as db:
            self.assertEqual(memory.prompt_records(db), {})
            self.assertEqual(len(memory.resolve(db, history=True)["product.name"]["history"]), 5)
            self.assertFalse(Memory(State(self.path, "two")).resolve(db))

    def test_synthetic_workflow_through_fresh_cli_processes(self):
        with fixture_server(respond) as server:
            result = run(self.folder, server)
        self.assertTrue(result["identical_after_process_restart"])
        self.assertFalse(result["outbound_send"])
