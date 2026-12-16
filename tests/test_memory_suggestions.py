import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

from jarvis.config import JarvisError, Mode
from jarvis.memory import MAX_PENDING, Memory, capture_turn, new_prompt_session
from jarvis.memory_suggest import (
    IDLE_FLUSH_SECONDS,
    Facts,
    MemorySuggester,
    has_durable_fact_cue,
    parse_facts,
    suggest,
    trivial,
)
from jarvis.runtime import Result
from jarvis.state import State


USER = "Our project is called Quillmoor and I prefer short replies without bullet lists."


def facts(*items):
    return json.dumps({"facts": [dict(zip(("key", "value", "quote", "replaces"), item)) for item in items]})


class FakeRuntime:
    def __init__(self, text):
        self.text = text
        self.calls = []

    def generate(self, messages, mode_name, mode, on_text=None, **kwargs):
        self.calls.append({"messages": messages, "mode_name": mode_name, "mode": mode, **kwargs})
        return Result(text=self.text, finish_reason="stop")


def chat_turn(state, text=USER, task_id=None):
    """Save a chat turn and return the episode for it."""
    with state.transaction("BEGIN IMMEDIATE") as db:
        if task_id is None or db.execute("SELECT 1 FROM tasks WHERE id=?", (task_id,)).fetchone() is None:
            task_id = db.execute("INSERT INTO tasks(id,project,role,goal) VALUES(?,?,'admin','Chat')",
                                 (task_id, state.project)).lastrowid
        turn_id = db.execute("INSERT INTO turns(task_id,generation,user_text,final_text) VALUES(?,1,?,'Noted.')",
                             (task_id, text)).lastrowid
        return capture_turn(db, turn_id)


def config(**memory):
    return SimpleNamespace(modes={"fast": Mode(max_tokens=1024, temperature=0.7, top_p=0.9, top_k=40)},
                           memory=memory)


class MemorySuggestionStoreTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.state = State(Path(self.temp.name) / "state.db", "demo")
        self.memory = Memory(self.state)
        self.chat = {number: chat_turn(self.state, f"Turn {number}: {USER}") for number in range(1, 4)}
        new_prompt_session()

    def tearDown(self):
        self.temp.cleanup()

    def records(self, frozen=False):
        with self.state.transaction("BEGIN") as db:
            return self.memory.prompt_records(db, frozen=frozen)

    def test_pending_suggestion_stays_out_of_prompts_until_next_session(self):
        staged = self.memory.propose_fact("project.name", "The project is called Quillmoor.", self.chat[1],
                                          quote="Our project is called Quillmoor")
        self.assertEqual(staged["status"], "pending")
        self.assertEqual(self.records(), {})
        self.assertEqual([row["key"] for row in self.memory.pending()], ["project.name"])

        accepted = self.memory.accept(staged["id"])
        self.assertEqual(accepted["applies"], "next_session")
        self.assertEqual(self.memory.pending(), [])
        self.assertIn("project.name", self.records())
        self.assertNotIn("project.name", self.records(frozen=True))

        new_prompt_session()
        self.assertEqual(self.records(frozen=True)["project.name"]["value"], "The project is called Quillmoor.")

    def test_manual_edits_still_apply_at_once(self):
        self.memory.edit("product.name", "Examplia", "user edit")
        self.assertEqual(self.records(frozen=True)["product.name"]["value"], "Examplia")

    def test_edited_acceptance_and_dismissal(self):
        first = self.memory.propose_fact("preference.reply_style", "Prefers short replies.", self.chat[1])
        second = self.memory.propose_fact("user.city", "Lives in Springfield.", self.chat[1])
        self.memory.accept(first["id"], "  Prefers short replies   without bullet lists. ")
        self.memory.dismiss(second["id"])
        self.assertEqual(self.records()["preference.reply_style"]["value"],
                         "Prefers short replies without bullet lists.")
        self.assertNotIn("user.city", self.records())
        with self.assertRaises(JarvisError):
            self.memory.accept(second["id"])
        with self.assertRaises(JarvisError):
            self.memory.dismiss(first["id"])
        again = self.memory.propose_fact("user.city", "lives in  springfield.", self.chat[2])
        self.assertEqual(again["status"], "dismissed")

    def test_duplicates_and_same_key_updates(self):
        self.memory.edit("project.name", "Quillmoor", "user edit")
        self.assertEqual(self.memory.propose_fact("project.title", "quillmoor", self.chat[1])["status"], "duplicate")
        first = self.memory.propose_fact("preference.tone", "Prefers a formal tone.", self.chat[1])
        self.assertEqual(self.memory.propose_fact("preference.tone", "Prefers a formal tone.", self.chat[2])["status"],
                         "duplicate")
        updated = self.memory.propose_fact("preference.tone", "Prefers a casual tone.", self.chat[3])
        self.assertEqual((updated["status"], updated["id"]), ("updated", first["id"]))
        pending = self.memory.pending()
        self.assertEqual([(row["key"], row["value"], row["episode_id"]) for row in pending],
                         [("preference.tone", "Prefers a casual tone.", self.chat[3])])
        self.assertEqual(pending[0]["source"], "chat turn 3")

    def test_replacement_shows_old_value_and_other_key_is_forgotten_on_accept(self):
        self.memory.edit("project.name", "Quillmoor", "user edit")
        same = self.memory.propose_fact("project.name", "Brackenfold", self.chat[1])
        self.assertEqual((same["replaces_key"], same["replaces_value"]), ("project.name", "Quillmoor"))
        self.memory.dismiss(same["id"])

        other = self.memory.propose_fact("project.title", "Brackenfold", self.chat[2], replaces="project.name")
        self.assertEqual((other["replaces_key"], other["replaces_value"]), ("project.name", "Quillmoor"))
        self.memory.accept(other["id"])
        records = self.records()
        self.assertNotIn("project.name", records)
        self.assertEqual(records["project.title"]["value"], "Brackenfold")
        # Both revisions wait for the next session, so this session's prompt keeps the old fact.
        frozen = self.records(frozen=True)
        self.assertEqual(frozen["project.name"]["value"], "Quillmoor")
        self.assertNotIn("project.title", frozen)

    def test_queue_is_capped_and_stale_items_expire(self):
        for index in range(MAX_PENDING + 3):
            self.memory.propose_fact(f"note.item_{index}", f"Fact number {index}.", self.chat[1])
        pending = self.memory.pending()
        self.assertEqual(len(pending), MAX_PENDING)
        self.assertNotIn("note.item_0", {row["key"] for row in pending})
        with self.state.transaction("BEGIN IMMEDIATE") as db:
            db.execute("UPDATE memory_suggestions SET created_at=datetime('now','-15 days') WHERE key='note.item_5'")
        self.assertNotIn("note.item_5", {row["key"] for row in self.memory.pending()})

    def test_possible_contradiction_under_another_key_is_shown_for_review(self):
        self.memory.edit("user.name", "Robin", "user edit")
        self.memory.edit("preference.tone", "Prefers a formal tone.", "user edit")
        staged = self.memory.propose_fact("profile.name", "Robin Vale", self.chat[1])
        self.assertEqual(staged["status"], "pending")
        self.assertEqual(staged["possible_conflicts"], [{"key": "user.name", "value": "Robin"}])
        self.assertEqual(self.memory.pending()[0]["conflicts"], [{"key": "user.name", "value": "Robin"}])
        # A key the main model names is shown too; a replaced key is shown as replaced instead.
        self.memory.check_conflicts = lambda *args: ["preference.tone"]
        style = self.memory.propose_fact("preference.style", "Prefers casual replies.", self.chat[2])
        self.assertEqual(style["possible_conflicts"], [{"key": "preference.tone", "value": "Prefers a formal tone."}])
        replaced = self.memory.propose_fact("preference.voice", "Prefers casual replies, always.", self.chat[3],
                                            replaces="preference.tone")
        self.assertEqual(replaced["possible_conflicts"], [])

    def test_suggestion_table_from_before_conflicts_gains_the_column(self):
        path = Path(self.temp.name) / "old.db"
        State(path, "demo")
        with State(path, "demo").transaction("BEGIN IMMEDIATE") as db:
            db.execute("ALTER TABLE memory_suggestions DROP COLUMN conflicts")
        memory = Memory(State(path, "demo"))
        memory.propose_fact("project.name", "Quillmoor", chat_turn(memory.state))
        self.assertEqual(memory.pending()[0]["conflicts"], [])

    def test_prompt_facts_leave_out_source_and_revision(self):
        self.memory.edit("project.name", "Quillmoor", "chat 4, 2026-12-11 09:30")
        with self.state.transaction("BEGIN") as db:
            self.assertEqual(self.memory.prompt_facts(db), {"project.name": {"value": "Quillmoor"}})

    def test_suggestions_are_kept_per_project(self):
        self.memory.propose_fact("project.name", "Quillmoor", self.chat[1])
        self.assertEqual(Memory(State(self.state.path, "other")).pending(), [])


class ExtractionTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.state = State(Path(self.temp.name) / "state.db", "demo")
        for task_id in (1, 7):
            chat_turn(self.state, USER, task_id)
        new_prompt_session()

    def tearDown(self):
        self.temp.cleanup()

    def test_trivial_turns(self):
        for text in ("thanks", "ok thanks!", "Good morning", "yes please", "Sounds good, thanks."):
            self.assertTrue(trivial(text), text)
        self.assertFalse(trivial(USER))

    def test_facts_must_quote_the_user_and_keep_names_from_the_user(self):
        raw = facts(
            ("project.name", "The project is called Quillmoor.", "Our project is called Quillmoor", None),
            ("preference.reply_style", "Prefers short replies.", "I prefer short replies", None),
            ("vendor.contact", "The vendor contact is Dana Reyes.", "short replies", None),
        )
        kept = parse_facts(raw, USER)
        self.assertEqual([fact.key for fact in kept], ["project.name", "preference.reply_style"])
        raw = facts(
            ("project.deadline", "The deadline is 2027-01-04.", "Our project is called Quillmoor", None),
            ("project.owner", "The owner is Quillmoor Labs.", "the email says so", None),
            ("project.site", "The site is https://example.com/x.", "Our project is called Quillmoor", None),
        )
        self.assertEqual(parse_facts(raw, USER), [])
        # More facts than the schema allows are rejected as a whole.
        self.assertEqual(parse_facts(facts(*[("note.a", "Prefers short replies.", "short replies", None)] * 4),
                                     USER), [])

    def test_names_only_in_the_assistant_reply_are_dropped(self):
        runtime = FakeRuntime(facts(("project.lead", "The project lead is Dana.", "I prefer short replies", None)))
        self.assertEqual(suggest(config(), self.state, runtime, 7, USER, "Noted: Dana leads the project."), [])
        self.assertIn("assistant_reply", runtime.calls[0]["messages"][1]["content"])  # Still read as context.
        self.assertEqual(Memory(self.state).pending(), [])

    def test_invalid_output_and_schema(self):
        self.assertEqual(parse_facts("not json", USER), [])
        self.assertEqual(parse_facts(json.dumps({"facts": [{"key": "Bad Key"}]}), USER), [])
        schema = Facts.model_json_schema()
        self.assertEqual(schema["properties"]["facts"]["maxItems"], 3)

    def test_suggest_runs_at_temperature_zero_with_schema(self):
        runtime = FakeRuntime(facts(("project.name", "The project is called Quillmoor.",
                                     "Our project is called Quillmoor", None)))
        staged = suggest(config(), self.state, runtime, 7, USER)
        self.assertEqual([item["key"] for item in staged], ["project.name"])
        call = runtime.calls[0]
        self.assertEqual(call["mode"].temperature, 0)
        self.assertLessEqual(call["mode"].max_tokens, 400)
        self.assertEqual(call["envelope"], Facts.model_json_schema())
        self.assertEqual(Memory(self.state).pending()[0]["task_id"], 7)
        pending = Memory(self.state).pending()[0]
        with self.state.transaction("BEGIN") as db:
            turn = db.execute("SELECT id FROM turns WHERE task_id=7").fetchone()[0]
        self.assertEqual((pending["kind"], pending["ref"], pending["source"]), ("turn", str(turn), f"chat turn {turn}"))
        # Known and pending facts are passed so the model does not repeat them.
        payload = json.loads(call["messages"][1]["content"].split("\n", 1)[1])
        self.assertEqual(payload["pending_suggestions"], {})
        suggest(config(), self.state, runtime, 7, USER)
        payload = json.loads(runtime.calls[1]["messages"][1]["content"].split("\n", 1)[1])
        self.assertIn("project.name", payload["pending_suggestions"])

    def test_scheduler_hides_untrusted_replies_and_honors_config(self):
        runtime = FakeRuntime(facts())
        reply = Result(text="The email says the project lead is Dana.", finish_reason="stop")

        def turns(untrusted, **memory):
            return SimpleNamespace(config=config(**memory), state=self.state, runtime=runtime,
                                   last_turn_untrusted=untrusted)

        suggester = MemorySuggester(idle_seconds=60.0)
        self.assertIsNone(suggester.schedule(turns(True), 1, USER, reply))
        # Deferred: nothing runs until flushed.
        self.assertEqual(len(runtime.calls), 0)
        suggester.flush().join(5)
        self.assertNotIn("assistant_reply", runtime.calls[-1]["messages"][1]["content"])

        self.assertIsNone(suggester.schedule(turns(False), 1, USER, reply))
        suggester.flush().join(5)
        self.assertIn("assistant_reply", runtime.calls[-1]["messages"][1]["content"])

        self.assertIsNone(suggester.schedule(turns(False, suggestions=False), 1, USER, reply))
        self.assertIsNone(suggester.schedule(turns(False), 1, "thanks!", reply))
        self.assertIsNone(suggester.schedule(turns(False), 1, "What is the capital of France?", reply))
        canceled = Result(text="partial", finish_reason="stop", canceled=True)
        self.assertIsNone(suggester.schedule(turns(False), 1, USER, canceled))
        self.assertIsNone(suggester.flush())
        self.assertEqual(len(runtime.calls), 2)

    def test_new_turn_cancels_a_running_pass(self):
        started, release = threading.Event(), threading.Event()

        class SlowRuntime:
            def generate(self, messages, mode_name, mode, on_text=None, *, cancel=None, **kwargs):
                started.set()
                release.wait(5)
                return Result(text=facts(("project.name", "The project is called Quillmoor.",
                                          "Our project is called Quillmoor", None)),
                              finish_reason="stop", canceled=cancel.is_set())

        notified = []
        suggester = MemorySuggester(idle_seconds=60.0)
        suggester.listeners.append(notified.append)
        turns = SimpleNamespace(config=config(), state=self.state, runtime=SlowRuntime(),
                                last_turn_untrusted=True)
        suggester.schedule(turns, 1, USER, Result(text="ok", finish_reason="stop"))
        thread = suggester.flush()
        self.assertTrue(started.wait(5))
        suggester.cancel()
        release.set()
        thread.join(5)
        self.assertEqual((notified, Memory(self.state).pending()), ([], []))

    def test_lexical_pre_gate_filters_non_fact_turns_and_allows_durable_cues(self):
        self.assertEqual(IDLE_FLUSH_SECONDS, 300.0)
        for text in (
            USER,
            "My name is Robin and I live in Springfield.",
            "Remember that I work in Eastern time.",
            "Always reply in plain text without tables.",
            "Never include greetings in draft emails.",
            "Our product deadline is next month and our budget is fixed.",
        ):
            self.assertTrue(has_durable_fact_cue(text), text)
        for text in (
            "What is the capital of France?",
            "How does binary search work in Python?",
            "Explain the difference between TCP and UDP.",
            "Convert 100 kilometers to miles.",
        ):
            self.assertFalse(has_durable_fact_cue(text), text)


if __name__ == "__main__":
    unittest.main()
