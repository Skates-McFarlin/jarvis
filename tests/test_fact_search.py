"""Per-turn lookup of saved memory facts: FTS5 and sqlite-vec tables, current facts only, RRF and the budget."""

import json
import tempfile
import unittest
from pathlib import Path

from jarvis.context_budget import dynamic_max_prompt_bytes, estimate_json_tokens, fit_memory_facts
from jarvis.core import MEMORY_FACTS_LABEL, Core
from jarvis.fact_search import FactIndex, prompt_facts
from jarvis.knowledge_vec import is_sqlite_vec_installed
from jarvis.memory import Memory
from jarvis.state import State
from tests.test_context_expansion import _make_config
from tests.test_hybrid_search import RenamedConceptEmbedder, SemanticConceptEmbedder


class FactIndexTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.state = State(Path(self.temp.name) / "state.db", "facts")
        self.memory = Memory(self.state)
        self.embedder = SemanticConceptEmbedder()

    def tearDown(self):
        self.temp.cleanup()

    def index(self, **kwargs):
        return FactIndex(self.state, **({"embedder": self.embedder} | kwargs))

    def keys(self, hits):
        return [hit["key"] for hit in hits]

    def indexed(self):
        with self.state.transaction("BEGIN") as db:
            return {row[0] for row in db.execute("SELECT assertion_id FROM memory_fact_index WHERE project=?",
                                                 (self.state.project,))}

    def test_text_search_matches_entity_key_and_value(self):
        self.memory.edit("client.ceo", "Rowan Hale", "user edit", entity="Birchwood Ltd")
        self.memory.edit("user.city", "Lives in Springfield.", "user edit")
        index = self.index(enable_vectors=False)
        self.assertEqual(self.keys(index.lookup("Who runs Birchwood?")), ["client.ceo"])  # entity
        self.assertEqual(self.keys(index.lookup("which city")), ["user.city"])  # key
        self.assertEqual(self.keys(index.lookup("Springfield weather")), ["user.city"])  # value
        hit = index.lookup("Birchwood")[0]
        self.assertEqual((hit["value"], hit["entity"], hit["retrieval_source"]), ("Rowan Hale", "Birchwood Ltd", "fts"))
        # The prompt names the entity only when the key does not.
        self.assertEqual(prompt_facts(index.lookup("Birchwood Springfield")),
                         {"client.ceo": {"value": "Rowan Hale", "about": "Birchwood Ltd"},
                          "user.city": "Lives in Springfield."})
        self.assertEqual(index.lookup("unrelated zebra"), [])

    @unittest.skipUnless(is_sqlite_vec_installed(), "sqlite-vec is not installed")
    def test_vectors_find_a_fact_with_no_shared_words_and_merge_with_text_ranking(self):
        self.memory.edit("account.terms", "Invoices go out monthly.", "user edit")
        self.memory.edit("release.day", "We ship on Thursdays.", "user edit")
        index = self.index()
        hits = index.lookup("How much is the subscription fee?")
        self.assertEqual(self.keys(hits), ["account.terms"])
        self.assertEqual(hits[0]["retrieval_source"], "vec")
        hits = index.lookup("When is the release rollout? Thursdays?")
        self.assertEqual(hits[0]["key"], "release.day")
        self.assertEqual(hits[0]["retrieval_source"], "hybrid")
        self.assertEqual(index.last_search_telemetry.mode, "hybrid")

    @unittest.skipUnless(is_sqlite_vec_installed(), "sqlite-vec is not installed")
    def test_facts_are_embedded_again_when_the_embedding_model_changes(self):
        self.memory.edit("account.terms", "Invoices go out monthly.", "user edit")
        self.memory.edit("release.day", "We ship on Thursdays.", "user edit")
        self.index().lookup("invoice")
        self.index().lookup("invoice")
        self.assertEqual(len(self.embedder.batch_calls), 1)
        renamed = RenamedConceptEmbedder()
        hits = self.index(embedder=renamed).lookup("How much is the subscription fee?")
        self.assertEqual([len(call) for call in renamed.batch_calls], [2])
        self.assertEqual((self.keys(hits), hits[0]["retrieval_source"]), (["account.terms"], "vec"))

    @unittest.skipUnless(is_sqlite_vec_installed(), "sqlite-vec is not installed")
    def test_each_fact_is_embedded_once(self):
        self.memory.edit("account.terms", "Invoices go out monthly.", "user edit")
        index = self.index()
        index.lookup("invoice")
        index.lookup("invoice again")
        self.assertEqual(len(self.embedder.batch_calls), 1)
        self.memory.edit("release.day", "We ship on Thursdays.", "user edit")
        index.lookup("invoice")
        self.assertEqual(self.embedder.batch_calls[-1], ["release\nrelease.day\nWe ship on Thursdays."])

    def test_only_facts_true_now_are_ranked(self):
        index = self.index()
        self.memory.edit("project.name", "Quillmoor", "user edit")
        self.assertEqual([hit["value"] for hit in index.lookup("project name")], ["Quillmoor"])
        self.memory.edit("project.name", "Brackenfold", "user edit")
        self.assertEqual([hit["value"] for hit in index.lookup("Quillmoor project name")], ["Brackenfold"])
        # A backdated row older than the current one does not displace it.
        self.memory.edit("project.name", "Ashgrove", "user edit", valid_from="2020-01-01")
        self.assertEqual([hit["value"] for hit in index.lookup("project name Ashgrove")], ["Brackenfold"])
        self.memory.edit("project.name", None, "user edit")
        self.assertEqual(index.lookup("project name Brackenfold Quillmoor"), [])
        self.assertEqual(self.indexed(), set())

    def test_conflicting_sprint_facts_are_left_out(self):
        for value in ("Red", "Blue", None):
            task = self.state.create("admin", "Sprint")
            if value:
                self.state.update(task, {"memory": {"brand.colour": value}})
            self.state.complete(task)
        self.memory.run()
        with self.state.transaction("BEGIN") as db:
            self.assertEqual(self.memory.resolve(db)["brand.colour"]["status"], "conflict")
        self.assertEqual(self.index().lookup("brand colour"), [])

    def test_entity_rename_reindexes_the_fact(self):
        self.memory.edit("client.ceo", "Rowan Hale", "user edit", entity="Birchwood Ltd")
        index = self.index(enable_vectors=False)
        self.assertEqual(self.keys(index.lookup("Birchwood")), ["client.ceo"])
        with self.state.transaction("BEGIN IMMEDIATE") as db:
            db.execute("UPDATE entities SET name='Alderbridge Group' WHERE name='Birchwood Ltd'")
        self.assertEqual(index.lookup("Birchwood"), [])
        self.assertEqual(self.keys(index.lookup("Alderbridge")), ["client.ceo"])

    def test_tables_are_per_project(self):
        self.memory.edit("user.city", "Lives in Springfield.", "user edit")
        other = FactIndex(State(self.state.path, "other"), enable_vectors=False)
        self.assertEqual(other.lookup("Springfield"), [])
        self.assertNotEqual(other.fts, self.index().fts)

    def test_standing_facts_come_first_whatever_the_message(self):
        self.memory.edit("user.city", "Lives in Springfield.", "user edit")
        self.memory.edit("preference.reply_style", "Prefers short replies.", "user edit")
        self.memory.edit("outreach.constraints", "Avoid a call request.", "user edit")
        index = self.index(enable_vectors=False)
        hits = index.lookup("Where do I live?")
        self.assertEqual([(hit["key"], hit["retrieval_source"]) for hit in hits],
                         [("outreach.constraints", "standing"), ("preference.reply_style", "standing"),
                          ("user.city", "fts")])  # "live" finds "Lives" through the stemmer.
        self.assertEqual(self.keys(index.lookup("Write a haiku")), ["outreach.constraints", "preference.reply_style"])

    def test_unavailable_embedder_falls_back_to_text_search(self):
        self.memory.edit("user.city", "Lives in Springfield.", "user edit")
        index = self.index(embedder=SemanticConceptEmbedder(available=False))
        self.assertEqual(self.keys(index.lookup("Springfield")), ["user.city"])
        self.assertEqual(index.last_search_telemetry.mode, "fts")

    def test_untrusted_facts_are_excluded_from_lookup_until_promoted(self):
        self.memory.edit("user.city", "Lives in Springfield.", "user edit")
        self.memory.edit("user.city", "Lives in Untrustedville.", "web import",
                         taint_level="untrusted", confidence=0.3)
        untrusted = self.memory.edit("partner.note", "Oakridge warehouse is open.", "web import",
                                     taint_level="untrusted", confidence=0.5)
        index = self.index(enable_vectors=False)
        self.assertEqual(index.lookup("Oakridge"), [])
        self.assertNotIn(untrusted["revision"], self.indexed())
        city_hits = index.lookup("Springfield")
        self.assertEqual([hit["value"] for hit in city_hits], ["Lives in Springfield."])
        self.assertEqual(index.lookup("Untrustedville"), [])

        promoted = self.memory.promote(untrusted["revision"], "user confirmed")
        hits = index.lookup("Oakridge")
        self.assertEqual([(hit["id"], hit["key"], hit["value"]) for hit in hits],
                         [(promoted["revision"], "partner.note", "Oakridge warehouse is open.")])
        self.assertNotIn(untrusted["revision"], self.indexed())
        self.assertIn(promoted["revision"], self.indexed())


class FitMemoryFactsTests(unittest.TestCase):
    def test_keeps_whole_facts_in_rank_order_and_skips_one_too_large(self):
        facts = {"a.first": {"value": "short"}, "b.large": {"value": "word " * 200}, "c.third": {"value": "tiny"}}
        fitted, truncated, signals = fit_memory_facts(facts, 36)
        self.assertEqual(list(fitted), ["a.first", "c.third"])
        self.assertTrue(truncated)
        self.assertEqual(signals, ())
        self.assertLessEqual(estimate_json_tokens(fitted), 36)
        self.assertEqual(fit_memory_facts(facts, 10_000), (facts, False, ()))
        self.assertEqual(fit_memory_facts(facts, 0), ({}, True, ()))
        self.assertEqual(fit_memory_facts({"preference.tone": {"value": "Formal"}}, 100)[2], ("user_preferences",))
        # With room for part of it, a long fact is condensed and marked rather than dropped.
        fitted, truncated, _ = fit_memory_facts(facts, 70)
        self.assertEqual(list(fitted), ["a.first", "b.large", "c.third"])
        self.assertTrue(fitted["b.large"]["value"].endswith("[truncated]"))
        self.assertTrue(truncated)
        self.assertLessEqual(estimate_json_tokens(fitted), 70)


class RequestContextTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        root = Path(self.temp.name)
        (root / "state").mkdir()
        self.cfg = _make_config(root, context=16384, max_prompt_bytes=dynamic_max_prompt_bytes(16384, 1024))
        self.state = State(self.cfg.state_dir / "jarvis.sqlite3", self.cfg.project)
        self.task = self.state.create("marketing", "Launch campaign")
        self.core = Core(self.cfg, self.state, None)
        # Text search only: the concept embedder puts every message without a concept word at one point.
        self.core.fact_embedder = SemanticConceptEmbedder(available=False)

    def tearDown(self):
        self.temp.cleanup()

    def test_matching_facts_go_after_the_current_message_and_the_system_prompt_stays_the_same(self):
        memory = Memory(self.state)
        memory.edit("product.name", "Examplia", "user edit")
        memory.edit("user.city", "Lives in Springfield.", "user edit")
        _, _, first = self.core.request_context(self.task, "What is the product name?")
        memory.edit("preference.tone", "Prefers a formal tone.", "user edit")
        _, _, second = self.core.request_context(self.task, "Which tone should the email use?")
        self.assertEqual(first[0], second[0])
        self.assertNotIn("Examplia", first[0]["content"])
        current = next(i for i, item in enumerate(first) if item["content"] == "What is the product name?")
        facts = first[current + 1]
        self.assertEqual(facts["role"], "user")
        self.assertTrue(facts["content"].startswith(MEMORY_FACTS_LABEL))
        self.assertEqual(json.loads(facts["content"][len(MEMORY_FACTS_LABEL):]), {"product.name": "Examplia"})
        self.assertIn("preference.tone", second[-1]["content"])
        self.assertNotIn("Springfield", str(second))

    def test_no_message_when_nothing_matches(self):
        Memory(self.state).edit("user.city", "Lives in Springfield.", "user edit")
        _, _, messages = self.core.request_context(self.task, "Write a haiku about the sea")
        self.assertEqual(messages[-1]["content"], "Write a haiku about the sea")
        self.assertFalse(any(MEMORY_FACTS_LABEL in str(item["content"]) for item in messages))

    def test_facts_are_fitted_to_the_system_bucket(self):
        memory = Memory(self.state)
        for index in range(8):
            memory.edit(f"product.note_{index}", f"Product detail {index}: " + "long words " * 40, "user edit")
        _, _, messages = self.core.request_context(self.task, "Tell me the product details",
                                                   context_limit=1536)
        facts = json.loads(messages[-1]["content"][len(MEMORY_FACTS_LABEL):])
        self.assertTrue(0 < len(facts) < 8)
        self.assertIn("system", self.core.last_budget_plan.truncated)
        plan = self.core.last_budget_plan
        self.assertLessEqual(plan.used["system"], plan.buckets["system"])


if __name__ == "__main__":
    unittest.main()
