"""Phase 2 unit tests: single-file sqlite-vec + FTS5 + RRF hybrid search and FTS5-only fallback."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from jarvis.knowledge import Knowledge
from jarvis.knowledge_vec import (
    DEFAULT_EMBEDDING_DIMS,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_RRF_K,
    FastEmbedCpuEmbedder,
    is_sqlite_vec_installed,
    normalize_vector,
    reciprocal_rank_fusion,
    use_vector_model,
)
from jarvis.state import State


class SemanticConceptEmbedder:
    """Deterministic CPU-only concept embedder for testing real sqlite-vec vec0 + RRF.

    Maps semantic concept clusters (synonyms/paraphrases with zero keyword overlap)
    into orthogonal 8-dimensional unit vectors so tests run offline with zero GPU use.
    """

    CONCEPTS = (
        ("billing", "invoice", "pricing", "fee", "cost", "subscription", "charge", "tariff", "payment"),
        ("deploy", "rollout", "release", "launch", "ship", "production", "cutover"),
        ("security", "encryption", "privacy", "local", "offline", "airgap", "credential", "secret"),
        ("latency", "speed", "throughput", "fast", "streaming", "realtime", "responsiveness"),
        ("onboarding", "training", "orientation", "starter", "handbook", "setup"),
        ("warranty", "refund", "guarantee", "cancellation", "termination"),
        ("hardware", "vram", "gpu", "memory", "quantization", "context"),
        ("voice", "speech", "audio", "microphone", "tts", "barge"),
    )

    def __init__(self, *, available: bool = True) -> None:
        self._available = available
        self.batch_calls: list[list[str]] = []
        self.query_calls: list[str] = []

    @property
    def dimensions(self) -> int:
        return len(self.CONCEPTS)

    @property
    def model_name(self) -> str:
        return "test-semantic-concept-cpu"

    def is_available(self) -> bool:
        return self._available

    def _encode(self, text: str) -> list[float]:
        lowered = text.lower()
        vec = [0.05] * len(self.CONCEPTS)
        for idx, terms in enumerate(self.CONCEPTS):
            hits = sum(1 for term in terms if term in lowered)
            vec[idx] += float(hits)
        return normalize_vector(vec)

    def embed_batch(self, texts):
        items = list(texts)
        self.batch_calls.append(items)
        return [self._encode(t) for t in items]

    def embed_query(self, text: str):
        self.query_calls.append(text)
        return self._encode(text)


class RenamedConceptEmbedder(SemanticConceptEmbedder):
    """The same vectors under another model name, as after the embedding model is changed."""

    @property
    def model_name(self) -> str:
        return "test-other-concept-cpu"


class HybridSearchTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.docs = self.root / "docs"
        self.docs.mkdir(parents=True)
        self.state = State(self.root / "state" / "jarvis.sqlite3", "hybrid-test")

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_transactional_insert_hash_skip_update_and_delete(self) -> None:
        self.assertTrue(is_sqlite_vec_installed(), "sqlite-vec must be installed in test env")
        embedder = SemanticConceptEmbedder()
        knowledge = Knowledge(self.state, embedder=embedder)
        self.assertTrue(knowledge.vector_search_enabled)

        doc_a = self.docs / "commercial.md"
        doc_b = self.docs / "ops.md"
        doc_a.write_text("# Commercial\nMonthly subscription tariff is $1200.\n", encoding="utf-8")
        doc_b.write_text("# Operations\nAirgap deployment keeps credentials offline.\n", encoding="utf-8")

        res1 = knowledge.sync(self.docs, select=True)
        self.assertEqual(res1["added"], 2)
        self.assertEqual(len(embedder.batch_calls), 1)
        self.assertEqual(len(embedder.batch_calls[0]), 2)

        with self.state.transaction("BEGIN") as db:
            sec_count = db.execute("SELECT count(*) FROM knowledge_sections").fetchone()[0]
            fts_count = db.execute(f"SELECT count(*) FROM {knowledge.fts}").fetchone()[0]
            vec_count = db.execute(f"SELECT count(*) FROM {knowledge.vec_table}").fetchone()[0]
            self.assertEqual((sec_count, fts_count, vec_count), (2, 2, 2))

        # Re-sync unchanged folder -> hash-based skip must NOT re-embed!
        res2 = knowledge.sync(self.docs)
        self.assertEqual(res2["unchanged"], 2)
        self.assertEqual(res2["added"], 0)
        self.assertEqual(res2["updated"], 0)
        self.assertEqual(len(embedder.batch_calls), 1)

        # Update doc_a -> only doc_a re-embedded, counts remain in sync
        doc_a.write_text("# Commercial\nUpdated annual billing fee is $10000.\n", encoding="utf-8")
        res3 = knowledge.sync(self.docs)
        self.assertEqual(res3["updated"], 1)
        self.assertEqual(res3["unchanged"], 1)
        self.assertEqual(len(embedder.batch_calls), 2)
        self.assertEqual(len(embedder.batch_calls[1]), 1)

        # Delete doc_b -> removed transactionally from sections, FTS5, and vec0
        doc_b.unlink()
        res4 = knowledge.sync(self.docs)
        self.assertEqual(res4["deleted"], 1)
        with self.state.transaction("BEGIN") as db:
            sec_count = db.execute("SELECT count(*) FROM knowledge_sections").fetchone()[0]
            fts_count = db.execute(f"SELECT count(*) FROM {knowledge.fts}").fetchone()[0]
            vec_count = db.execute(f"SELECT count(*) FROM {knowledge.vec_table}").fetchone()[0]
            self.assertEqual((sec_count, fts_count, vec_count), (1, 1, 1))

    def vector_model(self, table):
        with self.state.transaction("BEGIN") as db:
            row = db.execute("SELECT model,dimensions FROM vector_models WHERE vector_table=?", (table,)).fetchone()
            count = db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
        return tuple(row), count

    def test_vectors_are_embedded_again_when_the_embedding_model_changes(self) -> None:
        (self.docs / "fees.md").write_text("# Commercial\nMonthly subscription tariff is $1200.\n", encoding="utf-8")
        (self.docs / "ops.md").write_text("# Operations\nAirgap deployment keeps credentials offline.\n",
                                          encoding="utf-8")
        first = SemanticConceptEmbedder()
        knowledge = Knowledge(self.state, embedder=first)
        knowledge.sync(self.docs, select=True)
        self.assertEqual(self.vector_model(knowledge.vec_table), (("test-semantic-concept-cpu", 8), 2))

        # The same model keeps its vectors.
        Knowledge(self.state, embedder=first).sync(self.docs)
        self.assertEqual(len(first.batch_calls), 1)

        second = RenamedConceptEmbedder()
        knowledge = Knowledge(self.state, embedder=second)
        self.assertEqual(self.vector_model(knowledge.vec_table), (("test-other-concept-cpu", 8), 0))
        knowledge.sync(self.docs)  # No file changed, but every passage is embedded again.
        self.assertEqual(sorted(len(call) for call in second.batch_calls), [2])
        self.assertEqual(self.vector_model(knowledge.vec_table), (("test-other-concept-cpu", 8), 2))
        with self.state.transaction("BEGIN") as db:
            hits = knowledge.search(db, "How much is the invoice pricing?")
        self.assertEqual(hits[0]["path"], "fees.md")
        self.assertIn(hits[0]["retrieval_source"], {"vec", "hybrid"})

    def test_vectors_saved_before_the_model_was_recorded_belong_to_the_default_model(self) -> None:
        class Named:
            def __init__(self, model_name, dimensions=DEFAULT_EMBEDDING_DIMS):
                self.model_name, self.dimensions = model_name, dimensions

        cleared = []
        self.assertFalse(use_vector_model(self.state, "old_vectors", Named(DEFAULT_EMBEDDING_MODEL), cleared.append))
        self.assertEqual(cleared, [])
        self.assertTrue(use_vector_model(self.state, "older_vectors", Named("other/model"), cleared.append))
        self.assertTrue(use_vector_model(self.state, "old_vectors", Named(DEFAULT_EMBEDDING_MODEL, 768),
                                         cleared.append))
        self.assertEqual(len(cleared), 2)
        with self.state.transaction("BEGIN") as db:
            self.assertEqual(sorted(tuple(row) for row in db.execute("SELECT * FROM vector_models")),
                             [("old_vectors", DEFAULT_EMBEDDING_MODEL, 768), ("older_vectors", "other/model", 384)])

    def test_hybrid_rrf_beats_keyword_only_on_semantic_paraphrase(self) -> None:
        embedder = SemanticConceptEmbedder()
        knowledge = Knowledge(self.state, embedder=embedder)

        (self.docs / "fees.md").write_text(
            "# Commercial Terms\nThe enterprise subscription tariff is billed annually at $12,000.\n",
            encoding="utf-8",
        )
        (self.docs / "rollout.md").write_text(
            "# Release Checklist\nProduction cutover happens every Tuesday morning.\n",
            encoding="utf-8",
        )
        knowledge.sync(self.docs, select=True)

        # Paraphrase query shares ZERO keywords with fees.md ("payment invoice cost" vs "subscription tariff billed")
        paraphrase = "What is the payment invoice cost?"

        # Keyword-only FTS5 returns nothing for this paraphrase
        fts_only = Knowledge(self.state, enable_vectors=False)
        with self.state.transaction("BEGIN") as db:
            fts_hits = fts_only.search(db, paraphrase, limit=3)
            self.assertEqual(fts_hits, [])

            # Hybrid search finds fees.md via sqlite-vec KNN + RRF and preserves exact provenance
            hybrid_hits = knowledge.search(db, paraphrase, limit=3)
            self.assertGreaterEqual(len(hybrid_hits), 1)
            top = hybrid_hits[0]
            self.assertEqual(top["path"], "fees.md")
            self.assertEqual(top["heading"], "Commercial Terms")
            self.assertEqual((top["first_line"], top["last_line"]), (2, 2))
            self.assertTrue(top["sha256"])
            self.assertEqual(top["retrieval_source"], "vec")
            assert knowledge.last_search_telemetry is not None
            self.assertEqual(knowledge.last_search_telemetry.mode, "vec")

            # Query with both keyword + semantic match -> source is "hybrid"
            both_hits = knowledge.search(db, "subscription tariff billing", limit=3)
            self.assertEqual(both_hits[0]["path"], "fees.md")
            self.assertEqual(both_hits[0]["retrieval_source"], "hybrid")
            assert knowledge.last_search_telemetry is not None
            self.assertEqual(knowledge.last_search_telemetry.mode, "hybrid")

    def test_source_code_is_found_by_its_lines_and_gets_no_vectors(self) -> None:
        embedder = SemanticConceptEmbedder()
        knowledge = Knowledge(self.state, embedder=embedder)
        (self.docs / "fees.md").write_text("# Terms\nThe subscription tariff is billed annually.\n", encoding="utf-8")
        (self.docs / "metrics.ts").write_text(
            "export const unrelated = 1;\n\nexport function calculateSellThrough(sold: number) {\n  return sold;\n}\n",
            encoding="utf-8")
        knowledge.sync(self.docs, select=True)
        self.assertEqual(sum(map(len, embedder.batch_calls)), 1)
        with self.state.transaction() as db:
            code_id = db.execute("SELECT id FROM knowledge_sections WHERE path='metrics.ts'").fetchone()[0]
            hit = knowledge.search(db, "sell through", limit=3)[0]
            self.assertEqual((hit["path"], hit["retrieval_source"]), ("metrics.ts", "code"))
            self.assertIn("calculateSellThrough", hit["body"])
            self.assertLessEqual(hit["first_line"], 3)
            # A word inside a longer word is not a match.
            self.assertEqual([row["path"] for row in knowledge.search(db, "rough", limit=3)], [])
            # A vector stored for code by an earlier version goes at the next sync.
            db.execute(f"INSERT INTO {knowledge.vec_table}(chunk_id,embedding) SELECT ?,embedding FROM {knowledge.vec_table}",
                       (code_id,))
        knowledge.sync(self.docs)
        self.assertEqual(knowledge.status()["hybrid_search"]["vector_count"], 1)

    def test_rrf_formula_deduplication_and_provenance(self) -> None:
        row_1 = {"id": 1, "path": "spec.pdf", "heading": "Pricing", "first_line": 1, "last_line": 1,
                 "part": 0, "body": "Pricing details", "sha256": "aaa", "location": "Page 3"}
        row_2 = {"id": 2, "path": "notes.md", "heading": "Intro", "first_line": 1, "last_line": 5,
                 "part": 0, "body": "Intro text", "sha256": "bbb", "location": None}
        # Overlapping passage in notes.md lines 4-8 under same heading
        row_2_overlap = {"id": 3, "path": "notes.md", "heading": "Intro", "first_line": 4, "last_line": 8,
                         "part": 1, "body": "Overlapping text", "sha256": "bbb", "location": None}

        fused, total = reciprocal_rank_fusion([row_2, row_1], [row_1, row_2_overlap], k=DEFAULT_RRF_K, limit=3)
        self.assertEqual(total, 3)
        # row_1 appears at rank 2 in FTS and rank 1 in VEC -> highest RRF score
        self.assertEqual(fused[0]["id"], 1)
        self.assertEqual(fused[0]["retrieval_source"], "hybrid")
        self.assertEqual(fused[0]["location"], "Page 3")
        expected_score = round((1.0 / (60 + 2)) + (1.0 / (60 + 1)), 8)
        self.assertAlmostEqual(fused[0]["rrf_score"], expected_score, places=7)
        # row_2_overlap overlaps row_2 (same path, same heading, lines 1-5 vs 4-8) -> deduplicated
        self.assertEqual([r["id"] for r in fused], [1, 2])

    def test_graceful_fts5_only_fallback_when_embedder_unavailable(self) -> None:
        unavailable_embedder = SemanticConceptEmbedder(available=False)
        knowledge = Knowledge(self.state, embedder=unavailable_embedder)
        self.assertFalse(knowledge.vector_search_enabled)

        (self.docs / "guide.md").write_text("# Setup\nRun jarvis locally on Windows.\n", encoding="utf-8")
        res = knowledge.sync(self.docs, select=True)
        self.assertEqual(res["added"], 1)

        with self.state.transaction("BEGIN") as db:
            hits = knowledge.search(db, "Windows setup", limit=3)
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0]["path"], "guide.md")
            self.assertEqual(hits[0]["retrieval_source"], "fts")
            assert knowledge.last_search_telemetry is not None
            self.assertEqual(knowledge.last_search_telemetry.mode, "fts")

        # Default FastEmbedCpuEmbedder reports unavailable cleanly when fastembed is not installed
        default_embedder = FastEmbedCpuEmbedder()
        self.assertEqual(default_embedder.dimensions, 384)
        self.assertIsInstance(default_embedder.is_available(), bool)


if __name__ == "__main__":
    unittest.main()
