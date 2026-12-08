"""File selection, resumable embedding, folder changes and disk use of the knowledge index."""

import tempfile
import unittest
from pathlib import Path
from threading import Event
from unittest.mock import patch

from jarvis import knowledge as knowledge_module
from jarvis.desktop_turn import local_links
from jarvis.core import section_evidence
from jarvis.knowledge import MAX_DATA_BYTES, Knowledge, SyncStopped
from jarvis.knowledge_split import code_passages, html_passages
from jarvis.knowledge_vec import reciprocal_rank_fusion
from jarvis.state import State
from tests.test_hybrid_search import SemanticConceptEmbedder


class KnowledgeIndexingTests(unittest.TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.state = State(self.base / "state" / "jarvis.sqlite3", "indexing")
        self.embedder = SemanticConceptEmbedder()
        self.knowledge = Knowledge(self.state, embedder=self.embedder)

    def write(self, relative, text="plain words\n"):
        path = self.base / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def paths(self):
        with self.state.transaction("BEGIN") as db:
            return {row[0] for row in db.execute("SELECT path FROM knowledge_files")}

    def counts(self):
        """Passages, text index rows and vectors, which must always agree."""
        with self.state.transaction("BEGIN") as db:
            return tuple(db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
                         for table in ("knowledge_sections", self.knowledge.fts, self.knowledge.vec_table))

    def embedded(self):
        return sum(map(len, self.embedder.batch_calls))

    def test_environments_tool_folders_and_bulk_data_stay_out(self):
        for kept in ("docs/guide.md", "src/app.py", "environment/notes.md", ".github/workflow.yml", "small.json"):
            self.write(f"repo/{kept}")
        self.write("repo/.eslintrc.json", "{}")
        self.write("repo/forecast/.venv-chronos/Lib/site-packages/torch/api.h")
        self.write("repo/venv-gpu/Lib/thing.py")
        self.write("repo/myenv/pyvenv.cfg", "home = C:/Python\n")
        self.write("repo/myenv/Lib/thing.py")
        self.write("repo/lib/site-packages/thing.py")
        self.write("repo/.seed-state/orders.json")
        self.write("repo/app/vendor/library.js")
        self.write("repo/backup/old.md")
        self.write("repo/raw/dump.json", "[" + "1," * MAX_DATA_BYTES + "1]")
        self.write("repo/long.md", "word " * MAX_DATA_BYTES)

        result = self.knowledge.sync(self.base / "repo", add=True)

        self.assertEqual(self.paths(), {"docs/guide.md", "src/app.py", "environment/notes.md",
                                        ".github/workflow.yml", "small.json", ".eslintrc.json", "long.md"})
        self.assertEqual([(item["path"], item["code"]) for item in result["issues"]], [("raw/dump.json", "data_file")])

    def test_interrupted_embedding_resumes_without_repeating_work(self):
        for number in range(10):
            self.write(f"repo/{number}.md", f"billing note {number}\n")
        stop = Event()

        def stop_after_first_batch(info):
            if info["stage"] == "embedding" and info["current"]:
                stop.set()

        with patch.object(knowledge_module, "EMBED_BATCH_SIZE", 4):
            with self.assertRaises(SyncStopped):
                self.knowledge.sync(self.base / "repo", add=True, stop=stop, on_progress=stop_after_first_batch)
            self.assertEqual(self.counts(), (10, 10, 4))
            resumed = self.knowledge.sync()
        self.assertEqual(self.counts(), (10, 10, 10))
        self.assertEqual(self.embedded(), 10)
        self.assertNotIn("skipped", resumed)
        self.assertEqual(self.knowledge.sync()["reason"], "up_to_date")

    def test_interrupted_scan_does_not_stay_syncing(self):
        self.write("repo/a.md")
        stop = Event()
        with self.assertRaises(SyncStopped):
            self.knowledge.sync(self.base / "repo", add=True, stop=stop,
                                on_progress=lambda info: info["stage"] == "indexing" and stop.set())
        self.assertEqual(self.knowledge.status()["status"], "idle")
        self.assertIn("interrupted", self.knowledge.status()["detail"])

    def test_leftover_vectors_are_removed_and_do_not_block_sync(self):
        self.write("repo/a.md")
        with self.state.transaction("BEGIN IMMEDIATE") as db:
            db.execute(f"INSERT INTO {self.knowledge.vec_table}(chunk_id,embedding) VALUES(?,?)", (99, b"\0\0\x80?" * 8))
        self.knowledge.sync(self.base / "repo", add=True)
        self.assertEqual(self.counts(), (1, 1, 1))

    def test_adding_and_removing_folders_keeps_vectors_of_unchanged_files(self):
        # "alpha/alpha/a.md" also covers a subfolder that shares its root's label.
        for path in ("alpha/a.md", "alpha/alpha/a.md", "beta/b.md", "other/alpha/c.md"):
            self.write(path, f"invoice for {path}\n")
        self.knowledge.sync(self.base / "alpha", add=True)
        self.assertEqual((self.paths(), self.embedded()), ({"a.md", "alpha/a.md"}, 2))
        added = self.knowledge.sync(self.base / "beta", add=True)
        self.assertEqual(self.paths(), {"alpha/a.md", "alpha/alpha/a.md", "beta/b.md"})
        self.assertEqual((added["added"], added["unchanged"], self.embedded()), (1, 2, 3))
        self.knowledge.sync(self.base / "other" / "alpha", add=True)
        self.assertIn("alpha (2)/c.md", self.paths())
        self.assertEqual(self.embedded(), 4)

        removed = self.knowledge.remove_root(self.base / "alpha")
        self.assertEqual((self.paths(), removed["deleted"]), ({"beta/b.md", "alpha/c.md"}, 2))
        self.knowledge.remove_root(self.base / "beta")
        self.assertEqual((self.paths(), self.embedded(), self.counts()), ({"c.md"}, 4, (1, 1, 1)))
        with self.state.transaction("BEGIN") as db:
            self.assertEqual(self.knowledge.search(db, "invoice")[0]["path"], "c.md")
            self.assertEqual(db.execute("PRAGMA foreign_key_check").fetchall(), [])

        self.knowledge.remove_root(self.base / "other" / "alpha")
        self.assertEqual((self.paths(), self.counts()), (set(), (0, 0, 0)))
        status = self.knowledge.status()
        self.assertEqual((status["roots"], status["selected_root"], status["status"]), ([], None, "idle"))

    def test_removal_settles_when_the_remaining_folder_is_empty(self):
        kept = self.write("kept/a.md")
        self.write("gone/b.md")
        self.knowledge.sync(self.base / "kept", add=True)
        self.knowledge.sync(self.base / "gone", add=True)
        kept.unlink()
        self.knowledge.sync()
        self.knowledge.remove_root(self.base / "gone")
        self.assertEqual((self.paths(), self.knowledge.status()["status"]), (set(), "ready"))

    def test_removing_the_last_folder_returns_disk_space(self):
        self.write("repo/big.md", "".join(f"line {number} of the billing record\n" for number in range(20000)))
        self.knowledge.sync(self.base / "repo", add=True)
        before = self.state.path.stat().st_size
        with patch.object(knowledge_module, "RECLAIM_BYTES", 1024):
            self.knowledge.remove_root(self.base / "repo")
            self.assertLess(self.state.path.stat().st_size, before / 2)
            # The rebuilt database still indexes, searches and shrinks on partial removals.
            self.knowledge.sync(self.base / "repo", add=True)
            self.write("repo/small.md", "warranty terms\n")
            (self.base / "repo" / "big.md").write_text("short\n", encoding="utf-8")
            self.knowledge.sync()
        self.assertLess(self.state.path.stat().st_size, before / 2)
        with self.state.transaction("BEGIN") as db:
            self.assertEqual(self.knowledge.search(db, "refund guarantee")[0]["path"], "small.md")

    def test_source_links_open_the_right_folder(self):
        first, second = self.write("alpha/a.md", "invoice\n"), self.write("beta/b.md", "rollout\n")

        def targets(query):
            with self.state.transaction("BEGIN") as db:
                evidence = section_evidence(self.knowledge.search(db, query, limit=1))
                return [link.target for link in local_links(self.knowledge.evidence_roots(db), evidence)]

        self.knowledge.sync(self.base / "alpha", add=True)
        self.assertEqual(targets("invoice"), [first.resolve()])
        self.knowledge.sync(self.base / "beta", add=True)
        self.assertEqual(targets("invoice"), [first.resolve()])
        self.assertEqual(targets("rollout"), [second.resolve()])

    def test_identical_copies_fill_one_result(self):
        copy = {"heading": "Rules", "first_line": 2, "last_line": 3, "part": 0, "body": "same", "sha256": "aa", "location": None}
        rows = [{"id": 1, "path": "AGENTS.md", **copy}, {"id": 2, "path": "CLAUDE.md", **copy},
                {"id": 3, "path": "other.md", **copy, "sha256": "bb"}]
        fused, _ = reciprocal_rank_fusion(rows, [], limit=3)
        self.assertEqual([row["id"] for row in fused], [1, 3])

    def test_one_file_leaves_room_for_others(self):
        def row(number, path):
            return {"id": number, "path": path, "heading": str(number), "first_line": number, "last_line": number,
                    "part": number, "body": f"text {number}", "sha256": path, "location": None}

        rows = [row(1, "long.md"), row(2, "long.md"), row(3, "long.md"), row(4, "other.md")]
        fused, _ = reciprocal_rank_fusion(rows, [], limit=3)
        self.assertEqual([item["id"] for item in fused], [1, 2, 4])
        fused, _ = reciprocal_rank_fusion(rows[:3], [], limit=3)
        self.assertEqual([item["id"] for item in fused], [1, 2, 3])

    def test_code_passages_follow_definitions_and_keep_every_line(self):
        def function(name, indent=""):
            return [f"{indent}# About {name}.", f"{indent}def {name}():",
                    *(f"{indent}    {name}_value_{n} = {n}" for n in range(8)), ""]

        lines = ["import os", "", *function("load"), *function("save"), "class Store:", *function("read", "    "),
                 *function("write", "    ")]
        passages = list(code_passages("\n".join(lines), "storage", 260))
        covered = set()
        for _, first, last, _, text in passages:
            self.assertLessEqual(len(text), 260)
            self.assertEqual(text, "\n".join(lines[first - 1:last]))
            covered.update(range(first, last + 1))
        self.assertEqual({n for n, line in enumerate(lines, 1) if line} - covered, set())
        # A comment stays with its function, which starts and names its own passage.
        starts = {text.splitlines()[0].strip(): heading for heading, _, _, _, text in passages}
        self.assertEqual(starts["# About save."], "storage · save")
        self.assertEqual(starts["# About write."], "storage · write")

    def test_code_after_a_nested_function_is_named_after_the_outer_one(self):
        lines = ["def outer(", "    value,", "):", "    def inner():", "        return 1", "",
                 *(f"    total_{n} = value + {n}" for n in range(30))]
        passages = list(code_passages("\n".join(lines), "module", 200))
        self.assertGreater(len(passages), 2)
        self.assertEqual({heading for heading, *_ in passages[1:]}, {"module · outer"})

    def test_html_keeps_visible_text_and_scripts_without_markup(self):
        page = """<html><head><title>Pricing</title><style>.hero { color: red }</style></head>
<body><div class="hero"><h1>Plans &amp; prices</h1>
<p>The <b>starter</b> plan is free.</p><img src="a.png" alt="Plan comparison"></div>
<script>
function quote(size) { return size * 2; }
</script><script type="application/json">{"hidden": 1}</script></body></html>"""
        passages = list(html_passages(page, "pricing", 900))
        text = "\n".join(row[4] for row in passages)
        for shown in ("The starter plan is free.", "Plan comparison", "function quote(size)"):
            self.assertIn(shown, text)
        for markup in ("<p>", "hero", "color: red", "hidden"):
            self.assertNotIn(markup, text)
        plans = next(row for row in passages if row[0] == "Plans & prices")
        self.assertEqual(plans[1:3], (2, 3))
        self.assertEqual(next(row[:2] for row in passages if "quote" in row[4]), ("pricing · quote", 5))


if __name__ == "__main__":
    unittest.main()
