"""Unit tests for the Step 10B reproducible held-out evaluation suite."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from jarvis.routing import CATEGORY_LABELS
from tests.step10b_eval import (
    DEFAULT_CORPUS,
    DEFAULT_DATASET,
    main,
    render_markdown,
    run_evaluation,
)


class Step10BEvalHarnessTests(unittest.TestCase):
    def test_heldout_dataset_covers_all_seven_categories_and_compression_probes(self) -> None:
        dataset = json.loads(DEFAULT_DATASET.read_text(encoding="utf-8"))
        routing_categories = {case["expected_category"] for case in dataset["routing_cases"]}
        self.assertEqual(routing_categories, set(CATEGORY_LABELS.keys()))
        self.assertGreaterEqual(len(dataset["routing_cases"]), 35)
        self.assertGreaterEqual(len(dataset["retrieval_cases"]), 12)
        self.assertGreaterEqual(len(dataset["compression_cases"]), 8)
        for case in dataset["compression_cases"]:
            probes = case["probes"]
            for dim in ("key_facts", "unresolved_constraints", "source_citations", "user_preferences"):
                self.assertIn(dim, probes)
                self.assertTrue(probes[dim], f"Case {case['id']} missing probe dimension {dim}")

    def test_single_cli_command_produces_deterministic_json_and_markdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            json_out = root / "eval.json"
            md_out = root / "eval.md"
            rc = main([
                "--dataset", str(DEFAULT_DATASET),
                "--corpus", str(DEFAULT_CORPUS),
                "--json-out", str(json_out),
                "--md-out", str(md_out),
                "--skip-live",
            ])
            self.assertEqual(rc, 0)
            self.assertTrue(json_out.is_file())
            self.assertTrue(md_out.is_file())

            report = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertEqual(report["schema_version"], "step10b-eval-report-v1")
            self.assertEqual(report["routing"]["categories_covered"], 7)
            self.assertTrue(report["routing"]["step10a"]["deterministic"])
            self.assertEqual(report["routing"]["step10a"]["extra_llm_calls"], 0)
            self.assertEqual(report["routing"]["mode_overrides"]["accuracy"], 1.0)
            self.assertEqual(report["context_compression"]["step10a"]["compliance_rate"], 1.0)
            self.assertTrue(report["context_compression"]["step10a"]["deterministic"])
            self.assertGreater(
                report["routing"]["step10a"]["accuracy"],
                report["routing"]["baseline"]["accuracy"],
            )
            self.assertGreater(
                report["context_compression"]["step10a"]["retention"]["overall"]["rate"],
                report["context_compression"]["baseline"]["naive_truncation_retention"]["overall"]["rate"],
            )

            md = md_out.read_text(encoding="utf-8")
            self.assertIn("# Jarvis Step 10B Held-Out Evaluation Report", md)
            self.assertIn("## Executive Summary", md)
            self.assertIn("## 5. Refinement Gate Decision", md)

    def test_run_evaluation_is_reproducible_across_runs(self) -> None:
        r1 = run_evaluation(skip_live=True)
        r2 = run_evaluation(skip_live=True)
        self.assertEqual(r1["routing"]["step10a"]["correct"], r2["routing"]["step10a"]["correct"])
        self.assertEqual(
            r1["selective_retrieval"]["step10a_selective"]["gating_accuracy"],
            r2["selective_retrieval"]["step10a_selective"]["gating_accuracy"],
        )
        self.assertEqual(
            r1["context_compression"]["step10a"]["retention"],
            r2["context_compression"]["step10a"]["retention"],
        )
        self.assertIn("Reproduce", render_markdown(r1))


if __name__ == "__main__":
    unittest.main()
